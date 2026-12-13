"""CPU-only M1 calibration. Run with --mode smoke, full or syntax."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time

import measure
import workloads as w
from analyze import analyze, latest_block_rows, write_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = HERE / 'plan.csv'


def parse_cpus(value):
    cpus = []
    for chunk in value.split(','):
        ends = list(map(int, chunk.split('-')))
        if len(ends) not in (1, 2) or ends[-1] < ends[0]:
            raise ValueError(f'Invalid CPU range {chunk}')
        cpus.extend(range(ends[0], ends[-1]+1))
    return cpus


def blocks(mode):
    groups = defaultdict(list)
    with PLAN.open(encoding='utf-8-sig') as stream:
        for i, row in enumerate(csv.DictReader(stream), 1):
            if int(row['run_no']) != i or row['stage'] != 'M1':
                raise ValueError('Unexpected M1 run order')
            groups[row['block_id']].append(row)
    if len(groups) != 60 or any(
        len(b) != 3 or {r['config'] for r in b} != {'cores=1', 'cores=2', 'cores=4'}
        or len({(r['scenario'], r['seed'], r['rep']) for r in b}) != 1
        for b in groups.values()
    ):
        raise ValueError('Incomplete or inconsistent M1 blocks')
    if mode == 'smoke':
        return [b for b in groups.values() if b[0]['rep'] == '1'
                and b[0]['scenario'] in ('build_S_solo', 'test_S_shared')]
    extra = []
    for kind in (['noop', 'syntax'] if mode == 'syntax' else ['noop', 'io', 'serial']):
        for load in ('solo', 'shared'):
            for rep in range(1, 6):
                seed = 901001 + len(extra)
                order = [1, 2, 4]
                random.Random(seed).shuffle(order)
                scenario = f'{kind}_S_{load}'
                extra.append([dict(stage='real' if kind == 'syntax' else 'control',
                                   scenario=scenario, rep=str(rep), seed=str(seed),
                                   run_no=f'{scenario}-{rep}-{i}', block_id=f'{scenario}-{rep}',
                                   order_in_block=str(i), config=f'cores={k}')
                              for i, k in enumerate(order, 1)])
    return extra if mode == 'syntax' else extra + list(groups.values())


def schedule(mode):
    rows, seen = [], set()
    for block in blocks(mode):
        first = block[0]
        name = first['scenario']
        if name not in seen:
            seen.add(name)
            for r in block:
                rows.append(dict(r, phase='warmup', run_no='warm-'+r['run_no'],
                                 block_id='warm-'+r['block_id']))
        rows.extend(dict(r, phase='measure') for r in block)
        if first['stage'] in ('M1', 'real'):
            # Repeat one identical action per block. Rotate the repeated CPU count.
            k = (1, 2, 4)[(int(first['rep'])-1) % 3]
            base = next(r for r in block if r['config'] == f'cores={k}')
            rows.append(dict(base, phase='noise', run_no='repeat-'+base['run_no'],
                             order_in_block='4'))
    return rows


def save_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    temp.replace(path)


def source_groups():
    paths = sorted((ROOT/'vllm-continuum/vllm').rglob('*.py'))
    if len(paths) < 16:
        raise ValueError('Missing vLLM Python sources')
    groups = [[str(p) for p in paths[i::16]] for i in range(16)]
    signature = w.digest(b'\n'.join(w.digest(Path(p).read_bytes()).encode()
                                     for group in groups for p in group))
    return groups, signature


def ambient():
    # Read existing host counters only. No scheduler or cgroup changes.
    info = {'loadavg': os.getloadavg()}
    for name in ('cpu', 'memory', 'io'):
        path = Path('/proc/pressure') / name
        try:
            info[name+'_pressure'] = path.read_text().partition('\n')[0]
        except OSError:
            pass
    return info


def configure(args):
    cpus = parse_cpus(args.tool)
    control = parse_cpus(args.control)
    if len(cpus) != 4 or not control:
        raise ValueError('Select exactly four tool cores and at least one control CPU')
    topology = measure.check_topology([control, cpus])
    measure.pin(control)
    compiler = shutil.which(args.cxx) if args.cxx else (
        shutil.which('x86_64-conda-linux-gnu-g++') or shutil.which('g++'))
    if not compiler or Path(compiler).resolve().name in ('ccache', 'sccache'):
        raise ValueError('Provide a direct GCC C++ executable using --cxx')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.update(CCACHE_DISABLE='1', CUDA_VISIBLE_DEVICES='', LC_ALL='C')
    version = subprocess.check_output([compiler, '--version'], text=True).splitlines()[0]
    groups, signature = source_groups() if args.mode == 'syntax' else ([], None)
    if signature:
        os.environ['M1_SYNTAX_SHA'] = signature
    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()
    plan = schedule(args.mode)
    profile = dict(mode=args.mode, tool=cpus, control=control, topology=topology,
                   cxx=compiler, compiler_version=version, flags=w.FLAGS, python=sys.version,
                   kernel=platform.release(),
                   steps=args.steps, timeout=args.timeout, cgroup=str(args.cgroup or ''),
                   host=platform.node(), commit=commit, syntax_sha256=signature,
                   plan_sha256=w.digest(PLAN.read_bytes()),
                   scripts={p.name: w.digest(p.read_bytes()) for p in HERE.glob('*.py')})
    key = w.digest(json.dumps(profile, sort_keys=True).encode())
    return cpus, groups, plan, profile, key


def trial(row, folder, args, cpus, src, compiler, groups, key):
    kind, size, load = row['scenario'].split('_')
    k = int(row['config'].split('=')[1])
    record = dict(row, cores=k, profile_id=key, status='failed', reason='',
                  trace_path=str(folder.relative_to(args.output)/'record.json'),
                  utc=datetime.now(timezone.utc).isoformat(), ambient=ambient())
    try:
        w.setup_trial(folder, kind, size, groups)
        with measure.contention(load == 'shared', cpus) as pids:
            record['interference_pids'] = pids
            record.update(measure.measure(folder, cpus[:k], args.timeout, args.cgroup,
                                         src=src, compiler=[compiler], kind=kind, size=size,
                                         steps=args.steps, sources=groups))
        record['status'] = 'ok'
    except Exception as exc:
        record['reason'] = f'{type(exc).__name__}: {exc}'
    save_json(folder/'record.json', record)
    print(f"{row['run_no']} {row['phase']} {row['scenario']} k={k} {record['status']} "
          f"{record.get('wall_s', 0):.4f}s {record['reason']}", flush=True)
    return record


def run(args):
    if sys.platform != 'linux':
        raise SystemExit('Linux is required for CPU affinity and /proc measurements.')
    if not 0 < args.steps <= 2**32-1 or not 0 < args.timeout <= 86400:
        raise ValueError('Invalid --steps or --timeout')
    if args.cgroup and not (args.cgroup/'cgroup.subtree_control').is_file():
        raise ValueError('Expected a delegated cgroup v2 parent with cpu enabled')
    cpus, groups, plan, profile, key = configure(args)
    out = args.output
    out.mkdir(parents=True, exist_ok=args.resume)
    import fcntl
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out/'profile.json'
        if args.resume:
            if json.loads(manifest.read_text(encoding='utf8'))['profile_id'] != key:
                raise ValueError('Profile changed. Use a new output directory.')
        else:
            save_json(manifest, dict(profile, profile_id=key))
            write_csv(out/'schedule.csv', plan)
        print(f'Output: {out}\n{profile["compiler_version"]}, CPUs {cpus}, '
              f'control {profile["control"]}, {len(plan)} including warmups and controls', flush=True)
        src = out/'inputs'
        w.prepare(src, [profile['cxx']], 16 if args.mode == 'smoke' else 256)
        checksum = w.digest(b''.join(f.read_bytes() for f in sorted(src.iterdir())
                                     if f.suffix in ('.cpp', '.h')))
        save_json(out/'inputs.json', dict(seed=w.SEED, source_sha256=checksum,
                                         units=w.UNITS, shards=w.SHARDS, steps=args.steps))
        history = out/'runs.jsonl'
        old = [json.loads(line) for line in history.read_text(encoding='utf8').splitlines()] if history.exists() else []
        done = {r['run_no'] for r in latest_block_rows(old) if r['status'] == 'ok'}
        pending = {r['block_id'] for r in plan if r['run_no'] not in done}
        if args.resume:
            # A fresh process may start with a cold filesystem cache.
            scenarios = {r['scenario'] for r in plan if r['block_id'] in pending}
            pending.update(r['block_id'] for r in plan
                           if r['phase'] == 'warmup' and r['scenario'] in scenarios)
        # Restart the entire interrupted/failed block, retaining all prior attempts.
        session = str(time.time_ns())
        with history.open('a', encoding='utf8') as stream:
            for row in plan:
                if row['block_id'] not in pending:
                    continue
                folder = out/'trials'/session/row['run_no']
                folder.mkdir(parents=True)
                result = trial(dict(row, session=session), folder, args, cpus, src,
                               profile['cxx'], groups, key)
                stream.write(json.dumps(result)+'\n')
                stream.flush()
                if result['status'] != 'ok' and (row['phase'] == 'warmup' or args.mode == 'smoke'):
                    analyze(out)
                    raise SystemExit(f'Check {folder} and retry with --resume')
        valid = analyze(out)
        if not valid:
            raise SystemExit('Incomplete or failed trials. See results.csv and runs.jsonl.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'full', 'syntax'], default='smoke')
    parser.add_argument('--control', default='0-3')
    parser.add_argument('--tool', default='4-7')
    parser.add_argument('--steps', type=int, default=16000000, help='Fixed iterations per test shard')
    parser.add_argument('--timeout', type=float, default=300, help='Seconds per trial')
    parser.add_argument('--cxx')
    parser.add_argument('--cgroup', type=Path, help='Optional delegated cgroup v2 parent')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.plan_only:
        from collections import Counter
        print(Counter((r['stage'], r['phase']) for r in schedule(args.mode)))
        return
    if args.resume and not args.output:
        parser.error('--resume requires --output')
    args.output = (args.output or ROOT/'outputs/m1'/f'{time.time_ns()}-{args.mode}').resolve()
    run(args)


if __name__ == '__main__':
    main()
