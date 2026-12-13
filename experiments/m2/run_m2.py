"""CPU calibration and controlled two-root continuation on a single A100."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback

import gpu
import protocol
import report
from trial import run_trial, measure, workloads as w
from run import ambient, save_json, source_groups  # existing M1 helpers

ROOT = gpu.ROOT
HERE = protocol.HERE


def fingerprint(obj):
    return w.digest(json.dumps(obj,sort_keys=True).encode())


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def inputs(args):
    compiler = shutil.which('x86_64-conda-linux-gnu-g++') or shutil.which('g++')
    if not compiler or Path(compiler).resolve().name in ('ccache','sccache'):
        raise ValueError('Direct Conda GCC or g++ required')
    ctrl,tool = list(range(4)),list(range(4,8))
    topology = measure.check_topology([ctrl,tool])
    measure.pin(ctrl)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.update(CCACHE_DISABLE='1',LC_ALL='C')
    sources,signature = source_groups() if args.partner=='syntax' else ([],None)
    commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    files = [HERE/'plan.csv',*HERE.glob('*.py'),*(HERE.parent/'m1').glob('*.py')]
    profile = dict(tool=tool, control=ctrl, topology=topology, host=platform.node(),
                   kernel=platform.release(), commit=commit, python=sys.version,
                   scripts={str(p.relative_to(ROOT)):w.digest(p.read_bytes()) for p in files},
                   compiler=compiler, gcc=subprocess.check_output([compiler,'--version'],
                   text=True).splitlines()[0], flags=w.FLAGS, partner=args.partner,
                   branch=args.branch, steps=16000000, syntax_sha=signature)
    return profile, sources


def checked(folder, base_id, mode):
    meta = read(folder/'profile.json')
    outcome = read(folder/'summary.json')
    cal = read(folder/'calibration.json')
    if (not outcome['passed'] or meta['base_id']!=base_id or meta['mode']!=mode
            or meta['profile_id']!=outcome['profile_id'] or cal['base_id']!=base_id):
        raise ValueError(f'{folder}: incomplete or incompatible calibration')
    return cal


async def fit_branch(out, config, cal, session):
    # C is a fixed number of steps per shard, never an adaptive sleep loop.
    folder = out/'trials'/session/'fit-C'
    folder.mkdir(parents=True)
    measured = await run_trial(folder,config,'A','raw_free',c_only=config['steps'])
    save_json(out/'c_probe.json',measured)
    sample = measured['tools']['C']['returned']
    cal['c_steps'] = {name:round(config['steps']*cal[name]/sample)
                      for name in ('early','late')}
    if not all(0<x<2**32 for x in cal['c_steps'].values()):
        raise ValueError('C calibration outside uint32 workload range')


async def collect(args, out, profile, config, plan, cal, engine, session):
    history = out/'runs.jsonl'
    old = list(map(json.loads,history.read_text(encoding='utf8').splitlines()))
    done = report.latest(old)
    # Resume entire interrupted blocks only. Pressure failures stay in the data.
    pending = {r['block_id'] for r in plan if done.get(r['run_no'],{}).get('status')
               not in ('ok','invalid')}
    records = []
    with history.open('a',encoding='utf8') as f:
        for item in plan:
            if item['block_id'] not in pending:
                continue
            if item['stage']=='check' and not cal:
                cal = protocol.calibrate(records)
                cal['base_id'] = profile['base_id']
                cal['tool_hashes'] = {k:records[0]['tools'][k]['sha'] for k in 'AB'}
                if args.branch=='tool':
                    await fit_branch(out,config,cal,session)
                save_json(out/'calibration.json',cal)
                print('CPU calibration:',cal,flush=True)
            action = item['config'][-1]
            folder = out/'trials'/session/item['run_no']
            folder.mkdir(parents=True)
            row = dict(item,session=session,action=action,profile_id=profile['profile_id'],
                       status='failed',utc_s=time.time(),ambient=ambient(),
                       trace_path=str(folder.relative_to(out)/'record.json'))
            print(f"{item['run_no']} {item['scenario']} spare={action}",flush=True)
            try:
                row.update(await run_trial(folder,config,action,item['scenario'],
                                           cal,engine,cal.get('bg_tokens')))
                metrics,bad = protocol.evaluate(row,cal,cal.get('baseline'))
                for k in 'AB':
                    digest = row['tools'][k]['sha']
                    if cal and digest!=cal['tool_hashes'][k]:
                        raise ValueError(f'{k} result differs from calibration')
                    if records and digest!=records[0]['tools'][k]['sha']:
                        raise ValueError(f'{k} result changed')
                row.update(metrics=metrics,status='invalid' if bad else 'ok',reason='|'.join(bad))
                print(f"  {row['status']}  A={metrics['a_s']:.3f} B={metrics['b_s']:.3f} "
                      f"C={metrics['c_s']:.3f} skew={1000*metrics['skew_s']:.2f}ms "
                      f"B_wait={metrics.get('b_wait_s',0):.3f}s {row['reason']}",flush=True)
            except BaseException as exc:
                row.update(reason=str(exc),failure=traceback.format_exc())
                raise
            finally:
                save_json(folder/'record.json',row)
                f.write(json.dumps(row)+'\n')
                f.flush()
                records.append(row)


async def execute(args, base, sources, out, cpu, pilot, plan):
    base_id = fingerprint(base)
    use_gpu = args.mode in ('pilot','full')
    cal = {}
    opts = None
    if use_gpu:
        cal = checked(cpu,base_id,'calibrate')
        opts = gpu.options(args.model.resolve())
        if args.mode=='full':
            frozen = checked(pilot,base_id,'pilot')
            if (frozen['engine']!=opts or frozen['cpu_calibration_id']!=fingerprint(cal)):
                raise ValueError('CPU calibration or engine changed since pilot')
            cal = frozen
    profile = dict(base=base,base_id=base_id,mode=args.mode,engine=opts,
                   prior_id=fingerprint(cal),batch=args.batch)
    profile['profile_id'] = fingerprint(profile)
    if args.resume:
        if read(out/'profile.json')['profile_id']!=profile['profile_id']:
            raise ValueError('Cannot resume with different inputs')
    else:
        out.mkdir(parents=True)
        save_json(out/'profile.json',profile)
        report.write_csv(out/'schedule.csv',plan)
    (out/'runs.jsonl').touch()
    session = str(time.time_ns())
    src = out/'inputs'
    w.prepare(src,[base['compiler']],256)
    config = dict(base,src=str(src),sources=sources)
    engine = None
    try:
        if use_gpu:
            check = gpu.preflight(args.model)
            save_json(out/f'preflight-{session}.json',check)
            print('A100 preflight passed. Loading local model...',flush=True)
            engine = gpu.Engine(opts)
            async with asyncio.timeout(240):
                warm = await engine.warm()
                if args.mode=='pilot':
                    fit = await engine.fit(cal['late'],args.bg_tokens)
                    save_json(out/'bg_fit.json',fit)
                    cal = dict(cal,engine=opts, cpu_calibration_id=fingerprint(cal),
                               bg_tokens=fit['tokens'], baseline=fit['baseline'],
                               wait_gate=max(.10, max(r['queue_s'] for r in warm)+.05))
                else:
                    # Measure background in isolation again, keeping its length frozen.
                    baseline = await engine.background(time.monotonic()+gpu.LEAD,cal['bg_tokens'])
                    cal = dict(cal,baseline=baseline)
                save_json(out/f'baseline-{session}.json',dict(warm=warm,calibration=cal))
                save_json(out/'calibration.json',cal)
                print(f"Frozen burst: {gpu.SLOTS} x {cal['bg_tokens']} tokens; "
                      f"queue gate={cal['wait_gate']:.3f}s",flush=True)
        await collect(args,out,profile,config,plan,cal,engine,session)
    finally:
        try:
            if engine:
                engine.close()
        finally:
            passed = report.analyze(out)
    if not passed:
        raise SystemExit('Incomplete or invalid trial(s). Review results.csv before proceeding.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=['smoke','calibrate','pilot','full'])
    parser.add_argument('--partner',choices=['test','syntax'],default='test')
    parser.add_argument('--branch',choices=['timer','tool'],default='timer')
    parser.add_argument('--root',type=Path,default=ROOT/'outputs/m2')
    parser.add_argument('--model',type=Path,default=Path(gpu.MODEL))
    parser.add_argument('--batch',default='v1',help='New GPU pilot/full batch label')
    parser.add_argument('--bg-tokens',type=int,help='Override automatic fit in a fresh pilot')
    parser.add_argument('--resume',action='store_true',help='Resume interrupted full run')
    parser.add_argument('--plan-only',action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.batch):
        parser.error('Invalid batch label')
    if args.resume and args.mode!='full':
        parser.error('--resume is only for full')
    if args.bg_tokens is not None and (args.mode!='pilot' or not 64<=args.bg_tokens<=gpu.MAX_BG):
        parser.error('--bg-tokens requires pilot and 64..3840')
    plan = protocol.schedule(args.mode)
    folder = args.root.resolve()/f'{args.partner}-{args.branch}'
    cpu = folder/'calibrate'
    pilot = folder/f'pilot-{args.batch}'
    out = folder/(f'{args.mode}-{args.batch}' if args.mode in ('pilot','full') else args.mode)
    print(f"{len(plan)} trials, {args.mode}, B={args.partner}, C={args.branch}, {out}",flush=True)
    if args.plan_only:
        print('Analytic A/B scores:',[(protocol.analytic(c,g,'A'),protocol.analytic(c,g,'B'))
              for c,g in [(5,0),(9,0),(5,9),(9,9)]])
        return
    if sys.platform!='linux' or sys.version_info<(3,11):
        parser.error('Use Linux with the mars-a100 environment')
    import fcntl
    base,sources = inputs(args)
    args.root.resolve().mkdir(parents=True,exist_ok=True)
    with (args.root.resolve()/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.resume:
            if out.exists():
                parser.error('Output already exists. Use --root for new CPU runs or --batch for GPU.')
        asyncio.run(execute(args,base,sources,out,cpu,pilot,plan))


if __name__=='__main__':
    main()
