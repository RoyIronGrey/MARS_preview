"""M2 supplementary controls. Invoke by path from the MARS checkout."""
import argparse
import asyncio
import json
import re
import sys
import time
import traceback
from pathlib import Path

from design import (DEFAULT, MATRIX, C_LIMIT, FixedInputs, HERE, check, fingerprint,
                    gpu, pending, read, reference, report, schedule, w)
import analysis
from run_m2 import inputs, save_json, ambient, run_trial


def append(path, row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row)+'\n')
        f.flush()


async def fit_c(out, cfg, ref, session):
    """Fit actual C under A+B contention. Never sleep to pad a tool result."""
    cal = dict(ref['settings'],c_steps={},c_hashes={})
    work = dict(cfg,partner='test',branch='tool')
    async def probe(name, action, scene, steps=None):
        folder = out/'trials'/session/name
        folder.mkdir(parents=True)
        row = await run_trial(folder,work,action,scene,cal,c_only=steps)
        append(out/'probes.jsonl',dict(row,session=session,name=name,action=action,
                                       steps=steps or cal['c_steps'][scene.split('_')[0]]))
        if row['max_offset_s']>.05 or row['skew_s']>.05:
            raise ValueError('C probe launch drift')
        return row['tools']['C']

    base = await probe('probe','A','raw_free',cfg['steps'])
    for when in ('early','late'):
        target = cal[when]
        steps = round(cfg['steps']*target/base['returned'])
        for attempt in range(3):
            if not 0<steps<2**32:
                raise ValueError('C step count out of range')
            cal['c_steps'][when] = steps
            probes = [await probe(f'{when}-{attempt}-{a}',a,when+'_free') for a in 'AB']
            times = [c['returned'] for c in probes]
            print(f'{when} C target={target:.3f}s, steps={steps}, observed={times}',flush=True)
            if probes[0]['sha']!=probes[1]['sha']:
                raise ValueError('Inconsistent C outputs')
            if max(abs(t-target) for t in times)<=C_LIMIT*target:
                cal['c_hashes'][when] = probes[0]['sha']
                break
            steps = round(steps*target/(sum(times)/len(times)))
        else:
            raise ValueError('C calibration missed 3% tolerance. Retry in a quieter CPU window.')
    return cal


async def collect(out, config, ref, cal, engine, session, stage, plan, todo, history):
    for item in plan:
        if item['cluster'] not in todo:
            continue
        partner,branch = item['arm'].split('-')
        action = item['config'][-1]
        print(f"{stage} {item['position']}/{len(plan)} {item['arm']} "
              f"{item['scenario']} extra={action}",flush=True)
        folder = out/'trials'/session/item['run_no']
        folder.mkdir(parents=True)
        row = dict(item,session=session,utc_s=time.time(),ambient=ambient(),action=action,
                   status='failed',reason='',calibration_id=fingerprint(cal))
        try:
            cfg = dict(config,partner=partner,branch=branch)
            row.update(await run_trial(folder,cfg,action,item['scenario'],cal,
                                       engine,cal['bg_tokens'] if engine else None))
            metrics,bad = check(row,ref,config['syntax_sha'],cal,stage)
            row.update(metrics=metrics,status='invalid' if bad else 'ok',reason='|'.join(bad))
            print(f"  {row['status']} A={metrics['a_s']:.3f}s B={metrics['b_s']:.3f}s "
                  f"C={metrics['c_s']:.3f}s offset={metrics['c_error_s']:+.3f}s "
                  f"{row['reason']}",flush=True)
        except BaseException as e:
            row.update(reason=str(e),failure=traceback.format_exc())
            raise
        finally:
            append(out/'runs.jsonl',row)
            history.append(row)


async def execute_stage(root, config, arms, ref, stage, resume):
    out = root/stage
    plan = schedule(stage,arms)
    previous = {'cpu':None,'pilot':'cpu','full':'pilot'}[stage]
    cal = None
    if previous:
        source = root/previous
        if not (source/'summary.json').exists() or not read(source/'summary.json')['passed']:
            raise ValueError(f'Complete {previous} before {stage}')
        cal = read(source/'frozen.json')
        if fingerprint(cal)!=read(source/'summary.json')['frozen_id']:
            raise ValueError('Prior calibration changed')
    if out.exists() and not resume:
        raise ValueError(f'{out} exists. Continue with --resume or use a fresh --batch.')
    out.mkdir(parents=True,exist_ok=True)
    path = out/'runs.jsonl'
    history = list(map(json.loads,path.read_text(encoding='utf8').splitlines())) if path.exists() else []
    _,todo = pending(plan,history)

    def finalize():
        passed = analysis.summarize(out,plan,history,arms,ref,stage)
        if (out/'frozen.json').exists():
            save_json(out/'summary.json',dict(read(out/'summary.json'),
                      frozen_id=fingerprint(read(out/'frozen.json'))))
        analysis.pack(root)
        return passed

    if not todo:
        if finalize():
            print('Completed:',out,flush=True)
            return
        raise ValueError('Recorded invalid observations are retained. Use a new batch for a fresh run.')
    report.write_csv(out/'schedule.csv',plan)
    session = str(time.time_ns())
    engine = None
    try:
        if (out/'frozen.json').exists():
            saved = read(out/'frozen.json')
            if cal is not None and cal!=saved:
                raise ValueError('Calibration changed during resume')
            cal = saved
        if cal is None:
            cal = await fit_c(out,config,ref,session)
        save_json(out/'frozen.json',cal)
        if stage!='cpu':
            info = gpu.preflight(Path(cal['engine']['model']))
            save_json(out/f'preflight-{session}.json',info)
            print('Loading A100 MARS engine...',flush=True)
            engine = gpu.Engine(cal['engine'])
            async with asyncio.timeout(240):
                warm = await engine.warm()
                baseline = await engine.background(time.monotonic()+gpu.LEAD,cal['bg_tokens'])
                save_json(out/f'baseline-{session}.json',dict(warm=warm,baseline=baseline))
            cal = dict(cal,baseline=baseline)
        if todo:
            await collect(out,config,ref,cal,FixedInputs(engine,cal) if engine else None,
                          session,stage,plan,todo,history)
    finally:
        try:
            if engine:
                engine.close()
        finally:
            passed = finalize()
    if not passed:
        raise SystemExit(f'{stage}: invalid or incomplete rows. See {out}/results.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('cpu','pilot','full','all'),default='all')
    parser.add_argument('--matrix',action='store_true',help='Run all four arms in this batch')
    parser.add_argument('--batch',default='v1')
    parser.add_argument('--reference',type=Path,help='Prior Test-Timer full archive or directory')
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.batch):
        parser.error('Invalid batch label')
    ref = reference(args.reference)
    cal = ref['settings']
    arms = MATRIX if args.matrix else DEFAULT
    stages = ['cpu','pilot','full'] if args.stage=='all' else [args.stage]
    root = gpu.ROOT/'outputs/m2-controls'/('matrix-' if args.matrix else 'supplement-')
    root = root.with_name(root.name+args.batch)
    print('Output:',root,'Arms:',arms,flush=True)
    print('Trials:',{s:len(schedule(s,arms)) for s in stages},flush=True)
    print('Reference:',{k:cal[k] for k in ('early','late','bg_tokens','wait_gate')},flush=True)
    if args.plan_only:
        return
    if sys.platform!='linux' or sys.version_info<(3,11):
        parser.error('Use Linux and Python >=3.11')
    import fcntl
    from types import SimpleNamespace
    base,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
    for key in ('host','control','tool','topology','steps','gcc','flags','scripts'):
        if fingerprint(base[key])!=fingerprint(ref['base'][key]):
            raise ValueError(f'Original M2 {key} differs from reference')
    if gpu.options(Path(cal['engine']['model']))!=cal['engine']:
        raise ValueError('Engine parameters differ from reference')
    profile = dict(base=base,arms=list(arms),batch=args.batch,reference_id=fingerprint(ref),
                   controls={p.name:w.digest(p.read_bytes()) for p in HERE.glob('*.py')})
    lockdir = gpu.ROOT/'outputs/m2'
    lockdir.mkdir(parents=True,exist_ok=True)
    with (lockdir/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        root.mkdir(parents=True,exist_ok=True)
        if (root/'profile.json').exists() and fingerprint(read(root/'profile.json'))!=fingerprint(profile):
            raise ValueError('Batch profile changed. Use a new --batch.')
        save_json(root/'profile.json',profile)
        save_json(root/'reference.json',ref)
        src = root/'inputs'
        w.prepare(src,[base['compiler']],256)
        config = dict(base,src=str(src),sources=sources)
        for stage in stages:
            asyncio.run(execute_stage(root,config,arms,ref,stage,args.resume))


if __name__=='__main__':
    main()
