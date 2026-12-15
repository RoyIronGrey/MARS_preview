"""M5 inter-wave effects on a single A100. Run by path."""
import argparse
import asyncio
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import SimpleNamespace

import m5_design as d
import m5_predict as forecast
from m5_report import summarize,pack
from m5_design import gpu, fingerprint, save_json, report, completed, groups, load_history
from run_m4 import configs_for, locked, calibrate, ambient, inputs, w, append
from m4_stream import stream


def history_for(folder,plan,signature):
    history = load_history(folder/'runs.jsonl')
    by_run = {x['run_no']:x for x in plan}
    for row in history:
        item = by_run.get(row['run_no'])
        if row['frozen_id']!=signature or not item or any(row[k]!=v for k,v in item.items()):
            raise ValueError('M5 plan, policy or profile changed. Use another --batch.')
    return history


async def run_stage(root,stage,plan,history,signature,configs,source,engine,progress,session,frozen=None):
    folder = root/stage
    folder.mkdir(exist_ok=True)
    report.write_csv(folder/'schedule.csv',plan)
    model = source['model']
    done = completed(plan,history)
    blocks = groups(plan)
    try:
        for key,items in blocks.items():
            if key in done:
                continue
            for item in items:
                path = folder/'trials'/session/item['run_no']
                path.mkdir(parents=True)
                row = dict(item,attempt=session,session=session,status='failed',reason='',
                           utc_s=time.time(),ambient=ambient(),frozen_id=signature,
                           trace_path=str(path.relative_to(root)))
                print(f"{key} {item['config']} {item['run_no']} completed={len(done)}/{len(blocks)}",flush=True)
                try:
                    progress.begin(row)
                    try:
                        await stream(path,row,configs,source['cal'],engine,d.dispatch(row,model))
                    finally:
                        row['counts'] = progress.end()
                    d.measure(row,model)
                    m = row['metrics']
                    print(f"  current={m['current_s']:.3f} future={m['future_s']:.3f} total={m['total_s']:.3f}"
                          f" active={m['active']} pending={m['remaining_tokens']} lag={m['max_lag_s']:.4f}",flush=True)
                    row['status'] = 'ok'
                except BaseException as exc:
                    row.update(reason=repr(exc),failure=traceback.format_exc())
                    raise
                finally:
                    append(folder/'runs.jsonl',row)
                    history.append(row)
            done[key] = items
    finally:
        rows = summarize(folder,plan,history,model,frozen)
        pack(root)
    if len(rows)!=len(plan):
        raise RuntimeError('Incomplete M5 stage')
    return rows


async def run(root,stages,plans,configs,source,profile):
    engine = progress = frozen = None
    session = str(time.time_ns())
    training = None
    try:
        for stage in stages:
            if stage=='b':
                folder = root/'b'
                folder.mkdir(exist_ok=True)
                frozen = forecast.train(training,source['model'],folder)
                locked(folder/'policy.json',frozen)
                print('B: frozen before C. CV error table:',folder/'cv_errors.csv',flush=True)
                pack(root)
                continue
            plan = plans[stage]
            signature = fingerprint([profile,plan,frozen])
            history = history_for(root/stage,plan,signature)
            if len(completed(plan,history))!=len(groups(plan)) and engine is None:
                if stage=='a' and (root/'b/policy.json').exists():
                    raise ValueError('A missing after B freeze. Restore original data or start new --batch.')
                if stages[-1]=='b':
                    raise ValueError('Finish --stage a first. Stage b only runs offline.')
                options = source['cal']['engine']
                save_json(root/f'preflight-{session}.json',gpu.preflight(Path(options['model'])))
                print('Loading local MARS engine...',flush=True)
                engine = gpu.Engine(options)
                progress = d.Progress(engine)
                async with asyncio.timeout(240):
                    save_json(root/f'warm-{session}.json',await engine.warm())
            rows = await run_stage(root,stage,plan,history,signature,configs,source,engine,progress,session,frozen)
            if stage=='a':
                training = rows
    finally:
        if engine:
            engine.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('calibrate',*d.STAGES,'all'),default='pilot')
    p.add_argument('--reference',type=Path,default=d.DEFAULT)
    p.add_argument('--rounds',type=int,choices=(4,8),default=4)
    p.add_argument('--batch',default='v1')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.batch):
        p.error('Invalid batch')
    path = args.reference
    if path==d.DEFAULT and not path.exists():
        path = path.parent/'v1'
    if not path.exists():
        p.error('Need --reference pointing to M4 v1-summary.tar.gz or the M4 v1 directory')
    source = d.reference(path)
    root = gpu.ROOT/'outputs/m5'/args.batch
    plans = {s:d.schedule(s,source['model'],args.rounds) for s in ('pilot','a','c')}
    stages = () if args.stage=='calibrate' else d.STAGES if args.stage=='all' else d.STAGES[:d.STAGES.index(args.stage)+1]
    print('Output:',root,'M4 reference:',path)
    print('Target states:',d.TARGETS,'A gaps:',d.TRAIN,'C gaps:',d.TEST)
    print('Independent CPU checks: 8. Trace counts:',{s:len(plans[s]) if s!='b' else 'offline' for s in stages})
    print('Each block has four primary actions and a same-action repeat. No repeated run in scoring.')
    if args.plan_only:
        return
    if sys.platform!='linux' or sys.version_info<(3,11):
        p.error('Use Linux with Python >=3.11')
    if stages and args.stage!='b' and os.getenv('CUDA_VISIBLE_DEVICES')!='0':
        p.error('Use CUDA_VISIBLE_DEVICES=0 for the verified A100')
    import fcntl
    shared = gpu.ROOT/'outputs/m2'
    shared.mkdir(parents=True,exist_ok=True)
    with (shared/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.exists() and not args.resume:
            p.error('Existing output. Use --resume or a new --batch.')
        if args.stage=='b' and not (root/'a/summary.json').exists():
            p.error('Finish --stage a first')
        base,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
        for k in ('host','control','tool','topology','steps','gcc','flags','scripts','syntax_sha'):
            if fingerprint(base[k])!=fingerprint(source['profile']['base'][k]):
                raise ValueError(f'M4 base input changed: {k}')
        configs = configs_for(base,sources,root/'inputs')
        if {str(k):v['syntax_sha'] for k,v in configs.items()}!=source['profile']['syntax']:
            raise ValueError('M4 syntax inputs changed')
        scripts = [p for folder in ('m3','m3b','m4','m5') for p in (d.HERE.parent/folder).glob('*.py')]
        scripts.append(d.HERE.parent/'m2/controls/design.py')
        profile = dict(protocol='M5-v1',base=base,reference_id=fingerprint(source),plan_id=fingerprint(plans),
                       rounds=args.rounds,scripts={str(k.relative_to(gpu.ROOT)):w.digest(k.read_bytes()) for k in scripts})
        root.mkdir(exist_ok=True,parents=True)
        locked(root/'profile.json',profile)
        locked(root/'reference.json',source)
        if not (root/'calibration.json').exists():
            if any((root/s/'runs.jsonl').exists() for s in plans) or args.stage=='b':
                raise ValueError('Missing CPU calibration for existing data')
            w.prepare(root/'inputs',[base['compiler']],256)
        check = asyncio.run(calibrate(root,configs[16],source['ref'],2.7))
        if not check['median_bracket']:
            pack(root)
            p.error('2.7 s outside B CPU medians. Inspect calibration.json and server load.')
        if not stages:
            pack(root)
            return
        locked(root/'frozen.json',dict(profile_id=fingerprint(profile),cpu_id=fingerprint(check)))
        asyncio.run(run(root,stages,plans,configs,source,profile))


if __name__=='__main__':
    main()
