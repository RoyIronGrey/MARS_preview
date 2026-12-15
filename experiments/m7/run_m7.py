"""M7 adaptive headroom, ordered concurrent DAGs and offline learning objectives."""
import argparse
import asyncio
import os
from pathlib import Path
import re
import sys
import tarfile
import time
import traceback
from types import SimpleNamespace

import m7_design as d
import m7_dags as dags
import m7_stream as stream
import m7_models as models
from m7_design import gpu, fingerprint, report, save_json, locked, append
from run_m4 import inputs, configs_for, ambient, calibrate, w

STAGES = ('pilot','b_pilot','a','b','c')


def plans_for(stage,rounds):
    selected = dict(calibrate=(),pilot=('pilot','b_pilot'),a=('pilot','a'),
                    b=('b_pilot','b'),c=(),all=('pilot','b_pilot','a','b'))[stage]
    return {s:dags.schedule(s=='b_pilot') if s.startswith('b') else d.schedule(s,rounds)
            for s in selected}


def pack(root):
    target = root.with_name(root.name+'-summary.tar.gz')
    temp = target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as archive:
        for folder in [root,*(root/s for s in STAGES)]:
            for p in sorted(folder.glob('*')):
                if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.jsonl','.csv'):
                    archive.add(p,arcname=p.relative_to(root),recursive=False)
    temp.replace(target)
    print('Archive:',target,flush=True)


def summarize(folder,plan,history,fit):
    valid = d.completed(plan,history)
    rows = [x for g in valid.values() for x in g]
    stage = folder.name
    info = dict(stage=stage,passed=len(rows)==len(plan),planned=len(plan),accepted=len(rows),
                valid_blocks=len(valid),attempted=len(history),failed=sum(x['status']=='failed' for x in history))
    report.write_csv(folder/'attempts.csv',[{k:r[k] for k in
        ('block_id','run_no','config','attempt','status','reason')} for r in history])
    report.write_csv(folder/'results.csv',[dict(run_no=r['run_no'],scenario=r['scenario'],rep=r['rep'],
                     config=r['config'],**r['metrics']) for r in rows])
    if stage.startswith('b'):
        report.write_csv(folder/'scaling.csv',dags.summarize(folder,rows))
        if stage=='b' and info['passed']:
            info.update(models.score_b(folder,rows,fit))
    else:
        info.update(max_lag_s=max((x['metrics']['max_lag_s'] for x in rows),default=None))
        if stage=='a' and info['passed']:
            info.update(d.score_a(folder,rows))
    save_json(folder/'summary.json',info)
    print(info,flush=True)
    return info


async def run(root,plans,configs,ref,frozen):
    engine = None
    session = str(time.time_ns())
    src = ref['source']
    try:
        for stage,plan in plans.items():
            folder = root/stage
            signature = fingerprint([frozen,plan])
            history = d.history_for(folder,plan,signature)
            done = d.completed(plan,history)
            blocks = d.groups(plan)
            if engine is None and len(done)<len(blocks):
                options = src['cal']['engine']
                save_json(root/f'preflight-{session}.json',gpu.preflight(Path(options['model'])))
                engine = gpu.Engine(options)
                async with asyncio.timeout(240):
                    save_json(root/f'warm-{session}.json',await engine.warm())
            folder.mkdir(exist_ok=True)
            report.write_csv(folder/'schedule.csv',plan)
            log = folder/'runs.jsonl'
            try:
                for key,items in blocks.items():
                    if key in done:
                        continue
                    for item in items:
                        path = folder/'trials'/session/item['run_no']
                        path.mkdir(parents=True)
                        row = dict(item,session=session,attempt=session,utc_s=time.time(),ambient=ambient(),
                                   frozen_id=signature,status='failed',reason='',trace_path=str(path.relative_to(root)))
                        print(f"{key} {item['run_no']} {item['config']} completed={len(done)}/{len(blocks)}",
                              flush=True)
                        try:
                            if stage.startswith('b'):
                                await dags.execute(path,row,configs,src['cal'],engine,ref['fit'])
                                print(' ',row['metrics'],flush=True)
                            else:
                                await stream.execute(path,row,configs,src['cal'],engine)
                                stream.validate(row,configs)
                                m = row['metrics']
                                print(f"  J={m['total_s']:.3f} B start={m['next_b_start_s']:.3f}"
                                      f" beta first={m['beta_first']} lag={m['max_lag_s']:.4f}",flush=True)
                            row['status'] = 'ok'
                        except BaseException as exc:
                            row.update(reason=repr(exc),failure=traceback.format_exc())
                            raise
                        finally:
                            append(log,row)
                            history.append(row)
                    done[key] = items
                    if len(done)%12==0 and len(done)<len(blocks):
                        summarize(folder,plan,history,ref['fit'])
                        pack(root)
            finally:
                summary = summarize(folder,plan,history,ref['fit'])
                pack(root)
            if not summary['passed']:
                raise RuntimeError(f'{stage} incomplete')
    finally:
        if engine:
            engine.close()


def server(root,plans,ref,rounds):
    base,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
    src = ref['source']
    for k in ('host','control','tool','topology','steps','gcc','flags','scripts','syntax_sha'):
        if fingerprint(base[k])!=fingerprint(src['profile']['base'][k]):
            raise ValueError(f'M5 base input changed: {k}')
    configs = configs_for(base,sources,root/'inputs')
    if {str(k):v['syntax_sha'] for k,v in configs.items()}!=src['profile']['syntax']:
        raise ValueError('M5 syntax groups changed')
    scripts = [p for folder in ('m3','m3b','m4','m5','m6','m7') for p in (d.HERE.parent/folder).glob('*.py')]
    scripts.append(d.HERE.parent/'m2/controls/design.py')
    profile = dict(protocol='M7-v1',base=base,reference_id=fingerprint(ref),
                   scripts={str(k.relative_to(gpu.ROOT)):w.digest(k.read_bytes()) for k in scripts})
    locked(root/'profile.json',profile)
    if not (root/'calibration.json').exists():
        if any((root/s/'runs.jsonl').exists() for s in STAGES):
            raise ValueError('Calibration missing from existing batch')
        w.prepare(root/'inputs',[base['compiler']],256)
    check = asyncio.run(calibrate(root,configs[16],src['ref'],2.7))
    if not check['median_bracket']:
        pack(root)
        raise ValueError('2.7 s outside full-B CPU medians. Inspect calibration.json')
    frozen = dict(profile_id=fingerprint(profile),cpu_id=fingerprint(check))
    locked(root/'frozen.json',frozen)
    if 'a' in plans:
        locked(root/'rounds.json',dict(rounds=rounds,plan_id=fingerprint(plans['a'])))
    if plans:
        asyncio.run(run(root,plans,configs,ref,frozen))
    else:
        pack(root)


def offline(root,rounds,ref):
    plan = d.schedule('a',rounds)
    if not (root/'a/summary.json').is_file() or not d.read(root/'a/summary.json')['passed']:
        raise ValueError('Finish M7-A first')
    profile = d.read(root/'profile.json')
    frozen = d.read(root/'frozen.json')
    if (profile['reference_id']!=fingerprint(ref) or fingerprint(profile)!=frozen['profile_id']
            or profile['protocol']!='M7-v1' or frozen['cpu_id']!=fingerprint(d.read(root/'calibration.json'))):
        raise ValueError('Changed inputs or calibration')
    locked(root/'rounds.json',dict(rounds=rounds,plan_id=fingerprint(plan)))
    history = d.history_for(root/'a',plan,fingerprint([frozen,plan]))
    done = d.completed(plan,history)
    if len(done)!=len(d.groups(plan)):
        raise ValueError('M7-A incomplete')
    rows = [x for block in done.values() for x in block]
    locked(root/'c-input.json',dict(source=fingerprint(rows),models=w.digest(Path(models.__file__).read_bytes())))
    print(models.score_c(root/'c',rows))
    pack(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('calibrate','pilot','a','b','c','all'),default='pilot')
    p.add_argument('--batch',default='v1')
    p.add_argument('--reference',type=Path,default=d.DEFAULT)
    p.add_argument('--rounds',type=int,choices=(4,8,12))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    args = p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',args.batch):
        p.error('Invalid batch')
    root = gpu.ROOT/'outputs/m7'/args.batch
    ref,_ = d.reference(args.reference)
    rounds = args.rounds or (d.read(root/'rounds.json')['rounds'] if (root/'rounds.json').exists() else 4)
    plans = plans_for(args.stage,rounds)
    print('Output:',root,'GPU traces:',{s:len(v) for s,v in plans.items()},'A rounds:',rounds)
    if args.stage in ('c','all'):
        print('C: offline, requires complete M7-A')
    if (root/'rounds.json').exists() and rounds!=d.read(root/'rounds.json')['rounds']:
        p.error('Round count locked. Use a new --batch.')
    if args.plan_only:
        return
    if args.stage!='c' and (sys.platform!='linux' or sys.version_info<(3,11)):
        p.error('Use the Linux server for calibration and GPU traces')
    if plans and os.getenv('CUDA_VISIBLE_DEVICES')!='0':
        p.error('Set CUDA_VISIBLE_DEVICES=0 on the verified A100')
    if root.exists() and not args.resume:
        p.error('Output exists. Use --resume or a new --batch.')
    from contextlib import ExitStack
    with ExitStack() as stack:
        if sys.platform=='linux':
            import fcntl
            shared = gpu.ROOT/'outputs/m2'
            shared.mkdir(exist_ok=True,parents=True)
            lock = stack.enter_context((shared/'.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        root.mkdir(parents=True,exist_ok=True)
        locked(root/'reference.json',ref)
        if args.stage!='c':
            server(root,plans,ref,rounds)
        if args.stage in ('c','all'):
            offline(root,rounds,ref)


if __name__=='__main__':
    main()
