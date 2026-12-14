"""M4-A screen, M4-B held-out decisions, M4-C timed streams. Run by path."""
import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import sys
import tarfile
import time
import traceback
from types import SimpleNamespace

import m4_design as d
from m4_design import HERE, STATES, STAGES, gpu, fingerprint, read, report, save_json
from m3_design import DEFAULT_REF, reference, evaluate
from m3_report import load_history, completed, groups
from m3_trial import Observer, calibrate_state, execute
from run_m3b import calibrate, locked
from run_m2 import ambient, inputs, w
from m4_stream import stream


def configs_for(base,sources,src):
    if len(sources)!=16:
        raise ValueError('Need the 16 M2 syntax groups')
    configs = {}
    for n in sorted({s['shards'] for s in STATES.values()}):
        subset = (sources*2)[:n]
        digest = w.digest(b'\n'.join(w.digest(Path(p).read_bytes()).encode()
                                    for group in subset for p in group))
        configs[n] = dict(base,src=str(src),sources=subset,syntax_sha=digest)
    if configs[16]['syntax_sha']!=base['syntax_sha']:
        raise ValueError('M2 syntax inputs changed')
    return configs


def settings(frozen,state):
    s = STATES[state]
    cal = frozen['cal']
    return dict(cal,background_count=s['background_count'],n_tokens=s['n_tokens'],
                bg_tokens=s['bg_tokens'],delay_s=cal['delay_s']*s['scale'],
                bounds=frozen['bounds'][str(s['background_count'])])


async def snapshot_trial(folder,row,configs,ref,frozen,observer):
    state = row['state']
    cal = settings(frozen,state)
    cfg = configs[STATES[state]['shards']]
    await execute(folder,cfg,row,cal,observer)
    # M3 uses A2 solely as a minimum background last-token timestamp.
    # Short streams may finish at any time after zero. Keep all start/initial-state checks.
    local = dict(ref,base=dict(ref['base'],syntax_sha=cfg['syntax_sha']))
    m,errors = evaluate(row,local,dict(cal,A2=0.))
    m.update(d.race.slot_metrics(row['gpu'],row['background'],row['full_frames']))
    m.update(alpha_s=row['gpu']['A']['done'],beta_s=row['gpu']['B']['done'],
             delay_s=cal['delay_s'],n_tokens=cal['n_tokens'],bg_tokens=cal['bg_tokens'],
             bg_count=cal['background_count'],shards=STATES[state]['shards'])
    row['metrics'] = m
    return errors


def pack(root):
    dest = root.with_name(root.name+'-summary.tar.gz')
    tmp = dest.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        for folder in [root,*(root/k for k in STAGES[1:])]:
            for p in sorted(folder.glob('*')):
                if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.csv','.jsonl'):
                    t.add(p,arcname=p.relative_to(root),recursive=False)
    tmp.replace(dest)
    print('Archive:',dest,flush=True)


def summarize(out,plan,history,model):
    stage = out.name
    valid = completed(plan,history)
    rows = [r for g in valid.values() for r in g]
    summary = dict(stage=stage,planned=len(plan),accepted=len(rows),passed=len(rows)==len(plan),
                   valid_blocks=len(valid),attempted=len(history),
                   invalid=sum(r['status']=='invalid' for r in history),
                   failed=sum(r['status']=='failed' for r in history))
    report.write_csv(out/'attempts.csv',[{k:r[k] for k in
        ('block_id','run_no','config','session','attempt','status','reason')} for r in history])
    report.write_csv(out/'results.csv',[dict(block_id=r['block_id'],run_no=r['run_no'],
        rep=r['rep'],config=r['config'],**r['metrics']) for r in rows])
    if stage=='stream_pilot':
        if rows:
            summary['smoke'] = rows[0]['metrics']
            summary['decisions'] = rows[0]['decisions']
    elif stage=='c':
        pairs,stats = d.stream_stats(valid)
        report.write_csv(out/'paired.csv',pairs)
        report.write_csv(out/'waves.csv',[dict(block_id=r['block_id'],policy=r['config'],
            state=v['state'],arrival_s=v['arrival_s'],action=v['decision'],cpu_start_s=v['cpu_start_s'],
            arrival_lag_s=v['arrival_lag_s'],**{k+'_completion_s':g['done']-v['arrival_s']
                                               for k,g in v['gpu'].items()})
            for r in rows for v in r['waves']])
        if summary['passed']:
            summary['policies'] = stats
            report.write_csv(out/'policies.csv',stats)
    else:
        blocks = d.screen(valid)
        report.write_csv(out/'blocks.csv',blocks)
        effects = []
        for name,g in d.by_state(blocks).items():
            values = {k:mean(x[k] for x in g) for k in [*d.ACTIONS,'D_now_s','D_delay_s','I_s']}
            bands = d.interval([x['I_s'] for x in g]) if len(g)>=4 else {}
            effects.append(dict(state=name,n=len(g),**values,**bands,
                                best=min(d.ACTIONS,key=values.get),
                                contests=sum(x['contested'] for x in g)))
        report.write_csv(out/'states.csv',effects)
        summary.update(first=dict(Counter(r['metrics']['slot_first'] for r in rows)),
                       contested=sum(r['metrics']['slot_contested'] for r in rows))
        if stage=='a' and summary['passed']:
            model = d.fit(blocks)
            locked(out/'policy.json',model)
            report.write_csv(out/'choices.csv',[dict(state=s,**x) for s,x in model['choices'].items()])
        if stage=='b' and summary['passed']:
            pairs,stats = d.heldout(blocks,model)
            report.write_csv(out/'heldout.csv',pairs)
            report.write_csv(out/'policies.csv',stats)
            summary['policies'] = stats
    if model is not None:
        summary['policy_id'] = fingerprint(model)
    save_json(out/'summary.json',summary)
    print({k:v for k,v in summary.items() if k!='policies'},flush=True)
    for p in summary.get('policies',[]):
        print(f"  {p['policy']}: baseline - joint = {p['gain_s']:+.4f}s",flush=True)
    return summary


def append(log,row):
    with log.open('a',encoding='utf8') as f:
        f.write(json.dumps(row)+'\n')
        f.flush()
        os.fsync(f.fileno())


async def run_stage(root,stage,plan,configs,ref,frozen,observer,session,retries,model):
    out = root/stage
    out.mkdir(exist_ok=True)
    report.write_csv(out/'schedule.csv',plan)
    log = out/'runs.jsonl'
    history = load_history(log)
    signature = fingerprint([plan,frozen,model])
    if any(r['frozen_id']!=signature for r in history):
        raise ValueError('Changed plan, policy or calibration. Use a new --batch.')
    done = completed(plan,history)
    batches = groups(plan)
    try:
        for key,items in batches.items():
            if key in done:
                continue
            for attempt_no in range(retries+1):
                attempt = f'{session}-{attempt_no}'
                invalid = []
                for item in items:
                    folder = out/'trials'/attempt/item['run_no']
                    folder.mkdir(parents=True)
                    row = dict(item,session=session,attempt=attempt,status='failed',reason='',
                               frozen_id=signature,utc_s=time.time(),ambient=ambient(),
                               trace_path=str(folder.relative_to(root)))
                    print(f"{key} {item['config']} trial={item['run_no']} attempt={attempt_no+1}"
                          f" completed={len(done)}/{len(batches)} blocks",flush=True)
                    try:
                        if stage in ('stream_pilot','c'):
                            await stream(folder,row,configs,frozen['cal'],observer.engine,model)
                            # Queueing and arrival lag are outcomes, never grounds for deletion.
                            errors = []
                            print('  stream:',row['metrics'],flush=True)
                        else:
                            errors = await snapshot_trial(folder,row,configs,ref,frozen,observer)
                            m = row['metrics']
                            print(f"  J={m['j_s']:.3f}s first={m['slot_first']} "
                                  f"contested={m['slot_contested']} errors={errors}",flush=True)
                        invalid.extend(errors)
                        row.update(status='invalid' if errors else 'ok',reason='|'.join(errors))
                    except BaseException as exc:
                        row.update(reason=repr(exc),failure=traceback.format_exc())
                        raise
                    finally:
                        append(log,row)
                        history.append(row)
                if not invalid:
                    done[key] = items
                    break
            else:
                raise RuntimeError(f'{key}: {invalid}. Inspect attempts.csv before --resume.')
    finally:
        summary = summarize(out,plan,history,model)
        pack(root)
    if not summary['passed']:
        raise RuntimeError(f'{stage} incomplete')

async def run(root,plans,configs,ref,cal,retries):
    engine = observer = None
    session = str(time.time_ns())
    path = root/'frozen.json'
    frozen = read(path) if path.exists() else None
    if frozen and fingerprint(frozen['cal'])!=fingerprint(cal):
        raise ValueError('Changed calibration')
    if not frozen and any((root/s/'runs.jsonl').exists() for s in STAGES[1:]):
        raise ValueError('Missing frozen M4 inputs')
    try:
        for stage,plan in plans.items():
            model = read(root/'a/policy.json') if stage in ('b','c') else None
            if stage=='stream_pilot':
                model = d.stream_smoke()[1]
            history = load_history(root/stage/'runs.jsonl')
            if engine is None and len(completed(plan,history))<len(groups(plan)):
                info = gpu.preflight(Path(cal['engine']['model']))
                save_json(root/f'preflight-{session}.json',info)
                print('Loading local MARS A100 engine...',flush=True)
                engine = gpu.Engine(cal['engine'])
                observer = Observer(engine)
                async with asyncio.timeout(360):
                    warm = await engine.warm()
                    save_json(root/f'warm-{session}.json',warm)
                    if not frozen:
                        baselines = {}
                        for count in (2,3):
                            baselines[str(count)] = await calibrate_state(observer,dict(cal,background_count=count))
                        frozen = dict(cal=cal,measurements=baselines,
                                      bounds={k:v['bounds'] for k,v in baselines.items()})
                        locked(path,frozen)
                    observer.watching = False
            await run_stage(root,stage,plan,configs,ref,frozen,observer,session,retries,model)
    finally:
        if engine:
            engine.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=(*STAGES,'all'),default='pilot',
                   help='Run through this stage, skipping complete blocks on --resume')
    p.add_argument('--batch',default='v1')
    p.add_argument('--reference',type=Path,default=DEFAULT_REF)
    p.add_argument('--delay-s',type=float,default=2.7)
    p.add_argument('--test-rounds',type=int,choices=(4,8),default=8)
    p.add_argument('--retries',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    args = p.parse_args()
    if (not re.fullmatch(r'[A-Za-z0-9_-]+',args.batch) or args.retries<0
            or not math.isfinite(args.delay_s) or not 0<args.delay_s<60):
        p.error('Invalid batch, retries or delay')
    src = args.reference
    if src==DEFAULT_REF and not src.exists():
        src = src.parent/'matrix-v1'
    if not src.exists():
        p.error('Need completed M2 matrix (--reference)')
    ref = reference(src)
    if ref['cal']['engine']['max_num_seqs']!=4 or gpu.SLOTS!=4:
        p.error('Expected four GPU sequence slots')
    stop = 'c' if args.stage=='all' else args.stage
    plans = {'stream_pilot':d.stream_smoke()[0],'pilot':d.plan('pilot'),
             'a':d.plan('a'),'b':d.plan('b',args.test_rounds),'c':d.stream_plan()}
    selected = {k:v for k,v in plans.items() if STAGES.index(k)<=STAGES.index(stop)}
    root = gpu.ROOT/'outputs/m4'/args.batch
    print('Output:',root,'model:',ref['cal']['engine']['model'])
    print('Independent CPU checks: 8. GPU plan through',stop,{k:len(v) for k,v in selected.items()})
    print('M4-C entries are four-wave streams. Base delay:',args.delay_s,'test rounds:',args.test_rounds)
    for name,s in STATES.items():
        print(name,s)
    if args.plan_only:
        return
    if sys.platform!='linux' or sys.version_info<(3,11):
        p.error('Run on the Linux A100 server with Python >=3.11')
    if selected and os.getenv('CUDA_VISIBLE_DEVICES')!='0':
        p.error('Use CUDA_VISIBLE_DEVICES=0 on the verified A100 server')
    import fcntl
    shared = gpu.ROOT/'outputs/m2'
    shared.mkdir(parents=True,exist_ok=True)
    with (shared/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.exists() and not args.resume:
            p.error('Existing output. Use --resume or a fresh --batch.')
        base,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
        for k in ('host','control','tool','topology','steps','gcc','flags','scripts','syntax_sha'):
            if fingerprint(base[k])!=fingerprint(ref['base'][k]):
                raise ValueError(f'M2 matrix {k} changed')
        root.mkdir(parents=True,exist_ok=True)
        configs = configs_for(base,sources,root/'inputs')
        scripts = [p for folder in (HERE,HERE.parent/'m3',HERE.parent/'m3b') for p in folder.glob('*.py')]
        scripts.append(HERE.parent/'m2/controls/design.py')
        profile = dict(protocol='M4-v1',base=base,states=STATES,reference_id=ref['reference_id'],
                       delay_s=args.delay_s,test_rounds=args.test_rounds,plan_id=fingerprint(plans),
                       syntax={str(k):cfg['syntax_sha'] for k,cfg in configs.items()},
                       scripts={str(k.relative_to(gpu.ROOT)):w.digest(k.read_bytes()) for k in scripts})
        locked(root/'profile.json',profile)
        locked(root/'reference.json',ref)
        w.prepare(root/'inputs',[base['compiler']],256)
        check = asyncio.run(calibrate(root,configs[16],ref,args.delay_s))
        if not check['median_bracket']:
            pack(root)
            p.error('Delay must lie between the calibrated full B medians. Choose a new --batch and --delay-s.')
        if not selected:
            pack(root)
            return
        cal = dict(ref['cal'],delay_s=args.delay_s,n_tokens=339,bg_tokens=339,
                   trace_contention=True,cpu_check_id=fingerprint(check),profile_id=fingerprint(profile))
        asyncio.run(run(root,selected,configs,ref,cal,args.retries))


if __name__=='__main__':
    main()
