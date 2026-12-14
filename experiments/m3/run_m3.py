"""Four-action CPU allocation and new-root admission trials. Run by path."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from m3_design import (BUSY_PROGRESS,DEFAULT_REF,HERE,SMOKE,TRACE,delay_seconds,evaluate,fingerprint,
                       gpu,interval_ticks,read,reference,report,save_json,schedule)
from m3_report import completed,groups,load_history,pack,summarize
from m3_trial import Observer,background,calibrate_state,execute
from run_m2 import ambient,inputs,measure,w

STAGES = ('pilot','noise','full')


def calibrate_clock(model):
    """Run the existing independent functional stream with opt-in decision logging."""
    command = [sys.executable,str(SMOKE),'--model',model,'--policy','mars',
               '--requests','4','--run']
    print('Measuring admission intervals on independent MARS n4 burst...',flush=True)
    result = None
    with subprocess.Popen(command,env=dict(os.environ,MARS_M3_TRACE_EVAL='1'),
                          stdout=subprocess.PIPE,text=True) as process:
        try:
            for line in process.stdout:
                print(line,end='',flush=True)
                if line.startswith('Report: '):
                    result = Path(line[8:].strip())
            if process.wait() or result is None:
                raise RuntimeError('MARS calibration stream failed. See n4 driver.log.')
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise
    validation = read(result)
    if not validation['functional_ok'] or validation['policy']!='mars' or validation['requests']!=4:
        raise ValueError('Independent calibration did not complete')
    events, = list(result.parent.glob('driver/*/events.jsonl'))
    timing = interval_ticks(map(json.loads,events.read_text(encoding='utf8').splitlines()))
    return dict(timing,source=str(events),commit=validation['checkout_commit'])


def locked(path,data):
    if path.exists():
        if fingerprint(read(path))!=fingerprint(data):
            raise ValueError(f'Changed frozen inputs in {path}. Use another --batch.')
    else:
        save_json(path,data)


async def run_stage(root,stage,plan,config,ref,cal,observer,session,retries,experiment=None):
    out = root/stage
    out.mkdir(exist_ok=True)
    report.write_csv(out/'schedule.csv',plan)
    log = out/'runs.jsonl'
    history = load_history(log)
    frozen = fingerprint(cal)
    if any(r['frozen_id']!=frozen for r in history):
        raise ValueError('Frozen settings changed since partial run')
    done = completed(plan,history)
    noise = read(root/'noise/summary.json')['noise95_s'] if stage=='full' else {}
    try:
        for key,items in groups(plan).items():
            if key in done:
                continue
            for attempt_no in range(retries+1):
                attempt = f'{session}-{attempt_no}'
                bad = []
                for item in items:
                    folder = out/'trials'/attempt/item['run_no']
                    folder.mkdir(parents=True)
                    row = dict(item,session=session,attempt=attempt,status='failed',reason='',
                               frozen_id=frozen,utc_s=time.time(),ambient=ambient(),
                               trace_path=str(folder.relative_to(root)))
                    print(f"{stage} {key} {item['scenario']} {item['config']} "
                          f"attempt {attempt_no+1} [{len(done)}/{len(groups(plan))} blocks]",flush=True)
                    try:
                        await execute(folder,config,row,cal,observer)
                        evaluate_trial = experiment.evaluate if experiment else evaluate
                        metrics,errors = evaluate_trial(row,ref,cal)
                        row.update(metrics=metrics,status='invalid' if errors else 'ok',
                                   reason='|'.join(errors))
                        bad.extend(errors)
                        if any(e.startswith('initial_state.') for e in errors):
                            print('Snapshot:',row['admission']['initial'],flush=True)
                        print(f"  {row['status']} J={metrics['j_s']:.4f}s "
                              f"N admitted={metrics['admit_s']:.6f}s {row['reason']}",flush=True)
                    except BaseException as exc:
                        row.update(reason=repr(exc),failure=traceback.format_exc())
                        raise
                    finally:
                        with log.open('a',encoding='utf8') as stream:
                            stream.write(json.dumps(row)+'\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                        history.append(row)
                if not bad:
                    done[key] = items
                    break
                print('Invalid block, retaining all actions:',key,bad,flush=True)
            else:
                raise RuntimeError(f'{key}: retry limit reached. Check attempts.csv, then --resume.')
    finally:
        summarize_stage = experiment.summarize if experiment else summarize
        summary = summarize_stage(out,plan,history,cal['delay_s'],noise)
        pack(root)
    if not summary['passed']:
        raise RuntimeError(f'{stage} incomplete')


async def run(root,config,ref,settings,stages,retries,experiment=None):
    engine = None
    state = root/'frozen.json'
    session = str(time.time_ns())
    try:
        for stage in stages:
            plan = experiment.schedule(stage) if experiment else schedule(stage)
            history = load_history(root/stage/'runs.jsonl')
            done = completed(plan,history)
            if history and not state.exists():
                raise ValueError('Missing frozen.json. Do not mix calibrations.')
            if state.exists():
                cal = read(state)
                if any(cal[k]!=v for k,v in settings.items()):
                    raise ValueError('Settings differ from frozen.json')
            if len(done)!=len(groups(plan)) and engine is None:
                info = gpu.preflight(Path(settings['engine']['model']))
                save_json(root/f'preflight-{session}.json',info)
                print('Loading local A100 MARS engine...',flush=True)
                engine = gpu.Engine(settings['engine'])
                observer = Observer(engine)
                async with asyncio.timeout(240):
                    warm = await engine.warm()
                    if not state.exists():
                        baseline = await calibrate_state(observer,settings)
                        cal = dict(settings,**baseline)
                        save_json(state,cal)
                    else:
                        # Repeat a background warm-up before resuming a frozen session.
                        await background(engine,time.monotonic()+gpu.LEAD,cal)
                    save_json(root/f'warm-{session}.json',warm)
            await run_stage(root,stage,plan,config,ref,cal,observer if engine else None,
                            session,retries,experiment)
    finally:
        if engine:
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=(*STAGES,'all'),default='all',
                        help='Run through this stage, including unfinished prerequisites')
    parser.add_argument('--interval',choices=('main','half','double','stress'),default='main')
    parser.add_argument('--reference',type=Path,default=DEFAULT_REF)
    parser.add_argument('--batch',default='v2')
    parser.add_argument('--n-tokens',type=int,default=339)
    parser.add_argument('--retries',type=int,default=2,help='Extra whole-block attempts per invocation')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--plan-only',action='store_true')
    args = parser.parse_args()
    if (not re.fullmatch(r'[a-zA-Z0-9_-]+',args.batch) or args.retries<0
            or not 1<=args.n_tokens<=gpu.MAX_BG):
        parser.error('Invalid batch, retry count or N token budget')
    source = args.reference
    if source==DEFAULT_REF and not source.exists():
        source = source.parent/'matrix-v1'
    if not source.exists():
        parser.error('Provide --reference with completed M2 matrix archive or directory')
    ref = reference(source)
    stages = STAGES if args.stage=='all' else STAGES[:STAGES.index(args.stage)+1]
    parent = gpu.ROOT/'outputs/m3'/args.batch
    root = parent/args.interval
    print('Output:',root,'N output tokens:',args.n_tokens,flush=True)
    print('Trials:',{k:len(schedule(k)) for k in stages},flush=True)
    print('Reference:',source,'model:',ref['cal']['engine']['model'],flush=True)
    if args.plan_only:
        return
    if sys.platform!='linux' or sys.version_info<(3,11) or os.getenv('CUDA_VISIBLE_DEVICES')!='0':
        parser.error('Use Linux, Python >=3.11, CUDA_VISIBLE_DEVICES=0')
    import fcntl
    shared = gpu.ROOT/'outputs/m2'
    shared.mkdir(exist_ok=True,parents=True)
    with (shared/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.exists() and not args.resume:
            parser.error('Output exists. Use --resume or a new --batch.')
        original = os.sched_getaffinity(0)
        base,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
        for k in ('host','control','tool','topology','steps','gcc','flags','scripts','syntax_sha'):
            if fingerprint(base[k])!=fingerprint(ref['base'][k]):
                raise ValueError(f'M2 matrix {k} changed. Verify checkout and environment.')
        root.mkdir(parents=True,exist_ok=True)
        files = [*HERE.glob('*.py'),HERE/'plan.csv',SMOKE,TRACE,
                 HERE.parent/'m2/controls/design.py']
        profile = dict(base=base,reference_id=ref['reference_id'],n_tokens=args.n_tokens,
                       scripts={p.name:w.digest(p.read_bytes()) for p in files})
        locked(parent/'profile.json',profile)
        locked(root/'profile.json',profile)
        locked(root/'reference.json',ref)
        clock = parent/'timing.json'
        if not clock.exists():
            # inputs() pins this process to 0..3. The independent driver needs 4,5 too.
            measure.pin(original)
            try:
                timing = calibrate_clock(ref['cal']['engine']['model'])
                save_json(clock,timing)
            finally:
                measure.pin(base['control'])
        timing = read(clock)
        locked(root/'timing.json',timing)
        delay = delay_seconds(args.interval,timing,ref['cal'])
        print(f"Evaluation median={timing['median_s']:.6f}s, {args.interval} delay={delay:.6f}s",
              flush=True)
        if timing['median_s']<.01 and args.interval=='main':
            print('Near-zero admission interval (<10 ms). Run --interval stress separately.',
                  flush=True)
        settings = dict(ref['cal'],delay_s=delay,interval=args.interval,n_tokens=args.n_tokens,
                        busy_min_tokens=BUSY_PROGRESS)
        src = root/'inputs'
        w.prepare(src,[base['compiler']],256)
        config = dict(base,src=str(src),sources=sources)
        asyncio.run(run(root,config,ref,settings,stages,args.retries))


if __name__=='__main__':
    main()
