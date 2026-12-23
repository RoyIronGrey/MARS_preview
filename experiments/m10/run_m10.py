"""M10 repair feedback and concurrent scheduling. The default path always waits for the A100 before loading vLLM."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from tasks10 import HERE, Task, REQUESTS, POINT
from workflow10 import TOKEN_CAP, execute
import report10
import report8 as out
import sandbox8
from run_m8 import locked
from runtime8 import ROOT, digest, gpu, monitor, nvml_report, text_request
sys.path.insert(0, str(HERE.parent/'scripts'))
import wait_m8r_d as gate

M8=HERE.parent/'m8'
STAGES={'pilot':['pilot'],'a':['a'],'b_pilot':['b_pilot'],'b':['b'],
        'quality':['pilot','a'],'scheduling':['b_pilot','b'],'all':['pilot','a','b_pilot','b']}


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=STAGES,default='pilot')
    p.add_argument('--batch',default='v1')
    p.add_argument('--seed',type=int,default=801)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--deadline',type=int,default=30,help='end-to-end success deadline, seconds')
    p.add_argument('--b-deadline',type=int,default=60)
    p.add_argument('--concurrency',type=int,default=3,choices=range(2,7))
    p.add_argument('--suite',choices=['requests','mixed'],default='requests')
    p.add_argument('--allow-zero',action='store_true',help='Allow diagnostic stage B without a successful G repair')
    p.add_argument('--model',type=Path,default=gate.MODEL)
    p.add_argument('--resume',action='store_true')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--plan-only',action='store_true')
    group.add_argument('--check-only',action='store_true')
    group.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--interval',type=int,default=5)
    p.add_argument('--samples',type=int,default=2)
    p.add_argument('--min-free-gib',type=float,default=30)
    p.add_argument('--timeout',type=int,default=0,help='wait limit in seconds (0 unlimited)')
    p.add_argument('--retries',type=int,default=3)
    a=p.parse_args(argv)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*',a.batch):
        p.error('Invalid batch name')
    if (min(a.samples,a.interval,a.reps,a.seed,a.deadline)<1 or a.reps>1000 or min(a.timeout,a.retries)<0
            or not 0<a.min_free_gib<=80 or a.deadline>180 or not 0<a.b_deadline<=180*a.concurrency or a.seed+a.reps+1000000>=2**32):
        p.error('Invalid timing, memory or seed settings')
    a.root=ROOT/'outputs/m10'/a.batch
    return a


def case_ids(a):
    return [REQUESTS,POINT] if a.suite=='mixed' else [REQUESTS]


def plans(a):
    rng=random.Random(a.seed)
    ids=case_ids(a)
    schedule={k:[] for k in ('pilot','a','b_pilot','b')}
    orders={False:rng.sample(list('LOG'),3),True:rng.sample(list('BCFPQJ'),6)}
    for n in range(-1,a.reps):
        for many in (False,True):
            stage=('b_pilot' if many else 'pilot') if n<0 else ('b' if many else 'a')
            order=orders[many]
            for task_id in range(1 if many else len(ids)):
                jobs=[dict(case=ids[(i+n)%len(ids)] if many else ids[task_id],
                           seed=a.seed+n+(10000*(i+1) if many else 0))
                      for i in range(a.concurrency if many else 1)]
                block=f"{a.seed+n}-"+('wave' if many else ids[task_id])
                k=(n+task_id)%len(order)
                for arm in order[k:]+order[:k]:
                    schedule[stage].append(dict(id=block+'-'+arm,block=block,jobs=jobs,arm=arm,
                        feedback={'L':'legacy','O':'observed'}.get(arm,'guard'),early=arm!='C',
                        repair=arm!='B',cpu=arm in 'PJ',gpu=arm in 'QJ',
                        deadline_s=a.b_deadline if many else a.deadline))
    return schedule


def identity(a,cases,uuid):
    files=[*M8.glob('*.py'),*HERE.glob('*.py'),HERE.parent/'m9/workflow9.py',Path(gate.__file__),
           HERE.parent/'m2/gpu.py',HERE.parent/'scripts/mars_nvml.sh']
    return dict(version='m10-v1',commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                uuid=uuid,cases=digest(cases),images={k:v['image_id'] for k,v in cases.items()},
                engine=gpu.options(a.model.resolve()),output_token_cap_per_job=TOKEN_CAP,plans=plans(a))


async def prepare(a):
    path=sandbox8.DEFAULT
    rows=sandbox8.read(path,len(gate.load(path)))
    cases={r['id']:r for r in rows if r['id'] in case_ids(a)}
    for ident in case_ids(a):
        if ident not in cases:
            raise ValueError(f'Missing {ident} in {path}. See experiments/m10/README.md')
        case=cases[ident]
        if case['image']!='swebench/sweb.eval.x86_64.'+ident.replace('__','_1776_')+':latest':
            raise ValueError(f'Unexpected image for {ident}')
        print('Inspecting',case['image'],flush=True)
        await sandbox8.inspect(case,4)
        Task(case)
    return cases


async def controls_for(cases):
    return {ident:await Task(case).calibrate() for ident,case in cases.items()}


def require(a,stage):
    for prior in {'pilot':[],'a':['pilot'],'b_pilot':['pilot','a'],'b':['pilot','a','b_pilot']}[stage]:
        path=a.root/prior/'summary.json'
        if not path.exists() or not gate.load(path)['clean']:
            raise SystemExit(f'Need complete valid monitored {prior}. Inspect {path} first.')
        if prior=='a' and not gate.load(path)['ready_for_b']:
            if not a.allow_zero:
                raise SystemExit('No successful G repair in A. Inspect a/candidates.csv. '
                                 'Use --allow-zero only for diagnostic contention runs.')
            print('DIAGNOSTIC B: A had no successful G repair.',flush=True)


def remaining(a,stages,schedule):
    # Recover summaries even if SSH died after an atomic attempt write.
    for i,stage in enumerate(stages):
        require(a,stage)
        plan=schedule[stage]
        folder=a.root/stage
        if set(report10.completed(folder))!={s['id'] for s in plan}:
            return stages[i:]
        info=report10.summarize(folder,plan)
        if stage in ('pilot','b_pilot') and not info['clean']:
            raise SystemExit(f'Check {folder}/summary.json before continuing')
    return []


async def worker(a,stages,schedule,uuid):
    from run_m2 import inputs
    root=a.root
    session=nvml_report()
    if session['session']['uuid']!=uuid:
        raise ValueError('Unexpected GPU')
    cases=await prepare(a)
    locked(root/'profile.json',identity(a,cases,uuid))
    cfg,_=inputs(SimpleNamespace(partner='syntax',branch='tool'))
    preflight=gpu.preflight(a.model)
    locked(root/'machine.json',dict(config=cfg,model=preflight['model'],torch=session['runtime']['torch'],
                                    kernel=session['session']['kernel']))
    out.save(root/f'session-{time.time_ns()}.json',dict(session=session,preflight=preflight))
    free,total=gate.query(uuid,os.environ)
    if free<max(a.min_free_gib,total*gate.BUDGET+2):
        raise RuntimeError('Insufficient free GPU memory for --gpu-fraction before engine load')
    engine=gpu.Engine(gpu.options(a.model.resolve()))
    try:
        engine.model8=str(a.model.resolve())
        async with asyncio.timeout(300):
            await engine.warm()
            await text_request(engine,'Say OK','warm',42,10,time.monotonic())
            kv=await engine.llm.engine_core.call_utility_async('get_kv_cache_stats')
            if kv['num_free_blocks']*kv['block_size']<4*4096:
                raise ValueError('Insufficient KV headroom')
        for stage in stages:
            require(a,stage)
            folder=root/stage
            plan=schedule[stage]
            done=report10.completed(folder)
            (folder/'attempts').mkdir(parents=True,exist_ok=True)
            for index,spec in enumerate(plan,1):
                if spec['id'] in done:
                    continue
                print(f"M10 TRIAL {stage} [{index}/{len(plan)}] {spec['id']}",flush=True)
                attempt=f"{time.time_ns()}-{spec['id']}"
                row=dict(spec=spec,attempt=attempt,status='failed',utc=time.time())
                private={}
                try:
                    row['diagnostic']=stage.startswith('b') and not gate.load(root/'a/summary.json')['ready_for_b']
                    async with asyncio.timeout(180*len(spec['jobs'])), monitor(uuid,row):
                        await execute(row,cases,engine,private)
                    row['status']='ok'
                    print(row['metrics'],flush=True)
                except BaseException as exc:
                    row['failure']=type(exc).__name__
                    private['traceback']=traceback.format_exc()
                    raise
                finally:
                    path=folder/'private'/attempt
                    path.mkdir(parents=True,exist_ok=True)
                    private['localization']={i:{k:c[k] for k in ('source','offset','file')} for i,c in cases.items()}
                    out.save(path/'artifacts.json',private)
                    row['artifact_hash']=digest(private)
                    out.save(folder/'attempts'/(attempt+'.json'),row)
                    report10.summarize(folder,plan)
                    out.pack(root)
            if stage in ('pilot','b_pilot') and not gate.load(folder/'summary.json')['clean']:
                raise SystemExit(f'Check {folder}/summary.json before continuing')
    finally:
        engine.close()


def main():
    a=options()
    os.chdir(ROOT)
    root=a.root
    stages=STAGES[a.stage]
    schedule=plans(a)
    print(f'M10 {root} | GPU fraction 0.30 | cap {TOKEN_CAP} tokens/job | deadlines {a.deadline}/{a.b_deadline}s | {a.suite} | concurrency {a.concurrency}')
    for stage in stages:
        print(stage,len(schedule[stage]),'trials:',[s['id'] for s in schedule[stage]],flush=True)
    if a.plan_only:
        return
    if not sys.platform.startswith('linux') or os.environ.get('CONDA_DEFAULT_ENV')!='mars-a100':
        raise SystemExit('Use Linux with conda activate mars-a100')
    import fcntl
    # Use the previous UUID, never the previous commit as an M10 version constraint.
    previous=gate.load(ROOT/'outputs/m8r/v2-3/profile-d.json')
    uuid=previous['session']
    root.mkdir(parents=True,exist_ok=True)
    with (root/('.worker.lock' if a.worker else '.launch.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This batch is already active.')
        if a.worker:
            if os.environ.get('M10_ADMITTED')!=uuid or not (root/'controls.json').exists():
                raise SystemExit('Use the normal M10 launcher')
            asyncio.run(worker(a,stages,schedule,uuid))
            return
        if not a.check_only:
            require(a,stages[0])
        if not a.check_only and (root/'profile.json').exists() and not a.resume:
            raise SystemExit('Use --resume or a new --batch')
        gate.verify_model(a.model)
        cases=asyncio.run(prepare(a))
        controls=asyncio.run(controls_for(cases))
        print('Docker controls passed:',list(controls),flush=True)
        if not a.check_only:
            locked(root/'profile.json',identity(a,cases,uuid))
            locked(root/'controls.json',controls)
            if not remaining(a,stages,schedule):
                out.pack(root)
                print('Already collected. No GPU needed.')
                return
        env=gate.monitor_env(uuid)
        def start(model,ready):
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
            return gate.run_command(cmd,dict(ready,M10_ADMITTED=uuid),r'^M10 TRIAL ')
        gate.log(f'M10 watching {uuid}, free threshold {a.min_free_gib} GiB')
        sys.exit(gate.wait(a,uuid,env,launch=start))


if __name__=='__main__':
    main()
