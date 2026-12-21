"""M9 Requests-1142. The default path always waits for the A100 before loading vLLM."""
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

from workflow9 import HERE, M8, TOKEN_CAP, calibrate, execute
import report9
import report8 as out
import sandbox8
from run_m8 import locked
from runtime8 import ROOT, digest, gpu, monitor, nvml_report, text_request
sys.path.insert(0, str(HERE.parent/'scripts'))
import wait_m8r_d as gate


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['pilot','main','all'],default='all')
    p.add_argument('--batch',default='v1')
    p.add_argument('--seed',type=int,default=801)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--deadline',type=int,default=30,help='end-to-end success deadline, seconds')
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
    if (min(a.samples,a.interval,a.reps,a.seed,a.deadline)<1 or min(a.timeout,a.retries)<0
            or not 0<a.min_free_gib<=80 or a.deadline>180 or a.seed+a.reps+400>=2**32):
        p.error('Invalid timing, memory or seed settings')
    a.root=ROOT/'outputs/m9'/a.batch
    return a


def plans(a):
    rng=random.Random(a.seed)
    order=rng.sample(list('ABCD'),4)
    schedule={'pilot':[], 'main':[]}
    for n in range(-1,a.reps):
        stage='pilot' if n<0 else 'main'
        k=n%4
        for arm in order[k:]+order[:k]:
            schedule[stage].append(dict(id=f"{a.seed+n}-{arm}",seed=a.seed+n,arm=arm,
                                        deadline_s=a.deadline))
    return schedule


def identity(a,case,uuid):
    files=[*M8.glob('*.py'),*HERE.glob('*.py'),Path(gate.__file__),
           HERE.parent/'m2/gpu.py',HERE.parent/'scripts/mars_nvml.sh']
    return dict(version='m9-v1',commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                uuid=uuid,case=digest(case),image=case['image_id'],engine=gpu.options(a.model.resolve()),
                output_token_cap=TOKEN_CAP,plans=plans(a))


async def prepare():
    case,=sandbox8.read(sandbox8.DEFAULT,1)
    await sandbox8.inspect(case,4)
    return case


def check_pilot(root):
    path=root/'pilot/summary.json'
    if not path.exists() or not gate.load(path)['pilot_ready']:
        raise ValueError('Complete a valid monitored pilot in the same batch first. See pilot/summary.json.')


async def worker(a,stages,schedule,uuid):
    from run_m2 import inputs
    root=a.root
    session=nvml_report()
    if session['session']['uuid']!=uuid:
        raise ValueError('Unexpected GPU')
    case=await prepare()
    locked(root/'profile.json',identity(a,case,uuid))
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
            if stage=='main':
                check_pilot(root)
            folder=root/stage
            plan=schedule[stage]
            done=report9.completed(folder)
            (folder/'attempts').mkdir(parents=True,exist_ok=True)
            for index,spec in enumerate(plan,1):
                if spec['id'] in done:
                    continue
                print(f"M9 TRIAL {stage} [{index}/{len(plan)}] {spec['id']}",flush=True)
                attempt=f"{time.time_ns()}-{spec['id']}"
                row=dict(spec=spec,attempt=attempt,status='failed',utc=time.time())
                private={}
                try:
                    async with asyncio.timeout(180), monitor(uuid,row):
                        await execute(row,case,engine,private)
                    row['status']='ok'
                    print(row['metrics'],flush=True)
                except BaseException:
                    row['failure']=traceback.format_exc()
                    raise
                finally:
                    path=folder/'private'/attempt
                    path.mkdir(parents=True,exist_ok=True)
                    private['localization']={k:case[k] for k in ('source','offset','file')}
                    out.save(path/'artifacts.json',private)
                    row['artifact_hash']=digest(private)
                    out.save(folder/'attempts'/(attempt+'.json'),row)
                    report9.summarize(folder,plan)
                    out.pack(root)
            if stage=='pilot':
                report9.summarize(folder,plan)
                check_pilot(root)
    finally:
        engine.close()


def main():
    a=options()
    os.chdir(ROOT)
    root=a.root
    stages=['pilot','main'] if a.stage=='all' else [a.stage]
    schedule=plans(a)
    print(f'M9 {root} | GPU fraction 0.30 | cap {TOKEN_CAP} output tokens | deadline {a.deadline}s')
    for stage in stages:
        print(stage,len(schedule[stage]),'trials:',[s['id'] for s in schedule[stage]],flush=True)
    if a.plan_only:
        return
    if not sys.platform.startswith('linux') or os.environ.get('CONDA_DEFAULT_ENV')!='mars-a100':
        raise SystemExit('Use Linux with conda activate mars-a100')
    import fcntl
    # Use the previous UUID, never the previous commit as an M9 version constraint.
    previous=gate.load(ROOT/'outputs/m8r/v2-3/profile-d.json')
    uuid=previous['session']
    root.mkdir(parents=True,exist_ok=True)
    with (root/('.worker.lock' if a.worker else '.launch.lock')).open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This batch is already active.')
        if a.worker:
            if os.environ.get('M9_ADMITTED')!=uuid or not (root/'controls.json').exists():
                raise SystemExit('Use the normal M9 launcher')
            asyncio.run(worker(a,stages,schedule,uuid))
            return
        if a.stage=='main' and not a.check_only:
            check_pilot(root)
        if not a.check_only and (root/'profile.json').exists() and not a.resume:
            raise SystemExit('Use --resume or a new --batch')
        gate.verify_model(a.model)
        case=asyncio.run(prepare())
        controls=asyncio.run(calibrate(case))
        print('Docker controls passed:',list(controls['suites']),flush=True)
        if not a.check_only:
            locked(root/'profile.json',identity(a,case,uuid))
            locked(root/'controls.json',controls)
            if all(set(report9.completed(root/st))=={s['id'] for s in schedule[st]} for st in stages):
                for st in stages:
                    report9.summarize(root/st,schedule[st])
                out.pack(root)
                if 'pilot' in stages:
                    check_pilot(root)
                print('Already collected. No GPU needed.')
                return
        env=gate.monitor_env(uuid)
        def start(model,ready):
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
            return gate.run_command(cmd,dict(ready,M9_ADMITTED=uuid),r'^M9 TRIAL ')
        gate.log(f'M9 watching {uuid}, free threshold {a.min_free_gib} GiB')
        sys.exit(gate.wait(a,uuid,env,launch=start))


if __name__=='__main__':
    main()
