"""M8-R-Native: review vLLM sources without running model-generated programs."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import scan

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'m8'))
import report8 as report
from runtime8 import ROOT, Pool, digest, gpu, monitor, nvml_report, replay_request, text_request


async def scanner(name,core):
    cmd = [sys.executable,'-I','-S',str(HERE/'scan.py'),name]
    if core is not None:
        cmd.append(str(core))
    proc = await asyncio.create_subprocess_exec(*cmd,stdout=asyncio.subprocess.PIPE,
              stderr=asyncio.subprocess.PIPE,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    try:
        data,err = await proc.communicate()
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise RuntimeError(f'{name}: {err[-1500:]!r}')
    result = json.loads(data)
    if result['name']!=name or result['core']!=core:
        raise RuntimeError('Scanner identity mismatch')
    return result


def summary(result):
    return {k:v for k,v in result.items() if k not in ('cpu_s','core')}


def batches(args):
    ids = list(range(2 if args.stage=='pilot' else len(scan.GROUPS)))
    return [ids[i:i+args.concurrent] for i in range(0,len(ids),args.concurrent)]


def schedule(args):
    rng = random.Random(802)
    labels = ('S','E') if args.stage=='pilot' else ('S','E','C','G','I','K','J')
    rows = []
    for r in range(args.reps):
        for ids in batches(args):
            block = f'b{ids[0]}-r{r}'
            for label in rng.sample(labels,len(labels)):
                rows.append(dict(block=block,id=block+'-'+label,indices=ids,label=label))
    return rows


def scheduler(policy, left, sizes):
    def choose(jobs,running,now):
        def rank(j):
            root,role = j['root'],j['role']
            age = now-j['ready']
            size = sizes.get(role,0)
            if policy=='K':
                return (role=='plan',role!='final',size)
            if policy=='J':
                # Favor finishing a fork, but yield CPU to other roots if this
                # one already has work queued behind a saturated GPU.
                backlog = sum(other['kind']=='gpu' and other['root']==root for other in jobs)
                pressure = sum(other['kind']=='gpu' for other in running)
                weight = 4/(1+left[root])
                if j['kind']=='cpu':
                    return weight+size/(1+backlog*pressure)+age/10
                return 5*(role=='final')+weight+age/10
            return (size if j['kind']=='cpu' and policy in ('C','I') else
                    int(role=='final') if j['kind']=='gpu' and policy in ('G','I') else 0)
        return max((x for x in jobs if x['kind']==jobs[0]['kind']),key=rank)
    return choose


async def trial(row,engine,args,expected,reference=None,worker=scanner):
    spec = row['spec']
    policy = spec['label']
    ids = spec['indices']
    left = {i:len(scan.GROUPS[i]) for i in ids}
    sizes = {name:s['files']/max(x['files'] for x in expected.values()) for name,s in expected.items()}
    pool = Pool(range(4,4+args.cpu),args.slots,scheduler(policy,left,sizes))
    row.update(events=pool.events,dispatch=pool.dispatch,roots=[])
    records = {}
    pool.zero = row['zero'] = time.monotonic()

    async def review(i):
        names = scan.GROUPS[i]
        async def model(role,prompt,budget):
            key = f'{i}-{role}'
            async def request(_):
                if reference is None:
                    text,stat = await text_request(engine,prompt,key,802+i,budget,pool.zero)
                    records[key] = dict(prompt=prompt,text=text,length=stat['output_tokens'],
                                        prompt_hash=stat['prompt_hash'])
                else:
                    rec = reference[key]
                    if prompt!=rec['prompt']:
                        raise ValueError(f'Changed prompt: {key}')
                    stat = await replay_request(engine,rec,key,pool.zero)
                    if stat['prompt_hash']!=rec['prompt_hash'] or stat['output_tokens']!=rec['length']:
                        raise ValueError('GPU replay mismatch')
                    records[key] = rec
                return stat
            await pool.use('gpu',key,role,request,root=i)
            return records[key]['text']

        plan = await model('plan','Give a short maintainability review checklist for these vLLM modules: '
                           +', '.join(names)+'. Focus on testability and dependencies.',96)
        scanned = {}
        barrier = asyncio.Event()

        async def branch(name):
            result = await pool.use('cpu',f'{i}-scan-{name}',name,
                                    lambda mask:worker(name,mask[0]),root=i)
            if summary(result)!=expected[name]:
                raise ValueError('CPU source or scan changed: '+name)
            scanned[name] = pool.now()
            if len(scanned)==len(names):
                barrier.set()
            if policy=='S':
                await barrier.wait()
            prompt = ('Use this checklist: '+plan+'\nReview the static facts below. Identify one specific '
                      'review target, cite its file and function, and suggest a follow-up check. '
                      'Do not assume a defect.\n'+json.dumps(expected[name],sort_keys=True))
            note = await model('review-'+name,prompt,128)
            left[i] -= 1
            return note

        async with asyncio.TaskGroup() as tasks:
            branches = [tasks.create_task(branch(name)) for name in names]
        joined = pool.now()
        await model('final','Prioritize two follow-up reviews based only on these notes:\n'+
                    '\n'.join(t.result() for t in branches),160)
        row['roots'].append(dict(root=i,finish=pool.now(),join=joined,last_scan=max(scanned.values())))

    async with asyncio.TaskGroup() as tasks:
        for i in ids:
            tasks.create_task(review(i))
    if reference is not None and records.keys()!=reference.keys():
        raise ValueError('Missing requests')
    metrics = pool.stats([r['finish'] for r in row['roots']])
    scans = [e for e in pool.events if e['kind']=='cpu']
    reviews = [e for e in pool.events if e['role'].startswith('review-')]
    last = {r['root']:r['last_scan'] for r in row['roots']}
    metrics.update(files=sum(e['result']['files'] for e in scans),
                   cpu_s=sum(e['result']['cpu_s'] for e in scans),
                   early_reviews=sum(e['result']['scheduled']<last[e['root']] for e in reviews),
                   tokens=sum(r['length'] for r in records.values()))
    row['metrics'] = metrics
    row['work'] = digest([expected,records])
    return records


def freeze(path,data):
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))!=data:
            raise ValueError(f'Inputs changed at {path}. Use a fresh --root.')
    else:
        report.save(path,data)


async def run(a):
    check = a.stage=='check'
    if not check:
        if sys.platform!='linux':
            raise ValueError('Live runs require Linux and the A100')
        import fcntl
        sys.path.insert(0,str(HERE.parent/'m1'))
        import measure
        session = nvml_report()
        topology = measure.check_topology([list(range(4+a.cpu))])
        measure.pin(range(4))
        a.root.mkdir(parents=True,exist_ok=True)
        lock = (a.root/'.lock').open('w')
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected = {}
    for i,group in enumerate(scan.GROUPS):
        for name in group:
            core = 4 if not check or (sys.platform=='linux' and 4 in os.sched_getaffinity(0)) else None
            data = await scanner(name,core)
            expected[name] = summary(data)
            print(i,name,data['files'],'files',round(data['cpu_s'],3),'CPU s',flush=True)
    print('Scan OK:',sum(v['files'] for v in expected.values()),'files',digest(expected),flush=True)
    if check:
        return
    folder = a.root/a.stage
    if folder.exists() and not a.resume:
        raise ValueError('Use --resume or another --root')
    folder.mkdir(exist_ok=True)
    plan = schedule(a)
    options = gpu.options(a.model.resolve())
    options['max_num_seqs'] = a.slots
    probe = gpu.preflight(a.model)
    files = [*HERE.glob('*.py'),HERE.parent/'m8/runtime8.py',HERE.parent/'m8/report8.py',
             HERE.parent/'m2/gpu.py']
    freeze(a.root/'profile.json',dict(
        inputs=digest(expected),engine=options,model=probe['model'],python=sys.version,
        cpu=a.cpu,topology=str(topology),concurrent=a.concurrent,uuid=session['session']['uuid'],
        torch=session['runtime']['torch'],scripts={p.name:digest(p.read_text(encoding='utf8')) for p in files},
        commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()))
    freeze(folder/'plan.json',plan)
    stamp = str(time.time_ns())
    report.save(folder/f'session-{stamp}.json',dict(session=session,probe=probe))
    private = folder/'private'
    private.mkdir(exist_ok=True)
    attempts = folder/'attempts'
    attempts.mkdir(exist_ok=True)
    done = {r['spec']['id'] for r in report.history(folder) if r['status']=='ok'}
    engine = None
    try:
        if len(done)<len(plan):
            engine = gpu.Engine(options)
            engine.model8 = options['model']
            async with asyncio.timeout(300):
                await engine.warm()
                await text_request(engine,'Say OK','warm',42,10,time.monotonic())
                kv = await engine.llm.engine_core.call_utility_async('get_kv_cache_stats')
                if kv['num_free_blocks']*kv['block_size']<a.slots*4096:
                    raise ValueError('Insufficient KV headroom')
        for index,spec in enumerate(plan):
            if spec['id'] in done:
                continue
            print(index+1,'/',len(plan),spec,flush=True)
            row = dict(spec=spec,status='failed',utc=time.time())
            try:
                path = private/f"capture-{spec['indices'][0]}.json"
                if not path.exists():
                    capture = dict(spec=dict(spec,label='E'))
                    async with asyncio.timeout(900):
                        records = await trial(capture,engine,a,expected)
                    report.save(path,dict(data=records,sha=digest(records)))
                saved = json.loads(path.read_text(encoding='utf8'))
                if digest(saved['data'])!=saved['sha']:
                    raise ValueError('Changed capture')
                async with asyncio.timeout(900),monitor(session['session']['uuid'],row):
                    await trial(row,engine,a,expected,saved['data'])
                row['status'] = 'ok'
                print(row['metrics'],flush=True)
            except BaseException:
                row['failure'] = traceback.format_exc()
                raise
            finally:
                report.save(attempts/f'{stamp}-{index}.json',row)
    finally:
        if engine:
            engine.close()
        info = report.summarize(folder,plan)
        report.pack(a.root)
    if not info['passed']:
        raise SystemExit('Incomplete or mismatched trials')


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['check','pilot','compare'],required=True)
    p.add_argument('--root',type=Path,default=ROOT/'outputs/m8r-native/v1')
    p.add_argument('--model',type=Path,default=Path(gpu.MODEL))
    p.add_argument('--reps',type=int,default=1)
    p.add_argument('--cpu',type=int,choices=(2,4,8),default=4)
    p.add_argument('--slots',type=int,choices=(2,4,8),default=4)
    p.add_argument('--concurrent',type=int,choices=(1,2),default=2)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    a = p.parse_args(argv)
    if a.reps<1:
        p.error('Positive --reps required')
    return a


if __name__=='__main__':
    args = arguments()
    if args.plan_only:
        print(scan.GROUPS if args.stage=='check' else schedule(args))
    else:
        asyncio.run(run(args))
