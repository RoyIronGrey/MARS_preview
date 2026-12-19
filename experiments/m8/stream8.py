"""Continuous controlled DAGs. One arrival releases three foreground roots and background load."""
import asyncio
import os
import random
import signal
import statistics as st
import tempfile
from pathlib import Path
from time import monotonic, perf_counter
from runtime8 import Pool, pct
from policy import decide


def trace(seed, waves, pattern, gap, slots):
    rng = random.Random(seed)
    at = 0.
    out = []
    for i in range(waves):
        if i:
            at += {'fixed':gap, 'random':rng.uniform(.35,1.65)*gap,
                   'burst':(.12 if i%3 else 2.76)*gap}[pattern]
        out.append(dict(at=round(at,6),bg=[rng.choice((192,384,512)) for _ in range(slots-1)],
                        n=rng.choice((64,192,256,339)),branch=rng.random()<.5))
    return out


async def tool(cfg, role, mask):
    from trial import worker, collect
    spec = dict(mask=mask,kind=dict(A='build',B='syntax',C='test')[role],
                src=cfg['src'],compiler=cfg['compiler'],syntax_sha=cfg['syntax_sha'],
                sources=cfg['sources'] if role=='B' else [],steps=cfg['steps'])
    procs = []
    with tempfile.TemporaryDirectory(dir=cfg['tmp']) as tmp:
        try:
            p = await worker(Path(tmp)/'job',spec,procs)
            start = monotonic()
            p.stdin.write(f'{start}\n'.encode())
            p.stdin.close()
            result = await collect(p,mask,start)
            if await p.wait():
                raise RuntimeError('CPU worker failed')
            return result
        finally:
            for p in procs:
                if p.returncode is None:
                    try:
                        os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await p.wait()


async def execute(row, cfg, engine, args, run_tool=tool):
    pool = Pool(cfg['tool'],args.slots)
    history,observed,decisions,results = [],[],[],[]
    row.update(events=pool.events,dispatch=pool.dispatch,decisions=decisions,roots=results)
    spec = row['spec']
    pool.zero = row['zero'] = monotonic()+.05

    async def wave(i,w):
        t = w['at']
        start = perf_counter()
        lag = pool.now()-t
        history.append(t)
        interval = st.mean(b-a for a,b in zip(history,history[1:])) if i else args.prior_gap
        rates = {'cpu':[], 'gpu':[]}
        for e in pool.events:
            ref = e['estimate']
            if e['kind']=='gpu':
                ref = e['result']['output_tokens']*.027
            rates[e['kind']].append((e['end']-e['start'])/ref)
        state = dict(seed=spec['seed']*100+i,gap=interval,cores=pool.available('cpu'),
                     slots=pool.available('gpu'),p=(1+sum(observed))/(2+len(observed)),
                     **{k:st.median(v[-24:]) if v else 1 for k,v in rates.items()})
        collect_ms = (perf_counter()-start)*1000
        act,info = decide(state,spec['policy'],spec['error'],args.depth,args.samples,args.actions)
        decisions.append(dict(wave=i,state=state,at=pool.now(),lag=lag,action=act,
                              collect_ms=collect_ms,**info))

        async def cpu(role,suffix=''):
            width = 1+int(role==act[0])
            dur = dict(A=9.8,B=3.65,C=1.6)[role]/width
            return await pool.use('cpu',f'{i}-{role}{suffix}',role,
                                  lambda mask:run_tool(cfg,role,mask),width,dur,i)

        async def request(role,n,tag):
            key = f'{i}-{role}'
            await pool.use('gpu',key,role,lambda _:engine.request(key,tag,pool.zero,n),
                           estimate=6.2 if role=='N' else (8 if role.startswith('bg') else 1.7),root=i)
            return pool.now()-t

        async def nroot():
            if act.endswith('delay'):
                await asyncio.sleep(max(0,t+2.7-pool.now()))
            return await request('N',w['n'],'new')

        async def alpha():
            x,y = await a,await c
            return await request('A',64,x['sha']+y['sha'])

        async def beta():
            elapsed = await request('B',64,(await b)['sha'])
            observed.append(int(w['branch']))
            if w['branch']:
                return await request('B2',64,(await cpu('C','2'))['sha'])
            return elapsed

        async with asyncio.TaskGroup() as g:
            for j,length in enumerate(w['bg']):
                g.create_task(request(f'bg{j}',length,'fixed'))
            a,b,c = [g.create_task(cpu(k)) for k in 'ABC']
            jobs = [g.create_task(f()) for f in (alpha,beta,nroot)]
        results.append(dict(wave=i,**{k:j.result() for k,j in zip('ABN',jobs)}))

    async with asyncio.TaskGroup() as group:
        for i,w in enumerate(spec['trace']):
            while pool.now()<w['at']:
                await asyncio.sleep(max(0,w['at']-pool.now()))
            group.create_task(wave(i,w))
    response = [r[k] for r in results for k in 'ABN']
    nlat = [r['N'] for r in results]
    costs = [d['collect_ms']+d['ms'] for d in decisions]
    stats = pool.stats(response)
    stats.update(total_s=sum(response),n_p95_s=pct(nlat,.95),n_p99_s=pct(nlat,.99),
                 decision_p95_ms=pct(costs,.95),max_lag_s=max(d['lag'] for d in decisions),
                 switches=sum(x['action']!=y['action'] for x,y in zip(decisions,decisions[1:])))
    row['metrics'] = stats
    row['work'] = sorted((e['id'],e['result'].get('sha') or e['result']['prompt_hash'],
                          e['result'].get('output_tokens')) for e in pool.events)
