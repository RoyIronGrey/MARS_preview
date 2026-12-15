"""Two waves with fixed, per-tool release. Vary the second N budget and gate independently."""
import asyncio
from time import monotonic
from m7_design import STATES, gpu
from m6_stream import workers, headroom, prepare, launch, blockers, until, masks, N_EVIDENCE, stream_metrics


def spec_for(tr):
    spec = dict(STATES[tr['state']])
    if 'n_tokens' in tr:
        spec['n_tokens'] = tr['n_tokens']
    return spec


async def execute(folder,row,configs,cal,engine):
    cfgs = [configs[spec_for(tr)['shards']] for tr in row['trace']]
    decisions = [row['action'],'B_'+row['gate']]
    aff = [masks(a[0],cfgs[0]['tool']) for a in decisions]
    lengths = []
    for tr in row['trace']:
        spec = spec_for(tr)
        lengths.extend([spec['bg_tokens']]*spec['background_count']+[spec['n_tokens'],64,64])
    await headroom(engine,row,lengths)
    waves = [dict(tr,decision=a,tools={},gpu={}) for tr,a in zip(row['trace'],decisions)]
    row.update(waves=waves,decisions=decisions)
    async with workers() as procs, asyncio.timeout(240):
        prepared = {(i,k):await prepare(folder/f'{i}-{k}',procs,cfgs[i],cal,k,aff[i][k])
                    for i in range(2) for k in 'ABC'}
        zero = row['zero'] = monotonic()+.1
        released = {k:asyncio.Event() for k in 'ABC'}

        async def wave(i,w):
            t = zero+w['arrival_s']
            await until(t)
            w['arrival_lag_s'] = monotonic()-t
            spec = spec_for(w)
            # Already idle masks share one barrier. Masks unblocked later have their own 10 ms lead.
            barrier = monotonic()+.010
            starts = {}
            async def run_tool(k):
                deps = blockers(row['mode'],aff[0],aff[1],k) if i else []
                for dep in deps:
                    await released[dep].wait()
                if not deps or max(waves[0]['tools'][dep]['release_s'] for dep in deps)<=w['arrival_s']:
                    start = barrier
                else:
                    key = max(waves[0]['tools'][dep]['release_s'] for dep in deps)
                    start = starts.setdefault(key,monotonic()+.010)
                task = await launch(prepared[i,k],k,cfgs[i],cal,aff[i][k],start,zero)
                w['tools'][k] = task
                if not i:
                    released[k].set()

            async def request(k,tag,n):
                w['gpu'][k] = await engine.request(k,tag,zero,n)

            async def new_root():
                delay = 2.7*spec['scale'] if w['decision'].endswith('delay') else 0.
                await until(t+delay)
                await request('N',N_EVIDENCE,spec['n_tokens'])

            async def continuation(role):
                await events[role]
                if role=='A':
                    await events['C']
                await request(role,w['tools'][role]['sha']+'|ok',64)

            async with asyncio.TaskGroup() as jobs:
                for j in range(3):
                    jobs.create_task(request(f'bg{j}','constant',spec['bg_tokens']))
                jobs.create_task(new_root())
                events = {k:jobs.create_task(run_tool(k)) for k in 'ABC'}
                for k in 'AB':
                    jobs.create_task(continuation(k))
            w['cpu_start_s'] = min(x['target_s'] for x in w['tools'].values())
        async with asyncio.TaskGroup() as tg:
            for i,w in enumerate(waves):
                tg.create_task(wave(i,w))
        for p in procs:
            if await p.wait():
                raise RuntimeError('CPU worker failed')
    row['metrics'] = stream_metrics(waves)


def validate(row,configs):
    costs = []
    decisions = [row['action'],'B_'+row['gate']]
    if row['decisions']!=decisions or len(row['waves'])!=2:
        raise ValueError('Action sequence mismatch')
    for w,tr,act in zip(row['waves'],row['trace'],decisions):
        spec = spec_for(tr)
        arms = masks(act[0],configs[spec['shards']]['tool'])
        if any(w[k]!=v for k,v in tr.items()) or w['decision']!=act:
            raise ValueError('Changed workload')
        if {k:v['mask'] for k,v in w['tools'].items()}!=arms:
            raise ValueError('Unexpected CPU mapping')
        lengths = dict(A=64,B=64,N=spec['n_tokens'],**{f'bg{i}':spec['bg_tokens'] for i in range(3)})
        g = w['gpu']
        t = tr['arrival_s']
        if g.keys()!=lengths.keys():
            raise ValueError('Missing request')
        for k,x in g.items():
            if x['cached'] or x['input_tokens']!=gpu.PROMPT or x['output_tokens']!=lengths[k]:
                raise ValueError('Token budget or cache mismatch')
            if not t<=x['submit']<=x['queued']<=x['scheduled']<=x['last_token']<=x['done']:
                raise ValueError('GPU timeline mismatch')
        if act.endswith('delay') and g['N']['submit']<t+2.7*spec['scale']-1e-6:
            raise ValueError('Premature N admission')
        costs.append(sum(g[k]['done']-t for k in 'ABN'))
    row['metrics'].update(current_s=costs[0],future_s=costs[1],total_s=sum(costs))
    u,v = row['waves']
    t = row['gap']
    first = {k:x['mask'] for k,x in u['tools'].items()}
    second = {k:x['mask'] for k,x in v['tools'].items()}
    for k,task in v['tools'].items():
        deps = blockers(row['mode'],first,second,k)
        if task['target_s']<max([t]+[u['tools'][dep]['release_s'] for dep in deps])-1e-6:
            raise ValueError('Tool started before mask release')
    for wave in (u,v):
        for role,keys in [('B','B'),('A','AC')]:
            if wave['gpu'][role]['submit']+1e-6<max(wave['tools'][k]['release_s'] for k in keys):
                raise ValueError('Missing continuation dependency')
    b,n = v['gpu']['B'],v['gpu']['N']
    row['metrics'].update(next_b_start_s=v['tools']['B']['target_s']-t,
        beta_first=b['scheduled']<n['scheduled'],beta_minus_n_submit_s=b['submit']-n['submit'],
        next_n_s=n['done']-t,next_beta_s=b['done']-t)
