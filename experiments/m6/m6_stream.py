"""M6-A two-wave execution. The only treatment is the CPU release dependency."""
import asyncio
from contextlib import asynccontextmanager
import math
import os
import signal
from time import monotonic

from m6_design import STATES, gpu, prev
from m3_design import N_EVIDENCE, KV_TARGET
from m3_trial import until
from trial import masks, worker, collect
from m4_stream import stream_metrics


@asynccontextmanager
async def workers():
    procs = []
    try:
        yield procs
    finally:
        for p in procs:
            if p.returncode is None:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        await asyncio.gather(*(p.wait() for p in procs),return_exceptions=True)


async def headroom(engine,row,lengths):
    kv = await engine.llm.engine_core.call_utility_async('get_kv_cache_stats')
    need = sum(math.ceil((gpu.PROMPT+n)/kv['block_size']) for n in lengths)
    budget = kv['num_free_blocks']-math.ceil(kv['num_gpu_blocks']*(1-KV_TARGET))
    if need>budget:
        raise RuntimeError('Insufficient KV headroom for trace')
    row.update(kv_required=need,kv_budget=budget)


async def prepare(folder,procs,cfg,cal,role,mask):
    kind = dict(A='build',B='syntax',C='test')[role]
    spec = dict(mask=mask,kind=kind,src=cfg['src'],compiler=cfg['compiler'],
                syntax_sha=cfg['syntax_sha'],sources=cfg['sources'] if role=='B' else [],
                steps=cal['c_steps']['early'] if role=='C' else cfg['steps'])
    return await worker(folder,spec,procs)


async def launch(proc,role,cfg,cal,mask,start,zero):
    proc.stdin.write(f'{start}\n'.encode())
    proc.stdin.close()
    task = await collect(proc,mask,start)
    expected = dict(A=cal['tool_hashes']['A'],B=cfg['syntax_sha'],C=cal['c_hashes']['early'])
    if task['sha']!=expected[role]:
        raise ValueError('Tool signature mismatch')
    task.update(target_s=start-zero,release_s=start-zero+task['returned'])
    return task


def blockers(mode,first,second,role):
    if mode=='wave':
        return list(first)
    if mode!='tool':
        raise ValueError(mode)
    return [k for k,mask in first.items() if set(mask).intersection(second[role])]


async def execute(folder,row,configs,cal,engine):
    cfg = configs[16]
    decisions = [row['action'],'B_delay']
    aff = [masks(a[0],cfg['tool']) for a in decisions]
    lengths = []
    for tr in row['trace']:
        spec = STATES[tr['state']]
        lengths.extend([spec['bg_tokens']]*spec['background_count']+[spec['n_tokens'],64,64])
    await headroom(engine,row,lengths)
    waves = [dict(tr,decision=a,tools={},gpu={}) for tr,a in zip(row['trace'],decisions)]
    row.update(waves=waves,decisions=decisions)
    async with workers() as procs, asyncio.timeout(240):
        prepared = {(i,k):await prepare(folder/f'{i}-{k}',procs,cfg,cal,k,aff[i][k])
                    for i in range(2) for k in 'ABC'}
        zero = row['zero'] = monotonic()+.1
        released = {k:asyncio.Event() for k in 'ABC'}

        async def wave(i,w):
            t = zero+w['arrival_s']
            await until(t)
            w['arrival_lag_s'] = monotonic()-t
            spec = STATES[w['state']]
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
                task = await launch(prepared[i,k],k,cfg,cal,aff[i][k],start,zero)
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
                await request(role,cal['tool_hashes'][role]+'|ok',64)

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


def validate(row,model):
    prev.measure(row,model)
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
    requests = [g for wave in (u,v) for g in wave['gpu'].values()]
    # Reconstruct occupancy from V1 scheduled/last-token timestamps, not NVML.
    occupancy = prev.snapshot(requests,b['submit'])
    row['metrics'].update(first_pool_free_s=max(x['release_s'] for x in u['tools'].values()),
                          beta_minus_n_submit_s=b['submit']-n['submit'],
                          beta_active=occupancy['active'],beta_slot_wait_s=occupancy['slot_wait_s'],
                          next_beta_queue_s=b['scheduled']-b['queued'],next_n_s=n['done']-t)
    row['metrics'].update(next_b_start_s=v['tools']['B']['target_s']-t,next_beta_submit_s=b['submit']-t,
                          next_beta_s=b['done']-t,next_n_submit_s=n['submit']-t,
                          beta_before_n=b['submit']<n['submit'],beta_first=b['scheduled']<n['scheduled'],
                          next_beta_schedule_s=b['scheduled']-t,next_n_schedule_s=n['scheduled']-t)
