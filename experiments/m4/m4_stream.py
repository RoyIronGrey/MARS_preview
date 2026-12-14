"""M4-C: open-loop timed arrivals on one live engine, FIFO four-core tool lane."""
import asyncio
import math
import os
import signal
from statistics import mean
from time import monotonic

from m4_design import STATES, gpu
from m3_design import N_EVIDENCE, KV_TARGET
from m3_trial import until
from trial import masks, worker, collect


def stream_metrics(waves):
    front,all_jobs,ns,wait,queues = [],[],[],[],[]
    tokens,overlaps = 0,0
    prior_end = 0.
    for wave in waves:
        t = wave['arrival_s']
        overlaps += int(prior_end>t)
        req = wave['gpu']
        for k,g in req.items():
            delta = g['done']-t
            if delta<=0 or g['submit']<t:
                raise ValueError('Stream request before arrival or nonpositive completion')
            if k in ('A','B','N'):
                front.append(delta)
            if k=='N':
                ns.append(delta)
                wait.append(g['scheduled']-t)
            all_jobs.append(delta)
            prior_end = max(prior_end,g['done'])
            tokens += g['output_tokens']
        queues.append(wave['cpu_start_s']-t)
    def p95(xs):
        return sorted(xs)[math.ceil(.95*len(xs))-1]
    return dict(mean_foreground_s=mean(front),p95_foreground_s=p95(front),
                mean_all_s=mean(all_jobs),mean_n_s=mean(ns),max_n_s=max(ns),
                n_wait_s=mean(wait),cpu_wait_s=mean(queues),makespan_s=prior_end,
                jobs_per_s=len(all_jobs)/prior_end,tokens_per_s=tokens/prior_end,
                max_lag_s=max(w['arrival_lag_s'] for w in waves),overlapping_arrivals=overlaps)


async def stream(path,row,configs,cal,engine,model):
    trace = row['trace']
    choices = model['choices']
    policy = row['config']
    # Reserve for the entire finite trace even if no request retires before the last arrival.
    kv = await engine.llm.engine_core.call_utility_async('get_kv_cache_stats')
    lengths = []
    for item in trace:
        s = STATES[item['state']]
        lengths.extend([gpu.OUTPUT,gpu.OUTPUT,s['n_tokens']]+[s['bg_tokens']]*s['background_count'])
    need = sum(math.ceil((gpu.PROMPT+n)/kv['block_size']) for n in lengths)
    budget = kv['num_free_blocks']-math.ceil(kv['num_gpu_blocks']*(1-KV_TARGET))
    if need>budget:
        raise RuntimeError('Insufficient idle KV headroom for the whole M4-C trace')
    row.update(kv_required=need,kv_budget=budget,waves=[],decisions=[])
    procs,prepared = [],[]
    lane = asyncio.Lock()
    try:
        async with asyncio.timeout(360):
            # Pre-create dormant workers for every wave. No subprocess setup in measured time.
            for i,item in enumerate(trace):
                state = item['state']
                s = STATES[state]
                cfg = configs[s['shards']]
                act = choices[state][policy]
                row['decisions'].append(act)
                aff = masks(act[0],cfg['tool'])
                tools = {}
                for role,kind in [('A','build'),('B','syntax'),('C','test')]:
                    spec = dict(mask=aff[role],kind=kind,src=cfg['src'],compiler=cfg['compiler'],
                                syntax_sha=cfg['syntax_sha'],sources=cfg['sources'] if role=='B' else [],
                                steps=cal['c_steps'][s['phase']] if role=='C' else cfg['steps'])
                    tools[role] = await worker(path/f'{i}-{role}',spec,procs)
                prepared.append((tools,aff))
                row['waves'].append(dict(item,decision=act,gpu={},tools={}))
            zero = monotonic()+.1
            row['zero'] = zero

            async def wave(i,w):
                s,act = STATES[w['state']],w['decision']
                arrival = zero+w['arrival_s']
                tools,aff = prepared[i]
                await until(arrival)
                w['arrival_lag_s'] = monotonic()-arrival
                delay = cal['delay_s']*s['scale'] if act.endswith('_delay') else 0.

                async def request(label,evidence,length):
                    w['gpu'][label] = await engine.request(label,evidence,zero,length)

                async def new_root():
                    await until(arrival+delay)
                    await request('N',N_EVIDENCE,s['n_tokens'])

                async def collect_one(role):
                    result = await collect(tools[role],aff[role],start)
                    expected = dict(A=cal['tool_hashes']['A'],B=configs[s['shards']]['syntax_sha'],
                                    C=cal['c_hashes'][s['phase']])
                    if result['sha']!=expected[role]:
                        raise ValueError('Tool signature changed in stream')
                    w['tools'][role] = result

                async def continuation(role):
                    await events[role]
                    if role=='A':
                        await events['C']
                    await request(role,cal['tool_hashes'][role]+'|ok',gpu.OUTPUT)

                async with asyncio.TaskGroup() as jobs:
                    for j in range(s['background_count']):
                        jobs.create_task(request(f'bg{j}','constant',s['bg_tokens']))
                    jobs.create_task(new_root())
                    # Release the lane at tool completion, not GPU completion.
                    async with lane:
                        start = monotonic()+.010
                        w['cpu_start_s'] = start-zero
                        for p in tools.values():
                            p.stdin.write(f'{start}\n'.encode())
                            p.stdin.close()
                        events = {r:jobs.create_task(collect_one(r)) for r in 'ABC'}
                        for r in 'AB':
                            jobs.create_task(continuation(r))
                        await asyncio.gather(*events.values())

            async with asyncio.TaskGroup() as tasks:
                for i,w in enumerate(row['waves']):
                    tasks.create_task(wave(i,w))
            for p in procs:
                if await p.wait():
                    raise RuntimeError('CPU worker failed')
            row['metrics'] = stream_metrics(row['waves'])
    finally:
        for p in procs:
            if p.returncode is None:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        await asyncio.gather(*(p.wait() for p in procs),return_exceptions=True)
