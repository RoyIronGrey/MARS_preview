"""Controlled DAG execution. The same root order is shared by all resource budgets."""
import asyncio
import random
from statistics import mean,median
from time import monotonic,perf_counter_ns

import m7_design
import m6_dags
from m6_dags import (branch, graph, predict, headroom, workers, prepare, launch, until,
                     summarize)


def schedule(smoke=False):
    rng = random.Random(704)
    rows = []
    for base in m6_dags.schedule(smoke)[::4]:
        n = base['n']
        perms = [rng.sample(range(n),n)]
        if not smoke:
            while len(perms)<2:
                order = rng.sample(range(n),n)
                if order not in perms:
                    perms.append(order)
        for j,order in enumerate(perms):
            budgets = [(2,2)] if smoke else rng.sample([(2,2),(2,4),(4,2),(4,4)],4)
            for cpu,slots in budgets:
                stage = 'b_pilot' if smoke else 'b'
                family = f"n{n}-graph{base['rep']}"
                rows.append(dict(base,stage=stage,cpu=cpu,slots=slots,order=order,permutation=j,
                    graph_id=family,block_id=f'{stage}-{family}-{j}',config=f'CPU{cpu}-GPU{slots}',
                    run_no=f'{stage}-{len(rows)+1:03}'))
    return rows


def ordered_prediction(item,fit,branches):
    order = item['order']
    pred = predict(dict(item,trace=[item['trace'][i] for i in order]),fit,
                   {j for j,i in enumerate(order) if i in branches})
    result = [None]*len(order)
    for i,p in zip(order,pred):
        result[i] = p
    return result


def check_order(row):
    fs = row['flows']
    # Preserve the observed call sequence on tied clocks or batched scheduler events.
    for stamp in ('ready_s','submit','queued','scheduled'):
        calls = row['ready_calls'] if stamp=='ready_s' else row['submit_calls']
        row['order_'+stamp] = sorted(calls,key=lambda i:fs[i]['nodes']['start'][stamp])
    if any(row[k]!=row['order'] for k in ('ready_calls','submit_calls','order_ready_s','order_submit')):
        raise ValueError('Root ready/submit order differs from frozen permutation')


async def execute(path,row,configs,cal,engine,fit):
    trace = row['trace']
    n = len(trace)
    await headroom(engine,row,[b for x in trace for b in (x['tokens'],64,64)])
    # Primary prediction is made before observing which optional paths are taken.
    timings = []
    for _ in range(21):
        t = perf_counter_ns()
        prediction = ordered_prediction(row,fit,set())
        timings.append((perf_counter_ns()-t)/1e6)
    cpu = asyncio.Queue()
    for core in configs[16]['tool'][:row['cpu']]:
        cpu.put_nowait(core)
    admission = asyncio.Semaphore(row['slots'])
    row.update(ready_calls=[],submit_calls=[])
    row['flows'] = [dict(nodes={}) for _ in trace]
    async with workers() as procs, asyncio.timeout(480):
        zero = row['zero'] = monotonic()+.1

        # Chain coroutine starts explicitly. Each root enters the semaphore queue
        # before waking the next task can transfer control to it.
        turns = [asyncio.Event() for _ in range(n+1)]
        async def flow(i,w,rank):
            rec = row['flows'][i]
            nodes = rec['nodes']
            cfg = configs[w['shards']]
            async def infer(tag,evidence,n_tokens):
                ready = monotonic()-zero
                if tag=='start':
                    row['ready_calls'].append(i)
                async with admission:
                    if tag=='start':
                        row['submit_calls'].append(i)
                    g = await engine.request(f'flow{i}-{tag}',evidence,zero,n_tokens)
                    nodes[tag] = dict(g,ready_s=ready)
                    return g['output_hash']

            async def tool(tag,role):
                ready = monotonic()-zero
                core = await cpu.get()
                allocated = monotonic()-zero
                try:
                    proc = await prepare(path/f'{i}-{tag}',procs,cfg,cal,role,[core])
                    task = await launch(proc,role,cfg,cal,[core],monotonic()+.010,zero)
                    if await proc.wait():
                        raise RuntimeError('DAG worker failed')
                    nodes[tag] = dict(task,allocated_s=allocated,ready_s=ready,done=monotonic()-zero)
                    return task['sha']
                finally:
                    cpu.put_nowait(core)

            await turns[rank].wait()
            turns[rank+1].set()
            first = await infer('start','fixed',w['tokens'])
            async with asyncio.TaskGroup() as tg:
                b = tg.create_task(tool('syntax','B'))
                c = tg.create_task(tool('compute','C')) if w['kind']=='fork' else None
            evidence = first+b.result()+(c.result() if c else '')
            rec['extended'] = w['kind']=='branch' and branch(w['seed'],b.result())
            if rec['extended']:
                extra = await infer('middle',evidence,64)
                evidence = extra+await tool('again','B')
            await infer('final',evidence,64)
            rec['completion_s'] = nodes['final']['done']

        async with asyncio.TaskGroup() as tg:
            for rank,i in enumerate(row['order']):
                tg.create_task(flow(i,trace[i],rank))
            await until(zero)
            turns[0].set()
    check_order(row)
    extended = {i for i,x in enumerate(row['flows']) if x['extended']}
    known = ordered_prediction(row,fit,extended)
    actual = [x['completion_s'] for x in row['flows']]
    topology = graph(trace,extended)
    if len(topology)!=sum(len(x['nodes']) for x in row['flows']):
        raise ValueError('Wrong DAG size')
    for (i,k),(_,_,deps) in topology.items():
        nodes = row['flows'][i]['nodes']
        if any(nodes[k]['ready_s']+1e-6<nodes[p]['done'] for _,p in deps):
            raise ValueError('Invalid DAG precedence')
        row['flows'][i].update(predicted_s=prediction[i],known_path_s=known[i])
    row['metrics'] = dict(workflows=n,queued_matches=row['order_queued']==row['order'],
        scheduled_matches=row['order_scheduled']==row['order'],nodes=len(topology),extended=len(extended),
        mae_s=mean(abs(x-y) for x,y in zip(actual,prediction)),
        known_path_mae_s=mean(abs(x-y) for x,y in zip(actual,known)),
        mean_s=mean(actual),makespan_s=max(actual),flows_per_s=n/max(actual),
        predicted_span_s=max(prediction),predict_ms=median(timings[1:]),
        cpu_setup_s=mean(v['target_s']-v['allocated_s'] for x in row['flows']
                         for v in x['nodes'].values() if 'allocated_s' in v))
