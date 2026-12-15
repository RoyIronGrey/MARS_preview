"""Concurrent, bounded DAG workload and discrete-event prediction for M6-C."""
import asyncio
from collections import Counter,defaultdict,deque
import hashlib
import heapq
from statistics import mean,median
from time import monotonic,perf_counter_ns
import random

from m6_design import report
from m6_stream import headroom,workers,prepare,launch
from m3_trial import until


def schedule(smoke=False):
    rng = random.Random(607 if not smoke else 606)
    rows = []
    for rep in range(1,2 if smoke else 3):
        for n in ([4] if smoke else rng.sample([4,8,16],3)):
            kinds = ['chain','fork','branch','branch']*(n//4)
            rng.shuffle(kinds)
            trace = [dict(kind=k,shards=rng.choice([8,16]),seed=rng.randrange(10**7),
                          tokens=rng.choice([64,256,339])) for k in kinds]
            for cpu,slots in ([(2,2)] if smoke else rng.sample([(2,2),(4,2),(2,4),(4,4)],4)):
                name = 'c_pilot' if smoke else 'c'
                rows.append(dict(stage=name,rep=rep,scenario=f'n{n}',n=n,cpu=cpu,slots=slots,trace=trace,
                                 config=f'CPU{cpu}-GPU{slots}',block_id=f'{name}-{n}-{rep}',
                                 run_no=f'{name}-{len(rows)+1:03}'))
    return rows


def branch(seed,sha):
    return bool(hashlib.sha256(f'{seed}-{sha}'.encode()).digest()[0]&1)


def graph(trace,branches):
    # Nodes: id -> (resource, role or token budget, predecessors).
    result = {}
    for i,w in enumerate(trace):
        def add(k,resource,work,*deps):
            result[i,k] = (resource,work,[(i,d) for d in deps])
        add('start','gpu',w['tokens'])
        add('syntax','cpu','B','start')
        deps = ['syntax']
        if w['kind']=='fork':
            add('compute','cpu','C','start')
            deps.append('compute')
        if w['kind']=='branch' and i in branches:
            add('middle','gpu',64,'syntax')
            add('again','cpu','B','middle')
            deps = ['again']
        add('final','gpu',64,*deps)
    return result


def predict(item,fit,branches):
    """FIFO list scheduling with finite CPU and GPU capacity. No observed node times."""
    nodes = graph(item['trace'],branches)
    caps = dict(cpu=item['cpu'],gpu=item['slots'])
    queue = {k:deque() for k in caps}
    succ = defaultdict(list)
    need = {}
    for k,(res,work,deps) in nodes.items():
        need[k] = len(deps)
        if not deps:
            queue[res].append(k)
        for dep in deps:
            succ[dep].append(k)
    busy,done = [],{}
    now = 0.
    while len(done)<len(nodes):
        for res in caps:
            while queue[res] and caps[res]:
                k = queue[res].popleft()
                caps[res] -= 1
                arg = nodes[k][1]
                if res=='gpu':
                    duration = fit['service'][str(arg)]
                else:
                    state = 'fast_B' if item['trace'][k[0]]['shards']==8 else 'bg512'
                    duration = fit['tools'][state+'/A/'+arg]+.010
                heapq.heappush(busy,(now+duration,k))
        now = busy[0][0]
        while busy and busy[0][0]==now:
            _,k = heapq.heappop(busy)
            caps[nodes[k][0]] += 1
            done[k] = now
            for child in succ[k]:
                need[child] -= 1
                if not need[child]:
                    queue[nodes[child][0]].append(child)
    return [done[i,'final'] for i in range(item['n'])]


async def execute(path,row,configs,cal,engine,fit):
    trace = row['trace']
    n = len(trace)
    await headroom(engine,row,[b for x in trace for b in (x['tokens'],64,64)])
    # Primary prediction is made before observing which optional paths are taken.
    timings = []
    for _ in range(21):
        t = perf_counter_ns()
        prediction = predict(row,fit,set())
        timings.append((perf_counter_ns()-t)/1e6)
    cpu = asyncio.Queue()
    for core in configs[16]['tool'][:row['cpu']]:
        cpu.put_nowait(core)
    admission = asyncio.Semaphore(row['slots'])
    row['flows'] = [dict(nodes={}) for _ in trace]
    async with workers() as procs, asyncio.timeout(480):
        zero = row['zero'] = monotonic()+.1

        async def flow(i,w):
            rec = row['flows'][i]
            nodes = rec['nodes']
            cfg = configs[w['shards']]
            async def infer(tag,evidence,n_tokens):
                ready = monotonic()-zero
                async with admission:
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

            await until(zero)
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
            for i,w in enumerate(trace):
                tg.create_task(flow(i,w))
    extended = {i for i,x in enumerate(row['flows']) if x['extended']}
    known = predict(row,fit,extended)
    actual = [x['completion_s'] for x in row['flows']]
    topology = graph(trace,extended)
    if len(topology)!=sum(len(x['nodes']) for x in row['flows']):
        raise ValueError('Wrong DAG size')
    for (i,k),(_,_,deps) in topology.items():
        nodes = row['flows'][i]['nodes']
        if any(nodes[k]['ready_s']+1e-6<nodes[p]['done'] for _,p in deps):
            raise ValueError('Invalid DAG precedence')
        row['flows'][i].update(predicted_s=prediction[i],known_path_s=known[i])
    row['metrics'] = dict(workflows=n,nodes=len(topology),extended=len(extended),
        mae_s=mean(abs(x-y) for x,y in zip(actual,prediction)),
        known_path_mae_s=mean(abs(x-y) for x,y in zip(actual,known)),
        mean_s=mean(actual),makespan_s=max(actual),flows_per_s=n/max(actual),
        predicted_span_s=max(prediction),predict_ms=median(timings[1:]),
        cpu_setup_s=mean(v['target_s']-v['allocated_s'] for x in row['flows']
                         for v in x['nodes'].values() if 'allocated_s' in v))


def summarize(folder,rows):
    data = []
    for item in rows:
        for i,f in enumerate(item['flows']):
            data.append(dict(run_no=item['run_no'],config=item['config'],rep=item['rep'],
                             n=item['n'],flow=i,kind=item['trace'][i]['kind'],
                             **{k:v for k,v in f.items() if k!='nodes'}))
    report.write_csv(folder/'flows.csv',data)
    groups = defaultdict(list)
    for r in rows:
        groups[r['scenario'],r['config']].append(r['metrics'])
    return [dict(scenario=s,config=k,repetitions=len(g),**{f:mean(x[f] for x in g) for f in g[0]})
            for (s,k),g in sorted(groups.items())]
