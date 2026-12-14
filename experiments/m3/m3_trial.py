"""A fixed-window admission experiment on the existing MARS V1 engine."""
import asyncio
from collections import Counter
import os
import signal
from time import monotonic

from m3_design import BUSY_PROGRESS, N_EVIDENCE, bounds, capacity, gpu
from trial import collect, masks, worker


async def until(target):
    while (remaining := target-monotonic())>0:
        await asyncio.sleep(remaining)


async def background(engine,origin,cal):
    """The number of pressure requests is independent of the engine's slot limit."""
    count = cal.get('background_count',gpu.SLOTS)
    if count == gpu.SLOTS:
        return await engine.background(origin,cal['bg_tokens'])
    if not 1 <= count < gpu.SLOTS:
        raise ValueError('Invalid background concurrency')
    return await asyncio.gather(*(engine.request(f'bg{i}','constant',origin,cal['bg_tokens'])
                                  for i in range(count)))


class Observer:
    """Count delivered tokens and observe V1 queue stats without changing scheduling."""
    def __init__(self, engine):
        self.engine = engine
        self.core = engine.llm.engine_core
        get = self.core.get_output_async
        self.reset()

        async def observed():
            value = await get()
            if self.watching:
                for msg in value.outputs:
                    self.tokens[msg.request_id] += len(msg.new_token_ids)
                stats = value.scheduler_stats
                if stats is not None:
                    self.queue = (stats.num_running_reqs,stats.num_waiting_reqs)
                    self.usage = stats.kv_cache_usage
                    self.last_stats = monotonic()
                if len(self.tokens)==self.background_count and min(self.tokens.values())>=BUSY_PROGRESS:
                    self.ready.set()
            elif self.trace_zero is not None and value.scheduler_stats is not None:
                stats = value.scheduler_stats
                if stats.num_running_reqs==gpu.SLOTS and stats.num_waiting_reqs>0:
                    # EngineCore timestamps share the request events' monotonic clock.
                    active = [m.request_id for m in value.outputs if m.new_token_ids]
                    self.full_frames.append((value.timestamp-self.trace_zero,
                                             stats.num_waiting_reqs,active))
            return value
        # AsyncLLM calls this instance method on every output, even after warm-up.
        self.core.get_output_async = observed

    def reset(self):
        self.trace_zero = None
        self.full_frames = []
        self.background_count = gpu.SLOTS
        self.tokens = Counter()
        self.queue = None
        self.usage = self.last_stats = None
        self.ready = asyncio.Event()
        self.watching = True

    async def begin(self, tasks, busy, cal):
        # No unfinished roots from preceding trials. Check total capacity before
        # launching any new work. Later account for the live busy KV occupancy.
        self.reset()
        self.background_count = cal.get('background_count',gpu.SLOTS)
        self.idle = await self.core.call_utility_async('get_kv_cache_stats')
        if not self.idle or 'error' in self.idle:
            raise RuntimeError(f'No engine KV stats: {self.idle}')
        if capacity(self.idle,cal,busy)['blocked']:
            raise RuntimeError('Insufficient idle KV headroom for M3')
        if not busy:
            return monotonic()+.08, None, None
        origin = monotonic()
        bg = tasks.create_task(background(self.engine,origin,cal))
        async with asyncio.timeout(5):
            await self.ready.wait()
        # Give the three already prepared workers time to receive their barrier.
        # Background work before this new zero must not enter the cost function.
        return monotonic()+.010, bg, origin

    async def snapshot(self, zero, busy, cal):
        await until(zero)
        taken = monotonic()-zero
        self.watching = False
        if cal.get('trace_contention'):
            self.trace_zero = zero
        served = [v for k,v in sorted(self.tokens.items(),key=lambda kv:kv[0].rsplit('-',1)[-1])]
        running,waiting = self.queue or (0,0)
        kv = self.idle.copy()
        if busy:
            # V1 BlockPool.get_usage() excludes the null block from the denominator.
            if self.usage is None or not 0<=self.usage<=1:
                raise RuntimeError('Missing or invalid MARS scheduler KV usage')
            kv['num_free_blocks'] = round((1-self.usage)*(kv['num_gpu_blocks']-1))
        return dict(capacity(kv,cal,busy),taken_s=taken,
                    kv_source='scheduler' if busy else 'idle',
                    stats_s=self.last_stats-zero if self.last_stats is not None else None,
                    running=running,waiting=waiting,served=served,
                    remaining=[cal['bg_tokens']-x for x in served])


def relative_background(results, origin, zero):
    """Shift absolute event offsets only. Service, latency and queue are durations."""
    fields = ('submit','queued','scheduled','first_token','last_token','done')
    return [dict(r,**{k:r[k]+(origin-zero) for k in fields}) for r in results]


async def calibrate_state(observer,cal):
    measurements = {'free':[], 'busy':[]}
    for _ in range(3):
        for load in measurements:
            busy = load=='busy'
            async with asyncio.TaskGroup() as tasks:
                zero,_,origin = await observer.begin(tasks,busy,cal)
                shot = await observer.snapshot(zero,busy,cal)
                shot['lead_s'] = zero-origin if busy else None
            measurements[load].append(shot)
            print('State calibration',load,shot,flush=True)
    return dict(measurements=measurements,
                bounds=bounds(measurements,cal.get('background_count',gpu.SLOTS)))


async def admit(observer, cal, zero, busy, gate, log):
    """Only N can arrive. Reserve KV for the entire remaining trace at eligibility."""
    initial = await observer.snapshot(zero,busy,cal)
    log.update(arrival=0.,initial=initial,evaluations=[],capacity_blocked=False)
    check = initial
    for _ in range(100):
        now = monotonic()-zero
        log['evaluations'].append(dict(at_s=now,capacity=check,
                                       reason=check['blocked'] or gate))
        if not check['blocked']:
            break
        log['capacity_blocked'] = True
        await asyncio.sleep(.05)
        kv = await observer.core.call_utility_async('get_kv_cache_stats')
        check = capacity(kv,cal,busy)
    else:
        raise RuntimeError('N not eligible within five seconds. Check KV/window headroom.')
    # A and B are already active, and no other external roots can enter.
    # The upper bound includes all future A/B, N and background tokens.
    target = now+(cal['delay_s'] if gate=='delay' else 0.)
    log.update(eligible=now,planned=target)
    await until(zero+target)
    log['admitted'] = monotonic()-zero
    log['evaluations'].append(dict(at_s=log['admitted'],reason='release_reserved_slot'))
    return await observer.engine.request('N',N_EVIDENCE,zero,cal['n_tokens'])


async def execute(path, cfg, row, cal, observer):
    """Use the M2 worker protocol and the same barrier for A, B, C and queued N."""
    action = row['action']
    phase,load = row['scenario'].split('_')
    busy = load=='busy'
    affinity = masks(action,cfg['tool'])
    procs,workers = [],{}
    row['admission'] = {}
    engine = observer.engine
    try:
        async with asyncio.timeout(240):
            for role,kind in [('A','build'),('B','syntax'),('C','test')]:
                spec = dict(mask=affinity[role],kind=kind,src=cfg['src'],compiler=cfg['compiler'],
                            syntax_sha=cfg['syntax_sha'],sources=cfg['sources'] if role=='B' else [],
                            steps=cal['c_steps'][phase] if role=='C' else cfg['steps'])
                workers[role] = await worker(path/role,spec,procs)
            async def collect_tool(role,proc):
                # Keep the first synchronous /proc scan out of N's release path.
                await until(zero+.050)
                return await collect(proc,affinity[role],zero)

            async def continuation(role):
                await events[role]
                if role=='A':
                    await events['C']
                return await engine.request(role,cal['tool_hashes'][role]+'|ok',zero)

            async with asyncio.TaskGroup() as tasks:
                launch = tasks.create_task
                zero,bg,origin = await observer.begin(tasks,busy,cal)
                for p in procs:
                    p.stdin.write(f'{zero}\n'.encode())
                    p.stdin.close()
                n = launch(admit(observer,cal,zero,busy,row['gate'],row['admission']))
                events = {r:launch(collect_tool(r,p)) for r,p in workers.items()}
                queries = {r:launch(continuation(r)) for r in 'AB'}
                queries['N'] = n
            for p in procs:
                if await p.wait():
                    raise RuntimeError(f'Tool worker exit {p.returncode}')
            tools = {r:t.result() for r,t in events.items()}
            if cal.get('trace_contention'):
                observer.trace_zero = None
                row['full_frames'] = observer.full_frames
            offsets = [t['start'] for t in tools.values()]
            row.update(zero=zero,tools=tools,skew_s=max(offsets)-min(offsets),
                       max_offset_s=max(map(abs,offsets)),
                       gpu={r:t.result() for r,t in queries.items()},
                       background=relative_background(bg.result(),origin,zero) if bg else [])
    finally:
        for p in procs:
            if p.returncode is None:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        await asyncio.gather(*(p.wait() for p in procs),return_exceptions=True)
