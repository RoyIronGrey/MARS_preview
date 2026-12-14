"""A fixed-window admission experiment on the existing MARS V1 engine."""
import asyncio
from collections import Counter
import os
import signal
from time import monotonic

from m3_design import N_EVIDENCE, bounds, capacity, gpu
from trial import collect, masks, worker


async def until(target):
    while (remaining := target-monotonic())>0:
        await asyncio.sleep(remaining)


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
            return value
        # AsyncLLM calls this instance method on every output, even after warm-up.
        self.core.get_output_async = observed

    def reset(self):
        self.tokens = Counter()
        self.queue = None
        self.watching = True

    async def snapshot(self, zero, busy, cal):
        await until(zero)
        taken = monotonic()-zero
        self.watching = False
        served = [v for k,v in sorted(self.tokens.items(),key=lambda kv:kv[0].rsplit('-',1)[-1])]
        running,waiting = self.queue or (0,0)
        kv = await self.core.call_utility_async('get_kv_cache_stats')
        if not kv or 'error' in kv:
            raise RuntimeError(f'No engine KV stats: {kv}')
        return dict(capacity(kv,cal,busy),taken_s=taken,kv_read_s=monotonic()-zero,
                    running=running,waiting=waiting,served=served,
                    remaining=[cal['bg_tokens']-x for x in served])


async def calibrate_state(observer,cal):
    measurements = {'free':[], 'busy':[]}
    for _ in range(3):
        for load in measurements:
            busy = load=='busy'
            observer.reset()
            zero = monotonic()+(gpu.LEAD if busy else .02)
            async with asyncio.TaskGroup() as tasks:
                if busy:
                    tasks.create_task(observer.engine.background(zero,cal['bg_tokens']))
                shot = await observer.snapshot(zero,busy,cal)
            measurements[load].append(shot)
            print('State calibration',load,shot,flush=True)
    return dict(measurements=measurements,bounds=bounds(measurements))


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
            observer.reset()
            zero = monotonic() + (gpu.LEAD if busy else .08)
            for p in procs:
                p.stdin.write(f'{zero}\n'.encode())
                p.stdin.close()

            async def continuation(role):
                await events[role]
                if role=='A':
                    await events['C']
                return await engine.request(role,cal['tool_hashes'][role]+'|ok',zero)

            async with asyncio.TaskGroup() as tasks:
                launch = tasks.create_task
                bg = launch(engine.background(zero,cal['bg_tokens'])) if busy else None
                n = launch(admit(observer,cal,zero,busy,row['gate'],row['admission']))
                events = {r:launch(collect(p,affinity[r],zero)) for r,p in workers.items()}
                queries = {r:launch(continuation(r)) for r in 'AB'}
                queries['N'] = n
            for p in procs:
                if await p.wait():
                    raise RuntimeError(f'Tool worker exit {p.returncode}')
            tools = {r:t.result() for r,t in events.items()}
            offsets = [t['start'] for t in tools.values()]
            row.update(zero=zero,tools=tools,skew_s=max(offsets)-min(offsets),
                       max_offset_s=max(map(abs,offsets)),
                       gpu={r:t.result() for r,t in queries.items()},
                       background=bg.result() if bg else [])
    finally:
        for p in procs:
            if p.returncode is None:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
        await asyncio.gather(*(p.wait() for p in procs),return_exceptions=True)
