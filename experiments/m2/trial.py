"""Barrier-synchronized workers. Never fork a Python worker from the CUDA runtime."""
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
from time import monotonic

import gpu

M1 = Path(__file__).resolve().parents[1]/'m1'
sys.path.insert(0, str(M1))
import measure
import workloads


def masks(action, cores):
    a, b, spare, c = cores
    if action not in ('A', 'B'):
        raise ValueError(action)
    return dict(A=[a, spare] if action == 'A' else [a],
                B=[b, spare] if action == 'B' else [b], C=[c])


async def worker(folder, cfg, procs):
    folder.mkdir()
    p = await asyncio.create_subprocess_exec(
        sys.executable, '-u', str(Path(__file__).with_name('tool_worker.py').resolve()),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, cwd=folder, start_new_session=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    procs.append(p)
    p.stdin.write((json.dumps(cfg)+'\n').encode())
    await p.stdin.drain()
    data = await p.stdout.readline()
    if not data:
        raise RuntimeError((await p.stderr.read()).decode(errors='replace')[-2000:])
    ready = json.loads(data)
    if not ready['ready'] or ready['mask'] != sorted(cfg['mask']):
        raise RuntimeError(f'Affinity check failed {ready}')
    return p


async def collect(p, mask, zero):
    stats = dict(samples=0, child_observations=0, peak_tree_rss_sample_bytes=0)

    async def sample():
        await asyncio.sleep(max(0, zero-monotonic()))
        while p.returncode is None:
            measure.sample_tree(p.pid, set(mask), stats)
            await asyncio.sleep(0.025)
    sampler = asyncio.create_task(sample())
    try:
        line = await p.stdout.readline()
        returned = monotonic() - zero
        if not line:
            raise RuntimeError((await p.stderr.read()).decode(errors='replace')[-2000:])
        result = json.loads(line)
    finally:
        if not sampler.done():
            sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
        if not sampler.cancelled():
            sampler.result()
    if 'affinity_mismatch' in stats or result['mask'] != mask:
        raise ValueError(f'Wrong tool affinity: {stats}')
    return dict(result, **stats, returned=returned)


async def timer(zero, delay):
    await asyncio.sleep(max(0, zero+delay-monotonic()))
    return dict(kind='timer', returned=monotonic()-zero, target=delay)


async def run_trial(path, config, action, scenario, calibration=None,
                    engine=None, background_tokens=None, c_only=None):
    phase, load = scenario.split('_')
    masks_by_role = masks(action, config['tool'])
    procs, tasks = [], []

    def launch(coro):
        t = asyncio.create_task(coro)
        tasks.append(t)
        return t

    try:
        async with asyncio.timeout(240):
            specs = {} if c_only else {'A': 'build', 'B': config['partner']}
            with_c = phase in ('early', 'late')
            if c_only or (with_c and config['branch']=='tool'):
                specs['C'] = 'test'
            workers = {}
            for role, kind in specs.items():
                steps = config['steps']
                if role == 'C':
                    steps = c_only or calibration['c_steps'][phase]
                cfg = dict(mask=masks_by_role[role], src=config['src'], compiler=config['compiler'],
                           steps=steps, kind=kind, syntax_sha=config['syntax_sha'],
                           sources=config['sources'] if kind=='syntax' else [])
                workers[role] = await worker(path/role, cfg, procs)
            busy = load == 'busy'
            if busy and (not engine or not background_tokens):
                raise ValueError('Busy trial requires real inference')
            zero = monotonic() + (gpu.LEAD if busy else 0.08)
            for p in procs:
                p.stdin.write(f'{zero}\n'.encode())
                p.stdin.close()
            bg = launch(engine.background(zero, background_tokens)) if busy else None
            events = {role:launch(collect(p, masks_by_role[role], zero))
                      for role,p in workers.items()}
            if with_c and 'C' not in events:
                events['C'] = launch(timer(zero, calibration[phase]))

            async def infer(role):
                output = await events[role]
                # Tool failure prevents inference. C contributes a validation bit
                # so tokens remain identical across C timing and allocation.
                if role == 'A':
                    await events['C']
                return await engine.request(role, output['sha']+'|ok', zero)

            queries = {r:launch(infer(r)) for r in ('A','B')} if engine else {}
            await asyncio.gather(*tasks)
            for p in procs:
                if await p.wait():
                    raise RuntimeError(f'Worker exit {p.returncode}')
            tools = {r:t.result() for r,t in events.items()}
            offsets = [tools[r]['start'] for r in workers]
            return dict(zero=zero, tools=tools, skew_s=max(offsets)-min(offsets),
                        max_offset_s=max(map(abs, offsets)),
                        gpu={r:t.result() for r,t in queries.items()},
                        background=bg.result() if bg else [])
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        for p in procs:
            if p.returncode is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        await asyncio.gather(*tasks, *(p.wait() for p in procs), return_exceptions=True)
