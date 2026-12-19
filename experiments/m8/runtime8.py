"""Shared bounded nonpreemptive dispatcher, vLLM adapter, observation and A100 checks."""
import asyncio
import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from time import monotonic, perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'m2'))
import gpu


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def pct(values, q):
    import math
    return sorted(values)[max(0,math.ceil(q*len(values))-1)] if values else None


class Pool:
    def __init__(self, cpus, slots, rule=None):
        self.units = {'cpu':list(cpus),'gpu':list(range(slots))}
        self.idle = {k:set(v) for k,v in self.units.items()}
        self.rule = rule
        self.pending = []
        self.active = []
        self.events = []
        self.dispatch = []
        self.scheduled = False
        self.zero = monotonic()

    def now(self):
        return monotonic()-self.zero

    def wake(self):
        if not self.scheduled:
            self.scheduled = True
            asyncio.get_running_loop().call_soon(self.assign)

    def assign(self):
        self.scheduled = False
        try:
            while self.pending:
                self.pending[:] = [j for j in self.pending if not j['future'].cancelled()]
                start = perf_counter()
                feasible = [j for j in self.pending if len(self.idle[j['kind']])>=j['width']]
                if not feasible:
                    return
                now = self.now()
                stale = [j for j in feasible if now-j['ready']>30]
                if stale or not self.rule:
                    job = (stale or feasible)[0]
                else:
                    job = self.rule(feasible, self.active, now)
                self.pending.remove(job)
                idle = self.idle[job['kind']]
                mask = sorted(idle)[:job['width']]
                idle.difference_update(mask)
                job.update(mask=mask,start=self.now())
                self.active.append(job)
                self.dispatch.append(dict(id=job['id'], ms=(perf_counter()-start)*1000,
                                          eligible=len(feasible), at=job['start']))
                job['future'].set_result(mask)
        except Exception as e:
            for j in self.pending:
                if not j['future'].done():
                    j['future'].set_exception(e)
            self.pending.clear()
            raise

    async def use(self, kind, key, role, work, width=1, estimate=1., root=0):
        if not 1<=width<=len(self.units[kind]):
            raise ValueError('Invalid reservation')
        fut = asyncio.get_running_loop().create_future()
        job = dict(kind=kind,id=key,role=role,root=root,width=width,ready=self.now(),
                   estimate=estimate,future=fut)
        self.pending.append(job)
        self.wake()
        try:
            mask = await fut
            result = await work(mask)
            job['result'] = result
            return result
        finally:
            if job in self.pending:
                self.pending.remove(job)
            if job in self.active:
                self.active.remove(job)
                self.idle[kind].update(job['mask'])
                job.pop('future')
                job.update(end=self.now(), wait=job['start']-job['ready'])
                self.events.append(job)
                self.wake()

    def available(self,kind):
        from policy import reserve
        from heapq import heapify
        times = [0.]*len(self.idle[kind])
        for j in self.active:
            if j['kind']==kind:
                times += [max(.01,j['start']+j['estimate']-self.now())]*j['width']
        heapify(times)
        for j in self.pending:
            if j['kind']==kind:
                reserve(times,0,j['estimate'],j['width'])
        return sorted(times)

    def stats(self, response):
        span = max(j['end'] for j in self.events)
        cores = sum(j['width']*(j['end']-j['start']) for j in self.events if j['kind']=='cpu')
        metrics = dict(mean_s=statistics.mean(response), p95_s=pct(response,.95),
                       p99_s=pct(response,.99),makespan_s=span,throughput=len(response)/span,
                       reserved_core_s=cores,dispatches=len(self.dispatch),
                       dispatch_p95_ms=pct([j['ms'] for j in self.dispatch],.95))
        for k in self.units:
            metrics[k+'_wait_s'] = sum(j['wait'] for j in self.events if j['kind']==k)
        return metrics


def nvml_report():
    path = os.getenv('MARS_NVML_REPORT')
    if not path:
        raise RuntimeError('source experiments/scripts/mars_nvml.sh first')
    r = json.loads(Path(path).read_text())
    if not (r['session']['nvml_ok'] and r['runtime']['probe_ok'] and
            r['runtime']['platform']['class']=='NvmlCudaPlatform' and r['cuda_probe']['compute_ok']
            and 'A100' in r['session']['gpu'] and os.getenv('CUDA_VISIBLE_DEVICES')=='0'):
        raise ValueError('Invalid NVML session')
    return r


@contextlib.asynccontextmanager
async def monitor(uuid, row):
    from vllm.utils import import_pynvml
    nv = import_pynvml()
    nv.nvmlInit()
    samples = row['nvml'] = []
    try:
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        def sample():
            t = monotonic()
            try:
                u = nv.nvmlDeviceGetUtilizationRates(handle)
                m = nv.nvmlDeviceGetMemoryInfo(handle)
                return dict(t=t,util=u.gpu,used_mib=m.used/2**20,
                            watts=nv.nvmlDeviceGetPowerUsage(handle)/1000,
                            clock=nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM),
                            load=os.getloadavg()[0],ms=(monotonic()-t)*1000)
            except Exception as e:
                return dict(t=t,error=str(e))
        async def loop():
            while True:
                await asyncio.sleep(1)
                samples.append(sample())
        samples.append(sample())
        task = asyncio.create_task(loop())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
            samples.append(sample())
            row['monitor_ok'] = (all('util' in s for s in samples) and
                                 all(b['t']-a['t']<2.5 for a,b in zip(samples,samples[1:])))
            if row['monitor_ok'] and 'metrics' in row:
                row['metrics'].update(gpu_util=statistics.mean(s['util'] for s in samples),
                                      peak_mib=max(s['used_mib'] for s in samples))
    finally:
        nv.nvmlShutdown()


async def replay_request(engine, rec, key, zero):
    _, info = await text_request(engine,rec['prompt'],key,42,rec['length'],zero,True)
    return info


async def text_request(engine, prompt, key, seed, limit, zero, replay=False):
    from transformers import AutoTokenizer
    tok = getattr(engine,'tokenizer8',None)
    if tok is None:
        tok = engine.tokenizer8 = AutoTokenizer.from_pretrained(engine.model8, local_files_only=True)
    ids = tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,
                                  add_generation_prompt=True)
    cap = 4096-(40 if key.endswith('-select') else 768)
    if len(ids)>cap:
        ids = ids[:cap-1000]+ids[-1000:]
    engine.count += 1
    rid = f'm8-{engine.count}-{key}'
    params = engine.params(temperature=.45, seed=seed, max_tokens=limit,ignore_eos=replay,
                           min_tokens=limit if replay else 0,
                           extra_args=dict(job_id=rid,round_id=1,attempt=1,is_last_step=True))
    submit = monotonic()
    async for msg in engine.llm.generate({'prompt_token_ids':ids},params,rid):
        final = msg
    out = final.outputs[0]
    if not final.finished or not out.token_ids or (replay and len(out.token_ids)!=limit):
        raise RuntimeError('Generation failed or replay length changed')
    result = gpu.timings(engine.events.pop(rid),submit,monotonic(),zero)
    result.update(input_tokens=len(ids),output_tokens=len(out.token_ids),finish=out.finish_reason,
                  prompt_hash=digest(ids),output_hash=digest(out.text))
    return out.text, result
