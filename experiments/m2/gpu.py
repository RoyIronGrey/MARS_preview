"""One local V1 engine, bounded synthetic arrivals, engine-side timing."""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
MODEL = '/data_priv/yunzhen/models/qwen2.5-7b-instruct'
LEAD = 0.25
SLOTS = 4
PROMPT = 256
OUTPUT = 64
MAX_BG = 4096 - PROMPT


def options(model):
    return dict(model=str(model), dtype='float16', tensor_parallel_size=1,
                gpu_memory_utilization=0.30, max_model_len=4096, enforce_eager=True,
                max_num_seqs=SLOTS, max_num_batched_tokens=1024, scheduling_policy='mars',
                trust_remote_code=False, enable_prefix_caching=False, seed=42,
                disable_log_stats=False, disable_custom_all_reduce=True)


def preflight(model):
    if os.getenv('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('Set CUDA_VISIBLE_DEVICES=0 for the verified A100.')
    scripts = ROOT/'experiments/scripts'
    sys.path.insert(0, str(scripts))
    from smoke_local_model import inspect_model
    meta = inspect_model(model)
    paths = [str(ROOT/'vllm-continuum'), str(ROOT)]
    sys.path[:0] = paths
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      VLLM_NO_USAGE_STATS='1', VLLM_FLASH_ATTN_VERSION='2',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_USE_V1='1',
                      PYTHONPATH=os.pathsep.join(paths))
    probe = subprocess.check_output([sys.executable, '-c',
        'import sys,json,torch; sys.path.insert(0,sys.argv[1]); '
        'from smoke_local_model import check_a100; print(json.dumps(check_a100(torch,0.30)))',
        str(scripts)], timeout=120, text=True)
    return dict(gpu=json.loads(probe), model=meta)


def tokens(label, evidence):
    # Token IDs in the basic Qwen vocabulary. The validated results are inputs,
    # with a constant token count regardless of release order and wall time.
    payload = hashlib.sha256((label+'|'+evidence).encode()).digest()
    return [300 + payload[i % len(payload)] for i in range(PROMPT)]


def capture(processor, events):
    # In this checkout RequestOutput does not expose V1 RequestStateStats.
    # Keep the original callback and only observe finished requests on this engine.
    original = processor._update_stats_from_finished

    def record(req_state, finish_reason, iteration_stats):
        original(req_state, finish_reason, iteration_stats)
        s = req_state.stats
        if s is not None:
            events[req_state.request_id] = (s.queued_ts, s.scheduled_ts,
                                            s.first_token_ts, s.last_token_ts)
    processor._update_stats_from_finished = record


def timings(stamps, submit, done, zero):
    # Linux, single host, same CLOCK_MONOTONIC namespace. Reject inconsistent clocks.
    q, start, first, last = stamps
    if not (submit <= q <= start <= first <= last <= done):
        raise RuntimeError(f'Invalid V1 monotonic timestamps {stamps}, {submit}, {done}')
    return dict(submit=submit-zero, queued=q-zero, scheduled=start-zero,
                first_token=first-zero, last_token=last-zero, done=done-zero,
                queue_s=start-q, wait_s=start-submit, service_s=last-start,
                latency_s=done-submit)


class Engine:
    def __init__(self, config):
        import vllm
        from vllm import AsyncEngineArgs, SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM
        if not Path(vllm.__file__).resolve().is_relative_to(ROOT/'vllm-continuum'):
            raise RuntimeError('Expected repository vLLM')
        self.params = SamplingParams
        self.events = {}
        self.count = 0
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**config))
        capture(self.llm.output_processor, self.events)

    async def request(self, label, evidence, zero, length=OUTPUT):
        self.count += 1
        rid = f'm2-{self.count}-{label}'
        prompt = tokens(label, evidence)
        params = self.params(temperature=0, ignore_eos=True, max_tokens=length,
                             min_tokens=length, detokenize=False,
                             extra_args=dict(job_id=rid, round_id=1, attempt=1,
                                             is_last_step=True))
        submit = monotonic()
        final = None
        async for msg in self.llm.generate({'prompt_token_ids': prompt}, params, rid):
            final = msg
        done = monotonic()
        stamps = self.events.pop(rid, None)
        if stamps is None or final is None or not final.finished:
            raise RuntimeError(f'Missing V1 scheduler events for {rid}')
        output = final.outputs[0]
        if (len(output.token_ids) != length or list(final.prompt_token_ids) != prompt
                or final.num_cached_tokens != 0 or output.finish_reason != 'length'):
            raise ValueError(f'{rid}: token/cache/finish mismatch: {len(output.token_ids)}, '
                             f'{final.num_cached_tokens}, {output.finish_reason}')
        return dict(timings(stamps, submit, done, zero), request_id=rid,
                    cached=final.num_cached_tokens, input_tokens=len(prompt),
                    output_tokens=length, prompt_hash=hashlib.sha256(str(prompt).encode()).hexdigest(),
                    output_hash=hashlib.sha256(str(list(output.token_ids)).encode()).hexdigest())

    async def background(self, zero, length):
        return await asyncio.gather(*(self.request(f'bg{i}', 'constant', zero, length)
                                      for i in range(SLOTS)))

    async def warm(self):
        await self.request('warm', 'fixed', monotonic())
        return await asyncio.gather(*(self.request(label, 'fixed', monotonic())
                                      for label in ('A', 'B')))

    async def fit(self, target, fixed=None):
        # Only estimate length before the pilot. Freeze one identical burst for
        # both allocations, both C timings, and all subsequent full trials.
        probe = None
        if not fixed:
            probe = await self.background(monotonic(), 192)
            seconds = min(x['service_s'] for x in probe)
            fixed = max(64, math.ceil(192*(target+LEAD)/seconds))
        if not 64 <= fixed <= MAX_BG:
            raise ValueError(f'Background requires {fixed} tokens, range 64..{MAX_BG}')
        baseline = await self.background(monotonic()+LEAD, fixed)
        return dict(tokens=fixed, probe=probe, baseline=baseline, target_s=target)

    def close(self):
        self.llm.shutdown()
