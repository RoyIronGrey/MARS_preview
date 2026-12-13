#!/usr/bin/env python3
"""Inspect a local causal-LM checkpoint; optionally run one A100 request offline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def inspect_model(model: Path) -> dict:
    model = model.resolve()
    if not model.is_dir() or not (model / 'config.json').is_file():
        raise ValueError(f'Local model directory/config.json is missing: {model}')
    config = json.loads((model / 'config.json').read_text(encoding='utf-8'))
    architectures = config.get('architectures', [])
    if not any(str(name).endswith('ForCausalLM') for name in architectures):
        raise ValueError(f'Expected a text generation model, found: {architectures}')
    if not (model / 'tokenizer_config.json').is_file():
        raise ValueError('Missing tokenizer_config.json.')
    if not any((model / name).is_file() for name in ('tokenizer.json', 'tokenizer.model')):
        raise ValueError('Missing tokenizer.json/tokenizer.model.')
    weights = []
    for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        if (model / name).is_file():
            index = json.loads((model / name).read_text(encoding='utf-8'))
            weights = sorted(set(index.get('weight_map', {}).values()))
            if not weights:
                raise ValueError(f'Empty weight map: {name}')
            break
    else:
        weights = [name for name in ('model.safetensors', 'pytorch_model.bin')
                   if (model / name).is_file()][:1]
    if not weights:
        raise ValueError('Missing model weights or their shard index.')
    total_bytes = 0
    for name in weights:
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError(f'Unexpected weight shard path: {name}')
        path = model / name
        if not path.is_file():
            raise ValueError(f'Missing weight shard: {name}')
        if path.stat().st_size == 0:
            raise ValueError(f'Empty weight file: {name}')
        with path.open('rb') as handle:
            if handle.read(128).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError(f'Weight file is an LFS pointer: {name}')
        total_bytes += path.stat().st_size
    return {'path': str(model), 'model_type': config.get('model_type'),
            'architectures': architectures,
            'checkpoint_dtype': config.get('torch_dtype', config.get('dtype')),
            'quantization_config': config.get('quantization_config'),
            'weight_files': len(weights), 'weight_bytes': total_bytes,
            'weight_gib': round(total_bytes / 1024**3, 3)}


def check_a100(torch, utilization: float) -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one A100 using CUDA_VISIBLE_DEVICES before --run.')
    props = torch.cuda.get_device_properties(0)
    if 'A100' not in props.name or (props.major, props.minor) != (8, 0):
        raise ValueError(f'Expected A100/sm80; selected {props.name}. No model was loaded.')
    free, total = torch.cuda.mem_get_info(0)
    if free < total * utilization:
        raise ValueError(f'Free GPU memory {free / 1024**3:.2f} GiB is below the '
                         f'{total * utilization / 1024**3:.2f} GiB startup budget.')
    return {'name': props.name, 'capability': [props.major, props.minor],
            'free_gib_before_load': round(free / 1024**3, 3),
            'total_gib': round(total / 1024**3, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='Load the model and generate one response.')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.30)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/a100-local-model-smoke.json')
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization <= 0.5:
        parser.error('This smoke test accepts GPU memory utilization in (0, 0.5].')
    report = {'purpose': 'One-request functional check, not a quality/performance benchmark',
              'mode': 'inference' if args.run else 'inspect-only', 'metadata_check_ok': False,
              'inference_ok': False, 'model_loaded': False,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    try:
        report['model'] = inspect_model(args.model)
        report['metadata_check_ok'] = True
        if args.run:
            if os.environ.get('CONDA_DEFAULT_ENV') != 'mars-a100':
                raise ValueError('Activate mars-a100 before --run.')
            # Only this process and its children use offline mode.
            os.environ['HF_HUB_OFFLINE'] = '1'
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
            os.environ['VLLM_NO_USAGE_STATS'] = '1'
            os.environ['VLLM_FLASH_ATTN_VERSION'] = '2'
            import torch
            report['gpu'] = check_a100(torch, args.gpu_memory_utilization)
            import vllm
            if (ROOT / 'vllm-continuum').resolve() not in Path(vllm.__file__).resolve().parents:
                raise ValueError('vLLM was imported from outside this MARS checkout.')
            from vllm import LLM, SamplingParams
            report['checkout_commit'] = subprocess.check_output(
                ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
            options = dict(model=report['model']['path'], dtype='float16',
                           tensor_parallel_size=1, max_model_len=1024,
                           max_num_seqs=1, max_num_batched_tokens=1024,
                           gpu_memory_utilization=args.gpu_memory_utilization,
                           enforce_eager=True, enable_prefix_caching=False,
                           disable_custom_all_reduce=True, trust_remote_code=False,
                           scheduling_policy='fcfs', swap_space=0, seed=0)
            # Quantization is inferred by vLLM from the local checkpoint config.
            report['engine_options'] = options
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            llm = LLM(**options)
            report['model_loaded'] = True
            outputs = llm.chat([{'role': 'user', 'content': '请用一句简短中文介绍你自己。'}],
                               SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
            if not outputs or not outputs[0].outputs:
                raise RuntimeError('The request returned no completion.')
            completion = outputs[0].outputs[0]
            report['generated_text'] = completion.text
            report['output_tokens'] = len(completion.token_ids)
            report['finish_reason'] = completion.finish_reason
            if not completion.text.strip() or not completion.token_ids:
                raise RuntimeError('The completion is empty.')
            torch.cuda.synchronize()
            report['inference_ok'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f'Report: {args.output}', flush=True)
    if 'error' in report:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
