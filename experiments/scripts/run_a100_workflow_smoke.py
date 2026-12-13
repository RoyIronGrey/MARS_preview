#!/usr/bin/env python3
"""Run a self-contained GPU/file-tool/GPU functional check through the task driver."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from smoke_local_model import inspect_model

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'experiments/replay/vllm_tool_baseline/run_experiment.py'
SYSTEM_PROMPT = '''You are a file-tool agent. Follow the task using exactly one JSON object per turn.
Use these tools only:
{"action":"tool","tool":"read_file","path":"evidence.txt","offset":0,"max_chars":256}
{"action":"tool","tool":"write_file","path":"answer.txt","content":"the marker you read"}
First read evidence.txt, then write its exact marker to answer.txt, then finish with {"action":"final"}.
Wait for the tool result before choosing the next action. Do not guess the marker.
Do not use shell commands, create a venv, install packages, or access other paths.
No markdown or extra text. Output exactly one JSON object, then stop.
'''


def cpu_ids(spec: str) -> set[int]:
    result = set()
    for part in spec.split(','):
        bounds = [int(value) for value in part.strip().split('-')]
        if len(bounds) not in (1, 2) or bounds[0] < 0 or bounds[-1] < bounds[0]:
            raise ValueError(f'Invalid CPU list: {spec}')
        result.update(range(bounds[0], bounds[-1] + 1))
    return result


def check_cpu_sets(gpu: set[int], tool: set[int], allowed: set[int], topology: dict) -> None:
    if not gpu or not tool or not (gpu | tool) <= allowed:
        raise ValueError('CPU sets must be nonempty subsets of the process CPU allowance.')
    if gpu & tool or {topology[cpu] for cpu in gpu} & {topology[cpu] for cpu in tool}:
        raise ValueError('GPU and tool CPU sets overlap on logical CPUs or physical cores.')


def tasks_for(count: int) -> list[dict]:
    tasks = []
    for number in range(count):
        marker = hashlib.sha256(f'mars-a100-tool-loop-{number}'.encode()).hexdigest()[:24]
        tasks.append({'schema': 'mas_task_v1', 'request_id': f'a100-tool-{number}',
                      'benchmark': 'local_functional', 'task_id': f'a100-tool-{number}',
                      'payload': {'text': 'Read evidence.txt using read_file. Copy its exact marker '
                                  'into answer.txt using write_file. Then output {"action":"final"}.'},
                      'workspace_init': [{'path': 'evidence.txt', 'content': marker + '\n'}]})
    return tasks


def build_command(args, run_dir: Path) -> list[str]:
    return [sys.executable, str(RUNNER), '--tasks', str(run_dir / 'tasks.jsonl'),
            '--model-path', str(args.model), '--dtype', 'float16', '--tensor-parallel-size', '1',
            '--gpu-memory-utilization', '0.30', '--max-model-len', '4096',
            '--max-num-seqs', '4', '--max-num-batched-tokens', '1024',
            '--enforce-eager', '--enable-prefix-caching', '--scheduling-policy', args.policy,
            '--mars-active-pool-size', '4', '--emit-mode', 'burst',
            '--num-requests', str(args.requests), '--max-rounds', '6',
            '--action-max-tokens', '192', '--action-json-retries', '2',
            '--no-action-guided-decoding', '--gpu-timeout-s', '120', '--seed', '42',
            '--temperature', '0', '--tool-env-mode', 'workspace_venv',
            '--thread_pool', 'off', '--tool-sleep-s', '0',
            '--cpu-gpu', args.cpu_gpu, '--cpu-tool', args.cpu_tool,
            '--system-prompt-file', str(run_dir / 'system-prompt.txt'),
            '--output-dir', str(run_dir / 'driver')]


def validate_run(run_dir: Path, tasks: list[dict]) -> list[dict]:
    paths = list((run_dir / 'driver').glob('*/traces.jsonl'))
    if len(paths) != 1:
        raise ValueError(f'Expected one trace file, found {len(paths)}.')
    traces = [json.loads(line) for line in paths[0].read_text(encoding='utf-8').splitlines() if line.strip()]
    expected = {task['request_id']: task for task in tasks}
    seen = set()
    results = []
    for trace in traces:
        task_id = trace.get('dataset_request_id')
        if task_id not in expected or task_id in seen:
            raise ValueError(f'Unexpected/duplicate task trace: {task_id}')
        seen.add(task_id)
        marker = expected[task_id]['workspace_init'][0]['content'].strip()
        rounds = trace.get('rounds', [])
        if trace.get('error') is not None or not rounds or rounds[-1].get('action', {}).get('action') != 'final':
            raise ValueError(f'{task_id}: request failed or did not reach final.')
        stage = 0
        for round_info in rounds:
            action = round_info.get('action', {})
            tool = round_info.get('tool')
            if not round_info.get('gpu'):
                raise ValueError(f'{task_id}: missing actual GPU turn.')
            if action.get('action') != 'tool':
                continue
            if (not tool or tool.get('tool_rc') != 0 or tool.get('venv_rc') != 0
                    or tool.get('synthetic_feedback')):
                raise ValueError(f'{task_id}: failed or synthetic tool call.')
            if action.get('tool') == 'read_file' and action.get('path') == 'evidence.txt':
                commands = tool.get('command_results') or []
                if not commands or commands[0].get('rc') != 0 or commands[0].get('stdout_tail', '').strip() != marker:
                    raise ValueError(f'{task_id}: file-read result did not contain the expected marker.')
                stage = max(stage, 1)
            elif action.get('tool') == 'write_file' and action.get('path') == 'answer.txt' and stage >= 1:
                stage = 2
            else:
                raise ValueError(f'{task_id}: unexpected tool or write before read.')
        workspace = (paths[0].parent / 'workspaces' / trace['request_id']).resolve()
        if paths[0].parent.resolve() not in workspace.parents:
            raise ValueError(f'{task_id}: invalid workspace path.')
        answer = workspace / 'answer.txt'
        if stage != 2 or not answer.is_file() or answer.read_text(encoding='utf-8').strip() != marker:
            raise ValueError(f'{task_id}: missing/wrong answer or missing read/write sequence.')
        results.append({'task_id': task_id, 'rounds': len(rounds), 'marker_matches': True,
                        'e2e_latency_s': trace.get('e2e_latency_s')})
    if seen != set(expected):
        raise ValueError(f'Missing task traces: {sorted(set(expected) - seen)}')
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--policy', choices=('fcfs', 'mars'), default='fcfs')
    parser.add_argument('--requests', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--cpu-gpu', default='0-3')
    parser.add_argument('--cpu-tool', default='4-5')
    parser.add_argument('--run', action='store_true', help='Without this flag, only print the plan.')
    args = parser.parse_args()
    run_dir = ROOT / 'outputs/a100-workflow-smoke' / f'{time.time_ns()}-{args.policy}-n{args.requests}'
    command = build_command(args, run_dir)
    report = {'purpose': 'Self-contained task-driver functional check, not a performance benchmark',
              'policy': args.policy, 'requests': args.requests, 'functional_ok': False,
              'mode': 'run' if args.run else 'plan-only', 'command': command,
              'cpu_gpu': args.cpu_gpu, 'cpu_tool': args.cpu_tool, 'run_dir': str(run_dir)}
    if not args.run:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        if platform.system() != 'Linux' or os.environ.get('CONDA_DEFAULT_ENV') != 'mars-a100':
            raise ValueError('Run on Linux with the mars-a100 Conda environment activated.')
        gpu_cpus, tool_cpus = cpu_ids(args.cpu_gpu), cpu_ids(args.cpu_tool)
        topology = {}
        for cpu in gpu_cpus | tool_cpus:
            path = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            topology[cpu] = tuple((path / name).read_text().strip()
                                  for name in ('physical_package_id', 'core_id'))
        check_cpu_sets(gpu_cpus, tool_cpus, set(os.sched_getaffinity(0)), topology)
        report['model'] = inspect_model(args.model)
        report['checkout_commit'] = subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   VLLM_NO_USAGE_STATS='1', VLLM_FLASH_ATTN_VERSION='2',
                   VLLM_WORKER_MULTIPROC_METHOD='spawn', PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT), str(ROOT / 'vllm-continuum')])
        # Probe in a short-lived process so the task driver starts without a parent CUDA context.
        probe = subprocess.run([sys.executable, '-c',
            'import sys,json; sys.path.insert(0,sys.argv[1]); import torch; '
            'from smoke_local_model import check_a100; print(json.dumps(check_a100(torch,0.30)))',
            str(Path(__file__).parent)], env=env, text=True, capture_output=True, timeout=120)
        (run_dir / 'gpu-probe.log').write_text(probe.stdout + probe.stderr, encoding='utf-8')
        if probe.returncode != 0:
            raise ValueError(f'A100/free-memory probe failed: {probe.stderr[-2000:]}')
        report['gpu'] = json.loads(probe.stdout)
        tasks = tasks_for(args.requests)
        task_text = ''.join(json.dumps(task, ensure_ascii=False) + '\n' for task in tasks)
        (run_dir / 'tasks.jsonl').write_text(task_text, encoding='utf-8')
        report['tasks_sha256'] = hashlib.sha256(task_text.encode('utf-8')).hexdigest()
        (run_dir / 'system-prompt.txt').write_text(SYSTEM_PROMPT, encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        with (run_dir / 'driver.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    report['driver_returncode'] = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait(timeout=30)
                    raise
        if report['driver_returncode'] != 0:
            raise RuntimeError(f'Task driver exited with {report["driver_returncode"]}; see driver.log.')
        report['results'] = validate_run(run_dir, tasks)
        report['functional_ok'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        traceback.print_exc()
    finally:
        output = run_dir / 'validation.json'
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        print(f'Report: {output}', flush=True)
    if not report['functional_ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
