"""Wait for available A100 memory, then resume the locked M8-R v2.3 D experiment.

Run from the original MARS repository root. This standalone launcher may also
be placed under outputs/ to avoid changing the ABC checkout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path('outputs/m8r/v2-3')
MODEL = Path('/data_priv/yunzhen/models/qwen2.5-coder-7b-instruct')
MANIFEST = '42ecd166410e5344792694773a2c7ff3bf391f82ddd50789afaa5df6c13fc089'
BUDGET = 0.30
RUNNER = 'experiments/m8/run_m8.py'


def log(message):
    print(time.strftime('%F %T'), message, flush=True)


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def baseline(root):
    p = load(root/'profile.json')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if head != p['config']['commit']:
        raise ValueError(f"ABC requires checkout {p['config']['commit']}, found {head}")
    if p['quality'] != 'v2.3' or p['engine']['gpu_memory_utilization'] != BUDGET:
        raise ValueError('Expected v2.3 ABC with --gpu-fraction 0.30')
    if not load(root/'r1/summary.json')['collection_complete']:
        raise ValueError('ABC capture incomplete')
    settings = load(root/'r1/plan.json')['settings']
    if settings['arm'] != 'ABC' or settings['seed'] != 801 or settings['reps'] != 3:
        raise ValueError('Expected ABC seeds 801, 802, 803')
    return p['session']


def verify_model(model):
    manifest = model/'SHA256SUMS'
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError('Unexpected SHA256SUMS. Copy the original Coder model folder with SHA256SUMS.')
    log('Checking local Qwen2.5-Coder-7B-Instruct files before waiting')
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=model, check=True)


def query(uuid, env):
    output = subprocess.check_output([
        'nvidia-smi', '-i', uuid, '--query-gpu=uuid,name,memory.free,memory.total',
        '--format=csv,noheader,nounits'], env=env, text=True, timeout=10,
        stderr=subprocess.PIPE)
    got, name, free, total = (s.strip() for s in output.strip().split(','))
    if got != uuid or 'A100' not in name or not 0 <= int(free) <= int(total):
        raise ValueError(f'Unexpected device or memory report: {output.strip()}')
    return int(free)/1024, int(total)/1024


def monitor_env(uuid):
    # No torch/CUDA initialization while waiting, even when the card is full.
    env = os.environ.copy()
    if env.get('CUDA_VISIBLE_DEVICES', '0') != '0':
        raise ValueError('Expected the existing single A100 assignment on device 0')
    env['CUDA_VISIBLE_DEVICES'] = '0'
    try:
        query(uuid, env)
    except (FileNotFoundError, subprocess.CalledProcessError):
        version = '580.178.04'
        fix = Path.home()/('nvml-fix-'+version)/'usr'
        lib = fix/'lib/x86_64-linux-gnu'
        if (Path('/sys/module/nvidia/version').read_text().strip() != version
                or not (fix/'bin/nvidia-smi').is_file()
                or not (lib/'libnvidia-ml.so.1').samefile(lib/('libnvidia-ml.so.'+version))
                or any(lib.glob('libcuda.so*'))):
            raise ValueError('Check the existing NVML fix with experiments/scripts/mars_nvml.sh')
        for name, path in [('PATH', fix/'bin'), ('LD_LIBRARY_PATH', lib)]:
            env[name] = os.pathsep.join(filter(None, [str(path), env.get(name)]))
        query(uuid, env)
    return env


def session(uuid, env):
    # Use the original CUDA/vLLM probes once memory is available. Import only
    # the variables exported by mars_nvml.sh, never evaluate shell output.
    cmd = r'''
source experiments/scripts/mars_nvml.sh >&2 || exit 1
printf '%s\0' "$PATH" "$LD_LIBRARY_PATH" "$MARS_NVML_REPORT" "$NVML_FIX"
'''
    data = subprocess.check_output(['bash', '-c', cmd], env=env)
    fields = data.decode().split('\0')
    if len(fields) != 5:
        raise ValueError('Unexpected NVML setup output')
    ready = env.copy()
    for name, value in zip(('PATH', 'LD_LIBRARY_PATH', 'MARS_NVML_REPORT', 'NVML_FIX'), fields):
        if value:
            ready[name] = value
        else:
            ready.pop(name, None)
    report = load(Path(ready['MARS_NVML_REPORT']))
    if report['session']['uuid'] != uuid or not report['session']['nvml_ok']:
        raise ValueError('CUDA session does not match the ABC GPU UUID')
    return ready


def run_d(model, env):
    cmd = [sys.executable, '-u', RUNNER, '--stage', 'r1', '--quality', 'v2.3',
           '--arm', 'D', '--model', str(model), '--seed', '801', '--reps', '3',
           '--gpu-fraction', str(BUDGET), '--resume']
    return run_command(cmd, env, r'\[\d+/\d+\] r1 ')


def run_command(cmd, env, started_pattern):
    log('Launching ' + ' '.join(cmd))
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace') as proc:
        started = memory_error = False
        for line in proc.stdout:
            print(line, end='', flush=True)
            if re.search(started_pattern, line):
                started = True
            if any(s in line for s in ('GiB startup budget.',
                                      'Insufficient free GPU memory for --gpu-fraction',
                                      'is less than desired GPU memory utilization',
                                      'CUDA out of memory', 'CUDA error: out of memory',
                                      'Error in memory profiling.')):
                memory_error = True
        code = proc.wait()
    return code, memory_error and not started


def wait(args, uuid, env, launch=None):
    deadline = time.monotonic()+args.timeout if args.timeout else float('inf')
    hits = retries = 0
    ready = False
    while time.monotonic() < deadline:
        free, total = query(uuid, env)
        threshold = max(args.min_free_gib, total*BUDGET+2)
        if threshold > total:
            raise ValueError('Free memory threshold exceeds GPU capacity')
        hits = hits+1 if free >= threshold else 0
        log(f'A100 free {free:.2f}/{total:.2f} GiB, need {threshold:.2f}, '
            f'consecutive {hits}/{args.samples}')
        if args.check_only:
            log('Check only. No model loaded.')
            return 0
        if hits >= args.samples:
            if not ready:
                log('Running the existing NVML/CUDA preflight')
                try:
                    env = session(uuid, env)
                except subprocess.CalledProcessError:
                    if retries >= args.retries or query(uuid, env)[0] >= threshold:
                        raise
                    retries += 1
                    hits = 0
                    log('Free memory dropped during CUDA setup. Waiting again.')
                    continue
                ready = True
            free, _ = query(uuid, env)
            hits = 0
            if time.monotonic() >= deadline:
                break
            if free < threshold:
                log(f'Free memory fell to {free:.2f} GiB before launch. Waiting again.')
            else:
                code, transient = (launch or run_d)(args.model, env)
                if not code or not transient or retries >= args.retries:
                    log(f'Runner exited with code {code}. See the experiment summary for quality.')
                    return code
                retries += 1
                log(f'GPU memory changed during startup. Retry {retries}/{args.retries} after cooldown.')
                time.sleep(min(30, max(0, deadline-time.monotonic())))
                continue
        time.sleep(min(args.interval, max(0, deadline-time.monotonic())))
    log('Wait timeout. No further starts.')
    return 124


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=MODEL)
    p.add_argument('--min-free-gib', type=float, default=30)
    p.add_argument('--interval', type=int, default=5, help='seconds between samples')
    p.add_argument('--samples', type=int, default=2)
    p.add_argument('--timeout', type=int, default=0, help='wait deadline in seconds, 0 = unlimited')
    p.add_argument('--retries', type=int, default=3, help='GPU memory startup retries only')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if not 0 < a.min_free_gib <= 80 or min(a.samples, a.interval) < 1 or min(a.timeout, a.retries) < 0:
        p.error('Invalid memory threshold, interval, samples, timeout or retries')
    if os.environ.get('CONDA_DEFAULT_ENV') != 'mars-a100' or not Path(RUNNER).is_file():
        p.error('Run from the MARS root in conda environment mars-a100')
    if not sys.platform.startswith('linux'):
        p.error('Run this launcher on the Linux A100 server')
    import fcntl
    uuid = baseline(ROOT)
    with (ROOT/'.wait-d.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('A D launcher is already active in this experiment directory')
        result = ROOT/'r1-d/summary.json'
        if result.exists() and load(result).get('collection_complete'):
            log('D collection already complete. No GPU needed.')
            return 0
        verify_model(a.model)
        log(f'Watching ABC GPU {uuid}. No exclusive GPU reservation.')
        return wait(a, uuid, monitor_env(uuid))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(f'{exc}: {exc.stderr or "see output above"}')
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        sys.exit(f'Cannot start D: {exc}')
