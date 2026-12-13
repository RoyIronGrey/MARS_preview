"""Linux trial isolation, two independent contention workers and /proc sampling."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from workloads import execute, validate


def cpu_seconds():
    import resource
    usage = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(u.ru_utime + u.ru_stime for u in usage)


def check_topology(sets):
    allowed = os.sched_getaffinity(0)
    physical = {}
    for group in sets:
        for cpu in group:
            if cpu not in allowed:
                raise ValueError(f'CPU {cpu} unavailable. Allowed: {sorted(allowed)}')
            base = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            key = tuple(int((base / part).read_text())
                        for part in ('physical_package_id', 'core_id'))
            if min(key) < 0 or key in physical.values():
                raise ValueError(f'Unknown or duplicate physical core at CPU {cpu}: {key}')
            physical[cpu] = key
    return physical


def pin(cpus):
    os.sched_setaffinity(0, set(cpus))
    if os.sched_getaffinity(0) != set(cpus):
        raise RuntimeError(f'Cannot enforce requested affinity {cpus}')


def burn(cpus):
    # EOF on the controlling pipe also stops the worker if the supervisor dies.
    import select
    pin(cpus)
    data = b'x' * 65536
    start = time.monotonic()
    ready = False
    while not select.select([sys.stdin], [], [], 0)[0]:
        for _ in range(64):
            hashlib.sha256(data).digest()
        if not ready and time.monotonic() - start >= 0.4:
            print(json.dumps(sorted(os.sched_getaffinity(0))), flush=True)
            ready = True


@contextmanager
def contention(shared, cpus):
    import select
    workers = []
    try:
        if shared:
            for _ in range(2):
                workers.append(subprocess.Popen(
                    [sys.executable, __file__, *map(str, cpus)], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, text=True))
            for p in workers:
                if not select.select([p.stdout], [], [], 15)[0] or json.loads(p.stdout.readline()) != sorted(cpus):
                    raise RuntimeError('Interference worker did not warm up on the requested pool')
        yield [p.pid for p in workers]
        if any(p.poll() is not None for p in workers):
            raise RuntimeError('Interference stopped early')
    finally:
        for p in workers:
            p.stdin.close()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            p.stdout.close()


def sample_tree(pid, mask, stats):
    # Read descendants of all executor threads, not just the thread group leader.
    pending, seen, rss = [pid], set(), 0
    while pending:
        child = pending.pop()
        if child in seen:
            continue
        seen.add(child)
        base = Path(f'/proc/{child}')
        try:
            actual = os.sched_getaffinity(child)
            if actual and not actual <= mask:
                stats['affinity_mismatch'] = [child, sorted(actual)]
            if child != pid:
                stats['child_observations'] += 1
            fields = (base / 'statm').read_text().split()
            if len(fields) > 1:
                rss += int(fields[1]) * os.sysconf('SC_PAGE_SIZE')
            for children in (base / 'task').glob('*/children'):
                try:
                    pending.extend(map(int, children.read_text().split()))
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except (FileNotFoundError, ProcessLookupError):
            continue
    stats['samples'] += 1
    stats['peak_tree_rss_sample_bytes'] = max(stats['peak_tree_rss_sample_bytes'], rss)


def child_trial(folder, cpus, group, params):
    try:
        os.setsid()
        start = time.monotonic_ns()
        if group:
            (group / 'cgroup.procs').write_text(str(os.getpid()))
        pin(cpus)
        bound = time.monotonic_ns()
        (folder / 'bound').touch()
        before = cpu_seconds()
        launch = time.monotonic_ns()
        data = execute(folder, jobs=len(cpus), **params)
        end = time.monotonic_ns()
        cpu_s = cpu_seconds() - before
        output = validate(folder, params['kind'], params['size'], data,
                          params['steps'], os.environ.get('M1_SYNTAX_SHA'))
        result = dict(start_ns=launch, end_ns=end, wall_s=(end-launch)/1e9,
                      affinity_s=(bound-start)/1e9, cpu_s=cpu_s, output_sha256=output,
                      affinity=sorted(os.sched_getaffinity(0)))
    except BaseException:
        result = dict(error=traceback.format_exc())
    (folder / 'worker.json').write_text(json.dumps(result), encoding='utf8')
    os._exit(int('error' in result))


def stop(pid):
    try:
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    os.waitpid(pid, 0)


def measure(folder, cpus, timeout, cgroup_root, **params):
    stats = dict(samples=0, peak_tree_rss_sample_bytes=0, child_observations=0)
    begin = time.monotonic_ns()
    group = None
    if cgroup_root:
        group = cgroup_root / f'mars-m1-{os.getpid()}-{begin}'
        group.mkdir()
    try:
        if group:
            (group / 'cpu.max').write_text(f'{len(cpus)*100000} 100000')
        fork_ns = time.monotonic_ns()
        pid = os.fork()
        if not pid:
            try:
                child_trial(folder, cpus, group, params)
            finally:
                os._exit(2)
        try:
            while True:
                child, status = os.waitpid(pid, os.WNOHANG)
                if child:
                    break
                if (time.monotonic_ns() - begin)/1e9 > timeout:
                    raise TimeoutError(f'Trial exceeded {timeout} seconds')
                if (folder / 'bound').exists():
                    sample_tree(pid, set(cpus), stats)
                time.sleep(0.01)
        except BaseException:
            stop(pid)
            raise
        if not (folder / 'worker.json').exists():
            raise RuntimeError(f'Worker exited with wait status {status}')
        result = json.loads((folder / 'worker.json').read_text(encoding='utf8'))
        if status or 'error' in result:
            raise RuntimeError(result.get('error', f'Worker exit status {status}'))
        if 'affinity_mismatch' in stats or result['affinity'] != sorted(cpus):
            raise RuntimeError(f'Affinity mismatch: {stats}')
        if not stats['peak_tree_rss_sample_bytes']:
            stats['peak_tree_rss_sample_bytes'] = None
        if group and (group / 'memory.peak').is_file():
            stats['cgroup_peak_bytes'] = int((group / 'memory.peak').read_text())
        setup = (result['start_ns'] - begin)/1e9
        return dict(**result, **stats, setup_s=setup, total_s=setup+result['wall_s'],
                    cgroup_setup_s=(fork_ns-begin)/1e9 if group else 0)
    finally:
        if group:
            group.rmdir()


if __name__ == '__main__':
    burn(list(map(int, sys.argv[1:])))
