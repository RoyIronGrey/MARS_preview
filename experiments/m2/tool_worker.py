"""One isolated M2 tool. Only the supervisor uses vLLM."""
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'm1'))
import measure
import workloads as w


def main():
    folder = Path.cwd()
    cfg = json.loads(sys.stdin.readline())
    mask = cfg['mask']
    measure.pin(mask)
    # C uses a serial, fixed-size set of verified computations on CPU 7.
    kind = cfg['kind']
    sources = cfg['sources']
    w.setup_trial(folder, kind, 'L', sources)
    print(json.dumps({'ready': True, 'mask': sorted(os.sched_getaffinity(0))}), flush=True)
    line = sys.stdin.readline()
    if not line:
        return
    target = float(line)
    sleep(max(0, target - monotonic()))
    before = measure.cpu_seconds()
    start = monotonic()
    data = w.execute(folder, Path(cfg['src']), [cfg['compiler']], kind,
                     'L', len(mask), cfg['steps'], sources)
    end = monotonic()
    cpu = measure.cpu_seconds() - before
    digest = w.validate(folder, kind, 'L', data, cfg['steps'], cfg['syntax_sha'])
    done = monotonic()
    if set(os.sched_getaffinity(0)) != set(mask):
        raise RuntimeError('Worker affinity changed')
    print(json.dumps(dict(mask=mask, kind=kind, start=start-target, end=end-target,
                          done=done-target, wall=end-start, cpu_s=cpu,
                          active_cores=cpu/(end-start), sha=digest)), flush=True)


if __name__ == '__main__':
    main()
