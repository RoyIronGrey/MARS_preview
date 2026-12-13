"""Fixed-work build and test inputs. All subprocesses inherit the trial CPU mask."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

UNITS = dict(S=16, M=64, L=256)
SHARDS = dict(S=8, M=32, L=128)
SEED = 20261213
FLAGS = ['-std=c++17', '-O2', '-fno-lto']
MASK = 2**32 - 1
KERNEL = r"""#include <stdint.h>
// Fixed-step affine recurrence in Z/(2^32). Unsigned overflow is intentional.
static uint32_t solve(uint32_t i, uint32_t steps) {
    uint32_t x = 20261213u ^ i;
    const uint32_t a = 1664525u + 4u*i, b = 1013904223u + 2u*i;
    for (uint32_t j=0; j<steps; ++j) x = a*x + b;
    return x;
}
"""
TEST_MAIN = r"""
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    unsigned i = (unsigned)strtoul(argv[1], 0, 10);
    unsigned steps = (unsigned)strtoul(argv[2], 0, 10);
    printf("%u %u\n", i, (unsigned)solve(i, steps));
    return 0;
}
"""


def reference(i, steps):
    """Independent O(log steps) oracle by composition of affine maps."""
    x, a, b = SEED ^ i, 1664525 + 4*i, 1013904223 + 2*i
    while steps:
        if steps & 1:
            x = (a*x + b) & MASK
        a, b = a*a & MASK, (a*b + b) & MASK
        steps >>= 1
    return x


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_inputs(src, max_units):
    src.mkdir(parents=True, exist_ok=True)
    (src / 'numeric.h').write_text(KERNEL, encoding='ascii')
    (src / 'check.cpp').write_text('#include "numeric.h"\n' + TEST_MAIN, encoding='ascii')
    for i in range(max_units):
        code = f'#include "numeric.h"\nuint32_t unit{i}() {{ return solve({i}u, {10003+i}u); }}\n'
        (src / f'u{i}.cpp').write_text(code, encoding='ascii')
    for n in UNITS.values():
        if n > max_units:
            continue
        code = '#include <stdio.h>\n#include <stdint.h>\n'
        code += ''.join(f'uint32_t unit{i}();\n' for i in range(n))
        code += 'int main() {\n'
        code += ''.join(f'printf("{i} %u\\n", (unsigned)unit{i}());\n' for i in range(n))
        (src / f'main{n}.cpp').write_text(code + 'return 0;\n}\n', encoding='ascii')


def invoke(args, cwd):
    proc = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f'{args[:5]} returned {proc.returncode}: {proc.stderr[-1800:].decode(errors="replace")}')
    return proc.stdout


def prepare(src, compiler, max_units):
    write_inputs(src, max_units)
    invoke([*compiler, *FLAGS, 'check.cpp', '-o', 'check.exe'], src)
    verify(invoke([src / 'check.exe', '1', '10003'], src), 1, 1, 10003)


def verify(data, start, count, steps=None):
    expected = [(i, reference(i, steps if steps is not None else 10003+i))
                for i in range(start, start+count)]
    actual = [tuple(map(int, x.split())) for x in data.splitlines()]
    if expected != actual:
        raise ValueError('Incorrect numeric output, count, or case order')
    return digest(json.dumps(actual).encode())


def parallel(fn, items, jobs):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(fn, items))


# Real, read-only repository syntax check. Python source is compiled, never imported.
SYNTAX = """
import hashlib, json, pathlib, sys
for p in json.load(open(sys.argv[1], encoding='utf8')):
    data = pathlib.Path(p).read_bytes()
    compile(data, p, 'exec', dont_inherit=True)
    print(hashlib.sha256(data).hexdigest())
"""


def setup_trial(folder, kind, size, sources):
    if kind == 'test':
        for i in range(SHARDS[size]):
            (folder / str(i)).mkdir()
    elif kind == 'syntax':
        for i, group in enumerate(sources):
            (folder / f'{i}.json').write_text(json.dumps(group), encoding='utf8')
    elif kind == 'io':
        (folder / 'input').write_bytes(b'mars\n' * 128)


def execute(folder, src, compiler, kind, size, jobs, steps, sources):
    if kind == 'build':
        n = UNITS[size]
        names = [f'u{i}' for i in range(n)] + [f'main{n}']

        def compile_unit(name):
            invoke([*compiler, *FLAGS, '-c', src / (name+'.cpp'), '-o', name+'.o'], folder)

        parallel(compile_unit, names, jobs)
        invoke([*compiler, *FLAGS, *(s+'.o' for s in names), '-o', 'app.exe'], folder)
        return None  # Run and verify the binary outside the timed build.
    if kind in ('test', 'serial'):
        count = SHARDS[size] if kind == 'test' else 1

        def shard(i):
            return invoke([src / 'check.exe', str(i), str(steps)],
                          folder / str(i) if kind == 'test' else folder)

        return b''.join(parallel(shard, range(count), min(jobs, count)))
    if kind == 'io':
        data = (folder / 'input').read_bytes()
        (folder / 'answer').write_bytes(data)
        return (folder / 'answer').read_bytes()
    if kind == 'noop':
        return invoke([sys.executable, '-I', '-S', '-c', 'pass'], folder)
    if kind == 'syntax':
        def check(i):
            return invoke([sys.executable, '-I', '-S', '-c', SYNTAX, str(i)+'.json'], folder)
        return b''.join(parallel(check, range(len(sources)), jobs))
    raise ValueError(kind)


def validate(folder, kind, size, data, steps, syntax_digest):
    if kind == 'build':
        return verify(invoke([folder / 'app.exe'], folder), 0, UNITS[size])
    if kind in ('test', 'serial'):
        return verify(data, 0, SHARDS[size] if kind == 'test' else 1, steps)
    if kind == 'syntax':
        result = digest(b'\n'.join(data.splitlines()))
        if result != syntax_digest:
            raise ValueError('Repository source set changed')
        return result
    if data != (b'mars\n' * 128 if kind == 'io' else b''):
        raise ValueError('Control output mismatch')
    return digest(data)
