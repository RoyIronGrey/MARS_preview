"""Read-only syntax and dependency scanner. Run via python -I -S."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time

SRC = Path(__file__).resolve().parents[2]/'vllm-continuum/vllm'
GROUPS = (
    ('v1', 'core', 'engine', 'worker'),
    ('model_executor', 'attention', 'distributed', 'compilation'),
    ('entrypoints', 'transformers_utils', 'multimodal', 'config'),
    ('lora', 'executor', 'platforms', 'reasoning'),
)


def files(name):
    if name not in {x for group in GROUPS for x in group}:
        raise ValueError('Unknown review module')
    paths = sorted((SRC/name).rglob('*.py'))
    if not paths or any(not p.resolve().is_relative_to(SRC.resolve()) for p in paths):
        raise ValueError(f'Empty or external source tree: {name}')
    return paths


def analyze(name, core=None):
    start = time.process_time()
    if core is not None:
        os.sched_setaffinity(0,{core})
        if os.sched_getaffinity(0)!={core}:
            raise RuntimeError('Cannot bind scanner')
    sha = hashlib.sha256()
    deps = set()
    functions = []
    count = 0
    paths = files(name)
    for p in paths:
        data = p.read_bytes()
        label = p.relative_to(SRC).as_posix()
        sha.update(label.encode()+b'\x00'+hashlib.sha256(data).digest())
        tree = ast.parse(data,filename=label)
        compile(tree,label,'exec',dont_inherit=True)
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                deps.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node,ast.ImportFrom) and node.module:
                deps.add(node.module.split('.')[0])
            elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                count += 1
                functions.append((node.end_lineno-node.lineno+1,label,node.lineno,node.name))
    return dict(name=name,files=len(paths),sha=sha.hexdigest(),functions=count,
                imports=sorted(deps),longest=sorted(functions,reverse=True)[:5],
                core=core,cpu_s=time.process_time()-start)


if __name__=='__main__':
    print(json.dumps(analyze(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)))
