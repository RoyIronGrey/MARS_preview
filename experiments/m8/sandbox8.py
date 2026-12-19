"""SWE-bench Verified, single-file localization. Docker is required even for probing."""
import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import urllib.request
import uuid

from runtime8 import ROOT

DEFAULT = ROOT/'outputs/m8r/issues.json'
REPOS = ('psf/requests','pytest-dev/pytest','sphinx-doc/sphinx','sympy/sympy')
PYTHON = '/opt/miniconda3/envs/testbed/bin/python'


def select(rows,n):
    groups = defaultdict(list)
    for x in sorted(rows,key=lambda x:x['instance_id']):
        if x['repo'] not in REPOS:
            continue
        # Only file path and old hunk location are used. No gold solution content.
        edits = re.findall(r'^--- a/(.+?\.py)\n\+\+\+ b/\1\n@@ -(\d+)',x['patch'],re.M)
        edits = [(f,i) for f,i in edits if 'test' not in PurePosixPath(f).parts and
                 'tests' not in PurePosixPath(f).parts and not f.startswith('test')]
        if not edits:
            continue
        path,line = edits[0]
        ident = x['instance_id']
        image = 'swebench/sweb.eval.x86_64.'+ident.lower().replace('__','_1776_')+':latest'
        groups[x['repo']].append(dict(id=ident,repo=x['repo'],file=path,line=int(line),
            image=image,issue=x['problem_statement'],base=x['base_commit']))
    result = []
    for i in range(n):
        for repo in REPOS:
            if len(groups[repo])>i:
                result.append(groups[repo][i])
    if len(result)<n:
        raise ValueError('Too few Python issues in Verified input')
    return result[:n]


def fetch():
    rows = []
    for start in range(0,500,50):
        url = ('https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Verified'
               f'&config=default&split=test&offset={start}&length=50')
        print('Fetching Verified rows',start,flush=True)
        with urllib.request.urlopen(url,timeout=90) as f:
            page = json.load(f)
        rows.extend(e['row'] for e in page['rows'])
    if len({x['instance_id'] for x in rows})!=500:
        raise ValueError('Incomplete dataset. Supply --jsonl from the Verified test split')
    return rows


def read(path,limit):
    cases = json.loads(path.read_text(encoding='utf8'))[:limit]
    if len(cases)!=limit or len({c['id'] for c in cases})!=limit:
        raise ValueError('Check issue count and unique IDs')
    for c in cases:
        if not re.fullmatch(r'[a-zA-Z0-9_.-]+',c['id']) or not re.fullmatch(
                r'swebench/sweb\.eval\.x86_64\.[a-z0-9_.-]+:latest',c['image']):
            raise ValueError('Expected a SWE-bench issue and official image name')
        if not re.fullmatch(r'[a-zA-Z0-9_./-]+\.py',c['file']) or '..' in c['file'] or c['file'].startswith('/'):
            raise ValueError('Invalid source file')
    return cases


# This program runs INSIDE the sealed disposable container only.
INNER = r"""
import json,sys,shutil,os,subprocess,pathlib,time
q=json.load(sys.stdin)
path=pathlib.Path('/testbed')/q['file']
path.resolve().relative_to('/testbed')
src=path.read_text(encoding='utf8')
if q['mode']=='probe':
    lines=src.splitlines(keepends=True)
    left=max(0,q['line']-31)
    print(json.dumps(dict(source=''.join(lines[left:left+65]),offset=left+1,
        affinity=sorted(os.sched_getaffinity(0)))))
    sys.exit()
begin=time.monotonic()
shutil.copytree('/testbed','/tmp/repo',symlinks=True,ignore=shutil.ignore_patterns('.git','__pycache__'))
os.chdir('/tmp/repo')
target=pathlib.Path(q['file'])
target.resolve().relative_to('/tmp/repo')
if q['old']:
    if src.count(q['old'])!=1:
        print(json.dumps(dict(status='invalid_edit')))
        sys.exit()
    target.write_text(src.replace(q['old'],q['new'],1),encoding='utf8')
pathlib.Path('_m8_check.py').write_text(q['test'],encoding='utf8')
start=time.monotonic()
with open('/tmp/out','wb+') as log:
    try:
        p=subprocess.run([sys.executable,'_m8_check.py'],stdout=log,stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL,timeout=q['timeout'],env=dict(os.environ,PYTHONPATH='.:src'))
        status='pass' if p.returncode==0 else 'fail'
    except subprocess.TimeoutExpired:
        status='timeout'
    log.seek(max(0,log.tell()-1000))
    tail=log.read().decode(errors='replace')
print(json.dumps(dict(status=status,tail=tail,setup_s=start-begin,test_s=time.monotonic()-start)))
"""


def command(image,name,mask):
    return ['docker','run','--rm','-i','--name',name,'--pull=never','--network=none',
            '--read-only','--user=65534:65534','--cap-drop=ALL','--security-opt=no-new-privileges',
            '--memory=3g','--pids-limit=96','--tmpfs=/tmp:rw,nosuid,nodev,size=1536m,mode=1777',
            '--cpuset-cpus='+','.join(map(str,mask)),'--ulimit','fsize=134217728:134217728',
            '-e','HOME=/tmp','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
            '-e','PATH=/opt/miniconda3/envs/testbed/bin:/usr/bin:/bin',
            '--workdir=/tmp','--entrypoint',PYTHON,image,'-I','-B','-c',INNER]


async def sandbox(case,mask,pair=None,timeout=45):
    name = 'mars8-'+uuid.uuid4().hex
    payload = dict(file=case['file'],line=case['line'],timeout=timeout,
                   mode='probe' if pair is None else 'test',**(pair or {}))
    p = await asyncio.create_subprocess_exec(*command(case['image_id'],name,mask),
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
    try:
        data,err = await asyncio.wait_for(p.communicate(json.dumps(payload).encode()),timeout+60)
    except BaseException:
        if p.returncode is None:
            p.kill()
            await p.wait()
        subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=20)
        raise
    if p.returncode:
        raise RuntimeError(f"{case['id']}: Docker exited {p.returncode}: {err[-1200:]!r}")
    return json.loads(data)


async def inspect(case,core):
    raw = subprocess.check_output(['docker','image','inspect',case['image']],text=True)
    meta = json.loads(raw)[0]
    if meta['Config'].get('Volumes'):
        raise ValueError('Image declares external volumes')
    case['image_id'] = meta['Id']
    x = await sandbox(case,[core])
    if x['affinity']!=[core] or not x['source'].strip():
        raise RuntimeError('Empty source or CPU mask mismatch')
    case.update(x)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','probe'))
    p.add_argument('--issues',type=Path,default=DEFAULT)
    p.add_argument('--jsonl',type=Path)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--pull',action='store_true')
    p.add_argument('--core',type=int,default=4)
    a = p.parse_args()
    if a.limit<1:
        p.error('Positive --limit required')
    if a.action=='prepare':
        if a.issues.exists():
            cases = read(a.issues,a.limit)
            print('Reusing existing file',a.issues,[c['id'] for c in cases])
            return
        rows = [json.loads(x) for x in a.jsonl.read_text(encoding='utf8').splitlines()] if a.jsonl else fetch()
        cases = select(rows,a.limit)
        a.issues.parent.mkdir(parents=True,exist_ok=True)
        with a.issues.open('x',encoding='utf8') as f:
            json.dump(cases,f,indent=2)
        print(a.issues, [c['id'] for c in cases])
        return
    for case in read(a.issues,a.limit):
        print(case['id'],case['image'],flush=True)
        if a.pull:
            subprocess.run(['docker','pull',case['image']],check=True)
        await inspect(case,a.core)
        result = await sandbox(case,[a.core],dict(old='',new='',test='print("ok")'))
        if result['status']!='pass':
            raise ValueError(result)
        print('OK',case['image_id'],result)


if __name__=='__main__':
    asyncio.run(main())
