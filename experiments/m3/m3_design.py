"""Frozen M2 inputs, randomized M3 blocks and predeclared gates."""
import csv
import hashlib
import json
import math
import random
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
M2 = HERE.parent / 'm2'
sys.path[:0] = [str(M2), str(M2 / 'controls')]
from design import MATRIX, gpu, fingerprint, read, protocol, report
from run_m2 import save_json

CELLS = protocol.CELLS
ACTIONS = [(a, g) for a in 'AB' for g in ('now', 'delay')]
TRACE = HERE.parent / 'replay/vllm_tool_baseline/run_experiment.py'
SMOKE = HERE.parent / 'scripts/run_a100_workflow_smoke.py'
DEFAULT_REF = gpu.ROOT / 'outputs/m2-controls/matrix-v1-summary.tar.gz'
WINDOW = 4
KV_TARGET = .90
# Freeze the slowest stream's progress from the v1 pilot median [7,6,6,6].
BUSY_PROGRESS = 6
N_EVIDENCE = 'm3-frozen-v1'


def reference(path):
    def load(name):
        if path.is_dir():
            return read(path/name)
        return json.loads(t.extractfile(name).read())
    t = None if path.is_dir() else tarfile.open(path)
    try:
        profile, cal, summary, ref = map(load, (
            'profile.json', 'full/frozen.json', 'full/summary.json', 'reference.json'))
    finally:
        if t:
            t.close()
    if (profile['arms'] != list(MATRIX) or not summary['passed']
            or summary['valid_pairs'] != 128 or summary['ok'] != 256
            or summary['frozen_id'] != fingerprint(cal)
            or profile['reference_id'] != fingerprint(ref)
            or any(cal[k] != v for k, v in ref['settings'].items())
            or cal['engine'] != gpu.options(cal['engine']['model'])
            or not profile['base']['syntax_sha']):
        raise ValueError('Need the completed, frozen four-arm M2 matrix')
    return dict(base=profile['base'], cal=cal, prompts=ref['prompts'],
                reference_id=fingerprint(profile))


def schedule(stage):
    with (HERE/'plan.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if [int(r['run_no']) for r in rows] != list(range(245,373)):
        raise ValueError('M3 plan must contain trials 245..372')
    blocks = {}
    pilot = {}
    for i, r in enumerate(rows):
        if r['stage'] != 'M3' or int(r['order_in_block']) != i%4+1:
            raise ValueError('Broken M3 ordering')
        a, g = r['config'].split('|')
        r.update(action=a.removeprefix('extra='), gate=g.removeprefix('admit='))
        blocks.setdefault(r['block_id'], []).append(r)
    counts = Counter()
    for block in blocks.values():
        r = block[0]
        if (len(block) != 4 or len({(x['scenario'],x['rep'],x['seed']) for x in block}) != 1
                or [int(x['run_no']) for x in block] != list(range(int(r['run_no']),int(r['run_no'])+4))
                or {x['config'] for x in block} != {f'extra={a}|admit={g}' for a,g in ACTIONS}):
            raise ValueError('Incomplete four-action block')
        counts[r['scenario']] += 1
        pilot.setdefault(r['scenario'], block)
    if counts != Counter(dict.fromkeys(CELLS,8)):
        raise ValueError('Expected eight blocks in every scene')
    if stage == 'full':
        return rows
    if stage == 'pilot':
        return [dict(r,stage='pilot') for b in pilot.values() for r in b]
    if stage != 'noise':
        raise ValueError(stage)
    # Two independent duplicate pairs per action per scene. Never reuse full observations.
    picks = [(s,a,g,i) for s in CELLS for a,g in ACTIONS for i in (1,2)]
    random.Random(20261214).shuffle(picks)
    return [dict(stage='noise',scenario=s,block_id=f'noise-{j}',rep=i,action=a,
                 gate=g,run_no=f'n{j}-{k}',order_in_block=k,config=f'extra={a}|admit={g}')
            for j,(s,a,g,i) in enumerate(picks,1) for k in (1,2)]


def interval_ticks(events):
    ticks = [e for e in events if e['event']=='mars_m3_eval' and e['backlog']>0
             and e['slots']>0 and (e['budget_blocks'] or 0)>0]
    gaps = [(b['mono_ns']-a['mono_ns'])/1e9 for a,b in zip(ticks,ticks[1:])]
    if len(gaps)<3 or min(gaps)<=0:
        raise ValueError('Expected at least four independent-stream MARS evaluation ticks')
    return dict(ticks=ticks,gaps_s=gaps,median_s=median(gaps))


def delay_seconds(mode, timing, cal):
    if mode == 'stress':
        return .1*min(cal['A1'],cal['B1'])
    return timing['median_s']*{'main':1,'half':.5,'double':2}[mode]


def capacity(kv, cal, busy, active=2):
    """Conservatively reserve the entire known burst, including future decode."""
    size,total,free = (int(kv[k]) for k in ('block_size','num_gpu_blocks','num_free_blocks'))
    if not (size>0 and 0<=free<=total and total>1):
        raise ValueError(f'Invalid KV stats: {kv}')
    budget = max(0, free-math.ceil(total*(1-KV_TARGET)))
    count = cal.get('background_count',gpu.SLOTS) if busy else 0
    lengths = [gpu.OUTPUT,gpu.OUTPUT,cal['n_tokens']] + [cal['bg_tokens']]*count
    need = sum(math.ceil((gpu.PROMPT+n)/size) for n in lengths)
    reason = 'window' if active>=WINDOW else 'kv' if budget<need else ''
    return dict(block_size=size,total=total,free=free,budget=budget,required=need,
                slots=WINDOW-active,blocked=reason)


def bounds(samples,background_count=gpu.SLOTS):
    # Calibrate only on pre-admission measurements, never on the sign of D.
    out = {}
    for load, rows in samples.items():
        if len(rows)<3:
            raise ValueError('Insufficient snapshot calibration')
        n = background_count if load=='busy' else 0
        if any(r['waiting'] or r['running']!=n or len(r['served'])!=n or r['blocked']
               or (n and min(r['served'])<BUSY_PROGRESS) for r in rows):
            raise ValueError('Expected all background streams active at zero and N eligible')
        def band(values, floor):
            center = median(values)
            return [center,max(floor,max(abs(x-center) for x in values)+1)]
        if len({(r['total'],r['block_size']) for r in rows})!=1:
            raise ValueError('KV capacity changed during calibration')
        served = [band([r['served'][i] for r in rows],2) for i in range(n)]
        if any(width>2 for _,width in served):
            raise ValueError('Unstable background progress during calibration. Retry in a quieter window.')
        out[load] = dict(served=served,
                         used=band([r['total']-r['free'] for r in rows],max(1,n)),
                         total=rows[0]['total'],block_size=rows[0]['block_size'])
    return out


def snapshot_errors(snap, limit):
    def outside(value, band):
        return abs(value-band[0])>band[1]
    count = len(limit['served'])
    checks = dict(capacity=bool(snap['blocked']), waiting=bool(snap['waiting']),
                  running=snap['running']!=count, streams=len(snap['served'])!=count,
                  taken=snap['taken_s']>.05, block_size=snap['block_size']!=limit['block_size'],
                  kv_total=snap['total']!=limit['total'],
                  kv_used=outside(snap['total']-snap['free'],limit['used']),
                  served=any(x<BUSY_PROGRESS or outside(x,b)
                             for x,b in zip(snap['served'],limit['served'])))
    return [k for k,bad in checks.items() if bad]


def mismatch(snap, limit):
    return bool(snapshot_errors(snap,limit))


def evaluate(row, ref, cal):
    scene, load = row['scenario'].split('_')
    busy = load=='busy'
    t, bg, req = row['tools'], row['background'], row['gpu']
    n = req['N']
    a, b, c = (t[r]['returned'] for r in 'ABC')
    gate = row['admission']
    if (t['A']['sha']!=cal['tool_hashes']['A'] or t['B']['sha']!=ref['base']['syntax_sha']
            or t['C']['sha']!=cal['c_hashes'][scene]):
        raise ValueError('M2 tool signature mismatch')
    expected = cal.get('background_count',gpu.SLOTS) if busy else 0
    if (len(bg)!=expected or
            [x['prompt_hash'] for x in [req['A'],req['B'],*bg]] != ref['prompts'][load][:2+expected]):
        raise ValueError('M2 prompts or background set changed')
    if n['prompt_hash'] != hashlib.sha256(str(gpu.tokens('N',N_EVIDENCE)).encode()).hexdigest():
        raise ValueError('N prompt changed')
    for x, length in [(req['A'],gpu.OUTPUT),(req['B'],gpu.OUTPUT),(n,cal['n_tokens']),
                      *((x,cal['bg_tokens']) for x in bg)]:
        if x['input_tokens']!=gpu.PROMPT or x['output_tokens']!=length or x['cached']!=0:
            raise ValueError('Token or cache mismatch')
    bad = []
    bad.extend('initial_state.'+key for key in snapshot_errors(gate['initial'],cal['bounds'][load]))
    if row['skew_s']>.05 or row['max_offset_s']>.05:
        bad.append('tool_start')
    if abs(c-cal[scene])>.03*cal[scene]:
        bad.append('C_drift')
    if busy and any(x['submit']>=0 or x['first_token']>0 or x['scheduled']>0 or
                    x['last_token']<cal['A2'] for x in bg):
        bad.append('background')
    for r,ready in [('A',max(a,c)),('B',b),('N',gate['admitted'])]:
        if not 0<=req[r]['submit']-ready<=.05:
            bad.append('dispatch_'+r)
    planned = gate['eligible']+(cal['delay_s'] if row['gate']=='delay' else 0)
    if (gate['arrival']!=0 or abs(planned-gate['planned'])>1e-7 or gate['eligible']>.1
            or not 0<=gate['eligible']<=gate['admitted']
            or not -1e-7<=gate['admitted']-planned<=.05 or gate['capacity_blocked']):
        bad.append('admission')
    ab = req['A']['done']+req['B']['done']
    other = sum(x['done'] for x in bg)
    metrics = dict(bg_lead_s=-min(x['submit'] for x in bg) if bg else None,
                   j_s=ab+n['done']+other,ab_s=ab,bg_s=other,n_s=n['done'],
                   makespan_s=max(x['done'] for x in [*req.values(),*bg]),
                   a_s=a,b_s=b,c_s=c,ready_s=max(a,c)+b,eligible_s=gate['eligible'],
                   planned_s=planned,admit_s=gate['admitted'],n_submit_s=n['submit'],
                   n_queue_s=n['queue_s'],n_scheduled_s=n['scheduled'],
                   n_wait_s=n['submit']-gate['arrival'],capacity_blocked=gate['capacity_blocked'])
    return metrics,bad
