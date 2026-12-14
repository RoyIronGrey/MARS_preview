"""Shared reference, balanced order and measurement checks for supplementary M2."""
import json
from pathlib import Path
import random
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gpu
import protocol
import report
from run_m2 import fingerprint, read, w

DEFAULT = ('syntax-timer', 'test-tool')
MATRIX = ('test-timer', 'syntax-timer', 'test-tool', 'syntax-tool')
ANCHOR = 'test-timer'
REF = gpu.ROOT/'outputs/m2/test-timer'
C_LIMIT = .03  # design check in calibration/pilot; formal results keep original gates


def reference(path=None):
    """Read v1 locally without extracting files or running archived code."""
    if path is None:
        path = REF/'full-v1-summary.tar.gz'
        if not path.exists():
            path = REF/'full-v1'
    files = ('profile.json','summary.json','calibration.json','runs.jsonl')
    if path.is_dir():
        content = [(path/name).read_text(encoding='utf8') for name in files]
    else:
        with tarfile.open(path) as archive:
            content = [archive.extractfile(name).read().decode('utf8') for name in files]
    profile, summary, cal = map(json.loads,content[:3])
    base = profile['base']
    if (profile['mode']!='full' or base['partner']!='test' or base['branch']!='timer'
            or not summary['passed'] or summary['valid_pairs']!=32
            or summary['profile_id']!=profile['profile_id'] or cal['base_id']!=profile['base_id']
            or profile['engine']!=cal['engine'] or fingerprint(base)!=profile['base_id']
            or profile['profile_id']!=fingerprint({k:v for k,v in profile.items() if k!='profile_id'})):
        raise ValueError('Expected a completed M2 Test-Timer reference')
    latest = report.latest(list(map(json.loads,content[3].splitlines())))
    plan = protocol.schedule('full')
    if len(latest)!=len(plan):
        raise ValueError('Reference schedule incomplete')
    expected = {}
    for item in plan:
        r = latest[item['run_no']]
        scene = r['scenario']
        if (r['status']!='ok' or r['profile_id']!=profile['profile_id']
                or r['action']!=item['config'][-1] or scene!=item['scenario']
                or r['block_id']!=item['block_id']):
            raise ValueError('Reference trial mismatch')
        for role in 'AB':
            if r['tools'][role]['sha']!=cal['tool_hashes'][role]:
                raise ValueError('Reference tool hash changed')
        if abs(r['tools']['C']['returned']-cal[scene.split('_')[0]])>.05:
            raise ValueError('Reference timer not aligned')
        hashes = prompt_hashes(r, cal)
        if hashes!=expected.setdefault(scene.split('_')[1],hashes):
            raise ValueError('Inconsistent reference prompts')
    pairs = report.pair_rows(list(latest.values()))
    if len(pairs)!=32 or not all(r['valid'] for r in pairs):
        raise ValueError('Invalid reference pairing')
    return dict(base=base,profile_id=profile['profile_id'],prompts=expected,
                pairs=pairs,settings={k:cal[k] for k in
                ('A1','A2','B1','B2','early','late','tool_hashes','bg_tokens','engine','wait_gate')})


def prompt_hashes(row, cal):
    bg = row['background']
    if len(bg)!=(gpu.SLOTS if row['scenario'].endswith('busy') else 0):
        raise ValueError('Wrong background count')
    outputs = [row['gpu']['A'],row['gpu']['B'],*bg]
    for i,g in enumerate(outputs):
        if g['input_tokens']!=gpu.PROMPT or g['output_tokens']!=(
                gpu.OUTPUT if i<2 else cal['bg_tokens']) or g['cached']!=0:
            raise ValueError('Prompt length, generation length or cache changed')
    return [g['prompt_hash'] for g in outputs]


def schedule(stage, arms):
    if stage=='cpu':
        original = [r for r in protocol.schedule('pilot') if r['scenario'].endswith('free')]
    else:
        original = protocol.schedule(stage)
    rows = []
    # Rotate a shuffled permutation per cell. Across eight reps every arm is
    # first equally often; the two actions of an arm are always consecutive.
    for first,second in zip(original[::2],original[1::2]):
        if first['block_id']!=second['block_id']:
            raise ValueError('Expected contiguous original pairs')
        order = list(arms)
        random.Random(20261214+protocol.CELLS.index(first['scenario'])).shuffle(order)
        i = (int(first['rep'])-1)%len(order)
        for arm in order[i:]+order[:i]:
            for r in (first,second):
                rows.append(dict(r,arm=arm,cluster=r['block_id'],source_no=r['run_no'],
                                 run_no=arm+'-'+r['run_no'],block_id=arm+'-'+r['block_id'],
                                 position=len(rows)+1))
    return rows


def pending(plan, history):
    """Do not stitch together arms from two sessions after an interruption."""
    sessions = {r['cluster']:r['session'] for r in history}
    latest = {r['run_no']:r for r in history if r['session']==sessions[r['cluster']]}
    repeat = {r['cluster'] for r in plan if latest.get(r['run_no'],{}).get('status')
              not in ('ok','invalid')}
    return latest,repeat


def expected_tool(cal, signature, arm, role):
    if role=='B' and arm.startswith('syntax-'):
        return signature
    return cal['tool_hashes'][role]


class FixedInputs:
    """Keep the v1 token payload even when the verified tool task changes."""
    def __init__(self, engine, cal):
        self.engine = engine
        self.hashes = cal['tool_hashes']

    async def request(self, role, evidence, zero):
        return await self.engine.request(role,self.hashes[role]+'|ok',zero)

    async def background(self, zero, length):
        return await self.engine.background(zero,length)


def check(row, ref, signature, cal, stage):
    for role in 'AB':
        if row['tools'][role]['sha']!=expected_tool(cal,signature,row['arm'],role):
            raise ValueError('Unexpected tool result '+role)
    when,load = row['scenario'].split('_')
    c = row['tools']['C']
    if row['arm'].endswith('tool'):
        if c['mask']!=[7] or c['sha']!=cal['c_hashes'][when]:
            raise ValueError('C workload changed')
    elif c['kind']!='timer':
        raise ValueError('Expected timer')
    if stage!='cpu' and prompt_hashes(row,cal)!=ref['prompts'][load]:
        raise ValueError('Foreground/background prompt differs from Test-Timer')
    metrics,bad = protocol.evaluate(row,cal,cal.get('baseline'))
    error = c['returned']-cal[when]
    metrics.update(c_target_s=cal[when],c_error_s=error,
                   c_relative_error=error/cal[when])
    if stage!='full' and abs(error)>C_LIMIT*cal[when]:
        bad.append('C_calibration_drift')
    if load=='busy':
        first = min(g['submit'] for g in row['background'])
        metrics['bg_launch_error_s'] = first+gpu.LEAD
        if abs(first+gpu.LEAD)>protocol.SKEW:
            bad.append('background_launch_drift')
    return metrics,bad
