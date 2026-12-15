"""M5 prospective design. The next wave is exogenous and fixed across arms."""
from collections import Counter
import json
from pathlib import Path
import random
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'m4'))
import m4_design as m4
from m4_design import STATES, ACTIONS, gpu, fingerprint, read, report, save_json
from m3_report import groups, completed, load_history

TARGETS = ('bg512','n256','fast_B')
TRAIN = (2,4,6,8,10,12,16)
TEST = (3,7,11,16)
STAGES = ('pilot','a','b','c')
DEFAULT = gpu.ROOT/'outputs/m4/v1-summary.tar.gz'
FOLLOW = 'long_gate'
C1 = [('bg512',0),('long_gate',7),('short_gate',16),('anchor',24)]


def reference(path):
    """Only the M4 training split determines baseline actions."""
    if path.is_dir():
        path = path/'v1-summary.tar.gz' if (path/'v1-summary.tar.gz').exists() else path
    if path.is_dir():
        def get(name):
            return read(path/(name+'.json'))
        profile,ref,frozen,model,summary = map(get,('profile','reference','frozen','a/policy','a/summary'))
    else:
        with tarfile.open(path,'r:*') as t:
            profile,ref,frozen,model,summary = [json.load(t.extractfile(k+'.json')) for k in
                                                ('profile','reference','frozen','a/policy','a/summary')]
    cal = frozen['cal']
    if (not summary['passed'] or summary['accepted']!=256 or summary['policy_id']!=fingerprint(model)
            or cal['profile_id']!=fingerprint(profile) or profile['reference_id']!=ref['reference_id']
            or profile['states']!=STATES or cal['engine']!=gpu.options(cal['engine']['model'])
            or cal['delay_s']!=2.7 or gpu.SLOTS!=4):
        raise ValueError('Expected the frozen M4 v1 A100 profile and completed A split')
    for state in TARGETS:
        if model['choices'][state]['joint']!= 'B_delay' or model['choices'][state]['independent']!=(
                'A_delay' if state=='fast_B' else 'B_now'):
            raise ValueError('Unexpected M4 divergence states')
    if [model['choices'][s]['joint'] for s,t in C1[1:]]!=['B_delay','A_now','B_delay']:
        raise ValueError('Unexpected c-1 continuation actions')
    return dict(profile=profile,ref=ref,cal=cal,model=model)


def cells(stage):
    if stage=='pilot':
        return [('bg512',7,True),('fast_B',2,False),('n256',16,False)]
    if stage not in ('a','c'):
        raise ValueError(stage)
    return [(s,t,False) for s in TARGETS for t in (TRAIN if stage=='a' else TEST)]+(
        [('bg512',7,True)] if stage=='a' else [])


def schedule(stage,model,repeats=4):
    """Four balanced primary actions plus a separately labelled noise observation."""
    if repeats not in (4,8):
        raise ValueError('Use 4 or 8 rounds')
    rng = random.Random({'pilot':501,'a':502,'c':503}[stage])
    scenarios = cells(stage)
    rows = []
    for rep in range(1 if stage=='pilot' else repeats):
        if rep%4==0:
            labels = {s:rng.sample(ACTIONS,4) for s in scenarios}
            offsets = {s:rng.sample(range(4),4) for s in scenarios}
            start = {s:rng.randrange(2) for s in scenarios}
        for cell in rng.sample(scenarios,len(scenarios)):
            state,gap,replay = cell
            trace = [dict(state=s,arrival_s=float(t)) for s,t in (
                C1 if replay else [(state,0),(FOLLOW,gap)])]
            scene = 'c1_replay' if replay else f'{state}-{gap:02}'
            block = f'{stage}-{rep+1:02}-{scene}'
            offset = offsets[cell][rep%4]
            arms = [(labels[cell][(offset+k)%4],False) for k in (0,1,3,2)]
            duplicate = model['choices'][state][('joint','independent')[(rep+start[cell])%2]]
            arms.insert(rng.randrange(5),(duplicate,True))
            for pos,(act,control) in enumerate(arms,1):
                rows.append(dict(stage=stage,scenario=scene,state=state,gap=gap,trace=trace,
                                 block_id=block,rep=rep+1,order_in_block=pos,action=act,
                                 control=control,config=act+('_repeat' if control else ''),
                                 run_no=f'{stage}-{len(rows)+1:04}'))
    return rows


def actions(row,model):
    """Do not look at execution outcomes when dispatching the trace."""
    states = [w['state'] for w in row['trace']]
    if len(states)!=len(set(states)):
        raise ValueError('M4 stream mapping needs distinct states within one trace')
    return [row['action']]+[model['choices'][s]['joint'] for s in states[1:]]


def dispatch(row,model):
    return dict(choices={w['state']:{row['config']:a} for w,a in zip(row['trace'],actions(row,model))})


class Progress:
    """Observe delivered decode tokens at the scheduled second arrival, on the engine clock."""
    def __init__(self,engine):
        core = engine.llm.engine_core
        get = core.get_output_async
        self.row = None

        async def observe():
            out = await get()
            r = self.row
            if r is not None and 'zero' in r and out.timestamp < r['zero']+r['gap']:
                for msg in out.outputs:
                    if msg.new_token_ids:
                        self.counts[msg.request_id] += len(msg.new_token_ids)
            return out
        core.get_output_async = observe

    def begin(self,row):
        self.counts = Counter()
        self.row = row

    def end(self):
        self.row = None
        return dict(self.counts)


def snapshot(requests,gap):
    active = [g for g in requests if g['scheduled']<=gap<g['last_token']]
    if len(active)>gpu.SLOTS:
        raise ValueError('Invalid engine concurrency at arrival')
    return dict(active=len(active),queued=sum(g['queued']<=gap<g['scheduled'] for g in requests),
                slot_wait_s=min(g['last_token'] for g in active)-gap if len(active)==gpu.SLOTS else 0.)


def measure(row,model):
    """All times are offsets from trace zero. Costs include time before submission."""
    waves = row['waves']
    if len(waves)!=len(row['trace']) or row['decisions']!=actions(row,model):
        raise ValueError('Action sequence changed')
    costs = []
    for w,tr,act in zip(waves,row['trace'],row['decisions']):
        s = STATES[tr['state']]
        g = w['gpu']
        t = tr['arrival_s']
        if w['arrival_s']!=t or w['state']!=tr['state'] or w['decision']!=act:
            raise ValueError('Changed arrivals or workload')
        lengths = dict(A=64,B=64,N=s['n_tokens'],**{f'bg{i}':s['bg_tokens'] for i in range(s['background_count'])})
        if g.keys()!=lengths.keys():
            raise ValueError('Request set mismatch')
        for k,v in g.items():
            if v['output_tokens']!=lengths[k] or v['input_tokens']!=256 or v['cached']!=0:
                raise ValueError('Unexpected token count or cache hit')
            if not t<=v['submit']<=v['queued']<=v['scheduled']<=v['last_token']<=v['done']:
                raise ValueError('Unexpected request timestamps')
        for key,roles in [('A','AC'),('B','B')]:
            if g[key]['submit']+1e-6<w['cpu_start_s']+max(w['tools'][r]['returned'] for r in roles):
                raise ValueError('Missing tool dependency')
        if g['N']['submit']+1e-6<t+(2.7*s['scale'] if act.endswith('delay') else 0):
            raise ValueError('Premature admission')
        costs.append(sum(g[k]['done']-t for k in 'ABN'))
    row['costs'] = costs
    first,second = waves[:2]
    req = list(first['gpu'].values())
    gap = row['gap']
    seen = [row['counts'].get(g['request_id'],0) for g in req]
    if ((not sum(seen) and any(g['last_token']<gap for g in req))
            or any(x>g['output_tokens'] for x,g in zip(seen,req))):
        raise ValueError('Missing or inconsistent V1 token progress')
    pending = sum(g['output_tokens']-v for g,v in zip(req,seen))
    row['metrics'].update(snapshot(req,gap),current_s=costs[0],future_s=sum(costs[1:]),
                          total_s=sum(costs),next_s=costs[1],remaining_tokens=pending,
                          next_cpu_s=second['cpu_start_s']-gap,
                          next_queue_s=mean_queue(second['gpu']),
                          next_n_wait_s=second['gpu']['N']['scheduled']-gap)


def mean_queue(req):
    return sum(req[k]['scheduled']-req[k]['queued'] for k in 'ABN')/3
