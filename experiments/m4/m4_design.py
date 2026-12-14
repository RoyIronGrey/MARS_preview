"""Predeclared, mixed-state M4 screens, policy training and paired evaluation."""
from collections import defaultdict
from pathlib import Path
import math
import random
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'m3b'))
import competition as race
from m3_design import gpu, fingerprint, report, save_json, read
from m3_report import completed, groups

ACTIONS = race.ACTIONS
POLICIES = ('joint','independent','sequential','now_only','fixed','B_delay')
# Lengths are offered token budgets, never post-execution measurements.
# ID, phase, N, background (including warm lead), number running, syntax groups, delay scale
GRID = [
    ('anchor','early',339,339,3,16,1.),
    ('late','late',339,339,3,16,1.),
    ('n64','early',64,339,3,16,1.),
    ('n128','early',128,339,3,16,1.),
    ('n256','early',256,339,3,16,1.),
    ('n512','early',512,339,3,16,1.),
    ('bg64','early',339,64,3,16,1.),
    ('bg128','early',339,128,3,16,1.),
    ('bg256','early',339,256,3,16,1.),
    ('bg512','early',339,512,3,16,1.),
    ('two_slots','early',339,339,2,16,1.),
    ('fast_B','early',339,339,3,8,1.),
    ('slow_B','early',339,339,3,24,1.),
    ('short_gate','early',339,339,3,16,.5),
    ('long_gate','early',339,339,3,16,1.5),
    ('mixed','late',128,256,2,8,1.),
]
STATES = {i:dict(phase=p,n_tokens=n,bg_tokens=b,background_count=c,shards=k,scale=s)
          for i,p,n,b,c,k,s in GRID}
PILOT = ('anchor','bg64','mixed','slow_B')
STAGES = ('calibrate','stream_pilot','pilot','a','b','c')


def stream_smoke():
    # No learned action and no look at pilot outcomes. Exercise both CPU masks.
    trace = [dict(state='slow_B',arrival_s=0.),dict(state='mixed',arrival_s=4.)]
    plan = [dict(stage='stream_pilot',scenario='smoke',config='smoke',trace=trace,
                 rep=1,order_in_block=1,run_no='stream-smoke',block_id='smoke')]
    return plan,dict(choices={'slow_B':dict(smoke='B_delay'),'mixed':dict(smoke='A_now')})


def plan(stage, repeats=4):
    if stage not in ('pilot','a','b') or repeats not in (4,8):
        raise ValueError('Expected pilot/a/b and 4 or 8 repeats')
    rng = random.Random({'pilot':410,'a':411,'b':412}[stage])
    names = list(PILOT if stage=='pilot' else STATES)
    rows = []
    for r in range(1 if stage=='pilot' else repeats):
        if r%4==0:
            labels = {s:rng.sample(ACTIONS,4) for s in names}
            offsets = {s:rng.sample(range(4),4) for s in names}
        for state in rng.sample(names,len(names)):
            key = f'{stage}-{r+1:02}-{state}'
            for pos,idx in enumerate((0,1,3,2),1):
                act = labels[state][(offsets[state][r%4]+idx)%4]
                cpu,gate = act.split('_')
                rows.append(dict(stage=stage,scenario=STATES[state]['phase']+'_busy',state=state,
                                 rep=r+1,block_id=key,order_in_block=pos,action=cpu,gate=gate,
                                 config=act,run_no=f'{stage}-{len(rows)+1:04}'))
    return rows


def stream_plan():
    # Complete Williams square across policies. Arrival schedules are exogenous.
    rng = random.Random(413)
    labels = rng.sample(POLICIES,6)
    rows = []
    # Cover every non-anchor state once, then add three repeated controls.
    pool = [s for s in STATES if s!='anchor']+['n64','two_slots','late']
    while True:
        rng.shuffle(pool)
        if all(len(set(pool[j:j+3]))==3 for j in range(0,18,3)):
            break
    for i,offset in enumerate(rng.sample(range(6),6),1):
        names = ['anchor',*pool[3*i-3:3*i]]
        rng.shuffle(names)
        times = [0.,7.,16.,24.] if i%2 else [0.,10.,18.,28.]
        trace = [dict(state=s,arrival_s=t) for s,t in zip(names,times)]
        for pos,j in enumerate((0,1,5,2,4,3),1):
            pol = labels[(offset+j)%6]
            rows.append(dict(stage='c',scenario=f'trace-{i}',config=pol,trace=trace,
                             rep=i,order_in_block=pos,run_no=f'c-{len(rows)+1:03}',block_id=f'c-{i}'))
    return rows


def select(cost, fixed):
    # The sequential baseline first chooses CPU under immediate admission.
    now = min(('A_now','B_now'),key=cost.get)
    cpu = min('AB',key=lambda a:cost[a+'_now']+cost[a+'_delay'])
    gate = min(('now','delay'),key=lambda g:cost['A_'+g]+cost['B_'+g])
    return dict(joint=min(ACTIONS,key=cost.get),independent=cpu+'_'+gate,
                sequential=min((now,now[0]+'_delay'),key=cost.get),now_only=now,
                fixed=fixed,B_delay='B_delay')


def screen(valid):
    out = []
    for key,rows in valid.items():
        h = {r['config']:r['metrics'] for r in rows}
        cost = {a:h[a]['j_s'] for a in ACTIONS}
        dn = cost['A_now']-cost['B_now']
        dd = cost['A_delay']-cost['B_delay']
        out.append(dict(state=rows[0]['state'],block_id=key,rep=rows[0]['rep'],**cost,
                        D_now_s=dn,D_delay_s=dd,I_s=dn-dd,
                        first='|'.join(h[a]['slot_first'] for a in ACTIONS),
                        contested=sum(h[a]['slot_contested'] for a in ACTIONS)))
    return out


def by_state(blocks):
    data = defaultdict(list)
    for b in blocks:
        data[b['state']].append(b)
    return data


def fit(blocks):
    data = by_state(blocks)
    if (set(data)!=set(STATES) or any(not b['block_id'].startswith('a-') for b in blocks)
            or any(sorted(b['rep'] for b in g)!=[1,2,3,4] for g in data.values())):
        raise ValueError('Fit requires four complete M4-A rounds only')
    means = {s:{a:mean(x[a] for x in g) for a in ACTIONS} for s,g in data.items()}
    fixed = min(ACTIONS,key=lambda a:mean(h[a] for h in means.values()))
    return dict(training_id=fingerprint(blocks),means=means,
                choices={s:select(cost,fixed) for s,cost in means.items()})


def interval(xs):
    # Paired resampling by complete time round, not individual requests.
    rng = random.Random(414)
    values = sorted(sum(rng.choices(xs,k=len(xs)))/len(xs) for _ in range(5000))
    return dict(low95_s=values[124],high95_s=values[4874])


def heldout(blocks,model):
    rows,stats = [],[]
    for pol in POLICIES:
        scores = []
        for b in blocks:
            p = model['choices'][b['state']]
            comp,joint = p[pol],p['joint']
            scores.append(dict(state=b['state'],rep=b['rep'],block_id=b['block_id'],policy=pol,
                               selected=comp,joint=joint,j_s=b[comp],joint_j_s=b[joint],
                               different=comp!=joint,gain_s=b[comp]-b[joint]))
        rows.extend(scores)
        avg = mean(x['gain_s'] for x in scores)
        base = mean(x['j_s'] for x in scores)
        rounds = [mean(x['gain_s'] for x in scores if x['rep']==i)
                  for i in sorted({x['rep'] for x in scores})]
        diff = [x['gain_s'] for x in scores if x['different']]
        stats.append(dict(policy=pol,blocks=len(scores),baseline_j_s=base,
                          gain_s=avg,gain_pct=100*avg/base,**interval(rounds),
                          different=len(diff),disagreement_rate=len(diff)/len(scores),
                          gain_when_different_s=mean(diff) if diff else None))
    return rows,stats


def stream_stats(valid):
    rows = []
    for g in valid.values():
        joint = next(r for r in g if r['config']=='joint')
        for r in g:
            rows.append(dict(block_id=r['block_id'],policy=r['config'],**r['metrics'],
                             gain_s=r['metrics']['mean_foreground_s']-joint['metrics']['mean_foreground_s'],
                             same_actions=r['decisions']==joint['decisions']))
    stats = []
    for pol in POLICIES:
        group = [r for r in rows if r['policy']==pol]
        if not group:
            continue
        metrics = {k:mean(r[k] for r in group) for k in group[0] if k not in ('block_id','policy','same_actions')}
        # With 12 foreground jobs per trace, a trace p95 is its maximum. Also pool
        # all 72 observations for descriptive tails (not for the bootstrap).
        jobs = [(k,g['done']-w['arrival_s']) for block in valid.values()
                for r in block if r['config']==pol for w in r['waves']
                for k,g in w['gpu'].items() if k in ('A','B','N')]
        fg = sorted(v for _,v in jobs)
        ns = sorted(v for k,v in jobs if k=='N')
        metrics['pooled_p95_s'] = fg[math.ceil(.95*len(fg))-1]
        metrics['pooled_n_p95_s'] = ns[math.ceil(.95*len(ns))-1]
        for t in (10,20,30):
            metrics[f'over_{t}s_rate'] = mean(v>t for v in fg)
        stats.append(dict(policy=pol,traces=len(group),same_actions=sum(r['same_actions'] for r in group),
                          **metrics,**interval([r['gain_s'] for r in group])))
    return rows,stats
