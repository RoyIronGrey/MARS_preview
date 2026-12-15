"""Frozen M7 plans and independent repeat scoring."""
import itertools
import math
from pathlib import Path
import random
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'m6'))
import m6_design as base
from m6_design import (gpu, fingerprint, report, save_json, read, locked, append, groups,
                       completed, history_for, reference, DEFAULT, ACTIONS, STATES, interval)

FAMILIES = ('bg512','fast_B','n256')
GAPS = (3,7,9,11,16)
LENGTHS = (64,339,512)
CELLS = tuple(itertools.product(FAMILIES,GAPS,('now','delay'),LENGTHS))
PILOT = [('bg512',7,'delay',339),('fast_B',3,'now',64),('n256',16,'delay',512)]


def schedule(stage,rounds):
    if stage not in ('pilot','a') or rounds not in (4,8,12):
        raise ValueError('Unexpected stage or rounds')
    pilot = stage=='pilot'
    cells = PILOT if pilot else CELLS
    rng = random.Random(701 if pilot else 702)
    rows = []
    for i in range(1 if pilot else rounds):
        if i%4==0:
            orders = {c:(rng.sample(ACTIONS,4),rng.sample(range(4),4)) for c in cells}
        for cell in rng.sample(cells,len(cells)):
            state,gap,gate,n = cell
            labels,offset = orders[cell]
            scene = f'{state}-{gap}-{gate}-{n}'
            for pos,j in enumerate((0,1,3,2)):
                act = labels[(offset[i%4]+j)%4]
                rows.append(dict(stage=stage,scenario=scene,mode='tool',rep=i+1,
                    split='pilot' if pilot else 'select' if i<rounds//2 else 'score',
                    config=act,action=act,state=state,gap=gap,gate=gate,length=n,
                    order_in_block=pos+1,block_id=f'{stage}-{i+1:02}-{scene}',
                    run_no=f'{stage}-{len(rows)+1:05}',
                    trace=[dict(state=state,arrival_s=0.),dict(state='long_gate',arrival_s=float(gap),
                                                            n_tokens=n,gate=gate)]))
    return rows


def grouped(rows,key):
    out = {}
    for r in rows:
        out.setdefault(r[key],[]).append(r)
    return out


def costs(rows,split):
    return {a:mean(r['metrics']['total_s'] for r in rows if r['config']==a and r['split']==split)
            for a in ACTIONS}


def score_a(folder,rows):
    cells = grouped(rows,'scenario')
    training = costs(rows,'select')
    fixed = min(training,key=training.get)
    stats,comparisons = [],[]
    for scene,g in sorted(cells.items()):
        train,test = costs(g,'select'),costs(g,'score')
        act = min(train,key=train.get)
        first = min(ACTIONS,key=lambda a:mean(r['metrics']['current_s'] for r in g
                                             if r['config']==a and r['split']=='select'))
        best = min(test,key=test.get)
        rec = dict(scenario=scene,fixed=fixed,adaptive=act,first_only=first,score_best=best,
                   fixed_s=test[fixed],adaptive_s=test[act],first_s=test[first],
                   saving_s=test[fixed]-test[act],stable=act==best,
                   **{'select_'+a:train[a] for a in ACTIONS},**{'score_'+a:test[a] for a in ACTIONS})
        stats.append(rec)
        for rep,block in grouped([r for r in g if r['split']=='score'],'rep').items():
            by = {r['config']:r['metrics'] for r in block}
            comparisons.append(dict(scenario=scene,rep=rep,fixed=fixed,adaptive=act,
                saving_s=by[fixed]['total_s']-by[act]['total_s'],
                fixed_span=by[fixed]['makespan_s'],adaptive_span=by[act]['makespan_s']))
    report.write_csv(folder/'decisions.csv',stats)
    report.write_csv(folder/'paired.csv',comparisons)
    policies = []
    for policy in ['fixed','adaptive','first_only',*ACTIONS]:
        chosen = {r['scenario']:r.get(policy,policy) for r in stats}
        sel = [r for r in rows if r['split']=='score' and r['config']==chosen[r['scenario']]]
        ns = sorted(w['gpu']['N']['done']-w['arrival_s'] for r in sel for w in r['waves'])
        policies.append(dict(policy=policy,n=len(sel),J=mean(r['metrics']['total_s'] for r in sel),
            makespan_s=mean(r['metrics']['makespan_s'] for r in sel),N_p95_s=ns[math.ceil(.95*len(ns))-1]))
    report.write_csv(folder/'policies.csv',policies)
    j,adapt = (p['J'] for p in policies[:2])
    return dict(scenarios=len(cells),fixed=fixed,fixed_s=j,adaptive_s=adapt,
        gain_pct=100*(j-adapt)/j,paired_scene_interval_s=interval([r['saving_s'] for r in stats]),
        selected={a:sum(r['adaptive']==a for r in stats) for a in ACTIONS},
        stable=sum(r['stable'] for r in stats),score_best_fixed_s=min(p['J'] for p in policies[3:]),
        descriptive_oracle_s=mean(r['score_'+r['score_best']] for r in stats))
