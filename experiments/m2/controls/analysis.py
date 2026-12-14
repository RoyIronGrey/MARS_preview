"""Summaries for all predeclared M2 controls, including non-passing observations."""
from collections import defaultdict
import random
from statistics import mean
import tarfile

from design import ANCHOR, MATRIX, C_LIMIT, pending, protocol, report
from run_m2 import save_json


def compare(arms, pairs, reference):
    # Independent resampling across historical sessions; within a matrix session,
    # take the difference in D inside each complete randomized cluster first.
    by_arm = defaultdict(dict)
    for p in pairs:
        if p['valid']:
            by_arm[p['arm'],p['scenario']][p['cluster']] = p
    history = ANCHOR not in arms
    if history:
        for p in reference:
            by_arm[ANCHOR,p['scenario']][p['block_id']] = p
    contrasts = [('B_at_timer',{'syntax-timer':1,ANCHOR:-1}),
                 ('C_at_test',{'test-tool':1,ANCHOR:-1})]
    if not history:
        contrasts.extend([('B_at_tool',{'syntax-tool':1,'test-tool':-1}),
                          ('C_at_syntax',{'syntax-tool':1,'syntax-timer':-1}),
                          ('interaction',dict(zip(MATRIX,[1,-1,-1,1])))])
    results = []
    for scene in protocol.CELLS:
        for label,weights in contrasts:
            for metric in ('d_ready_sum_s','d_finish_sum_s','d_makespan_s'):
                groups = {k:by_arm[k,scene] for k in weights}
                if not all(groups.values()):
                    continue
                if history:
                    vals = {k:[p[metric] for p in g.values()] for k,g in groups.items()}
                    def diff(sample):
                        return sum(weights[k]*mean(v) for k,v in sample.items())
                    estimate = diff(vals)
                    n = min(map(len,vals.values()))
                    lo = hi = None
                    if n>=5:
                        rng = random.Random(20261214)
                        draws = sorted(diff({k:rng.choices(v,k=len(v)) for k,v in vals.items()})
                                       for _ in range(5000))
                        lo,hi = draws[124],draws[4874]
                else:
                    ids = sorted(set.intersection(*(set(g) for g in groups.values())))
                    if not ids:
                        continue
                    vals = [sum(weights[k]*g[i][metric] for k,g in groups.items()) for i in ids]
                    estimate,n = mean(vals),len(ids)
                    lo,hi = report.interval(vals)
                results.append(dict(scenario=scene,contrast=label,metric=metric,
                                    design='historical_independent' if history else 'within_cluster',
                                    min_n=n,estimate=estimate,low95=lo,high95=hi))
    return results


def summarize(out, plan, history, arms, ref, stage):
    latest,_ = pending(plan,history)
    rows = [latest.get(p['run_no'],dict(p,status='missing')) for p in plan]
    flat = []
    pairs = []
    effects = []
    for r in rows:
        z = {k:v for k,v in r.items() if not isinstance(v,(dict,list))}
        z.update(r.get('metrics',{}))
        for key,request in r.get('gpu',{}).items():
            z.update({key+'_'+k:v for k,v in request.items()})
        flat.append(z)
    for arm in arms:
        group = [r for r in rows if r['arm']==arm]
        blocks = defaultdict(list)
        for r in group:
            blocks[r['block_id']].append(r)
        arm_pairs = report.pair_rows(group)
        for pair in arm_pairs:
            x,y = blocks[pair['block_id']]
            a,b = (x,y) if x['action']=='A' else (y,x)
            # Location of C within the measured A2..A1 window. Do not clip
            # negative (early) values or discard pairs based on this position.
            a2,a1 = a['metrics']['a_s'],b['metrics']['a_s']
            position = ((a['metrics']['c_s']-a2)/(a1-a2) if a1>a2 else None)
            peak = max(abs(r['metrics']['c_relative_error']) for r in (x,y))
            gap = abs(pair.get('d_bg_first_end_s',0))
            pair.update(arm=arm,cluster=x['cluster'],max_c_error_rel=peak,
                        c_position=position,first_action=x['action'],
                        bg_shift_abs_s=gap,tight_match=pair['valid'] and
                        peak<=C_LIMIT and gap<=.10)
        pairs.extend(arm_pairs)
        for effect in report.summarize(arm_pairs):
            k = effect['metric']
            strict = [r[k] for r in arm_pairs if r['scenario']==effect['scenario']
                      and r['tight_match']]
            effects.append(dict(effect,arm=arm,tight_n=len(strict),
                                tight_mean=mean(strict) if strict else None))
    good = sum(r['status']=='ok' for r in rows)
    valid = sum(p['valid'] for p in pairs)
    summary = dict(stage=stage,passed=good==len(plan) and valid*2==len(plan),
                   planned=len(plan),ok=good,invalid=sum(r['status']=='invalid' for r in rows),
                   valid_pairs=valid,tight_pairs=sum(p['tight_match'] for p in pairs))
    report.write_csv(out/'results.csv',flat)
    report.write_csv(out/'paired.csv',pairs)
    report.write_csv(out/'effects.csv',effects)
    if stage=='full':
        report.write_csv(out/'contrasts.csv',compare(arms,pairs,ref['pairs']))
    save_json(out/'summary.json',summary)
    print(summary,flush=True)
    return summary['passed']


def pack(root):
    path = root.with_name(root.name+'-summary.tar.gz')
    tmp = path.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        for folder in (root,root/'cpu',root/'pilot',root/'full'):
            for p in sorted(folder.glob('*')):
                if not p.is_symlink() and p.is_file() and p.suffix in ('.json','.jsonl','.csv'):
                    t.add(p,arcname=p.relative_to(root),recursive=False)
    tmp.replace(path)
    print('Archive:',path,flush=True)
