"""M8-R offline diagnostics. No model invocation or execution of generated code."""
import argparse
from collections import defaultdict
import difflib
import json
from pathlib import Path
import re

import report8
from runtime8 import ROOT


def dependencies(events):
    """Recover logical precedence only, excluding waits induced by the actual policy."""
    by_root = defaultdict(list)
    for e in events:
        by_root[e['root']].append(e)
    edges = {}
    sinks = []
    for group in by_root.values():
        chains = defaultdict(list)
        matrix = {}
        final = None
        regression = None
        for j in sorted(group,key=lambda x:x['start']):
            key = j['id']
            if j['role']=='select':
                final = key
            elif j['role']=='regression':
                regression = key
            elif j['role']=='verify':
                i,k = map(int,re.search(r'-v(\d+)-(\d+)$',key).groups())
                matrix[i,k] = key
            else:
                i = int(re.search(r'-(?:gen|feedback|base)(\d+)',key)[1])
                edges[key] = chains[i][-1:]
                chains[i].append(key)
        if not final or len(matrix)!=len(chains)**2:
            raise ValueError('Incomplete graph')
        for (i,k),key in matrix.items():
            edges[key] = sorted({chains[i][-1],chains[k][-1]})
        edges[final] = list(matrix.values())
        if regression:
            edges[regression] = [final]
        sinks.append(regression or final)
    return edges,sinks


def oracle(row,cpu,slots,seconds):
    from ortools.sat.python import cp_model
    jobs = row['events']
    edges,sinks = dependencies(jobs)
    dur = {j['id']:max(1,round(1000*(j['end']-j['start']))) for j in jobs}
    horizon = sum(dur.values())
    model = cp_model.CpModel()
    start,end,pools = {},{},defaultdict(list)
    for j in jobs:
        k = j['id']
        start[k] = model.NewIntVar(0,horizon,'s'+k)
        end[k] = model.NewIntVar(0,horizon,'e'+k)
        pools[j['kind']].append(model.NewIntervalVar(start[k],dur[k],end[k],k))
    for k,parents in edges.items():
        for p in parents:
            model.Add(start[k]>=end[p])
    for k,pool in pools.items():
        model.AddCumulative(pool,[1]*len(pool),cpu if k=='cpu' else slots)
    model.Minimize(sum(end[k] for k in sinks))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    result = solver.Solve(model)
    return dict(block=row['spec']['block'],status=solver.StatusName(result),
                measured_s=row['metrics']['mean_s'],
                lower_s=solver.BestObjectiveBound()/1000/len(sinks),
                feasible_s=solver.ObjectiveValue()/1000/len(sinks)
                if result in (cp_model.OPTIMAL,cp_model.FEASIBLE) else None)


def patch_text(case,edit):
    if edit is None:
        return ''
    source = case['source']
    assert source.count(edit['old'])==1
    changed = source.replace(edit['old'],edit['new'],1)
    out = []
    for line in difflib.unified_diff(source.splitlines(True),changed.splitlines(True),
                                    'a/'+case['file'],'b/'+case['file']):
        if line.startswith('@@ '):
            line = re.sub(r'(?<=[+-])\d+',lambda m:str(int(m[0])+case['offset']-1),line)
        out.append(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n')
    return ''.join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=('oracle','export'))
    p.add_argument('--root',type=Path,default=ROOT/'outputs/m8r/v1')
    p.add_argument('--stage',choices=('r1','r2','r3'),default='r2')
    p.add_argument('--policy',default='E')
    p.add_argument('--arm',choices=list('ABCD'))
    p.add_argument('--seed',type=int,default=801)
    p.add_argument('--seconds',type=float,default=30)
    a = p.parse_args()
    folder = a.root/a.stage
    if a.arm:
        folder = (a.root/('r1-d' if a.arm=='D' else 'r1') if a.stage=='r1'
                  else a.root/f'{a.stage}-{a.arm}-{a.seed}')
    plan = json.loads((folder/'plan.json').read_text())['settings']
    rows = [r for r in report8.history(folder) if r['status']=='ok' and r['spec']['policy']==a.policy]
    if plan.get('quality')=='v2.3':
        if not a.arm:
            p.error('Specify --arm and --seed for v2.3')
        rows = [r for r in rows if r['spec']['arm']==a.arm and
                (a.stage!='r1' or r['spec']['seed']==a.seed)]
    if not rows:
        p.error('No matching successful trials. Use --policy S for r1.')
    if a.action=='oracle':
        result = [oracle(r,plan['cpu'],plan['slots'],a.seconds) for r in rows if r['metrics']['complete']]
        if not result:
            p.error('No complete test matrices with verified votes')
        report8.table(folder/f'oracle-{a.policy}.csv',result)
        print(result)
    else:
        predictions = []
        for row in rows:
            if not (a.stage=='r1' and a.arm) and row['spec']['block'].split('-')[1]!='0':
                continue
            if row['metrics'].get('quality') in ('v2','v2.2','v2.3') and not row['metrics']['complete']:
                p.error('Refusing to export an incomplete v2 trajectory')
            path = folder/'private'/row['attempt']
            obj = json.loads((path/'artifacts.json').read_text())
            for key,case in obj.items():
                predictions.append(dict(instance_id=key,model_name_or_path='m8-'+a.policy,
                                        model_patch=patch_text(case['localization'],case['final'])))
        if len(set(x['instance_id'] for x in predictions))!=plan['limit']:
            p.error('Incomplete issue coverage')
        suffix = f'-{a.arm}-{a.seed}' if a.arm else ''
        target = folder/'private'/f'predictions-{a.policy}{suffix}.jsonl'
        target.write_text(''.join(json.dumps(x)+'\n' for x in predictions))
        print(target)


if __name__=='__main__':
    main()
