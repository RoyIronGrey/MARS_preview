"""M5-B: leave an entire arrival gap out. Inputs are budgets, actions and announced gaps."""
from collections import defaultdict
from statistics import mean, median
from math import sqrt
import heapq

from m5_design import (TARGETS, TRAIN, TEST, ACTIONS, STATES, FOLLOW, fingerprint,
                       mean_queue, snapshot, report, save_json)

FIELDS = ('slot_wait_s','remaining_tokens','next_cpu_s','next_queue_s','next_n_wait_s',
          'current_s','next_s','total_s')


def primary(rows):
    return [r for r in rows if not r['control'] and r['scenario']!='c1_replay']


def fit(rows):
    if not rows or any(r['stage']!='a' or r['control'] or len(r['waves'])!=2 for r in rows):
        raise ValueError('Predictors may only use primary two-wave A trials')
    tools,decode,obs = defaultdict(list),defaultdict(list),defaultdict(list)
    for r in rows:
        for w in r['waves']:
            for k,v in w['tools'].items():
                tools[w['state']+'/'+w['decision'][0]+'/'+k].append(v['returned'])
            for g in w['gpu'].values():
                decode[str(g['output_tokens'])].append(g['last_token']-g['scheduled'])
        obs[(r['state'],r['action'],r['gap'])].append(r['metrics'])
    grid = defaultdict(dict)
    for (s,a,g),items in obs.items():
        grid[s+'/'+a][str(g)] = {f:mean(x[f] for x in items) for f in FIELDS}
    return dict(tools={k:median(v) for k,v in tools.items()},
                service={k:median(v) for k,v in decode.items()},grid=dict(grid))


def simulate(model,state,action,gap):
    """Fixed service time, FIFO 4-slot approximation. No access to evaluation timestamps."""
    lane = 0.
    arrivals = []
    for i,(s,act,t) in enumerate([(state,action,0.),(FOLLOW,'B_delay',float(gap))]):
        spec = STATES[s]
        start = max(t,lane)+.010
        a,b,c = [start+model['tools'][s+'/'+act[0]+'/'+k] for k in 'ABC']
        lane = max(a,b,c)
        jobs = [(f'bg{j}',t,spec['bg_tokens']) for j in range(spec['background_count'])]
        jobs.extend([('N',t+(2.7*spec['scale'] if act.endswith('delay') else 0.),spec['n_tokens']),
                     ('A',max(a,c),64),('B',b,64)])
        for k,q,n in jobs:
            arrivals.append((q,i,k,n))
    slots = [0.]*4
    waves = [{},{}]
    remaining = 0.
    for q,i,k,n in sorted(arrivals,key=lambda r:r[0]):
        begin = max(q,heapq.heappop(slots))
        duration = model['service'][str(n)]
        finish = begin+duration
        heapq.heappush(slots,finish)
        waves[i][k] = dict(queued=q,scheduled=begin,last_token=finish)
        if i==0:
            remaining += n*max(0.,min(1.,(finish-gap)/duration))
    first,second = waves
    cur = sum(first[k]['last_token'] for k in 'ABN')
    nxt = sum(second[k]['last_token']-gap for k in 'ABN')
    return dict(slot_wait_s=snapshot(first.values(),gap)['slot_wait_s'],remaining_tokens=remaining,
                next_cpu_s=start-gap,next_queue_s=mean_queue(second),
                next_n_wait_s=second['N']['scheduled']-gap,current_s=cur,next_s=nxt,total_s=cur+nxt)


def predict(model,state,action,gap):
    """Interpolation clips outside observed support. Blind ignores the gap."""
    curve = model['grid'][state+'/'+action]
    ticks = sorted(map(int,curve))
    lo = max((k for k in ticks if k<=gap),default=ticks[0])
    hi = min((k for k in ticks if k>=gap),default=ticks[-1])
    weight = (gap-lo)/(hi-lo) if hi!=lo else 0.
    interp = {k:(1-weight)*curve[str(lo)][k]+weight*curve[str(hi)][k] for k in FIELDS}
    blind = {k:mean(v[k] for v in curve.values()) for k in FIELDS}
    return dict(analytic=simulate(model,state,action,gap),interpolation=interp,blind=blind)


def errors(rows,fittings):
    estimates = []
    for r in primary(rows):
        predictions = predict(fittings[r['gap']],r['state'],r['action'],r['gap'])
        for method,est in predictions.items():
            estimates.append(dict(run_no=r['run_no'],state=r['state'],gap=r['gap'],action=r['action'],
                                  method=method,**est,**{'actual_'+k:r['metrics'][k] for k in FIELDS}))
    stats = []
    for method in ('blind','analytic','interpolation'):
        for k in FIELDS:
            diffs = [e[k]-e['actual_'+k] for e in estimates if e['method']==method]
            stats.append(dict(method=method,target=k,n=len(diffs),mae=mean(map(abs,diffs)),
                              rmse=sqrt(mean(x*x for x in diffs)),bias=mean(diffs)))
    return estimates,stats


def choose(fit_model,base,s,gap):
    costs = base['means'][s]
    p = base['choices'][s]
    conditional = min((a for a in ACTIONS if a[0]==p['independent'][0]),key=costs.get)
    forecasts = {a:predict(fit_model,s,a,gap) for a in ACTIONS}
    def best(method,field='total_s'):
        return min(ACTIONS,key=lambda a:forecasts[a][method][field])
    return dict(fixed=p['fixed'],independent=p['independent'],conditional=conditional,
                myopic=p['joint'],blind=best('blind'),analytic=best('analytic'),
                current_only=best('interpolation','current_s'),lookahead=best('interpolation'))


def train(rows,model,folder):
    data = primary(rows)
    expected = {(s,a,t) for s in TARGETS for a in ACTIONS for t in TRAIN}
    if {(r['state'],r['action'],r['gap']) for r in data}!=expected:
        raise ValueError('Incomplete training grid')
    folds = {g:fit([r for r in data if r['gap']!=g]) for g in TRAIN}
    estimates,stats = errors(data,folds)
    full = fit(data)
    decisions = {f'{s}-{gap:02}':choose(full,model,s,gap) for s in TARGETS for gap in TEST}
    frozen = dict(fit=full,choices=decisions,source_id=fingerprint(data))
    report.write_csv(folder/'cv_predictions.csv',estimates)
    report.write_csv(folder/'cv_errors.csv',stats)
    report.write_csv(folder/'choices.csv',[dict(scenario=k,**v) for k,v in decisions.items()])
    save_json(folder/'summary.json',dict(passed=True,folds=len(folds),primary=len(data),
                                        policy_id=fingerprint(frozen),metrics=stats))
    return frozen
