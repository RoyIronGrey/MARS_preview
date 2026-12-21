"""Matched-seed summaries. Count unsuccessful repairs; do not pair missing arms."""
from statistics import mean
from workflow9 import TOKEN_CAP
import report8 as out


def completed(folder):
    return {r['spec']['id']:r for r in out.history(folder) if r['status']=='ok'}


def summarize(folder, plan):
    attempts = out.history(folder)
    done = {r['spec']['id']:r for r in attempts if r['status']=='ok'}
    results, candidates, arms, contrasts, interactions = [], [], [], [], []
    pairs = {}
    for spec in plan:
        r = done.get(spec['id'])
        if not r:
            continue
        key = dict(seed=spec['seed'], arm=spec['arm'], attempt=r['attempt'])
        item = dict(**key, **r['metrics'], monitor_ok=r['monitor_ok'])
        results.append(item)
        for c in r['candidates']:
            candidates.append(dict(**key, **{k:v for k,v in c.items() if k!='history'},
                                   ast_path='|'.join(h.get('ast','invalid') for h in c['history'])))
        pairs.setdefault(spec['seed'], {})[spec['arm']] = r
    for a in 'ABCD':
        xs = [x for x in results if x['arm']==a]
        if not xs:
            continue
        def total(k):
            return sum(x[k] for x in xs)
        successes = total('within_budget')
        rejected = total('rejected')
        times = [x['first_failure_s'] for x in xs if x['first_failure_s'] is not None]
        summary = dict(arm=a,trials=len(xs),valid=total('valid'),monitored=total('monitor_ok'),
                       successes=total('success'),within_budget=successes,
                       budget_rate=successes/len(xs),mean_s=total('mean_s')/len(xs),
                       feedback_trials=len(times),first_failure_s=mean(times) if times else None,
                       qualified_rescue_rate=total('rescued')/rejected if rejected else None)
        for k in ('initial_local','rejected','repair_attempts','revisions','rescued','repaired_success',
                  'repairs_before_freeze','early_checks','rechecks','test_errors',
                  'input_tokens','output_tokens','reserved_core_s','gpu_slot_s','repair_slot_s'):
            summary[k]=total(k)
        for k in ('mean_s','gpu_slot_s','reserved_core_s','output_tokens'):
            summary[('wall_s' if k=='mean_s' else k)+'_per_budget_success']=total(k)/successes if successes else None
        arms.append(summary)
    fields = ('mean_s','last_freeze_s','first_failure_s','late_branch_s','rejection_lead_s','within_budget','success',
              'output_tokens','gpu_slot_s','reserved_core_s','rescued')
    for seed, block in pairs.items():
        for a,b in ('AB','AC','BD','CD','AD'):
            if a not in block or b not in block:
                continue
            r,s = block[a],block[b]
            x,y = r['metrics'],s['metrics']
            valid = x['valid'] and y['valid']
            same_work = r['work']==s['work'] and r['final']==s['final'] and r['initial']==s['initial']
            monitored = r['monitor_ok'] and s['monitor_ok']
            result = dict(seed=seed,baseline=a,treatment=b,valid=valid,monitor_ok=monitored,
                          same_initial=r['initial']==s['initial'],same_work=same_work,
                          same_final=r['final']==s['final'],
                          strict_time_pair=valid and monitored and same_work)
            for k in fields:
                result['delta_'+k]=y[k]-x[k] if None not in (x[k],y[k]) else None
            for u,v in zip(r['candidates'],s['candidates']):
                result[f"delta_freeze_{u['index']}_s"]=v['freeze_s']-u['freeze_s']
            contrasts.append(result)
        if len(block)==4:
            ms = [block[a]['metrics'] for a in 'ABCD']
            item = dict(seed=seed,valid=all(m['valid'] for m in ms),
                        monitor_ok=all(r['monitor_ok'] for r in block.values()),
                        same_initial=len({r['initial'] for r in block.values()})==1)
            for k in fields:
                a,b,c,d = (m[k] for m in ms)
                item['interaction_'+k]=(d-c)-(b-a) if None not in (a,b,c,d) else None
            interactions.append(item)
    for name, rows in [('results',results),('candidates',candidates),('arms',arms),
                       ('contrasts',contrasts),('interactions',interactions)]:
        out.table(folder/(name+'.csv'),rows)
    full = len(results)==len(plan)
    info = dict(stage=folder.name,planned=len(plan),attempts=len(attempts),accepted=len(results),
                failed_attempts=sum(r['status']!='ok' for r in attempts),
                collection_complete=full,valid=sum(x['valid'] for x in results),
                successes=sum(x['success'] for x in results),
                within_budget=sum(x['within_budget'] for x in results),
                deadline_s=plan[0]['deadline_s'],output_token_cap=TOKEN_CAP,
                monitored=sum(x['monitor_ok'] for x in results))
    if folder.name=='pilot':
        info['pilot_ready']=full and all(x['valid'] and x['checks']==16 and x['monitor_ok'] for x in results)
    out.save(folder/'summary.json',info)
    print(info,flush=True)
    return info
