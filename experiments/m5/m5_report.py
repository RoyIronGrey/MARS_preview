"""Pair only complete traces. Noise repeats never enter training or policy scoring."""
from statistics import mean
import math
import tarfile
from m5_design import STAGES, completed, groups, fingerprint, report, save_json, m4
import m5_predict as pred


def pack(root):
    path = root.with_name(root.name+'-summary.tar.gz')
    tmp = path.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as t:
        for folder in [root,*(root/s for s in STAGES)]:
            for f in sorted(folder.glob('*')):
                if f.is_file() and not f.is_symlink() and f.suffix in ('.json','.csv','.jsonl'):
                    t.add(f,arcname=f.relative_to(root),recursive=False)
    tmp.replace(path)
    print('Archive:',path,flush=True)


def percentile95(xs):
    return sorted(xs)[math.ceil(.95*len(xs))-1]


def pairs(valid,model):
    results = []
    for key,group in valid.items():
        control, = [r for r in group if r['control']]
        raw = {r['action']:r for r in group if not r['control']}
        if len(raw)!=4 or len({fingerprint([x['trace'],x['decisions'][1:]]) for x in group})!=1:
            raise ValueError('Unpaired trace or follow-up action')
        p = model['choices'][control['state']]
        i,j = raw[p['independent']],raw[p['joint']]
        dupe = raw[control['action']]
        out = dict(block_id=key,scenario=i['scenario'],rep=i['rep'],state=i['state'],gap=i['gap'],
                   independent=i['action'],myopic=j['action'],duplicate=control['action'])
        for k in ('current_s','future_s','total_s','next_cpu_s','next_queue_s','slot_wait_s','remaining_tokens'):
            out['gain_'+k] = i['metrics'][k]-j['metrics'][k]
            out['noise_'+k] = abs(dupe['metrics'][k]-control['metrics'][k])
        for n,(a,b) in enumerate(zip(i['costs'],j['costs']),1):
            out[f'wave{n}_s'] = a-b
        out['opposite'] = out['gain_current_s']>0>out['gain_total_s']
        results.append(out)
    return results


def effects(rows,expected):
    for scene in dict.fromkeys(r['scenario'] for r in rows):
        g = [r for r in rows if r['scenario']==scene]
        item = dict(scenario=scene,n=len(g),opposite_blocks=sum(r['opposite'] for r in g))
        for k in ('current_s','future_s','total_s'):
            values = [r['gain_'+k] for r in g]
            item[k] = mean(values)
            item['noise95_'+k] = percentile95([r['noise_'+k] for r in g])
            if len(g)>=4:
                item.update({field+'_'+k:v for field,v in m4.interval(values).items()})
        for k in ('next_cpu_s','next_queue_s','slot_wait_s','remaining_tokens'):
            item['gain_'+k] = mean(r['gain_'+k] for r in g)
        if len(g)<4 or len(g)!=expected:
            item['screen'] = 'incomplete_or_pilot'
        elif item['current_s']>0>item['total_s']:
            item['screen'] = ('reversal_above_noise' if item['current_s']>item['noise95_current_s']
                              and -item['total_s']>item['noise95_total_s']
                              and item['low95_s_current_s']>0>item['high95_s_total_s']
                              else 'direction_only')
        else:
            item['screen'] = 'no_reversal'
        yield item


def score(valid,frozen):
    """All selectors replay the same four measured arms. Only oracle may inspect outcomes."""
    scores = []
    for key,g in valid.items():
        scene = g[0]['scenario']
        raw = {r['action']:r for r in g if not r['control']}
        choices = dict(frozen['choices'][scene])
        choices['oracle'] = min(raw,key=lambda a:raw[a]['metrics']['total_s'])
        look = raw[choices['lookahead']]['metrics']['total_s']
        for policy,act in choices.items():
            r = raw[act]
            m = r['metrics']
            latencies = [w['gpu'][k]['done']-w['arrival_s'] for w in r['waves'] for k in 'ABN']
            scores.append(dict(block_id=key,scenario=scene,rep=r['rep'],policy=policy,selected=act,
                               lookahead=choices['lookahead'],unseen=r['gap'] not in pred.TRAIN,
                               current_s=m['current_s'],future_s=m['future_s'],total_s=m['total_s'],
                               gain_s=m['total_s']-look,mean_fg_s=mean(latencies),mean_n_s=m['mean_n_s'],
                               makespan_s=m['makespan_s'],tokens_per_s=m['tokens_per_s'],
                               **{f'latency_{k}':v for k,v in enumerate(latencies)}))
    stats = []
    for scope in ('all','unseen'):
        for name in dict.fromkeys(r['policy'] for r in scores):
            data = [r for r in scores if r['policy']==name and (scope=='all' or r['unseen'])]
            mean_gain = mean(x['gain_s'] for x in data)
            means = {k:mean(x[k] for x in data) for k in (
                'total_s','current_s','future_s','mean_fg_s','mean_n_s','makespan_s','tokens_per_s')}
            rounds = [mean(x['gain_s'] for x in data if x['rep']==rep) for rep in sorted({r['rep'] for r in data})]
            stats.append(dict(scope=scope,policy=name,n=len(data),**means,
                              gain_s=mean_gain,gain_pct=100*mean_gain/means['total_s'],
                              **m4.interval(rounds),different=sum(x['selected']!=x['lookahead'] for x in data),
                              p95_fg_s=percentile95([r[f'latency_{k}'] for r in data for k in range(6)]),
                              p95_n_s=percentile95([r[f'latency_{k}'] for r in data for k in (2,5)])))
    return scores,stats


def summarize(folder,plan,history,model,frozen=None):
    valid = completed(plan,history)
    stage = folder.name
    rows = [x for g in valid.values() for x in g]
    summary = dict(stage=stage,planned=len(plan),accepted=len(rows),passed=len(rows)==len(plan),
                   valid_blocks=len(valid),attempted=len(history),invalid=sum(x['status']=='invalid' for x in history),
                   failed=sum(x['status']=='failed' for x in history))
    report.write_csv(folder/'attempts.csv',[{k:r[k] for k in
        ('block_id','run_no','config','session','attempt','status','reason')} for r in history])
    report.write_csv(folder/'results.csv',[dict(block_id=r['block_id'],run_no=r['run_no'],state=r['state'],
        gap=r['gap'],action=r['action'],control=r['control'],**r['metrics']) for r in rows])
    report.write_csv(folder/'waves.csv',[dict(run_no=r['run_no'],block_id=r['block_id'],config=r['config'],
        wave=k+1,state=w['state'],arrival_s=w['arrival_s'],action=w['decision'],cost_s=r['costs'][k],
        cpu_start_s=w['cpu_start_s'],**{role+'_s':w['gpu'][role]['done']-w['arrival_s'] for role in 'ABN'})
        for r in rows for k,w in enumerate(r['waves'])])
    contrast = pairs(valid,model)
    estimates = list(effects(contrast,max(x['rep'] for x in plan)))
    report.write_csv(folder/'pairs.csv',contrast)
    report.write_csv(folder/'effects.csv',estimates)
    summary.update(above_noise=[x['scenario'] for x in estimates if x['screen']=='reversal_above_noise'],
                   max_lag_s=max((r['metrics']['max_lag_s'] for r in rows),default=None),
                   controls=len(contrast))
    if stage=='c' and summary['passed']:
        paired,stats = score(valid,frozen)
        report.write_csv(folder/'heldout.csv',paired)
        report.write_csv(folder/'policies.csv',stats)
        estimates,errs = pred.errors(rows,{g:frozen['fit'] for g in pred.TEST})
        report.write_csv(folder/'predictions.csv',estimates)
        report.write_csv(folder/'errors.csv',errs)
        summary['policy_id'] = fingerprint(frozen)
        for r in stats:
            if r['scope']=='all':
                print(f"  {r['policy']}: cost - lookahead = {r['gain_s']:+.3f}s, {r['gain_pct']:+.2f}%")
    save_json(folder/'summary.json',summary)
    print(summary,flush=True)
    return rows
