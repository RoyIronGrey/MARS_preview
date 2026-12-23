"""Report live trials, not just the winners. Match work before attributing speedup."""
from collections import defaultdict
from statistics import mean
import report8 as out
from runtime8 import pct


def completed(folder):
    return {r['spec']['id']:r for r in out.history(folder) if r['status']=='ok'}


FIELDS=('makespan_s','mean_s','p95_s','goodput','within_budget','success','rescued','repaired_success',
        'gpu_slot_s','reserved_core_s','output_tokens','cpu_wait_s','gpu_wait_s')


def summarize(folder,plan):
    history=out.history(folder)
    done={r['spec']['id']:r for r in history if r['status']=='ok'}
    blocks=defaultdict(dict)
    results,jobs,candidates,arms,pairs,interactions=[],[],[],[],[],[]
    for spec in plan:
        r=done.get(spec['id'])
        if r is None:
            continue
        if spec!=r['spec']:
            raise ValueError('Plan mismatch')
        blocks[spec['block']][spec['arm']]=r
        key=dict(block=spec['block'],arm=spec['arm'],attempt=r['attempt'],monitored=r['monitor_ok'],
                 diagnostic=r.get('diagnostic',False))
        results.append(dict(**key,**r['metrics']))
        for i,j in enumerate(r['jobs']):
            info=dict(**key,index=i,case=j['spec']['case'],seed=j['spec']['seed'])
            jobs.append(dict(**info,**j['metrics']))
            for c in j['candidates']:
                candidates.append(dict(**info,candidate=c['index'],
                    **{k:v for k,v in c.items() if k not in ('history','index')},
                    ast_path=[h.get('ast','invalid') for h in c['history']]))
    for arm in sorted({r['arm'] for r in results}):
        rows=[r for r in results if r['arm']==arm]
        xs=[x for x in jobs if x['arm']==arm]
        total=sum(r['makespan_s'] for r in rows)
        ok=[x['elapsed_s'] for x in xs if x['success']]
        hits=sum(r['within_budget'] for r in rows)
        item=dict(arm=arm,trials=len(rows),workflows=len(xs),valid_trials=sum(r['valid'] for r in rows),
                  monitored=sum(r['monitored'] for r in rows),successes=len(ok),within_budget=hits,
                  goodput=hits/total,success_rate=len(ok)/len(xs),mean_s=mean(x['elapsed_s'] for x in xs),
                  success_mean_s=mean(ok) if ok else None,p95_s=pct([x['elapsed_s'] for x in xs],.95),
                  mean_span_s=total/len(rows))
        for k in ('repair_attempts','revisions','repaired_success','trigger_fixed','regressed','promoted',
                  'rescued','gpu_slot_s','reserved_core_s','output_tokens','cpu_overrides','gpu_overrides',
                  'test_errors','cpu_wait_s','gpu_wait_s'):
            item[k]=sum(r[k] for r in rows)
        for k in ('gpu_slot_s','reserved_core_s','output_tokens'):
            item[k+'_per_success']=item[k]/len(ok) if ok else None
        arms.append(item)
    for block,g in blocks.items():
        for a,b in ('LO','OG','LG','BF','CF','FP','FQ','FJ','PJ','QJ'):
            if a not in g or b not in g:
                continue
            r,s=g[a],g[b]
            matched=all(r[k]==s[k] for k in ('initial','final','work'))
            valid=all(t['metrics']['valid'] and t['monitor_ok'] for t in (r,s))
            result=dict(block=block,baseline=a,treatment=b,valid=valid,same_initial=r['initial']==s['initial'],
                        same_work=matched,strict_time_pair=valid and matched)
            for k in FIELDS:
                result['delta_'+k]=s['metrics'][k]-r['metrics'][k]
            pairs.append(result)
        if all(a in g for a in 'FPQJ'):
            group=[g[a] for a in 'FPQJ']
            strict=(all(r['metrics']['valid'] and r['monitor_ok'] for r in group) and
                    all(len({r[k] for r in group})==1 for k in ('initial','final','work')))
            item=dict(block=block,strict_time_block=strict)
            for k in FIELDS:
                f,p,q,j=[r['metrics'][k] for r in group]
                item['interaction_'+k]=(j-p)-(q-f)
            interactions.append(item)
    by_case=[]
    for case,arm in sorted({(x['case'],x['arm']) for x in jobs}):
        xs=[x for x in jobs if x['case']==case and x['arm']==arm]
        item=dict(case=case,arm=arm,workflows=len(xs),mean_s=mean(x['elapsed_s'] for x in xs))
        for field in ('valid','monitored','success','within_budget','rejected','repair_attempts',
                      'trigger_fixed','regressed','rescued','repaired_success','gpu_slot_s','reserved_core_s'):
            item[field]=sum(x[field] for x in xs)
        by_case.append(item)
    for name,rows in [('results',results),('workflows',jobs),('candidates',candidates),('by_case',by_case),
                      ('arms',arms),('contrasts',pairs),('interactions',interactions)]:
        out.table(folder/(name+'.csv'),rows)
    complete=len(results)==len(plan)
    clean=complete and all(r['valid'] and r['monitored'] and r['checks']==16*r['workflows'] for r in results)
    rescued=sum(x['repaired_success'] for x in jobs if x['arm']=='G' and x['valid'] and x['monitored'])
    summary=dict(stage=folder.name,planned=len(plan),accepted=len(results),attempts=len(history),
                 failed_attempts=sum(r['status']!='ok' for r in history),collection_complete=complete,
                 valid=sum(r['valid'] for r in results),monitored=sum(r['monitored'] for r in results),
                 diagnostic=any(r['diagnostic'] for r in results),
                 workflows=len(jobs),successes=sum(j['success'] for j in jobs),
                 within_budget=sum(j['within_budget'] for j in jobs),clean=clean,
                 strict_pairs=sum(r['strict_time_pair'] for r in pairs),
                 strict_blocks=sum(r['strict_time_block'] for r in interactions))
    if folder.name=='a':
        summary.update(guard_repaired_successes=rescued,ready_for_b=clean and rescued>0)
    out.save(folder/'summary.json',summary)
    print(summary,flush=True)
    return summary
