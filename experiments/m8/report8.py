"""Matched-block summaries. Failed and mismatched runs remain available for audit."""
from collections import defaultdict
import csv
import json
import random
from statistics import mean
import tarfile
from time import perf_counter

from runtime8 import digest, pct
from policy import ACTIONS,decide


def save(path,obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf8')
    tmp.replace(path)


def table(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def pack(root):
    path = root.with_name(root.name+'-summary.tar.gz')
    tmp = path.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as archive:
        for p in sorted(root.rglob('*')):
            if 'private' in p.relative_to(root).parts or p.is_symlink():
                continue
            if p.is_file() and p.suffix in ('.json','.csv'):
                archive.add(p,arcname=p.relative_to(root),recursive=False)
    tmp.replace(path)
    print('Archive:',path,flush=True)


def history(folder):
    return [json.loads(p.read_text(encoding='utf8')) for p in sorted((folder/'attempts').glob('*.json'))]


def paired(pairs):
    rng = random.Random(481)
    def delta(data):
        return 100*(1-sum(b for a,b in data)/sum(a for a,b in data))
    boot = [delta(rng.choices(pairs,k=len(pairs))) for _ in range(1000)] if len(pairs)>1 else []
    return dict(blocks=len(pairs),gain_pct=delta(pairs),worse=sum(b>a for a,b in pairs),
                worst_pct=min(delta([p]) for p in pairs),
                lo_pct=pct(boot,.025),hi_pct=pct(boot,.975))


def summarize(folder,plan,ref=None):
    rows = history(folder)
    latest = {r['spec']['id']:r for r in rows if r['status']=='ok'}
    experiment = any('arm' in s for s in plan)
    contrast = experiment and folder.name in ('r1','r1-d')
    grouped = defaultdict(list)
    for item in plan:
        grouped[item['block']].append(item)
    results,excluded = [],[]
    matched = defaultdict(lambda:defaultdict(list))
    for block,items in grouped.items():
        if not all(i['id'] in latest for i in items):
            excluded.append((block,'incomplete'))
            if not contrast:
                continue
        group = [latest[i['id']] for i in items if i['id'] in latest]
        for r in group:
            results.append(dict(block=block,policy=r['spec']['label'],monitor_ok=r['monitor_ok'],
                                **r['metrics']))
            if experiment:
                results[-1].update(attempt=r['attempt'],policy=r['spec']['policy'])
        if contrast:
            # R1 varies feedback by design. An unsuccessful repair is a measured outcome.
            continue
        if any(not r['metrics'].get('complete',True) for r in group):
            if group[0]['metrics'].get('quality') in ('v2.2','v2.3'):
                reasons = []
                for r in group:
                    m = r['metrics']
                    if not m['complete']:
                        flags = [k for k in ('timeouts','test_errors','changed_tests','changed_final',
                                             'changed_suites') if m.get(k)]
                        reasons.append('/'.join([r['spec']['label'],r['issues'][0]['decision'],*flags]))
                excluded.append((block,', '.join(reasons)))
                continue
            no_patch = any(r['metrics'].get('quality') in ('v2','v2.2') and not r['metrics']['valid'] for r in group)
            excluded.append((block,'no valid patch; inspect parsing.csv' if no_patch else
                             'invalid candidate, timeout or no verified vote'))
            continue
        if len({digest(r['work']) for r in group})!=1:
            excluded.append((block,'different work or outcomes'))
            continue
        values = {r['spec']['label']:r['metrics']['mean_s'] for r in group}
        refs = [ref] if ref else [k for k in ('S','E','I','K','gap','A_now','look-zero','risk-zero') if k in values]
        for base in refs:
            for label,value in values.items():
                if label!=base and base in values:
                    for view in (['all','nvml'] if all(r['monitor_ok'] for r in group) else ['all']):
                        # Cluster repeated measurements of the same issue set or identical trace.
                        cluster = digest(items[0]['indices'] or items[0]['trace'])
                        matched[base,label,view][cluster].append((values[base],value))
    info = dict(planned=len(plan),accepted=len(latest),attempts=len(rows),
                failed=sum(r['status']=='failed' for r in rows),excluded=excluded,
                passed=len(latest)==len(plan) and not excluded)
    versions = {r['metrics'].get('quality') for r in latest.values()}
    if versions & {'v2','v2.2','v2.3'}:
        quality = []
        parsing = []
        probes = []
        steps = []
        for r in latest.values():
            tag = {k:r['spec'][k] for k in ('arm','seed') if k in r['spec']}
            if r['metrics'].get('quality') in ('v2.2','v2.3'):
                for event in r['events']:
                    if event['kind']=='cpu':
                        res = event['result']
                        probes.append(dict(attempt=r['attempt'],policy=r['spec']['policy'],
                            event=event['id'],role=event['role'],status=res['status'],
                            probes='|'.join(res['probes']),failed='|'.join(res['failed_probes']),
                            duration_s=event['end']-event['start'],wait_s=event['wait'],**tag))
            for issue in r['issues']:
                for step in issue.get('progress',[]):
                    steps.append(dict(attempt=r['attempt'],policy=r['spec']['policy'],**tag,
                        **dict(step,observations=json.dumps(step['observations'],sort_keys=True))))
                for key,entry in sorted(issue.get('parse_log',{}).items()):
                    candidate,turn = key.split('-')
                    parsing.append(dict(attempt=r['attempt'],policy=r['spec']['policy'],id=issue['id'],
                                        candidate=candidate,turn=turn,**tag,**entry))
                quality.append(dict(attempt=r['attempt'],policy=r['spec']['policy'],
                                    complete=r['metrics']['complete'],
                                    **{k:issue[k] for k in ('id','valid','unique_patches','useful_tests',
                                        'checks','distinguishing_tests','qualified_candidates','votes',
                                        'chosen','decision','fallback')}))
                quality[-1].update(tag)
                if r['metrics'].get('quality') in ('v2.2','v2.3'):
                    quality[-1].update({k:issue[k] for k in ('selected','regression','local_passed',
                        'newly_rejected','newly_rejected_ids','cross_rejections')})
        table(folder/'quality.csv',quality)
        table(folder/'parsing.csv',parsing)
        if experiment:
            table(folder/'progress.csv',steps)
        if versions & {'v2.2','v2.3'}:
            table(folder/'probes.csv',probes)
            info.update(regression_passed=sum(x['regression']=='pass' for x in quality),
                        newly_rejected=sum(x['newly_rejected'] for x in quality))
        info.update(quality=max(versions),complete=sum(x['complete'] for x in quality),
                    no_valid_patch=sum(x['decision']=='no_valid_patch' for x in quality),
                    zero_votes=sum(x['decision']=='zero_votes' for x in quality))
    if contrast:
        info.update(collection_complete=info['passed'],
                    ready_for_r2=[dict(arm=x['arm'],seed=x['seed']) for x in results if x['complete']])
        info['passed'] = info['collection_complete'] and len(info['ready_for_r2'])==len(plan)
    if folder.name=='train' and info['passed']:
        info['fixed'] = min(ACTIONS,key=lambda k:mean(r['mean_s'] for r in results if r['policy']==k))
    table(folder/'results.csv',results)
    table(folder/'paired.csv',[dict(reference=a,policy=b,view=v,**paired(
          [(mean(x for x,y in g),mean(y for x,y in g)) for g in clusters.values()]))
          for (a,b,v),clusters in matched.items()])
    save(folder/'summary.json',info)
    print(info,flush=True)
    return info


def benchmark(source,out,iterations):
    rows = history(source)
    states = [d['state'] for r in rows if r['status']=='ok' and r['spec']['policy']=='risk'
              for d in r['decisions']]
    if not states:
        raise ValueError('Run pilot or a with risk first')
    results = []
    for depth in (1,2,4):
        for actions in (2,4):
            for samples in (1,4,16):
                times,sim,choices = [],[],[]
                for _ in range(iterations):
                    for s in states:
                        t = perf_counter()
                        a,detail = decide(s,'risk',depth=depth,samples=samples,actions=actions)
                        times.append((perf_counter()-t)*1000)
                        sim.append(detail['simulate_ms'])
                        choices.append(a)
                results.append(dict(depth=depth,actions=actions,samples=samples,count=len(times),
                                    p50_ms=pct(times,.5),p95_ms=pct(times,.95),p99_ms=pct(times,.99),
                                    simulate_p95_ms=pct(sim,.95),choices=digest(choices)))
    out.mkdir(parents=True,exist_ok=True)
    table(out/'overhead.csv',results)
    save(out/'summary.json',dict(states=len(states),iterations=iterations,source=source.name,
                                   fingerprint=digest(states)))
