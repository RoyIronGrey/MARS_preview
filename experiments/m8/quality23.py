"""Paired M8-R v2.3 feedback interventions. No execution of generated code here."""
from collections import Counter
import json
import random
import re

import quality8 as q
from quality22 import LOCAL
from runtime8 import digest

VERSION = 'v2.3'


def plan(args):
    # Keep first-turn seeds identical across arms. Rotate the order within each triplet.
    order = random.Random(args.seed).sample(list("ABC"),3)
    rows = []
    for rep in range(args.reps):
        seed = args.seed + rep
        arms = ['D'] if args.arm=='D' else order[rep%3:] + order[:rep%3]
        for arm in arms:
            block = f'issue-{rep}-0'
            rows.append(dict(id=f'{block}-{arm}',block=block,policy='S',label=arm,arm=arm,
                             error='zero',seed=seed,trace=[],indices=[0]))
    return rows


def observe(result):
    """Require agreement between the instrumented local input and v2.2 check verdicts."""
    if result['status'] not in ('pass','fail'):
        return
    try:
        line = result['tail'].strip().splitlines()[-2]
        prefix = 'M8R23_OBS='
        if not line.startswith(prefix):
            raise ValueError
        actual = json.loads(line[len(prefix):])
        if not isinstance(actual,dict) or actual.keys()!=LOCAL.keys():
            raise ValueError
        details = {}
        for key,(_,_,_,expected) in LOCAL.items():
            values = actual[key]
            if not isinstance(values,list) or len(values)>2 or not all(
                    isinstance(v,str) and re.fullmatch(r'[0-9]{1,12}|invalid',v) for v in values):
                raise ValueError
            ok = values == ([] if expected is None else [expected])
            if ok != (key not in result['failed_probes']):
                raise ValueError
            kind = ('ok' if ok else 'missing' if not values else 'duplicate' if len(values)>1
                    else 'unexpected' if expected is None else 'wrong_value')
            details[key] = dict(expected=expected,actual=values,error=kind)
        result['observations'] = details
    except (KeyError,IndexError,ValueError,TypeError):
        result['status'] = 'protocol_error'


def progress(history, edit, result, arm, i, turn, tokens, intervened):
    """One history per candidate. The first accepted edit is not a repeat."""
    ast_id = q.fingerprint(edit)
    previous = history[-1] if history else None
    failures = sorted(result['failed_probes'])
    repeated = any(h['ast']==ast_id for h in history)
    consecutive = bool(previous and previous['ast']==ast_id)
    stalled = bool(consecutive and previous['status']==result['status']=='fail'
                   and previous['failures']==failures)
    # "Progress" is an observable local proxy. Never treat a new AST alone as success.
    improved = (result['status']=='pass' or
                bool(previous and previous['status']==result['status']=='fail'
                     and set(failures)<set(previous['failures'])))
    event = dict(candidate=i,turn=turn,ast=ast_id,tokens=tokens,repeat=repeated,
                 consecutive=consecutive,stalled=stalled,intervened=intervened,
                 status=result['status'],failures=failures,improved=improved,
                 observations=result.get('observations',{}))
    history.append(event)
    return arm=='C' and stalled


def feedback(arm, edit, result, intervene, history=()):
    msg = q.feedback(edit,result,local_only=True)
    if arm=='A' or not result.get('observations'):
        return msg
    msg += '\nObserved local Content-Length headers (empty list means absent):'
    for key,(verb,body,header,_) in LOCAL.items():
        d = result['observations'][key]
        msg += (f"\n{verb} body={body!r} supplied={header!r}: expected={d['expected']!r}, "
                f"actual={d['actual']!r}, result={d['error']}.")
        if len(history)>=2 and d['error']!='ok':
            prior = history[-2]['observations'].get(key)
            if prior and prior['error']==d['error']:
                msg += f" Same failure on the preceding attempt, actual={prior['actual']!r}."
    if intervene:
        msg += ('\nThe last two patches had identical Python syntax trees and failed the same '
                'local checks. Do not repeat that approach. Start again from the original '
                'method. Trace the first assignment or deletion that breaks a failing input. '
                'Try a different minimal change to that control flow. Mentally recheck the '
                'passing inputs. Return only the requested JSON.')
    return msg


def metrics(row, stats):
    steps = row['issues'][0]['progress']
    calls = row['issues'][0]['parse_log']
    counts = Counter(s['ast'] for s in steps)
    gen = [e for e in row['events'] if e['role']=='generate']
    gpu = [e for e in row['events'] if e['kind']=='gpu']
    by_key = {e['id'].split('-gen')[-1]:e for e in gen}
    for s in steps:
        e = by_key[f"{s['candidate']}-{s['turn']}"]
        s['slot_s'] = e['end']-e['start']
    total = stats['generation_tokens']
    stats.update(arm=row['spec']['arm'],seed=row['spec']['seed'],
        attempts_ast=len(counts),repeat_count=sum(s['repeat'] for s in steps),
        repeated_tokens=sum(s['tokens'] for s in steps if s['repeat']),
        progress_tokens=sum(s['tokens'] for s in steps if s['improved']),
        repeated_slot_s=sum(s['slot_s'] for s in steps if s['repeat']),
        gpu_slot_s=sum(e['end']-e['start'] for e in gpu),
        gpu_input_tokens=sum(e['result']['input_tokens'] for e in gpu),
        gpu_output_tokens=sum(e['result']['output_tokens'] for e in gpu),
        stalls=sum(s['stalled'] for s in steps),
        interventions=sum(e['intervention'] and not e['format_retry'] for e in calls.values()),
        intervention_parsed=sum(s['intervened'] for s in steps),
        changed_after_intervention=sum(s['intervened'] and not s['consecutive'] for s in steps),
        passed_after_intervention=sum(s['intervened'] and s['status']=='pass' for s in steps))
    for name in ('repeated','progress'):
        stats[name+'_fraction'] = stats[name+'_tokens']/total if total else None
    row['work'] = digest([row['work'],[(s['candidate'],s['turn'],s['ast'],s['observations'])
                                      for s in sorted(steps,key=lambda s:(s['candidate'],s['turn']))]])


def check_alt(root, model, plan, stage):
    from report8 import history
    base = root/'profile.json'
    if not base.is_file():
        raise ValueError('Run the ABC experiment under this --root before D')
    first = json.loads(base.read_text(encoding='utf8'))
    if first.get('quality')!=VERSION or str(model.resolve())==first['model']['path']:
        raise ValueError('D requires a different local checkpoint from the ABC model')
    if stage=='r1':
        seeds = {r['spec']['seed'] for r in history(root/'r1')
                 if r['status']=='ok' and r['spec']['arm']=='B'}
        if seeds!={s['seed'] for s in plan}:
            raise ValueError('Use the same --seed and --reps as the completed B arm')


def check_design(root, identity):
    def design(x):
        return dict({k:v for k,v in x.items() if k not in ('engine','model')},
                    engine={k:v for k,v in x['engine'].items() if k!='model'})
    baseline = json.loads((root/'profile.json').read_text(encoding='utf8'))
    if digest(design(baseline))!=digest(design(identity)):
        raise ValueError('D must match ABC budget, hardware, code and tests including --gpu-fraction')


def compare(root):
    """Matched quality contrasts. Include every finished quality failure in costs."""
    from report8 import history, table
    data = {}
    for folder in ('r1','r1-d'):
        for r in history(root/folder):
            if r['status']=='ok':
                m = r['metrics']
                data[m['arm'],m['seed']] = (m,r['monitor_ok'])
    totals = []
    for arm in 'ABCD':
        rows = [v[0] for (a,_),v in data.items() if a==arm]
        if not rows:
            continue
        def total(field):
            return sum(x[field] for x in rows)
        successes = total('complete')
        tokens = total('generation_tokens')
        item = dict(arm=arm,trials=len(rows),successes=successes,success_rate=successes/len(rows),
                    mean_s=total('mean_s')/len(rows),successes_per_s=successes/total('mean_s'),
                    repeated_fraction=total('repeated_tokens')/tokens if tokens else None,
                    progress_fraction=total('progress_tokens')/tokens if tokens else None,
                    monitored=sum(ok for (a,_),(_,ok) in data.items() if a==arm))
        for field in ('mean_s','gpu_slot_s','reserved_core_s','gpu_output_tokens'):
            name = 'wall_s' if field=='mean_s' else field
            item[name+'_per_success'] = total(field)/successes if successes else None
        for field in ('stalls','interventions','intervention_parsed','changed_after_intervention','passed_after_intervention',
                      'gpu_input_tokens','gpu_output_tokens','gpu_slot_s','repeated_slot_s','reserved_core_s',
                      'local_passed','newly_rejected','generation_tokens','repeated_tokens','progress_tokens'):
            item[field] = total(field)
        totals.append(item)
    diffs = []
    for seed in sorted({seed for _,seed in data}):
        for a,b in (('A','B'),('B','C'),('A','C'),('B','D')):
            if (a,seed) not in data or (b,seed) not in data:
                continue
            (x,mx),(y,my) = data[a,seed],data[b,seed]
            pair = dict(seed=seed,baseline=a,treatment=b,monitor_ok=mx and my,
                        same_first_prompts=x['first_prompts']==y['first_prompts'],
                        same_first_outputs=x['first_outputs']==y['first_outputs'],
                        baseline_ok=x['complete'],treatment_ok=y['complete'])
            for k in ('mean_s','gpu_slot_s','reserved_core_s','gpu_input_tokens','gpu_output_tokens',
                      'generation_tokens','repeated_fraction',
                      'progress_fraction','local_passed','newly_rejected'):
                pair['delta_'+k] = y[k]-x[k] if None not in (x[k],y[k]) else None
            diffs.append(pair)
    table(root/'arms.csv',totals)
    table(root/'contrasts.csv',diffs)
