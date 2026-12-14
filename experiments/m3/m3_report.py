"""Use only complete same-attempt groups. Keep every abandoned attempt on disk."""
from collections import defaultdict
import json
import math
from statistics import mean
import tarfile

from m3_design import CELLS, report, save_json


def groups(rows):
    result = defaultdict(list)
    for r in rows:
        result[r['block_id']].append(r)
    return result


def completed(plan, history):
    """An interruption after row 1 never permits mixing new and old actions."""
    result = {}
    attempts = {}
    for r in history:
        key = r['block_id']
        if attempts.get(key)!=r['attempt']:
            result[key] = []
            attempts[key] = r['attempt']
        result[key].append(r)
    return {key:result[key] for key,items in groups(plan).items()
            if [(x['run_no'],x['config'],x['scenario']) for x in result.get(key,[])] ==
               [(x['run_no'],x['config'],x['scenario']) for x in items]
            and all(x['status']=='ok' for x in result[key])}


def contrast(block):
    m = {(x['action'],x['gate']):x['metrics'] for x in block}
    if len(m)!=4:
        raise ValueError('Missing action')
    out = dict(scenario=block[0]['scenario'],block_id=block[0]['block_id'])
    for (a,g),metrics in m.items():
        out[f'j_{a}_{g}'] = metrics['j_s']
    for k in ('j_s','ab_s','n_s','bg_s','makespan_s'):
        vals = {g:m['A',g][k]-m['B',g][k] for g in ('now','delay')}
        for label,value in dict(vals,interaction=vals['now']-vals['delay']).items():
            out[f'{k}_{label}'] = value
    for a in 'AB':
        for k in ('admit_s','n_submit_s','n_scheduled_s'):
            out[f'{a}_{k}_shift'] = m[a,'delay'][k]-m[a,'now'][k]
    return out


def effects(blocks,noise,delay):
    results = []
    for scene in CELLS:
        g = [r for r in blocks if r['scenario']==scene]
        if not g:
            continue
        row = dict(scenario=scene,n=len(g),noise95_s=noise.get(scene),delay_s=delay)
        for k in g[0]:
            if k not in ('block_id','scenario'):
                xs = [x[k] for x in g]
                row[k] = mean(xs)
                row[k+'_low95'],row[k+'_high95'] = report.interval(xs)
        row['opposite_sign'] = row['j_s_now']*row['j_s_delay']<0
        row['release_separated'] = all(row[f'{a}_{k}_shift']>0 for a in 'AB'
                                       for k in ('admit_s','n_submit_s'))
        # A small but positive mean shift may still be dominated by dispatch jitter.
        row['shift_resolved'] = len(g)==8 and all(
            row[f'{a}_{k}_shift_low95']>0 for a in 'AB' for k in ('admit_s','n_submit_s'))
        if len(g)<8 or scene not in noise:
            row['result'] = 'incomplete_or_pilot'
        elif not row['shift_resolved']:
            row['result'] = 'unresolved_release'
        elif min(abs(row['j_s_now']),abs(row['j_s_delay']))<=noise[scene]:
            row['result'] = 'within_noise'
        elif row['opposite_sign']:
            row['result'] = 'reversal'
        else:
            row['result'] = 'same_direction'
        results.append(row)
    return results


def summarize(out, plan, history, delay, noise):
    valid = completed(plan,history)
    rows = []
    blocks = []
    for block in valid.values():
        rows.extend(block)
        if out.name=='noise':
            x,y = block
            blocks.append(dict(block_id=x['block_id'],scenario=x['scenario'],config=x['config'],
                               abs_j_diff_s=abs(x['metrics']['j_s']-y['metrics']['j_s'])))
        else:
            blocks.append(contrast(block))
    passed = len(rows)==len(plan)
    summary = dict(stage=out.name,passed=passed,planned=len(plan),accepted=len(rows),
                   valid_blocks=len(valid),attempted_trials=len(history),
                   invalid=sum(x['status']=='invalid' for x in history),
                   failed=sum(x['status']=='failed' for x in history))
    if out.name=='noise':
        if passed:
            def q95(scene):
                xs = sorted(x['abs_j_diff_s'] for x in blocks if x['scenario']==scene)
                return xs[math.ceil(len(xs)*.95)-1]
            summary['noise95_s'] = {s:q95(s) for s in dict.fromkeys(p['scenario'] for p in plan)}
    else:
        estimates = effects(blocks,noise,delay)
        summary['results'] = {r['scenario']:r['result'] for r in estimates}
        summary['target_delay_s'] = delay
        summary['release_separated'] = {r['scenario']:r['release_separated'] for r in estimates}
        report.write_csv(out/'effects.csv',estimates)
        for r in estimates:
            print(f"{r['scenario']} blocks={r['n']} "
                  f"N submit shifts A/B={r['A_n_submit_s_shift']:+.6f}/"
                  f"{r['B_n_submit_s_shift']:+.6f}s "
                  f"D(now)={r['j_s_now']:+.4f}s D(delay)={r['j_s_delay']:+.4f}s "
                  f"I={r['j_s_interaction']:+.4f}s {r['result']}",flush=True)
    flat = []
    for r in rows:
        item = {k:v for k,v in r.items() if not isinstance(v,(list,dict))}
        item.update(r['metrics'])
        for role,req in r['gpu'].items():
            item.update({role+'_'+k:v for k,v in req.items()})
        flat.append(item)
    report.write_csv(out/'results.csv',flat)
    report.write_csv(out/'blocks.csv',blocks)
    report.write_csv(out/'attempts.csv',[{k:r[k] for k in (
        'block_id','run_no','scenario','attempt','config','status','reason')} for r in history])
    save_json(out/'summary.json',summary)
    print(summary,flush=True)
    return summary


def pack(root):
    path = root.with_name(root.name+'-summary.tar.gz')
    temp = path.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as t:
        for folder in [root,*(root/k for k in ('pilot','noise','full'))]:
            for p in sorted(folder.glob('*')):
                if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.csv','.jsonl'):
                    t.add(p,arcname=p.relative_to(root),recursive=False)
    temp.replace(path)
    print('Archive:',path,flush=True)


def load_history(path):
    if not path.exists():
        return []
    # Power loss may leave an incomplete last line. Preserve it separately.
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        good,_,tail = raw.rpartition(b'\n')
        path.with_name('partial-'+str(len(raw))+'.json').write_bytes(tail)
        raw = good+b'\n' if good else b''
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.replace(path)
    return [json.loads(line) for line in raw.splitlines()]
