"""Pair A minus B, retain invalid pressure manipulations and historical attempts."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
import tarfile

from protocol import CELLS


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def latest(history):
    sessions = {r['block_id']:r['session'] for r in history}
    return {r['run_no']:r for r in history if r['session']==sessions[r['block_id']]}


def interval(values):
    if len(values)<5:
        return None,None
    rng = random.Random(20261213)
    n = len(values)
    estimates = sorted(sum(rng.choices(values,k=n))/n for _ in range(5000))
    return estimates[124],estimates[4874]


def pair_rows(rows):
    blocks = defaultdict(dict)
    for r in rows:
        if r['stage'] in ('M2','check') and r['status'] in ('ok','invalid'):
            blocks[r['block_id']][r['action']] = r
    pairs = []
    for block,g in blocks.items():
        if set(g)!=set('AB'):
            continue
        x,y = g['A'],g['B']
        if x['session']!=y['session'] or x['scenario']!=y['scenario']:
            raise ValueError('Mixed block')
        errors = [r['reason'] for r in (x,y) if r['status']!='ok']
        for key in 'AB':
            if x['tools'][key]['sha']!=y['tools'][key]['sha']:
                errors.append('changed_inputs')
            if x['gpu'] and x['gpu'][key]['prompt_hash']!=y['gpu'][key]['prompt_hash']:
                errors.append('changed_prompt')
        a,b = x['metrics'],y['metrics']
        diffs = {'d_'+k:a[k]-b[k] for k in a if k in b}
        pairs.append(dict(block_id=block, scenario=x['scenario'], valid=not errors,
                          reason='|'.join(errors), **diffs))
    return pairs


def summarize(pairs):
    result = []
    for name in CELLS:
        cell = [p for p in pairs if p['scenario']==name]
        if not cell:
            continue
        valid = [p for p in cell if p['valid']]
        for k in ('d_tools_sum_s','d_join_s','d_ready_sum_s','d_start_sum_s',
                  'd_finish_sum_s','d_makespan_s','d_bg_latency_sum_s'):
            all_values = [p[k] for p in cell if k in p]
            if not all_values:
                continue
            v = [p[k] for p in valid if k in p]
            lo,hi = interval(v)
            result.append(dict(scenario=name, metric=k, pairs=len(cell), valid=len(v),
                               all_mean=mean(all_values), valid_mean=mean(v) if v else None,
                               valid_median=median(v) if v else None, low95=lo, high95=hi,
                               a_faster=sum(x<0 for x in v), b_faster=sum(x>0 for x in v)))
    return result


def plot(out, effects):
    """A single symmetric scale across all four cells. Positive favors B."""
    metrics = [('d_tools_sum_s','Tools'), ('d_ready_sum_s','Ready'),
               ('d_start_sum_s','Scheduled'), ('d_finish_sum_s','Finished')]
    data = {(r['scenario'],r['metric']):r for r in effects if r['valid']}
    if not data:
        return
    bound = max(.01, *(abs(r[k]) for (cell,m),r in data.items()
                       if m in dict(metrics) for k in ('valid_mean','low95','high95')
                       if r[k] is not None))
    def x(value):
        return 545 + 210*value/bound
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 660" '
             'font-family="Arial,sans-serif" font-size="15" fill="#193545">',
             '<rect width="1020" height="660" fill="white"/>',
             '<text x="25" y="32" font-size="21">M2   /   Paired differences in seconds (A minus B)</text>',
             '<text x="25" y="61">Valid pairs only. Mean and 95% bootstrap interval when n &gt;= 5.</text>',
             '<text x="310" y="94">A faster</text><text x="710" y="94">B faster</text>',
             '<text x="538" y="94">0</text><path d="M545 103v540" stroke="#8396a9"/>']
    for i,cell in enumerate(CELLS):
        top = 125+i*135
        lines.append(f'<text x="25" y="{top}" font-weight="bold">{cell}</text>')
        for j,(key,name) in enumerate(metrics):
            r = data.get((cell,key))
            y = top+28*j
            if r is None:
                continue
            v = r['valid_mean']
            color = '#08746a' if v<0 else '#b04e25'
            lines.append(f'<text x="166" y="{y}">{name}</text>')
            if r['low95'] is not None:
                lines.append(f'<path d="M{x(r["low95"])} {y-5}H{x(r["high95"])}" '
                             f'stroke="{color}" stroke-width="3"/>')
            lines.append(f'<circle cx="{x(v)}" cy="{y-5}" r="5" fill="{color}"/>')
            lines.append(f'<text x="795" y="{y}">{v:+.4f} s  ({r["valid"]}/{r["pairs"]})</text>')
    (out/'effects.svg').write_text('\n'.join(lines+['</svg>']),encoding='utf8')


def analyze(out):
    with (out/'schedule.csv').open(encoding='utf8') as f:
        plan = list(csv.DictReader(f))
    history = list(map(json.loads,(out/'runs.jsonl').read_text(encoding='utf8').splitlines()))
    profile = json.loads((out/'profile.json').read_text(encoding='utf8'))
    if any(r['profile_id']!=profile['profile_id'] for r in history):
        raise ValueError('Mixed profiles')
    active = latest(history)
    rows = [active.get(r['run_no'],dict(r,status='missing')) for r in plan]
    flat = []
    for r in rows:
        item = {k:v for k,v in r.items() if not isinstance(v,(list,dict))}
        item.update(r.get('metrics',{}))
        for role,g in r.get('gpu',{}).items():
            item.update({role+'_'+k:v for k,v in g.items()})
        flat.append(item)
    pairs = pair_rows(rows)
    effects = summarize(pairs)
    write_csv(out/'results.csv',flat)
    write_csv(out/'paired.csv',pairs)
    write_csv(out/'effects.csv',effects)
    plot(out,effects)
    good = sum(r['status']=='ok' for r in rows)
    invalid = sum(r['status']=='invalid' for r in rows)
    passed = good==len(plan) and (profile['mode'] not in ('full','pilot','calibrate')
                                  or (len(pairs)==sum(r['stage'] in ('M2','check') for r in plan)//2
                                      and all(p['valid'] for p in pairs)))
    summary = dict(passed=passed,ok=good,invalid=invalid,planned=len(plan),
                   valid_pairs=sum(p['valid'] for p in pairs),paired=len(pairs),
                   profile_id=profile['profile_id'])
    print(summary,flush=True)
    for r in effects:
        if r['metric'] in ('d_finish_sum_s','d_ready_sum_s'):
            print(r,flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    archive = out.with_name(out.name+'-summary.tar.gz')
    with tarfile.open(archive,'w:gz') as t:
        for pattern in ('*.json','*.jsonl','*.csv','effects.svg'):
            for path in sorted(out.glob(pattern)):
                if path.is_file() and not path.is_symlink():
                    t.add(path,arcname=path.name,recursive=False)
    print('Archive:',archive,flush=True)
    return passed


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    raise SystemExit(0 if analyze(parser.parse_args().out.resolve()) else 1)
