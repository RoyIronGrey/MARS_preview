"""M6 protocols. Read data only from the frozen M5 bundle."""
import json
import math
from pathlib import Path
import random
import sys
import tarfile
from statistics import mean,stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'m5'))
import m5_design as prev
from m5_design import ACTIONS, STATES, gpu, fingerprint, report, read, save_json, groups, completed, load_history
from m5_predict import simulate
from run_m5 import history_for
from run_m4 import append, locked

DEFAULT = gpu.ROOT/'outputs/m5/v1-summary.tar.gz'
GAPS = (5,6,6.5,7,7.5,8,9)
MODES = ('wave','tool')
MAIN = ('A_now','B_delay')


def reference(path):
    if path==DEFAULT and not path.exists():
        path = path.parent/'v1'
    if path.is_dir() and (path/'v1-summary.tar.gz').exists():
        path = path/'v1-summary.tar.gz'
    if not path.exists():
        raise ValueError('Use --reference with the completed M5 archive or directory')
    archive = None if path.is_dir() else tarfile.open(path,'r:*')
    try:
        def get(name):
            return (path/name).read_bytes() if archive is None else archive.extractfile(name).read()
        def obj(name):
            return json.loads(get(name+'.json'))
        src,prof,policy,summary = map(obj,('reference','profile','b/policy','c/summary'))
        runs = [json.loads(line) for line in get('c/runs.jsonl').splitlines()]
    finally:
        if archive:
            archive.close()
    if (not summary['passed'] or summary['policy_id']!=fingerprint(policy)
            or prof['reference_id']!=fingerprint(src) or src['profile']['states']!=STATES
            or src['cal']['engine']!=gpu.options(src['cal']['engine']['model'])
            or src['cal']['delay_s']!=2.7 or gpu.SLOTS!=4):
        raise ValueError('M5 frozen inputs, engine or policy mismatch')
    plan = prev.schedule('c',src['model'],prof['rounds'])
    valid = completed(plan,runs)
    if len(valid)!=summary['valid_blocks'] or sum(map(len,valid.values()))!=len(plan):
        raise ValueError('Incomplete M5-C reference')
    expected = {r['run_no']:r for r in plan}
    for block in valid.values():
        for r in block:
            if any(r[k]!=v for k,v in expected[r['run_no']].items()):
                raise ValueError('M5 plan mismatch')
    return dict(source=src,fit=policy['fit'],choices=policy['choices'],policy_id=fingerprint(policy),
                input_id=fingerprint([prof,policy,runs])),valid


def schedule(stage,rounds=4):
    # Pair release modes within the same gap, reverse their order in alternating rounds.
    if stage not in ('pilot','noise','a') or rounds not in (4,8,12):
        raise ValueError('Invalid A stage or rounds')
    rng = random.Random({'pilot':601,'noise':602,'a':603}[stage])
    gaps = GAPS if stage=='a' else (7,)
    rows = []
    for i in range(rounds if stage=='a' else 4 if stage=='noise' else 1):
        if i%4==0:
            labels = {g:rng.sample(ACTIONS,4) for g in gaps}
            offsets = {g:rng.sample(range(4),4) for g in gaps}
            order = {g:rng.randrange(2) for g in gaps}
        for gap in rng.sample(gaps,len(gaps)):
            items = [(labels[gap][(offsets[gap][i%4]+j)%4],False) for j in (0,1,3,2)]
            if stage=='noise':
                items = [(k,False) for k in rng.sample(MAIN,2)]
            for k in MAIN:
                items.insert(rng.randrange(len(items)+1),(k,True))
            modes = MODES if (order[gap]+i)%2==0 else MODES[::-1]
            # One block spans BOTH release modes so paired interactions survive interruptions.
            for mode in modes:
                for pos,(act,control) in enumerate(items,1):
                    rows.append(dict(stage=stage,scenario=f'{mode}-{gap}',mode=mode,gap=gap,
                        rep=i+1,block_id=f'{stage}-{i+1:02}-{gap}',action=act,control=control,
                        order_in_block=pos,config=mode+'_'+act+('_repeat' if control else ''),
                        run_no=f'{stage}-{len(rows)+1:04}',state='bg512',
                        trace=[dict(state='bg512',arrival_s=0.),dict(state='long_gate',arrival_s=float(gap))]))
    return rows


def interval(values):
    rng = random.Random(611)
    ordered = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(5000))
    return ordered[124],ordered[4874]


def summarize_a(rows,folder):
    primary = []
    mechanisms = []
    cells = {}
    for x in rows:
        if not x['control'] and 'waves' in x:
            cells.setdefault((x['gap'],x['mode'],x['action']),[]).append(x)
    for (gap,mode,action),items in sorted(cells.items()):
        times = sorted(w['gpu']['N']['done']-w['arrival_s'] for r in items for w in r['waves'])
        rec = dict(gap=gap,mode=mode,action=action,rounds=len(items),
                   n_p95_s=times[math.ceil(.95*len(times))-1])
        for k in ('current_s','future_s','total_s','first_pool_free_s','next_b_start_s',
                  'next_beta_submit_s','next_n_submit_s','beta_minus_n_submit_s','beta_before_n',
                  'beta_first','beta_active','beta_slot_wait_s','next_beta_queue_s','next_n_s'):
            rec[k] = mean(r['metrics'][k] for r in items)
        mechanisms.append(rec)
    report.write_csv(folder/'mechanism.csv',mechanisms)
    for key,block in groups(rows).items():
        for mode in MODES:
            g = [x for x in block if x['mode']==mode]
            arms = {x['action']:x['metrics'] for x in g if not x['control']}
            dup = {x['action']:x['metrics'] for x in g if x['control']}
            an,bd = [arms[k] for k in MAIN]
            pair = dict(block_id=key,mode=mode,rep=g[0]['rep'],gap=g[0]['gap'])
            for k in ('current_s','future_s','total_s','next_beta_s','next_b_start_s','next_beta_submit_s'):
                pair[k] = bd[k]-an[k]
                pair['noise_'+k] = max(abs(dup[a][k]-arms[a][k]) for a in MAIN)
            for a,m in arms.items():
                pair[a] = m['total_s']
                pair[a+'_beta_first'] = m['beta_first']
            if len(arms)==4:
                pair['cpu_now'] = pair['B_now']-pair['A_now']
                pair['cpu_delay'] = pair['B_delay']-pair['A_delay']
                pair['gate_A'] = pair['A_delay']-pair['A_now']
                pair['gate_B'] = pair['B_delay']-pair['B_now']
                pair['interaction'] = pair['cpu_now']-pair['cpu_delay']
            primary.append(pair)
    report.write_csv(folder/'pairs.csv',primary)
    stats,paired = [],[]
    for gap in sorted({p['gap'] for p in primary}):
        values = {}
        for mode in MODES:
            g = [p for p in primary if p['gap']==gap and p['mode']==mode]
            values[mode] = g
            r = dict(gap=gap,mode=mode,n=len(g),reversals=sum(x['current_s']<0<x['total_s'] for x in g))
            for k in list(g[0])[4:]:
                xs = [x[k] for x in g]
                if k.startswith('noise_'):
                    r[k] = sorted(xs)[math.ceil(.95*len(xs))-1]
                else:
                    r[k] = mean(xs)
                    if len(g)>1 and k in ('current_s','total_s','future_s','interaction'):
                        r[k+'_lo'],r[k+'_hi'] = interval(xs)
            if folder.name=='noise':
                # Planning heuristic for half-width 0.5 s, not a formal power guarantee.
                if len(g)==4:
                    r['rounds_hint'] = max(4,4*math.ceil((1.96*stdev(x['total_s'] for x in g)/.5)**2/4))
            r['screen'] = 'descriptive'
            if folder.name=='a' and len(g)>=4:
                r['screen'] = 'no_reversal'
                if r['current_s']<0<r['total_s']:
                    above = (-r['current_s']>r['noise_current_s'] and r['total_s']>r['noise_total_s']
                             and r['current_s_hi']<0<r['total_s_lo'])
                    r['screen'] = 'above_noise' if above else 'direction_only'
            stats.append(r)
        change = [a['total_s']-b['total_s'] for a,b in zip(values['wave'],values['tool'])]
        lo,hi = interval(change)
        paired.append(dict(gap=gap,n=len(change),wave_minus_tool_s=mean(change),lo=lo,hi=hi))
    report.write_csv(folder/'effects.csv',stats)
    report.write_csv(folder/'release_effect.csv',paired)
    return stats
