"""M2 protocol and gates. No CUDA or OS dependencies."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import median

HERE = Path(__file__).resolve().parent
CELLS = ('early_free','late_free','early_busy','late_busy')
SKEW = 0.050


def analytic(c, g, action):
    a, b = (6,8) if action == 'A' else (10,6)
    return max(a,c,g) + max(b,g)


def schedule(mode):
    with (HERE/'plan.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    blocks = defaultdict(list)
    for n,r in enumerate(rows,181):
        if r['stage']!='M2' or int(r['run_no'])!=n or r['scenario'] not in CELLS:
            raise ValueError(r)
        blocks[r['block_id']].append(r)
    if len(blocks)!=32 or Counter(b[0]['scenario'] for b in blocks.values())!=Counter(dict.fromkeys(CELLS,8)):
        raise ValueError('Expected 32 blocks')
    pilot, seen = [], set()
    for b in blocks.values():
        if (len(b)!=2 or {r['config'] for r in b}!={'extra=A','extra=B'}
                or len({(r['seed'],r['scenario'],r['rep']) for r in b})!=1):
            raise ValueError('Broken pair')
        if b[0]['scenario'] not in seen:
            pilot.extend(b)
            seen.add(b[0]['scenario'])
    if mode in ('pilot','full'):
        return rows if mode=='full' else pilot
    jobs = []
    def add(phase, scene, rep):
        seed = 20261213+len(jobs)
        actions = list('AB')
        random.Random(seed).shuffle(actions)
        for order,action in enumerate(actions,1):
            jobs.append(dict(stage=phase, block_id=f'{phase}-{scene}-{rep}', scenario=scene,
                             rep=str(rep), order_in_block=str(order), seed=str(seed),
                             run_no=f'cpu-{len(jobs)+1}',config='extra='+action))
    if mode=='smoke':
        add('smoke','raw_free',1)
    elif mode=='calibrate':
        add('warm','raw_free',1)
        for i in range(1,6):
            add('fit','raw_free',i)
        for scene in ('early_free','late_free'):
            add('check',scene,1)
    else:
        raise ValueError(mode)
    return jobs


def calibrate(records):
    values = {}
    for role in 'AB':
        for k in [1,2]:
            samples = [r['tools'][role]['returned'] for r in records
                       if r['stage']=='fit' and r['status']=='ok' and len(r['tools'][role]['mask'])==k]
            if len(samples)!=5:
                raise ValueError('Need five complete CPU fit blocks')
            values[role+str(k)] = median(samples)
    if any(values[x+'1'] <= values[x+'2'] for x in 'AB'):
        raise ValueError('Concurrent tools did not both benefit from the spare core')
    a1,a2 = values['A1'],values['A2']
    return dict(values, early=.8*a2, late=a2+.75*(a1-a2))


def evaluate(row, cal, baseline=None):
    tools = row['tools']
    scene, pressure = row['scenario'].split('_')
    a,b = [tools[k]['returned'] for k in 'AB']
    c = tools.get('C',{}).get('returned',0.)
    metrics = dict(a_s=a,b_s=b,c_s=c,tools_sum_s=a+b,join_s=max(a,c),
                   ready_sum_s=max(a,c)+b,skew_s=row['skew_s'])
    bad = []
    if row['max_offset_s'] > SKEW or row['skew_s'] > SKEW:
        bad.append('launch_skew')
    if c:
        if abs(c-cal[scene]) > max(.05,.15*cal[scene]):
            bad.append('C_off_target')
        # Do not discard a genuine observation based on which branch finished first.
        metrics['c_blocked_s'] = max(0.,c-a)
    if row['gpu']:
        ga,gb = row['gpu']['A'], row['gpu']['B']
        for r,g,ready in [('A',ga,max(a,c)),('B',gb,b)]:
            if g['submit'] < ready or g['submit']-ready > SKEW:
                bad.append('dispatch_'+r)
        bg = row['background']
        metrics.update(start_sum_s=ga['scheduled']+gb['scheduled'],
                       finish_sum_s=ga['done']+gb['done'],
                       makespan_s=max(ga['done'],gb['done']),
                       a_wait_s=ga['wait_s'], b_wait_s=gb['wait_s'])
        if pressure=='busy':
            if len(bg)!=4:
                raise ValueError('Missing background burst')
            metrics.update(bg_first_end_s=min(g['last_token'] for g in bg),
                           bg_last_end_s=max(g['last_token'] for g in bg),
                           bg_latency_sum_s=sum(g['latency_s'] for g in bg))
            metrics['bg_delta_s'] = metrics['bg_latency_sum_s'] - sum(g['latency_s'] for g in baseline)
            if any(g['scheduled']>0 or g['last_token']<gb['submit'] for g in bg):
                bad.append('burst_missed_B')
            if metrics['bg_first_end_s'] < cal['A2']:
                bad.append('burst_shorter_than_A2')
            if gb['queue_s'] <= cal['wait_gate']:
                bad.append('busy_not_delayed')
        elif bg or max(ga['queue_s'],gb['queue_s']) > cal['wait_gate']:
            bad.append('free_not_idle')
    return metrics,bad
