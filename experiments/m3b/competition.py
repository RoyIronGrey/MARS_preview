"""M3-B design and offline scoring. No CUDA imports or changes to scheduler policy."""
from collections import Counter
from pathlib import Path
import random
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
M3 = HERE.parent/'m3'
sys.path.insert(0, str(M3))
import m3_design as design
import m3_report as stats

SCENES = ('late_busy','early_busy')
BACKGROUND = 3
SHORT_S = .004189415  # M3 v2 calibration; a fixed negative control, not re-estimated.
ACTIONS = ('A_now','A_delay','B_now','B_delay')


def schedule(stage):
    """Two balanced 4x4 Williams squares per timing, interleaved by repetition."""
    if stage not in ('pilot','noise','full'):
        raise ValueError(stage)
    rng = random.Random({'pilot':731,'noise':732,'full':733}[stage])
    blocks = []
    if stage=='noise':
        for scene in SCENES:
            for key in ACTIONS:
                for rep in (1,2):
                    blocks.append((scene,rep,[key,key]))
        rng.shuffle(blocks)
    elif stage=='pilot':
        for scene in SCENES:
            blocks.append((scene,1,rng.sample(ACTIONS,4)))
    else:
        for cycle in range(2):
            orders = {}
            for scene in SCENES:
                labels = rng.sample(ACTIONS,4)
                orders[scene] = [[labels[(offset+i)%4] for i in (0,1,3,2)]
                                 for offset in rng.sample(range(4),4)]
            for i in range(4):
                for scene in rng.sample(SCENES,2):
                    blocks.append((scene,4*cycle+i+1,orders[scene][i]))
    plan = []
    for j,(scene,rep,keys) in enumerate(blocks,1):
        for pos,key in enumerate(keys,1):
            a,gate = key.split('_')
            plan.append(dict(stage=stage,scenario=scene,block_id=f'm3b-{stage}-{j:02d}',
                             rep=rep,order_in_block=pos,run_no=f'{stage}-{len(plan)+1:03d}',
                             action=a,gate=gate,config=f'extra={a}|admit={gate}'))
    return plan


def slot_metrics(req,bg,frames):
    """Use engine events, not submission order. Record non-contests as outcomes."""
    first_bg = min(r['last_token'] for r in bg)
    first = min(x['scheduled'] for x in req.values())
    leaders = [k for k,r in req.items() if r['scheduled']==first]
    winner = ('background_released' if first>=first_bg else
              'tie' if len(leaders)!=1 else leaders[0])
    overlap = 0.
    evidence = 0
    # A later arrival must already be queued while all four streams hold slots.
    # Cap the interval at first release, or earlier scheduling of the other job.
    if winner in ('B','N'):
        other = req['N' if winner=='B' else 'B']
        end = min(first_bg,req[winner]['last_token'],other['scheduled'])
        start = max(first,other['queued'])
        overlap = max(0.,end-start)
        expected = {x['request_id'] for x in [*bg,req[winner]]}
        evidence = sum(start<=ts<end and waiting>0 and set(active)==expected
                       for ts,waiting,active in frames)
    b,n = req['B'],req['N']
    return dict(slot_first=winner,slot_contested=evidence>0,contended_s=overlap,
                matching_frames=evidence,full_wait_frames=len(frames),
                first_bg_release_s=first_bg,slot_start_s=first,
                n_minus_b_submit_s=n['submit']-b['submit'],
                n_minus_b_schedule_s=n['scheduled']-b['scheduled'],
                b_engine_queue_s=b['queue_s'],n_engine_queue_s=n['queue_s'])


def evaluate(row,ref,cal):
    if (cal['engine']['max_num_seqs']!=4 or cal['background_count']!=BACKGROUND
            or len(row['background'])!=BACKGROUND
            or len(cal['bounds']['busy']['served'])!=BACKGROUND):
        raise ValueError('M3-B requires three background streams and four sequence slots')
    metrics,errors = design.evaluate(row,ref,cal)
    metrics.update(slot_metrics(row['gpu'],row['background'],row['full_frames']))
    # This is an observation, never a condition for accepting or retrying a trial.
    print(f"  first={metrics['slot_first']} contested={metrics['slot_contested']} "
          f"overlap={metrics['contended_s']:.4f}s",flush=True)
    return metrics,errors


def score_slots(valid,delay):
    counts = []
    pattern = {}
    for scene in SCENES:
        blocks = [b for b in valid.values() if b[0]['scenario']==scene]
        if not blocks:
            continue
        rows = [{x['action']+'_'+x['gate']:x['metrics'] for x in block} for block in blocks]
        for key in ACTIONS:
            ms = [r[key] for r in rows]
            first = Counter(x['slot_first'] for x in ms)
            counts.append(dict(scenario=scene,action=key,trials=len(ms),
                first_N=first['N'],first_B=first['B'],first_A=first['A'],
                ties=first['tie'],after_release=first['background_released'],
                contested=sum(m['slot_contested'] for m in ms),
                overlap_mean_s=mean(m['contended_s'] for m in ms),
                n_minus_b_submit_s=mean(m['n_minus_b_submit_s'] for m in ms),
                n_minus_b_schedule_s=mean(m['n_minus_b_schedule_s'] for m in ms),
                j_mean_s=mean(m['j_s'] for m in ms)))
        def matches(r,short):
            return all(r[k]['slot_contested'] and
                       r[k]['slot_first']==('B' if k=='B_delay' and not short else 'N')
                       for k in ACTIONS)
        pattern[scene]=dict(blocks=len(rows),
            three_N_one_B=sum(matches(r,False) for r in rows),
            all_N=sum(matches(r,True) for r in rows),
            expected='all_N' if delay==SHORT_S else 'three_N_one_B')
    return counts,pattern


def held_out(blocks):
    """Select on seven complete blocks and score on the eighth; no in-sample oracle."""
    scores = []
    gains = {}
    for scene in SCENES:
        subset = [b for b in blocks if b['scenario']==scene]
        if len(subset)!=8:
            continue
        tests = []
        for test in subset:
            cost = {k:mean(b['j_'+k] for b in subset if b is not test) for k in ACTIONS}
            joint = min(ACTIONS,key=cost.get)
            cpu = min('AB',key=lambda a:cost[a+'_now']+cost[a+'_delay'])
            gate = min(('now','delay'),key=lambda g:cost['A_'+g]+cost['B_'+g])
            independent = cpu+'_'+gate
            now = min(('A_now','B_now'),key=cost.get)
            actual = test['j_'+joint]
            tests.append(dict(scenario=scene,block_id=test['block_id'],joint=joint,
                independent=independent,now_only=now,joint_j_s=actual,
                gain_vs_independent_s=test['j_'+independent]-actual,
                gain_vs_now_s=test['j_'+now]-actual))
        gains[scene] = dict(folds=len(tests),different=sum(r['joint']!=r['independent'] for r in tests),
            gain_vs_independent_s=mean(r['gain_vs_independent_s'] for r in tests),
            gain_vs_now_s=mean(r['gain_vs_now_s'] for r in tests))
        scores.extend(tests)
    return scores,gains


def summarize(out,plan,history,delay,noise):
    summary = stats.summarize(out,plan,history,delay,noise)
    if out.name=='noise':
        return summary
    valid = stats.completed(plan,history)
    counts,pattern = score_slots(valid,delay)
    design.report.write_csv(out/'slots.csv',counts)
    summary['slot_patterns'] = pattern
    print('Observed slot competition:',pattern,flush=True)
    if out.name=='full':
        scores,gains = held_out([stats.contrast(block) for block in valid.values()])
        design.report.write_csv(out/'heldout.csv',scores)
        summary['heldout'] = gains
        print('Held-out cost savings (s):',gains,flush=True)
    design.save_json(out/'summary.json',summary)
    return summary
