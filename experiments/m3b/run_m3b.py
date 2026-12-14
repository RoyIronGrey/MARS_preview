"""M3-B: crowd three of four GPU slots and race B against N. Run by path."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
from types import SimpleNamespace

import competition as exp
from m3_design import BUSY_PROGRESS,DEFAULT_REF,fingerprint,gpu,read,reference,save_json
from run_m2 import inputs,w,run_trial
from run_m3 import STAGES,locked,run
from m3_report import load_history,pack


def cpu_plan():
    # Two runs of each (phase, CPU) combination, order reversed in the second half.
    first = [('late','B'),('late','A'),('early','A'),('early','B')]
    return first+list(reversed(first))


def calibration_summary(rows,delay):
    if [(r['phase'],r['action']) for r in rows]!=cpu_plan():
        raise ValueError('Incomplete independent CPU calibration')
    slow = [r['b_s'] for r in rows if r['action']=='A']
    fast = [r['b_s'] for r in rows if r['action']=='B']
    return dict(b_two_cores_s=fast,b_one_core_s=slow,race_delay_s=delay,
                all_bracket=max(fast)<delay<min(slow),
                median_bracket=median(fast)<delay<median(slow),
                observations_id=fingerprint(rows))


async def calibrate(parent,config,ref,delay):
    """Independent B return checks. Never tune the delay on measured J."""
    path = parent/'cpu.jsonl'
    rows = load_history(path)
    plan = cpu_plan()
    if [(r['phase'],r['action']) for r in rows]!=plan[:len(rows)]:
        raise ValueError('CPU calibration plan changed')
    if (parent/'calibration.json').exists() and len(rows)!=len(plan):
        raise ValueError('Frozen CPU calibration records missing')
    cal = ref['cal']
    for i,(phase,action) in enumerate(plan[len(rows):],len(rows)+1):
        folder = parent/'cpu-trials'/f'{i}-{time.time_ns()}'
        folder.mkdir(parents=True)
        print(f'CPU calibration {i}/{len(plan)} {phase} extra={action}',flush=True)
        result = await run_trial(folder,config,action,phase+'_free',cal)
        a,b,c = (result['tools'][r] for r in 'ABC')
        if (a['sha']!=cal['tool_hashes']['A'] or b['sha']!=config['syntax_sha']
                or c['sha']!=cal['c_hashes'][phase] or b['mask']!=([5,6] if action=='B' else [5])):
            raise ValueError('CPU workload changed')
        if max(result['skew_s'],result['max_offset_s'])>.05:
            save_json(folder/'invalid.json',result)
            raise ValueError('CPU launch skew >50 ms. Resume during a quieter period.')
        row = dict(result,action=action,phase=phase,b_s=b['returned'])
        with path.open('a',encoding='utf8') as f:
            f.write(json.dumps(row)+'\n')
            f.flush()
            os.fsync(f.fileno())
        rows.append(row)
    check = calibration_summary(rows,delay)
    locked(parent/'calibration.json',check)
    print('Independent B calibration:',check,flush=True)
    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('calibrate',*STAGES,'all'),default='pilot',
                   help='Run through this stage, including all unfinished prerequisites')
    p.add_argument('--interval',choices=('race','short'),default='race')
    p.add_argument('--batch',default='v1')
    p.add_argument('--reference',type=Path,default=DEFAULT_REF)
    p.add_argument('--delay-s',type=float,default=2.7,help='Frozen race delay for this batch')
    p.add_argument('--retries',type=int,default=2)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.batch) or args.retries<0:
        p.error('Invalid batch or retry count')
    if not math.isfinite(args.delay_s) or not exp.SHORT_S<args.delay_s<60:
        p.error('Invalid race delay')
    source = args.reference
    if source==DEFAULT_REF and not source.exists():
        source = source.parent/'matrix-v1'
    if not source.exists():
        p.error('Need the M2 matrix archive or directory (--reference)')
    ref = reference(source)
    if ref['cal']['engine']['max_num_seqs']!=4 or gpu.SLOTS!=4 or ref['cal']['bg_tokens']!=339:
        p.error('Expected four engine slots and the frozen M2 339-token background')
    stages = (() if args.stage=='calibrate' else STAGES if args.stage=='all'
              else STAGES[:STAGES.index(args.stage)+1])
    parent = gpu.ROOT/'outputs/m3b'/args.batch
    root = parent/args.interval
    delay = args.delay_s if args.interval=='race' else exp.SHORT_S
    print(f'Output: {root}\nEngine slots=4, background=3, available=1, '
          f'N=256+339, {args.interval} delay={delay:.9f}s',flush=True)
    print('Reference:',source,'model:',ref['cal']['engine']['model'],flush=True)
    print('CPU checks per batch:',len(cpu_plan()),'GPU plan:',
          {stage:len(exp.schedule(stage)) for stage in stages},flush=True)
    if args.plan_only:
        return
    if sys.platform!='linux' or sys.version_info<(3,11):
        p.error('Use Linux, Python >=3.11')
    if stages and os.getenv('CUDA_VISIBLE_DEVICES')!='0':
        p.error('Set CUDA_VISIBLE_DEVICES=0 on the verified A100 server.')
    import fcntl
    shared = gpu.ROOT/'outputs/m2'
    shared.mkdir(exist_ok=True,parents=True)
    with (shared/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.exists() and not args.resume:
            p.error('Output exists. Use --resume or a new --batch.')
        base,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
        for k in ('host','control','tool','topology','steps','gcc','flags','scripts','syntax_sha'):
            if fingerprint(base[k])!=fingerprint(ref['base'][k]):
                raise ValueError(f'M2 matrix {k} changed. Verify checkout and environment.')
        root.mkdir(parents=True,exist_ok=True)
        scripts = [*exp.HERE.glob('*.py'),*exp.M3.glob('*.py'),
                   exp.M3.parent/'m2/controls/design.py']
        profile = dict(base=base,reference_id=ref['reference_id'],race_delay_s=args.delay_s,
                       protocol='M3-B',scripts={str(k.relative_to(gpu.ROOT)):w.digest(k.read_bytes())
                                               for k in scripts})
        locked(parent/'profile.json',profile)
        locked(root/'profile.json',profile)
        locked(root/'reference.json',ref)
        src = parent/'inputs'
        w.prepare(src,[base['compiler']],256)
        config = dict(base,src=str(src),sources=sources)
        check = asyncio.run(calibrate(parent,config,ref,args.delay_s))
        locked(root/'calibration.json',check)
        locked(root/'cpu_checks.json',load_history(parent/'cpu.jsonl'))
        if not check['all_bracket']:
            print('Warning: race delay did not separate every calibration row. '
                  'Keep all GPU observations and inspect slots.csv.',flush=True)
        if not stages:
            pack(root)
            return
        if args.interval=='race' and not check['median_bracket']:
            pack(root)
            p.error('Race delay outside the two B medians. Inspect calibration.json. '
                    'Choose a new --batch with a predeclared --delay-s before GPU trials.')
        settings = dict(ref['cal'],delay_s=delay,interval=args.interval,n_tokens=339,
                        background_count=exp.BACKGROUND,busy_min_tokens=BUSY_PROGRESS,
                        trace_contention=True,cpu_check_id=fingerprint(check))
        asyncio.run(run(root,config,ref,settings,stages,args.retries,experiment=exp))


if __name__=='__main__':
    main()
