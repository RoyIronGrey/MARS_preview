"""Run from MARS root. Use --plan-only before a large batch."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

from runtime8 import HERE,ROOT,gpu,digest,nvml_report,monitor
import policy
import quality8
import quality22
import quality23
import repair8
import report8 as report
import sandbox8
import stream8

R_POLICIES = ('S','E','C','G','I','K','J')


def chunks(args):
    if args.stage.startswith('r'):
        size = 1 if args.stage=='r1' else args.concurrent
        for offset in range(0,args.limit,size):
            yield list(range(offset,min(args.limit,offset+size)))
    else:
        yield []


def plans(args):
    stage = args.stage
    if args.quality==quality23.VERSION and stage=='r1':
        return quality23.plan(args)
    labels = {'pilot':['A_now','B_delay','risk'],'train':policy.ACTIONS,'a':policy.BASE,
              'b':[f'{p}-{e}' for p in ('look','risk','fallback') for e in args.errors],
              'r1':['S'],'r2':R_POLICIES,'r3':R_POLICIES}[stage]
    rng = random.Random(args.seed)
    plan = []
    for rep in range(args.reps if stage!='r1' else 1):
        for pattern in (['issue'] if stage.startswith('r') else args.patterns):
            for indices in chunks(args):
                block = f"{pattern}-{rep}-{indices[0] if indices else 0}"
                seed = args.seed+rep*100+{'train':100000,'pilot':200000}.get(stage,0)
                seed += {'issue':0,'random':1,'fixed':2,'burst':3}[pattern]
                trace = [] if indices else stream8.trace(seed,args.waves,pattern,args.gap,args.slots)
                for label in rng.sample(list(labels),len(labels)):
                    name,_,error = label.partition('-')
                    plan.append(dict(id=f'{block}-{label}',block=block,label=label,policy=name,
                                     error=error or 'zero',seed=seed,trace=trace,indices=indices))
    if args.quality==quality23.VERSION:
        for trial in plan:
            trial['arm'] = args.arm
            if stage=='r2':
                trial['seed'] = args.seed
    return plan


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('pilot','train','a','b','c','r1','r2','r3'))
    p.add_argument('--root',type=Path)
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--quality',choices=('v1','v2','v2.2','v2.3'),default='v1',
                   help='v2 uses a calibrated, offline Requests-1142 harness for R stages')
    p.add_argument('--check-only',action='store_true',help='v2 R1 Docker controls only, without CUDA')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--model',type=Path,default=Path(gpu.MODEL))
    p.add_argument('--arm',choices=('ABC','A','B','C','D'),
                   help='v2.3 R1 defaults to ABC. D uses a separate checkpoint. R2/R3 select one arm.')
    p.add_argument('--gpu-fraction',type=float,help='v2.3 engine memory fraction (0.30 to 0.50)')
    p.add_argument('--cpu',type=int,choices=(2,4,8),default=4)
    p.add_argument('--slots',type=int,choices=(2,4,8),default=4)
    p.add_argument('--waves',type=int,choices=(4,8,16),default=4)
    p.add_argument('--patterns',nargs='+',choices=('fixed','random','burst'),default=['fixed'])
    p.add_argument('--gap',type=float,default=7.)
    p.add_argument('--prior-gap',type=float,default=7.)
    p.add_argument('--seed',type=int,default=801)
    p.add_argument('--reps',type=int,default=1)
    p.add_argument('--depth',type=int,choices=(1,2,4),default=2)
    p.add_argument('--actions',type=int,choices=(2,4),default=4)
    p.add_argument('--samples',type=int,default=6)
    p.add_argument('--errors',nargs='+',choices=list(policy.ERRORS),default=['zero','gap-2','gap+2','combined'])
    p.add_argument('--source',choices=('a','pilot'),default='a')
    p.add_argument('--issues',type=Path,default=sandbox8.DEFAULT)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--concurrent',type=int,choices=(1,2,4),default=1)
    p.add_argument('--turns',type=int)
    p.add_argument('--format-retries',type=int,help='v2.2 extra format attempts per candidate (default 2)')
    p.add_argument('--candidates',type=int,choices=(2,4,10),default=4)
    p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--tool-timeout',type=int,default=45)
    a = p.parse_args(argv)
    v23 = a.quality==quality23.VERSION
    v22 = a.quality==quality22.VERSION or v23
    if v23:
        if a.arm is None and a.stage=='r1':
            a.arm = 'ABC'
        if a.stage=='r1' and a.arm not in ('ABC','D'):
            p.error('v2.3 R1 uses --arm ABC or --arm D')
        if a.stage!='r1' and a.arm not in tuple('ABCD'):
            p.error('Select one --arm A/B/C/D for v2.3 R2/R3')
        if a.gpu_fraction is None:
            a.gpu_fraction = .30
        if not .30<=a.gpu_fraction<=.50:
            p.error('--gpu-fraction must be in [0.30,0.50]')
    elif a.arm is not None or a.gpu_fraction is not None:
        p.error('--arm and --gpu-fraction require --quality v2.3')
    if a.turns is None:
        a.turns = 3 if v22 else 2
    if a.quality!='v1' and (not a.stage.startswith('r') or a.limit!=1):
        p.error('Requests profiles require r1/r2/r3 and --limit 1 (psf__requests-1142)')
    if v22:
        if a.format_retries is None:
            a.format_retries = 2
        if a.candidates!=4 or not 0<=a.format_retries<=5 or a.turns>3:
            p.error('v2.2/v2.3 require 4 candidates, 1-3 turns and 0-5 format retries')
    elif a.format_retries is not None:
        p.error('--format-retries requires --quality v2.2 or v2.3')
    if a.check_only and (a.quality=='v1' or a.stage!='r1' or a.plan_only):
        p.error('--check-only requires --stage r1 --quality v2, v2.2 or v2.3 without --plan-only')
    if not a.root:
        a.root = ROOT/'outputs'/('m8r' if a.stage.startswith('r') else 'm8')/a.quality.replace('.','-')
    a.root = a.root.resolve()
    protected = ('v1','v2','v2-1') if v22 else ('v1',) if a.quality=='v2' else ()
    if v23:
        protected += ('v2-2',)
    if any(a.root.is_relative_to((ROOT/'outputs/m8r'/d).resolve()) for d in protected):
        p.error('Use a fresh directory outside previous experiment roots')
    if min(a.gap,a.prior_gap,a.reps,a.samples,a.turns,a.limit,a.timeout,a.tool_timeout)<=0 or a.seed<0:
        p.error('All sizes and times must be positive and seed nonnegative')
    if any(len(set(xs))!=len(xs) for xs in (a.patterns,a.errors)) or 'zero' not in a.errors:
        p.error('No duplicates. Include zero in --errors')
    if a.stage in ('r2','r3') and a.limit%a.concurrent:
        p.error('Choose --limit divisible by --concurrent')
    return a


def locked(path,obj):
    obj = json.loads(json.dumps(obj))
    if path.exists():
        if digest(json.loads(path.read_text(encoding='utf8')))!=digest(obj):
            raise ValueError(f'Changed inputs: {path}. Use a fresh --root')
    else:
        report.save(path,obj)


def reference(root,cases,quality='v1',arm=None,seed=None):
    refs = {}
    source = root/('r1-d' if arm=='D' else 'r1')
    for r in report.history(source):
        if quality==quality23.VERSION and (r['spec']['arm'],r['spec']['seed'])!=(arm,seed):
            continue
        if r['status']=='ok':
            if quality!='v1' and (r['metrics'].get('quality')!=quality or not r['metrics']['complete']):
                raise ValueError(f'R2 requires a complete {quality} R1 capture. Inspect r1/summary.json.')
            path = source/'private'/r['attempt']/'artifacts.json'
            obj = json.loads(path.read_text(encoding='utf8'))
            if digest(obj)!=r['artifact_hash']:
                raise ValueError('Changed capture')
            refs.update(obj)
    if set(refs)!={c['id'] for c in cases}:
        raise ValueError('Complete r1 before r2 under the same --root')
    return refs


async def prepare_cases(args):
    cases = sandbox8.read(args.issues,args.limit)
    controls = None
    for case in cases:
        await sandbox8.inspect(case,4)
        if args.quality=='v2':
            controls = await quality8.calibrate(case,args.candidates,4,args.tool_timeout,sandbox8.sandbox)
            print('M8-R v2 controls passed (expected failed probes):',controls,flush=True)
        elif args.quality in (quality22.VERSION,quality23.VERSION):
            observe = quality23.observe if args.quality==quality23.VERSION else None
            controls = await quality22.calibrate(case,4,args.tool_timeout,sandbox8.sandbox,observer=observe)
            controls['version'] = args.quality
            print('M8-R',args.quality,'controls passed',list(controls['suites']),flush=True)
    return cases,controls


async def run(args,plan):
    import fcntl
    from types import SimpleNamespace
    from run_m2 import inputs,measure,w
    root,stage = args.root,args.stage
    folder = root/stage
    v23 = args.quality==quality23.VERSION
    if v23:
        folder = (root/('r1-d' if args.arm=='D' else 'r1') if stage=='r1'
                  else root/f'{stage}-{args.arm}-{args.seed}')
    root.mkdir(parents=True,exist_ok=True)
    lock = (root/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if folder.exists() and not args.resume:
        raise ValueError('Use --resume or choose a new --root')
    if v23 and args.arm=='D':
        quality23.check_alt(root,args.model,plan,stage)
    session = nvml_report()
    cfg_topology = measure.check_topology([list(range(4+args.cpu))])
    cfg,sources = inputs(SimpleNamespace(partner='syntax',branch='tool'))
    cfg.update(tool=list(range(4,4+args.cpu)),topology=cfg_topology)
    cases,refs = [],None
    if stage.startswith('r'):
        cases,controls = await prepare_cases(args)
        if stage=='r2':
            refs = reference(root,cases,args.quality,args.arm,args.seed)
    else:
        w.prepare(root/'inputs',[cfg['compiler']],256)
    options = gpu.options(args.model.resolve())
    options['max_num_seqs'] = args.slots
    preflight = gpu.preflight(args.model)
    if v23:
        options['gpu_memory_utilization'] = args.gpu_fraction
        device = preflight['gpu']
        if device['free_gib_before_load'] < device['total_gib']*args.gpu_fraction:
            raise ValueError('Insufficient free GPU memory for --gpu-fraction')
    identity = dict(config=cfg,engine=options,model=preflight['model'],session=session['session']['uuid'],
                    kernel=session['session']['kernel'],torch=session['runtime']['torch'],
                    scripts={p.name:w.digest(p.read_bytes()) for p in HERE.glob('*.py')},
                    cases=[(c['id'],c['image_id'],digest(c)) for c in cases],
                    candidates=args.candidates,turns=args.turns,tool_timeout=args.tool_timeout)
    if args.quality==quality22.VERSION or v23:
        identity.update(quality=args.quality,format_retries=args.format_retries)
    if v23 and args.arm=='D':
        quality23.check_design(root,identity)
        locked(root/'profile-d.json',identity)
    else:
        locked(root/'profile.json',identity)
    if args.quality!='v1':
        locked(root/'controls.json',controls)
    cfg.update(sources=sources,src=str(root/'inputs'),tmp=str(root))
    ref = None
    if stage=='a':
        if not (root/'train/summary.json').exists():
            raise ValueError('Run --stage train under this --root before --stage a')
        ref = json.loads((root/'train/summary.json').read_text())['fixed']
    settings = {k:v for k,v in vars(args).items() if k not in ('resume','root','model','issues','plan_only')}
    folder.mkdir(exist_ok=True)
    locked(folder/'plan.json',dict(plan=plan,settings=settings,fixed=ref,capture=digest(refs)))
    attempts = folder/'attempts'
    attempts.mkdir(exist_ok=True)
    old = report.history(folder)
    done = {r['spec']['id'] for r in old if r['status']=='ok'}
    session_id = str(time.time_ns())
    report.save(folder/f'session-{session_id}.json',dict(session=session,preflight=preflight))
    engine = None
    try:
        if len(done)<len(plan):
            engine = gpu.Engine(options)
            engine.model8 = str(args.model.resolve())
            async with asyncio.timeout(300):
                await engine.warm()
                if cases:
                    from runtime8 import text_request
                    await text_request(engine,'Say OK','warm',42,10,time.monotonic())
                kv = await engine.llm.engine_core.call_utility_async('get_kv_cache_stats')
                if kv['num_free_blocks']*kv['block_size']<args.slots*(4096 if cases else 768):
                    raise ValueError('Insufficient KV headroom')
                report.save(folder/f'kv-{session_id}.json',kv)
        for i,item in enumerate(plan):
            if item['id'] in done:
                continue
            print(f"[{i+1}/{len(plan)}] {stage} {item['id']}",flush=True)
            attempt = f'{session_id}-{i:05}'
            row = dict(spec=item,attempt=attempt,utc=time.time(),status='failed')
            try:
                async with asyncio.timeout(args.timeout), monitor(identity['session'],row):
                    if cases:
                        private = folder/'private'/attempt
                        await repair8.execute(row,cfg,engine,args,[cases[j] for j in item['indices']],private,refs)
                        row['artifact_hash'] = digest(json.loads((private/'artifacts.json').read_text()))
                    else:
                        await stream8.execute(row,cfg,engine,args)
                row['status'] = 'ok'
                print(row['metrics'],flush=True)
            except BaseException:
                row['failure'] = traceback.format_exc()
                raise
            finally:
                report.save(attempts/(attempt+'.json'),row)
    finally:
        try:
            info = report.summarize(folder,plan,ref)
            if v23 and stage=='r1':
                quality23.compare(root)
            report.pack(root)
        finally:
            if engine:
                engine.close()
            lock.close()
    if info.get('collection_complete'):
        print('Collection complete. Only entries listed in ready_for_r2 passed the repair gate.')
    elif not info['passed']:
        raise SystemExit('Batch recorded with exclusions. Inspect summary.json before drawing conclusions.')


def main():
    a = arguments()
    print('Output:',a.root,flush=True)
    if a.check_only:
        asyncio.run(prepare_cases(a))
        return
    if a.stage=='c':
        print('CPU-only overhead replay from',a.source)
        if not a.plan_only:
            if (a.root/'c').exists() and not a.resume:
                raise ValueError('Use --resume to regenerate c')
            report.benchmark(a.root/a.source,a.root/'c',a.reps)
            report.pack(a.root)
        return
    plan = plans(a)
    if a.quality in (quality22.VERSION,quality23.VERSION):
        print(f'{a.quality}: {a.candidates} candidates, up to {a.turns} functional turns + '
              f'{a.format_retries} format retries per candidate. Final regression required.')
    print(len(plan),'trials',Counter(r['label'] for r in plan),flush=True)
    if a.plan_only:
        print(json.dumps(plan[0],indent=2))
        return
    if sys.platform!='linux':
        raise SystemExit('Live trials require Linux. Use --plan-only on Windows.')
    asyncio.run(run(a,plan))


if __name__=='__main__':
    main()
