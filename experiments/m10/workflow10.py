"""Bounded, live workflows sharing a single dispatcher and vLLM engine."""
import asyncio
import re

from tasks10 import Task, q, local, sandbox8, digest
from workflow9 import MAX_TURNS, MAX_FORMAT, MAX_OUTPUT, TOKEN_CAP, N
from runtime8 import Pool, text_request


def priority(cpu,gpu):
    """Only use ready work. The underlying Pool enforces a 30 s ageing limit."""
    def pick(feasible,active,now):
        # Do not change dispatch order across resource types.
        kind=feasible[0]['kind']
        if (cpu if kind=='cpu' else gpu):
            for item in feasible:
                if item['kind']==kind and item['role'] in ('trigger_check','repair'):
                    return item
        return feasible[0]
    return pick


async def workflow(row,case,engine,private,pool,index,generate,tool):
    task=Task(case)
    spec=row['spec']
    early,repair=spec['early'],spec['repair']
    seed=spec['seed']
    original, current = {}, {}
    ready = [asyncio.Event() for _ in N]
    barrier = asyncio.Event()
    finished = {(i,j):asyncio.Event() for i in N for j in N}
    initial, revised = {}, {}
    traces = [dict(index=i, calls=0, turns=0, format_errors=0, history=[], repaired=False,
                   trigger=None, reject_s=None, repair_start_s=None) for i in N]
    row['candidates'] = traces
    prefix = f"w{index}-{case['id']}-"

    async def llm(label, prompt, rng, role):
        limit = 40 if role=='select' else MAX_OUTPUT
        async def work(_):
            text, info = await generate(engine, prompt, prefix+label, rng, limit, pool.zero)
            if not 0 < info['output_tokens'] <= limit:
                raise ValueError('Generation exceeded budget')
            private[label] = dict(prompt=prompt, text=text, seed=rng)
            return info
        await pool.use('gpu', prefix+label, role, work, root=index)
        return private[label]['text']

    async def check(label, edit, probes, role):
        async def work(mask):
            result=await task.check(tool,mask,edit,probes,'verify' if role=='trigger_check' else role)
            private[label]=result
            return {k:v for k,v in result.items() if k!='tail'}
        return await pool.use('cpu',prefix+label,role,work,root=index)

    async def propose(i, prompt, revision):
        tr = traces[i]
        hint = ''
        while tr['calls'] < MAX_TURNS+MAX_FORMAT and tr['turns'] < MAX_TURNS:
            k = tr['calls']
            tr['calls'] += 1
            text = await llm(f'gen{i}-{k}', prompt+hint, seed+97*i+k,
                             'repair' if revision else 'generate')
            edit, reason = task.parse(text, case)
            entry = dict(call=k, revision=revision, parse=reason)
            tr['history'].append(entry)
            if edit is None:
                tr['format_errors'] += 1
                if tr['format_errors'] > MAX_FORMAT:
                    return None
                hint = (f'\nInvalid reply ({reason}). Return only {{"body":"...","test":"plain"}}. '
                        'No def or imports. Include the entire indented logic inside body.')
                continue
            tr['turns'] += 1
            result = await check(f'feedback{i}-{k}', edit, task.local, 'feedback')
            entry.update(ast=q.fingerprint(edit), variant=edit['test'], status=result['status'],
                         failures=result['failed_probes'])
            return dict(edit=edit, result=result, version=revision)
        return None

    async def base(i, item):
        probes = task.column(i, item['edit']['test'])
        result = await check(f"base{i}-{item['version']}", dict(old='', new=''), probes, 'base')
        return local.matches(result, task.base_errors(probes))

    async def candidate(i):
        history, last, item = [], '', None
        tr = traces[i]
        for _ in range(MAX_TURNS):
            proposal = await propose(i, task.prompt(i,last), 0)
            if proposal is None:
                break
            item = proposal
            edit, result = item['edit'], item['result']
            if result['status']=='pass':
                break
            history.append(dict(observations=result.get('observations', {})))
            full = private[f"feedback{i}-{tr['calls']-1}"]
            last = task.feedback(edit,full,history)
        if item:
            item['base_ok'] = await base(i, item)
            original[i] = current[i] = item
        tr.update(freeze_s=pool.now(), initial_pass=bool(item and item['result']['status']=='pass'))
        ready[i].set()
        if all(x.is_set() for x in ready):
            barrier.set()

    async def cross(i,j):
        if not early:
            await barrier.wait()
        await ready[i].wait()
        await ready[j].wait()
        status='missing'
        tr=traces[i]
        if i in original and j in original:
            col=original[j]
            probes=task.column(j,col['edit']['test'])
            can_trigger=repair and tr['initial_pass'] and tr['turns']<MAX_TURNS
            role='trigger_check' if can_trigger and j==0 else 'verify'
            result=await check(f'v{i}-{j}',original[i]['edit'],probes,role)
            status=result['status'] if col['base_ok'] else 'unverified'
        initial[i,j]=status
        if tr['initial_pass'] and status=='fail' and tr['reject_s'] is None:
            tr['reject_s']=pool.now()
        finished[i,j].set()

    async def retry(i):
        await ready[i].wait()
        tr = traces[i]
        if not repair or not tr['initial_pass'] or tr['turns']>=MAX_TURNS:
            return
        # Deterministic prefix in existing suite order, independent of Docker timing.
        # Other checks continue and are retained even after the first failure.
        for j in N:
            await finished[i,j].wait()
            if initial[i,j]=='fail':
                break
        else:
            return
        variant = original[j]['edit']['test']
        tr.update(trigger=j, repair_start_s=pool.now())
        evidence=private[f'v{i}-{j}']['observations']
        tr['evidence']=evidence
        prompt=task.repair(i,original[i]['edit'],j,variant,evidence,spec['feedback'])
        new = await propose(i,prompt,1)
        if not new:
            return
        # The four original test inputs are immutable across all repair strategies.
        tr.update(repaired=True,repaired_s=pool.now(),revision_local=new['result']['status']=='pass',
                  ast_changed=q.fingerprint(new['edit'])!=q.fingerprint(original[i]['edit']))
        async def recheck(j):
            await ready[j].wait()
            if j not in original:
                revised[i,j] = 'missing'
                return
            probes = task.column(j, original[j]['edit']['test'])
            result = await check(f'row{i}-{j}', new['edit'], probes, 'recheck')
            revised[i,j] = result['status'] if original[j]['base_ok'] else 'unverified'
        async with asyncio.TaskGroup() as group:
            for j in N:
                group.create_task(recheck(j))
        for j in N:
            await finished[i,j].wait()
        before=[initial[i,j] for j in N]
        after=[revised[i,j] for j in N]
        fixed=[j for j in N if before[j]=='fail' and after[j]=='pass']
        lost=[j for j in N if before[j]=='pass' and after[j]!='pass']
        promote=bool(fixed and not lost and tr['revision_local'])
        tr.update(revision_checks=after,fixed=fixed,lost=lost,promoted=promote,
                  trigger_fixed=tr['trigger'] in fixed,regressed=bool(lost or not tr['revision_local']))
        if promote:
            current[i]=new

    async with asyncio.TaskGroup() as group:
        for i in N:
            group.create_task(candidate(i))
        for i in N:
            for j in N:
                group.create_task(cross(i,j))
        for i in N:
            group.create_task(retry(i))

    eligible=[]
    for i,tr in enumerate(traces):
        before=[initial[i,j] for j in N]
        checks=tr['revision_checks'] if tr.get('promoted') else before
        tr.update(initial_checks=before,final_checks=checks,
                  local_pass=i in current and current[i]['result']['status']=='pass')
        tr['eligible']=tr['local_pass'] and all(x=='pass' for x in checks)
        if tr['eligible']:
            eligible.append(i)
    def signature(items):
        return {i:(q.fingerprint(item['edit']), item['edit']['test'], item['result']['status'])
                for i,item in sorted(items.items())}
    top, seen = [], set()
    for i in eligible:
        fp = q.fingerprint(current[i]['edit'])
        if fp not in seen:
            seen.add(fp)
            top.append(i)
    top = top[:3]
    chosen, fallback = None, False
    regression = holdout = 'not_run'
    if top:
        prompt = ('Choose the best fix. Return only its integer ID. Issue: '+case['issue'][:1500]+
                  '\nOptions: '+str([(i,4,current[i]['edit']['new'][:2000]) for i in top]))
        answer = await llm('select',prompt,seed,'select')
        fallback = not re.fullmatch(r'\s*\d{1,3}\s*',answer) or int(answer) not in top
        chosen = top[0] if fallback else int(answer)
        edit = current[chosen]['edit']
        regression = (await check('regression',edit,task.final,'regression'))['status']
        holdout = (await check('holdout',edit,task.held,'holdout'))['status']
    elapsed = pool.now()
    events=[e for e in pool.events if e['root']==index]
    gpu_events=[e for e in events if e['kind']=='gpu']
    cpu_events=[e for e in events if e['kind']=='cpu']
    tokens=sum(e['result']['output_tokens'] for e in gpu_events)
    if tokens>TOKEN_CAP:
        raise ValueError('Output budget exceeded')
    valid=(len(original)==4 and all(x['base_ok'] for x in original.values())
           and all(e['result']['status'] in ('pass','fail','test_error') for e in cpu_events))
    success=valid and regression==holdout=='pass'
    private['final']=current[chosen]['edit'] if success else None
    latest=max(t['freeze_s'] for t in traces)
    rejects=[t['reject_s'] for t in traces if t['reject_s'] is not None]
    row['metrics']=dict(elapsed_s=elapsed,valid=valid,success=success,
        within_budget=success and elapsed<=spec['deadline_s'],regression=regression,holdout=holdout,
        selected=chosen,fallback=fallback,initial_local=sum(t['initial_pass'] for t in traces),
        last_freeze_s=latest,first_failure_s=min(rejects,default=None),rejected=len(rejects),
        rejection_lead_s=latest-max(rejects) if rejects else None,
        repair_attempts=sum(t['trigger'] is not None for t in traces),
        revisions=sum(t['repaired'] for t in traces),eligible=len(eligible),
        rescued=sum(t['eligible'] and t.get('promoted',False) for t in traces),
        repaired_success=success and traces[chosen].get('promoted',False),
        repairs_before_freeze=sum(t['repaired'] and t['repaired_s']<latest for t in traces),
        checks=sum(e['role'] in ('verify','trigger_check') for e in cpu_events),
        rechecks=sum(e['role']=='recheck' for e in cpu_events),
        test_errors=sum(e['result']['status']=='test_error' for e in cpu_events),
        gpu_slot_s=sum(e['end']-e['start'] for e in gpu_events),
        reserved_core_s=sum(e['end']-e['start'] for e in cpu_events),
        cpu_wait_s=sum(e['wait'] for e in cpu_events),gpu_wait_s=sum(e['wait'] for e in gpu_events),
        output_tokens=tokens,input_tokens=sum(e['result']['input_tokens'] for e in gpu_events))
    for name in ('regressed','trigger_fixed','promoted','ast_changed'):
        row['metrics'][name]=sum(t.get(name,False) for t in traces)
    keys=('prompt_hash','output_hash','suite','status','failed_probes','observations','input_tokens','output_tokens')
    def fingerprint(events):
        return digest(sorted((e['id'],*(e['result'].get(k) for k in keys)) for e in events))
    revised_ids={f"{prefix}feedback{t['index']}-{h['call']}" for t in traces for h in t['history'] if h['revision']}
    initial_events=[e for e in events if e['id'] not in revised_ids and e['role'] in
                    ('generate','feedback','base','verify','trigger_check')]
    row.update(initial=digest((signature(original),fingerprint(initial_events))),
               final=digest(signature(current)),work=fingerprint(events))


async def execute(row,cases,engine,private,generate=text_request,tool=sandbox8.sandbox):
    spec=row['spec']
    policy=priority(spec['cpu'],spec['gpu'])
    overrides=dict(cpu=0,gpu=0)
    def choose(feasible,active,now):
        selected=policy(feasible,active,now)
        if selected is not feasible[0]:
            overrides[selected['kind']]+=1
        return selected
    pool=Pool([4,5,6,7],4,choose)
    jobs=[]
    row.update(jobs=jobs,events=pool.events,dispatch=pool.dispatch)
    async with asyncio.TaskGroup() as group:
        for i,item in enumerate(spec['jobs']):
            job={'spec':{**item,**{k:spec[k] for k in ('early','repair','feedback','deadline_s')}}}
            jobs.append(job)
            private[str(i)]={}
            group.create_task(workflow(job,cases[item['case']],engine,private[str(i)],pool,i,generate,tool))
    ms=[j['metrics'] for j in jobs]
    elapsed=[m['elapsed_s'] for m in ms]
    span=max(elapsed)
    metrics=pool.stats(elapsed)
    metrics.update(makespan_s=span,throughput=len(ms)/span,workflows=len(ms),
        valid=all(m['valid'] for m in ms),cpu_overrides=overrides['cpu'],gpu_overrides=overrides['gpu'])
    for field in ('success','within_budget','repaired_success','checks','rechecks','rejected','test_errors',
                  'repair_attempts','revisions','trigger_fixed','regressed','promoted','rescued','repairs_before_freeze',
                  'gpu_slot_s','input_tokens','output_tokens'):
        metrics[field]=sum(m[field] for m in ms)
    metrics['goodput']=metrics['within_budget']/span
    row['metrics']=metrics
    for key in ('work','initial','final'):
        row[key]=digest([j[key] for j in jobs])
