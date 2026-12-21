"""Online 2x2 experiment. Generated edits are only executed by sandbox8."""
import asyncio
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
M8 = HERE.parent/'m8'
sys.path.insert(0, str(M8))
import quality8 as q
import quality22 as local
import quality23 as obs
import sandbox8
from runtime8 import Pool, digest, text_request

N = range(4)
MAX_TURNS, MAX_FORMAT, MAX_OUTPUT = 3, 2, 768
TOKEN_CAP = len(N)*(MAX_TURNS+MAX_FORMAT)*MAX_OUTPUT+40
# Never passed to the generator, feedback or selector.
HOLDOUT = {
    'held_get_body_query': ('GET', 'elevenchars', None, '11'),
    'held_head_body_plain': ('HEAD', 'abcd', None, '4'),
    'held_get_header_plain': ('GET', None, '28', '28'),
    'held_head_header_query': ('HEAD', None, '91', '91'),
    'held_patch_empty_plain': ('PATCH', None, None, '0'),
    'held_put_body_query': ('PUT', 'abcdefgh', None, '8'),
}


async def calibrate(case, tool=sandbox8.sandbox):
    controls = await local.calibrate(case, 4, 45, tool, observer=obs.observe)
    development = list(local.LOCAL.values())+list(local.FINAL.values())
    for j in N:
        for variant in q.VARIANTS:
            development.extend(local.column(j, variant).values())
    if set(development).intersection(HOLDOUT.values()):
        raise ValueError('Overlapping held-out inputs')
    program = q.harness(HOLDOUT, with_file=False)
    ref = q.reference_edit(case)
    delete = dict(old=ref['old'], new=q.SIGNATURE+"        self.headers.pop('Content-Length', None)")
    outcomes = {}
    for name, edit, expected in [('base', dict(old='', new=''), local.expected_base(HOLDOUT)),
                                 ('reference', ref, []), ('delete_all', delete, sorted(HOLDOUT))]:
        result = q.checked(await tool(case, [4], dict(edit, test=program), 45), HOLDOUT, with_file=False)
        if not local.matches(result, expected):
            raise ValueError(f'holdout/{name}: {result}')
        outcomes[name] = result['failed_probes']
    controls['suites']['holdout'] = dict(program=digest(program), controls=outcomes)
    return controls


def repair_prompt(case, i, edit, j, variant):
    verb, body, supplied, expected = next(iter(local.column(j, variant).values()))
    return local.prompt(case, i, 'Previous body:\n'+edit['new'][len(q.SIGNATURE):]+
        '\nThis method passed the local checks but failed one additional offline check. '
        f'Method={verb}, body={body!r}, supplied Content-Length={supplied!r}, '
        f'query={variant=="query"}, expected Content-Length={expected!r} (None means absent). '
        'Fix this failure while keeping passing cases correct. Return the entire revised body and test.')


async def execute(row, case, engine, private, generate=text_request, tool=sandbox8.sandbox):
    spec = row['spec']
    arm, seed = spec['arm'], spec['seed']
    early, repair = arm in 'BD', arm in 'CD'
    pool = Pool([4,5,6,7], 4)
    row.update(events=pool.events, dispatch=pool.dispatch)
    original, current = {}, {}
    ready = [asyncio.Event() for _ in N]
    barrier = asyncio.Event()
    finished = {(i,j):asyncio.Event() for i in N for j in N}
    initial, revised = {}, {}
    traces = [dict(index=i, calls=0, turns=0, format_errors=0, history=[], repaired=False,
                   trigger=None, reject_s=None, repair_start_s=None) for i in N]
    row['candidates'] = traces
    prefix = case['id']+'-'

    async def llm(label, prompt, rng, role):
        limit = 40 if role=='select' else MAX_OUTPUT
        async def work(_):
            text, info = await generate(engine, prompt, prefix+label, rng, limit, pool.zero)
            if not 0 < info['output_tokens'] <= limit:
                raise ValueError('Generation exceeded budget')
            private[label] = dict(prompt=prompt, text=text, seed=rng)
            return info
        await pool.use('gpu', prefix+label, role, work)
        return private[label]['text']

    async def check(label, edit, probes, role):
        file_test = role=='regression'
        feedback = role=='feedback'
        program = q.harness(probes, with_file=file_test, observe=feedback)
        async def work(mask):
            result = q.checked(await tool(case, mask, dict(edit, test=program), 45),
                               probes, with_file=file_test)
            if feedback:
                obs.observe(result)
            private[label] = result
            return dict({k:v for k,v in result.items() if k!='tail'},
                        probes=sorted(probes), suite=digest(program))
        return await pool.use('cpu', prefix+label, role, work)

    async def propose(i, prompt, revision):
        tr = traces[i]
        hint = ''
        while tr['calls'] < MAX_TURNS+MAX_FORMAT and tr['turns'] < MAX_TURNS:
            k = tr['calls']
            tr['calls'] += 1
            text = await llm(f'gen{i}-{k}', prompt+hint, seed+97*i+k,
                             'repair' if revision else 'generate')
            edit, reason = local.parse_detail(text, case)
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
            result = await check(f'feedback{i}-{k}', edit, local.LOCAL, 'feedback')
            entry.update(ast=q.fingerprint(edit), variant=edit['test'], status=result['status'],
                         failures=result['failed_probes'])
            return dict(edit=edit, result=result, version=revision)
        return None

    async def base(i, item):
        probes = local.column(i, item['edit']['test'])
        result = await check(f"base{i}-{item['version']}", dict(old='', new=''), probes, 'base')
        return local.matches(result, local.expected_base(probes))

    async def candidate(i):
        history, last, item = [], '', None
        tr = traces[i]
        for _ in range(MAX_TURNS):
            proposal = await propose(i, local.prompt(case, i, last), 0)
            if proposal is None:
                break
            item = proposal
            edit, result = item['edit'], item['result']
            if result['status']=='pass':
                break
            history.append(dict(observations=result.get('observations', {})))
            # Same local feedback as M8-R v2.3 arm D.
            full = private[f"feedback{i}-{tr['calls']-1}"]
            last = obs.feedback('D', edit, full, False, history)
        if item:
            item['base_ok'] = await base(i, item)
            original[i] = current[i] = item
        tr.update(freeze_s=pool.now(), initial_pass=bool(item and item['result']['status']=='pass'))
        ready[i].set()
        if all(x.is_set() for x in ready):
            barrier.set()

    async def cell(i, j, source, label):
        if i not in source or j not in source:
            return 'missing'
        col = source[j]
        probes = local.column(j, col['edit']['test'])
        result = await check(f'{label}{i}-{j}', source[i]['edit'], probes,
                             'verify' if label=='v' else 'recheck')
        return result['status'] if col['base_ok'] else 'unverified'

    async def cross(i,j):
        if not early:
            await barrier.wait()
        await ready[i].wait()
        await ready[j].wait()
        status = initial[i,j] = await cell(i,j,original,'v')
        tr = traces[i]
        if tr['initial_pass'] and status=='fail' and tr['reject_s'] is None:
            tr['reject_s'] = pool.now()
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
        new = await propose(i, repair_prompt(case,i,original[i]['edit'],j,variant), 1)
        if not new:
            return
        changed = new['edit']['test'] != original[i]['edit']['test']
        new['base_ok'] = await base(i,new) if changed else original[i]['base_ok']
        current[i] = new
        tr.update(repaired=True, changed_column=changed, repaired_s=pool.now())
        # Check the new row against all original columns, including the failure
        # shown in the prompt. Changing a variant cannot remove a failing test.
        async def recheck(j):
            await ready[j].wait()
            if j not in original:
                revised[i,j] = 'missing'
                return
            probes = local.column(j, original[j]['edit']['test'])
            result = await check(f'row{i}-{j}', new['edit'], probes, 'recheck')
            revised[i,j] = result['status'] if original[j]['base_ok'] else 'unverified'
        async with asyncio.TaskGroup() as group:
            for j in N:
                group.create_task(recheck(j))

    async with asyncio.TaskGroup() as group:
        for i in N:
            group.create_task(candidate(i))
        for i in N:
            for j in N:
                group.create_task(cross(i,j))
        for i in N:
            group.create_task(retry(i))

    # Replacing j's test invalidates column j, including other repaired rows.
    # Keep every original variant as a guard as well.
    final = {**initial, **revised}
    async def refresh(i,j):
        final[i,j] = await cell(i,j,current,'col')
    async with asyncio.TaskGroup() as group:
        for j in N:
            if traces[j].get('changed_column'):
                for i in N:
                    group.create_task(refresh(i,j))
    eligible = []
    for i, tr in enumerate(traces):
        tr.update(initial_checks=[initial[i,j] for j in N], final_checks=[final[i,j] for j in N],
                  local_pass=i in current and current[i]['result']['status']=='pass')
        tr['guard_checks'] = [revised.get((i,j),initial[i,j]) for j in N]
        tr['eligible'] = tr['local_pass'] and all(x=='pass' for x in tr['final_checks']+tr['guard_checks'])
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
        regression = (await check('regression',edit,local.FINAL,'regression'))['status']
        holdout = (await check('holdout',edit,HOLDOUT,'holdout'))['status']
    elapsed = pool.now()
    events = pool.events
    gpu_events = [e for e in events if e['kind']=='gpu']
    checks = [e for e in events if e['kind']=='cpu']
    tokens = sum(e['result']['output_tokens'] for e in gpu_events)
    if tokens>TOKEN_CAP:
        raise ValueError('Token budget exceeded')
    valid = (len(original)==4 and all(x['base_ok'] for x in [*original.values(),*current.values()])
             and not any(e['result']['status'] in ('protocol_error','timeout','invalid_edit') for e in checks))
    success = valid and regression==holdout=='pass'
    private['final'] = current[chosen]['edit'] if success else None
    latest = max(tr['freeze_s'] for tr in traces)
    reject = [tr['reject_s'] for tr in traces if tr['reject_s'] is not None]
    m = pool.stats([elapsed])
    m.update(success=success, within_budget=success and elapsed<=spec['deadline_s'],
             valid=valid, regression=regression, holdout=holdout, selected=chosen, fallback=fallback,
             initial_local=sum(t['initial_pass'] for t in traces), rejected=len(reject),
             first_failure_s=min(reject,default=None), last_rejection_s=max(reject,default=None),
             rejection_lead_s=latest-max(reject) if reject else None, last_freeze_s=latest,
             late_branch_s=max((t['freeze_s'] for t in traces if not t['initial_pass']),default=None),
             early_checks=sum(e['role']=='verify' and e['start']<latest for e in checks),
             repair_attempts=sum(t['trigger'] is not None for t in traces),
             revisions=len(revised)//4, rescued=sum(t['repaired'] and t['eligible'] for t in traces),
             repaired_success=bool(success and traces[chosen]['repaired']),
             repairs_before_freeze=sum(t['repaired'] and t['repaired_s']<latest for t in traces),
             first_repair_s=min((e['start'] for e in gpu_events if e['role']=='repair'),default=None),
             eligible=len(eligible), checks=sum(e['role']=='verify' for e in checks),
             rechecks=sum(e['role']=='recheck' for e in checks),
             test_errors=sum(e['result']['status']=='test_error' for e in checks),
             input_tokens=sum(e['result']['input_tokens'] for e in gpu_events), output_tokens=tokens,
             gpu_slot_s=sum(e['end']-e['start'] for e in gpu_events),
             repair_slot_s=sum(e['end']-e['start'] for e in gpu_events if e['role']=='repair'))
    row.update(metrics=m, initial=digest(signature(original)), final=digest(signature(current)),
               work=digest(sorted((e['id'],e['result'].get('prompt_hash'),e['result'].get('output_hash'),
                    e['result'].get('suite'),e['result'].get('status'),e['result'].get('failed_probes'),
                    e['result'].get('input_tokens'),e['result'].get('output_tokens')) for e in events)))
