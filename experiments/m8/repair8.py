"""CodeMonkeys-inspired local issue workflows. No host execution of model output."""
import asyncio
import ast
import json
import re
from time import monotonic
from runtime8 import Pool, digest, text_request
from sandbox8 import sandbox
import quality8
import quality22
import quality23


def parse(text,case):
    raw = text[text.find('{'):text.rfind('}')+1]
    try:
        data = json.loads(raw)
        edit = {k:data[k] for k in ('old','new','test')}
        if not all(isinstance(v,str) and v.strip() for v in edit.values()):
            return None
        if case['source'].count(edit['old'])!=1 or edit['old']==edit['new']:
            return None
        if not any(isinstance(x,ast.Assert) for x in ast.walk(ast.parse(edit['test']))):
            return None
        return edit
    except (ValueError,TypeError,KeyError,SyntaxError,RecursionError):
        return None


def ranking(matrix,n):
    votes = [sum(matrix[i,j]=='pass' for j in range(n)) for i in range(n)]
    return sorted(range(n),key=lambda i:(-votes[i],i)),votes


def scheduler(policy,states):
    partner = None
    def choose(jobs,running,now):
        nonlocal partner
        def score(job):
            state = states[job['root']]
            interaction = job['role'] in ('feedback','base')
            final = job['role'] in ('select','regression')
            left = state['remaining']
            if policy=='C' or policy=='G' or policy=='I':
                return int(interaction and policy in ('C','I'))+int(final and policy in ('G','I'))
            if policy=='K':
                return {'generate':5,'feedback':4,'base':3,'verify':2,'select':1,'regression':0}[job['role']]
            if policy=='J':
                # Value of unblocking a downstream stage, discounted by opposite-pool pressure.
                opposite = 'gpu' if job['kind']=='cpu' else 'cpu'
                busy = sum(j['kind']==opposite for j in running)
                waiting = sum(j['kind']==opposite for j in jobs)
                children = state['frozen']*2+1 if interaction else 1
                if job['role']=='verify':
                    children = 1/max(1,left)
                return (8*final + 3/(1+left) + children/(1+busy+waiting)
                        + (now-job['ready'])/10)
            return 0
        if policy=='J':
            # Reserve the second member only if it is still eligible in this dispatch.
            if partner is not None:
                chosen,first = partner
                partner = None
                if any(j is first for j in running) and any(j is chosen for j in jobs):
                    return chosen
            cpu = [j for j in jobs if j['kind']=='cpu']
            gpu = [j for j in jobs if j['kind']=='gpu']
            if cpu and gpu:
                values = {j['id']:score(j) for j in jobs}
                def joint(pair):
                    c,g = pair
                    # Reduce the tail of one fork-join when both pools can advance it.
                    same = c['root']==g['root']
                    left = states[c['root']]['remaining']
                    bonus = 2/(1+left) if same else 0
                    return values[c['id']]+values[g['id']]+bonus
                first,second = max(((c,g) for c in cpu for g in gpu),key=joint)
                partner = (second,first)
                return first
        return max([j for j in jobs if j['kind']==jobs[0]['kind']],key=score)
    return choose


def generation(case,i,last):
    return ('Solve this Python repository issue. Return only a JSON object with string keys '
            '"old", "new", "test". old must be one exact, unique substring of the shown file. '
            'new replaces it including indentation. test is a standalone runnable Python script '
            'importing the project and using assert to reproduce the bug, failing before the fix '
            'and passing afterwards. No pytest fixtures, external network or shell. Use local mocks '
            'or prepare a request without sending it. Escape newlines in JSON. '
            f'Approach {i+1}.\nIssue: {case["issue"][:2300]}\nFile: {case["file"]}\n'
            f'{case["source"][:4600]}\n{last}')


async def execute(row,cfg,engine,args,cases,folder,reference=None,run_test=sandbox,generate=text_request):
    spec = row['spec']
    n = args.candidates
    v23 = args.quality == quality23.VERSION
    v22 = args.quality == quality22.VERSION or v23
    v2 = args.quality == 'v2' or v22
    protocol = quality22 if v22 else quality8
    states = [dict(remaining=n*n,frozen=0) for _ in cases]
    pool = Pool(cfg['tool'],args.slots,scheduler(spec['policy'],states))
    row.update(events=pool.events,dispatch=pool.dispatch,issues=[])
    pool.zero = row['zero'] = monotonic()
    frozen = {}
    async def issue(root,case):
        key = case['id']
        record = frozen[key] = {}
        record['localization'] = {k:case[k] for k in ('file','offset','source') if k in case}
        state = states[root]
        pairs, times, matrix = {},{},{}
        base_ok, feedback_ok, parse_log = {}, {}, {}
        histories = [[] for _ in range(n)]
        ready = [asyncio.Event() for _ in range(n)]
        shared = asyncio.Event()

        async def llm(label,prompt,seed,limit,role):
            async def work(_):
                nonlocal prompt
                if reference is not None:
                    rec = reference[key][label]
                    # Replay original prompt, exact number of decode tokens, freeze semantics.
                    from runtime8 import replay_request
                    info = await replay_request(engine,rec,key+label,pool.zero)
                    record[label] = rec
                else:
                    text,info = await generate(engine,prompt,key+label,seed,limit,pool.zero)
                    record[label] = dict(text=text,prompt=prompt,length=info['output_tokens'])
                return info
            await pool.use('gpu',key+label,role,work,root=root)
            return record[label]['text']

        async def check(label,role,edit,slot):
            if v2:
                probes = (quality22.probes_for(role,slot,edit['test']) if v22 else
                          quality8.probes_for(n,role,slot,edit['test']))
                with_file = not v22 or role=='regression'
                observe = v23 and role=='feedback'
                edit = dict(edit,test=quality8.harness(probes,with_file=with_file,observe=observe))
            async def work(mask):
                result = await run_test(case,mask,edit,args.tool_timeout)
                if v2:
                    result = quality8.checked(result,probes,with_file=with_file)
                    if observe:
                        quality23.observe(result)
                    if v22:
                        result['suite'] = digest(edit['test'])
                        result['probes'] = sorted(probes) + (['file_body'] if with_file else [])
                record[label] = result
                return {k:v for k,v in result.items() if k!='tail'}
            return await pool.use('cpu',key+label,role,work,root=root)

        async def candidate(i):
            last = ''
            edit = None
            retries = functional = 0
            intervened = False
            format_hint = ''
            budget = args.format_retries if v22 else 0
            for turn in range(args.turns+budget):
                prompt = protocol.prompt(case,i,last+format_hint) if v2 else generation(case,i,last)
                text = await llm(f'-gen{i}-{turn}',prompt,
                                 spec['seed']+i*97+turn,768,'generate')
                if v2:
                    parsed,reason = protocol.parse_detail(text,case)
                    parse_log[f'{i}-{turn}'] = dict(accepted=parsed is not None,detail=reason)
                    if v22:
                        parse_log[f'{i}-{turn}'].update(functional_turn=functional+1,
                                                        format_retry=bool(format_hint))
                    if v23:
                        parse_log[f'{i}-{turn}']['intervention'] = intervened
                else:
                    parsed = parse(text,case)
                if parsed is None:
                    hint = (f'Invalid reply ({reason}). Return only {{"body":"...","test":"plain"}}. '
                            'No def or imports. Include the entire indented logic inside body.'
                            if v2 else 'Invalid response. Use valid JSON, a unique old substring and assert.')
                    record[f'-invalid{i}-{turn}'] = True
                    if v22:
                        if retries>=budget:
                            break
                        format_hint = '\n'+hint
                        retries += 1
                    else:
                        last = hint
                    continue
                edit = parsed
                functional += 1
                format_hint = ''
                label = f'-feedback{i}-{turn}'
                result = await check(label,'feedback',edit,i)
                if v2:
                    feedback_ok[i] = result['status']=='pass'
                if v23:
                    intervene = quality23.progress(histories[i],edit,result,spec['arm'],i,turn,
                                                   record[f'-gen{i}-{turn}']['length'],intervened)
                status = reference[key][label]['status'] if reference is not None else result['status']
                if status=='pass' or functional>=args.turns:
                    break
                if v23:
                    intervened = intervene
                    last = quality23.feedback(spec['arm'],edit,record[label],intervene,histories[i])
                else:
                    last = (quality8.feedback(edit,record[label],local_only=v22) if v2 else
                            'Previous attempt: '+text[:1000]+'\nTest output: '+record[label]['tail'][-600:])
            if edit:
                base = await check(f'-base{i}','base',dict(edit,old='',new=''),i)
                if v22:
                    probes = quality22.column(i,edit['test'])
                    base_ok[i] = quality22.matches(base,quality22.expected_base(probes))
                elif v2:
                    probes = quality8.probes_for(n,'base',i,edit['test'])
                    base_ok[i] = (base['status']=='fail' and
                                  base['failed_probes']==quality8.original_failures(probes))
                else:
                    base_ok[i] = base['status']=='fail' and 'AssertionError' in record[f'-base{i}']['tail']
                pairs[i] = edit
            times[i] = pool.now()
            state['frozen'] += 1
            ready[i].set()
            if len(times)==n:
                shared.set()

        async def cross(i,j):
            if spec['policy']=='S':
                await shared.wait()
            await ready[i].wait()
            await ready[j].wait()
            if i not in pairs or j not in pairs:
                status = 'invalid'
            else:
                result = await check(f'-v{i}-{j}','verify',dict(pairs[i],test=pairs[j]['test']),j)
                status = result['status']
            matrix[i,j] = status
            state['remaining'] -= 1

        async with asyncio.TaskGroup() as group:
            for i in range(n):
                group.create_task(candidate(i))
            for i in range(n):
                for j in range(n):
                    group.create_task(cross(i,j))
        join = pool.now()
        usable = {k:v if base_ok.get(k[1]) else 'unverified' for k,v in matrix.items()}
        order,votes = ranking(usable,n)
        top = [i for i in order if i in pairs][:3]
        if v2:
            # Preserve all n*n scheduled checks, even for duplicate methods.
            fingerprints = {i:quality8.fingerprint(pairs[i]) for i in sorted(pairs)}
            eligible = [i for i in order if votes[i]==n and feedback_ok.get(i)]
            top = []
            seen = set()
            for i in eligible:
                if fingerprints[i] not in seen:
                    seen.add(fingerprints[i])
                    top.append(i)
            top = top[:3]
        if v22:
            # Replay the recorded selection even under test drift. Mismatches
            # invalidate the trial without dropping the last two timed tasks.
            if reference is not None:
                top = reference[key]['shortlist']
            record['shortlist'] = top
        chosen = None
        fallback = False
        if top:
            prompt = ('Choose the best fix. Return only its integer ID. Issue: '+case['issue'][:1500]+
                      '\nOptions: '+str([(i,votes[i],pairs[i]['new'][:2000 if v2 else 650]) for i in top]))
            text = await llm('-select',prompt,spec['seed'],40,'select')
            match = re.fullmatch(r'\s*(\d{1,3})\s*',text) if v2 else re.search(r'\b\d{1,3}\b',text)
            fallback = not match or int(match[0]) not in top
            chosen = top[0] if fallback else int(match[0])
        selected = chosen
        regression = 'not_run'
        if v22 and selected is not None:
            final_test = await check('-regression','regression',pairs[selected],selected)
            regression = final_test['status']
            if regression!='pass' or selected not in eligible:
                chosen = None
        done = pool.now()
        last = max(times.values())
        checks = [j for j in pool.events if j['root']==root and j['role']=='verify']
        row['issues'].append(dict(id=key,done_s=done,join_s=join,freeze=times,
            early=sum(e['start']<last for e in checks),early_done=sum(e['end']<last for e in checks),
            early_core_s=sum(max(0,min(last,e['end'])-e['start']) for e in checks),
            verify_tail_s=join-last,checks=len(checks),valid=len(pairs),useful_tests=sum(base_ok.values()),
            votes=votes,chosen=chosen,fallback=fallback,verified_vote=chosen is not None and votes[chosen]>0,
            matrix=[[matrix[i,j] for j in range(n)] for i in range(n)]))
        record['final'] = pairs.get(chosen)
        if v23:
            row['issues'][-1]['progress'] = [s for history in histories for s in history]
        if v2:
            distinguishing = sum(base_ok.get(j,False) and
                                 {matrix[i,j] for i in pairs} >= {'pass','fail'} for j in pairs)
            row['issues'][-1].update(
                parse_log=parse_log,
                unique_patches=len(set(fingerprints.values())), patch_hashes=fingerprints,
                distinguishing_tests=distinguishing,
                test_variants={i:pairs[i]['test'] for i in sorted(pairs)},
                eligible=eligible, base_ok=base_ok, feedback_ok=feedback_ok,
                qualified_candidates=len(eligible),
                decision='no_valid_patch' if not pairs else 'verified' if chosen is not None else
                         'regression_failed' if regression not in ('not_run','pass') else
                         'zero_votes' if not any(votes) else 'no_full_pass')
            if v22:
                # Count newly detected failures only after a successful local check.
                local = [i for i in sorted(pairs) if feedback_ok.get(i)]
                caught = [i for i in local if any(base_ok.get(j) and matrix[i,j]=='fail'
                                                  for j in range(n))]
                row['issues'][-1].update(selected=selected,regression=regression,
                    local_passed=len(local),newly_rejected=len(caught),
                    newly_rejected_ids=caught,
                    cross_rejections={quality22.GROUPS[j]:[i for i in local
                        if base_ok.get(j) and matrix[i,j]=='fail'] for j in range(n)})

    try:
        async with asyncio.TaskGroup() as group:
            for idx,case in enumerate(cases):
                group.create_task(issue(idx,case))
    finally:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'artifacts.json').write_text(json.dumps(frozen,sort_keys=True),encoding='utf8')
    issues = sorted(row['issues'],key=lambda x:x['id'])
    row['work'] = sorted((k,label,rec['text'],rec['length']) if 'text' in rec else
                         (k,label,rec['status'],0) for k,values in frozen.items()
                         for label,rec in values.items() if isinstance(rec,dict)
                         and label not in ('final','localization'))
    row['work'] = digest([row['work'],[(x['votes'],x['chosen']) for x in issues]])
    if v2:
        details = sorted((k,label,digest(rec.get('prompt')),rec.get('failed_probes'))
                         for k,values in frozen.items() for label,rec in values.items()
                         if label.startswith('-') and isinstance(rec,dict))
        row['work'] = digest([row['work'],details])
    stats = pool.stats([c['done_s'] for c in issues])
    stats.update(timeouts=sum(e['result'].get('status')=='timeout' for e in pool.events),
                 test_s=sum(e['result'].get('test_s',0) for e in pool.events),
                 setup_s=sum(e['result'].get('setup_s',0) for e in pool.events))
    for field in ('valid','useful_tests','early','early_done','early_core_s','checks','verified_vote'):
        stats[field] = sum(c[field] for c in issues)
    stats['complete'] = all(c['valid']==n and c['useful_tests'] and c['verified_vote']
                            for c in issues) and not stats['timeouts']
    if v2:
        stats['quality'] = args.quality
        for field in ('unique_patches','qualified_candidates','distinguishing_tests'):
            stats[field] = sum(c[field] for c in issues)
        stats['invalid_generations'] = sum(label.startswith('-invalid')
                                           for rec in frozen.values() for label in rec)
        stats['test_errors'] = sum(e['result'].get('status') in ('protocol_error','test_error','invalid_edit')
                                   for e in pool.events)
        stats['complete'] &= all(c['checks']==n*n and c['useful_tests']==n for c in issues)
        # Syntax/runtime errors in a rejected candidate can be valid feedback.
        stats['complete'] &= not any(e['result'].get('status')=='protocol_error' for e in pool.events)
        if v22:
            gen = [e for e in pool.events if e['role']=='generate']
            retry_ids = {x['id']+'-gen'+k for x in issues for k,v in x['parse_log'].items()
                         if v['format_retry']}
            extra = [e for e in gen if e['id'] in retry_ids]
            invalid_ids = {x['id']+'-gen'+k for x in issues for k,v in x['parse_log'].items()
                           if not v['accepted']}
            stats.update(functional_turns=sum(e['role']=='feedback' for e in pool.events),
                         generation_tokens=sum(e['result']['output_tokens'] for e in gen),
                         invalid_tokens=sum(e['result']['output_tokens'] for e in gen if e['id'] in invalid_ids),
                         format_retries=len(extra),
                         retry_slot_s=sum(e['end']-e['start'] for e in extra),
                         retry_tokens=sum(e['result']['output_tokens'] for e in extra),
                         local_passed=sum(x['local_passed'] for x in issues),
                         newly_rejected=sum(x['newly_rejected'] for x in issues),
                         regression_passed=sum(x['regression']=='pass' for x in issues))
            stats['complete'] &= stats['regression_passed']==len(issues)
    if reference is not None:
        def outcomes(records):
            return {(k,label):(rec['status'],rec.get('failed_probes'),rec.get('observations'))
                    for k in frozen for label,rec in records[k].items()
                    if isinstance(rec,dict) and 'status' in rec}
        actual,expected = outcomes(frozen),outcomes(reference)
        stats['changed_tests'] = sum(actual.get(k)!=expected.get(k) for k in actual.keys() | expected.keys())
        stats['complete'] &= not stats['changed_tests']
        if v2:
            stats['changed_final'] = sum(frozen[k]['final']!=reference[k]['final'] for k in frozen)
            stats['complete'] &= not stats['changed_final']
            if v22:
                stats['changed_suites'] = sum(rec.get('suite')!=reference[k].get(label,{}).get('suite')
                    for k,values in frozen.items() for label,rec in values.items()
                    if isinstance(rec,dict) and 'status' in rec)
                stats['complete'] &= not stats['changed_suites']
    if v23:
        capture = frozen[issues[0]['id']]
        first = [capture[f'-gen{i}-0'] for i in range(n)]
        stats['first_prompts'] = digest([r['prompt'] for r in first])
        stats['first_outputs'] = digest([r['text'] for r in first])
        quality23.metrics(row,stats)
    row['metrics'] = stats
