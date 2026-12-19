"""CodeMonkeys-inspired local issue workflows. No host execution of model output."""
import asyncio
import ast
import json
import re
from time import monotonic
from runtime8 import Pool, digest, text_request
from sandbox8 import sandbox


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
            final = job['role']=='select'
            left = state['remaining']
            if policy=='C' or policy=='G' or policy=='I':
                return int(interaction and policy in ('C','I'))+int(final and policy in ('G','I'))
            if policy=='K':
                return {'generate':5,'feedback':4,'base':3,'verify':2,'select':1}[job['role']]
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
        base_ok = {}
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

        async def check(label,role,edit):
            async def work(mask):
                result = await run_test(case,mask,edit,args.tool_timeout)
                record[label] = result
                return {k:v for k,v in result.items() if k!='tail'}
            return await pool.use('cpu',key+label,role,work,root=root)

        async def candidate(i):
            last = ''
            edit = None
            for turn in range(args.turns):
                text = await llm(f'-gen{i}-{turn}',generation(case,i,last),
                                 spec['seed']+i*97+turn,768,'generate')
                parsed = parse(text,case)
                if parsed is None:
                    last = 'Invalid response. Use valid JSON, a unique old substring and assert.'
                    record[f'-invalid{i}-{turn}'] = True
                    continue
                edit = parsed
                label = f'-feedback{i}-{turn}'
                result = await check(label,'feedback',edit)
                status = reference[key][label]['status'] if reference is not None else result['status']
                if status=='pass':
                    break
                last = 'Previous attempt: '+text[:1000]+'\nTest output: '+record[label]['tail'][-600:]
            if edit:
                base = await check(f'-base{i}','base',dict(edit,old='',new=''))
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
                result = await check(f'-v{i}-{j}','verify',dict(pairs[i],test=pairs[j]['test']))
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
        chosen = None
        fallback = False
        if top:
            prompt = ('Choose the best fix. Return only its integer ID. Issue: '+case['issue'][:1500]+
                      '\nOptions: '+str([(i,votes[i],pairs[i]['new'][:650]) for i in top]))
            text = await llm('-select',prompt,spec['seed'],40,'select')
            match = re.search(r'\b\d{1,3}\b',text)
            fallback = not match or int(match[0]) not in top
            chosen = top[0] if fallback else int(match[0])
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
    stats = pool.stats([c['done_s'] for c in issues])
    stats.update(timeouts=sum(e['result'].get('status')=='timeout' for e in pool.events),
                 test_s=sum(e['result'].get('test_s',0) for e in pool.events),
                 setup_s=sum(e['result'].get('setup_s',0) for e in pool.events))
    for field in ('valid','useful_tests','early','early_done','early_core_s','checks','verified_vote'):
        stats[field] = sum(c[field] for c in issues)
    stats['complete'] = all(c['valid']==n and c['useful_tests'] and c['verified_vote']
                            for c in issues) and not stats['timeouts']
    if reference is not None:
        stats['changed_tests'] = sum(
            rec['status']!=reference[k][label]['status']
            for k,values in frozen.items() for label,rec in values.items()
            if isinstance(rec,dict) and 'status' in rec)
        stats['complete'] &= not stats['changed_tests']
    row['metrics'] = stats
