"""M8-R v2.2: localized feedback, disjoint cross checks and a final regression gate."""
import json
import re
import quality8 as q
from runtime8 import digest

VERSION = 'v2.2'
# Keep keys compatible with q.feedback. Only these three outcomes reach repair prompts.
LOCAL = {'0_plain': ('GET', None, None, None),
         'get_explicit': q.GUARDS['get_explicit'], 'post_bytes': q.GUARDS['post_bytes']}
GROUPS = ('get_bytes', 'head_absent', 'head_explicit', 'post_empty')
# Fresh sandbox, full coverage of the historical v2.1 suite plus unseen combinations.
FINAL = {**q.triggers(4), **q.GUARDS,
         'final_head_bytes': ('HEAD', 'sample', None, '6'),
         'final_head_explicit': ('HEAD', None, '41', '41'),
         'final_put_empty': ('PUT', None, None, '0'),
         'final_patch_bytes': ('PATCH', 'abcdefg', None, '7')}


def column(slot, variant):
    if variant not in q.VARIANTS:
        raise ValueError('Unknown verification variant')
    query = variant == 'query'
    cases = [('GET', 'payload' if query else 'data', None, '7' if query else '4'),
             ('HEAD', None, None, None),
             ('HEAD', None, '73' if query else '37', '73' if query else '37'),
             ('POST', None, None, '0')]
    return {GROUPS[slot]+'_'+variant: cases[slot]}


def probes_for(role, slot, variant):
    if role == 'feedback':
        return LOCAL
    if role == 'regression':
        return FINAL
    if role in ('verify','base'):
        return column(slot,variant)
    raise ValueError(role)


def expected_base(probes):
    # The original always inserts zero for bodyless GET/HEAD, including explicit headers.
    return sorted(k for k,(verb,data,_,_) in probes.items()
                  if verb in ('GET','HEAD') and data is None)


def matches(result, expected):
    return (result['status']==('fail' if expected else 'pass')
            and result['failed_probes']==expected)


async def calibrate(case, core, timeout, sandbox, *, observer=None):
    ref = q.reference_edit(case)
    delete = dict(old=ref['old'],new=q.SIGNATURE+"        self.headers.pop('Content-Length', None)")
    cross = {k:v for i in range(4) for var in q.VARIANTS for k,v in column(i,var).items()}
    if set(LOCAL.values()) & set(cross.values()):
        raise ValueError('Cross inputs leaked into feedback')
    report = dict(version=VERSION,case=case['id'],image=case['image_id'],suites={})
    for stage,probes in [('feedback',LOCAL),('cross',cross),('regression',FINAL)]:
        with_file = stage=='regression'
        observe = observer is not None and stage=='feedback'
        program = q.harness(probes,with_file=with_file,observe=observe)
        failures = [k for k,(_,_,_,expected) in probes.items() if expected is not None]
        if with_file:
            failures.append('file_body')
        checks = {}
        for name,edit,expected in [('base',dict(old='',new=''),expected_base(probes)),
                                   ('reference',ref,[]),('delete_all',delete,sorted(failures))]:
            result = q.checked(await sandbox(case,[core],dict(edit,test=program),timeout),
                               probes,with_file=with_file)
            if observe:
                observer(result)
            if not matches(result,expected):
                raise ValueError(f'{stage}/{name}: expected {expected}, got {result["status"]} '
                                 f'{result["failed_probes"]} {result.get("tail","")[-500:]}')
            checks[name] = result['failed_probes']
        report['suites'][stage] = dict(program=digest(program),controls=checks)
    return report


def parse_detail(text, case):
    """Accept mixed code + JSON only if both independently pass and have identical ASTs."""
    raw = text.strip().replace('\r\n','\n').replace('\r','\n')
    fence = '```'
    mixed = re.fullmatch(r'```(?:python|py)[ \t]*\n(.*?)\n```\s*(\{.*\}|```json\s.*```)',
                         raw,re.S|re.I)
    code = None
    if mixed:
        code,_ = q.parse_detail(fence+'python\n'+mixed[1]+'\n'+fence,case)
        if code is None:
            return None,'invalid_code_block'
        raw = mixed[2]
    wrapped = re.fullmatch(r'```json\s+(.*?)\s*```',raw,re.S|re.I)
    if wrapped:
        raw = wrapped[1]
    normalized = False
    if raw.startswith('{'):
        try:
            obj = json.loads(raw)
        except (ValueError,RecursionError) as exc:
            return None,type(exc).__name__
        if isinstance(obj,dict) and isinstance(obj.get('body'),str) and '\r' in obj['body']:
            obj['body'] = obj['body'].replace('\r\n','\n').replace('\r','\n')
            raw = json.dumps(obj)
            normalized = True
    edit,reason = q.parse_detail(raw,case)
    if edit and code:
        if q.fingerprint(edit)!=q.fingerprint(code):
            return None,'conflicting_blocks'
        reason = 'matched_code_json'
    return edit,reason+('_normalized' if normalized and edit else '')


def prompt(case,i,last):
    approaches = ('Minimize the diff.', 'Distinguish a missing body from a nonempty body.',
                  'Check whether a caller supplied the header.', 'Avoid changing file handling.')
    return ('Repair the Python method. Return only one JSON object with two keys. '
            '"body" is the complete method body, starting at column zero with four-space '
            'indentation and escaped newlines. "test" chooses "plain" or "query". '
            'No markdown, def, imports or test scripts. Keep changes local. '
            'Consider GET and HEAD. Do not confuse skipping a default header with deleting a header. '
            'Preserve existing payload length calculation, explicit headers, and other methods. '
            'Use only the original operations, self.method and self.headers. '
            + approaches[i] + '\nIssue: ' + case['issue'][:1800]
            + '\nOriginal method:\n'+q.method(case)+'\n'+last
            + '\nOutput format: {"body":"<method body only>","test":"plain"}')
