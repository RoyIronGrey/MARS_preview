"""M8-R v2. Fixed Requests probes, bounded method edits and pre-timing controls."""
import ast
import json
import textwrap

from runtime8 import digest

CASE = 'psf__requests-1142'
BASE = '22623bd8c265b78b161542663ee980738441c307'
SIGNATURE = '    def prepare_content_length(self, body):\n'
VARIANTS = ('plain', 'query')
# (method, request body, explicit length, expected prepared length)
GUARDS = {
    'post_empty': ('POST', None, None, '0'),
    'post_bytes': ('POST', 'abc', None, '3'),
    'put_bytes': ('PUT', 'hello', None, '5'),
    'get_explicit': ('GET', None, '100', '100'),
    'get_bytes': ('GET', 'data', None, '4'),
}
# The explicit header is also overwritten by the original unconditional default.
REGRESSIONS = set(GUARDS) - {'get_explicit'}
MARK = 'M8R2_RESULT='


def method(case):
    if (case['id'], case['file'], case['base']) != (CASE, 'requests/models.py', BASE):
        raise ValueError(f'v2 only supports {CASE} at {BASE}. Check --issues and --limit 1.')
    source = case['source']
    start = source.index(SIGNATURE)
    end = source.index('\n    def prepare_auth(', start)
    return source[start:end].rstrip()


def triggers(n):
    return {f'{i}_{variant}': ('GET' if i % 2 == 0 else 'HEAD', None, None, None)
            for i in range(n) for variant in VARIANTS}


def harness(probes):
    """Only fixed data from this module are interpolated into the sandbox program."""
    return f"probes = {probes!r}\n" + r'''
import io
import json
import requests
from pathlib import Path

if Path(requests.models.__file__).resolve() != Path('requests/models.py').resolve():
    raise RuntimeError('Wrong Requests checkout')

def matches_length(headers, expected):
    # Requests 22623bd8 caches lower-case keys. Inherited dict.pop can leave
    # that index stale, so both "in" and get() can disagree with actual items.
    values = [v for k, v in headers.items() if k.lower() == 'content-length']
    return values == ([] if expected is None else [expected])

out = {}
for name, (verb, data, header, expected) in probes.items():
    headers = {} if header is None else {'Content-Length': header}
    url = 'http://example.invalid/' + name.split('_')[0]
    params = {'q': 'a b'} if name.endswith('_query') else None
    # In this revision explicit data=None becomes [] and enters the stream
    # path. Omit it entirely to exercise the default non-streaming path.
    kwargs = {} if data is None else {'data': data.encode('ascii')}
    req = requests.Request(verb, url, headers=headers, params=params, **kwargs).prepare()
    if req.method != verb:
        raise RuntimeError('Unexpected request method')
    out[name] = matches_length(req.headers, expected)
# Exercise this method directly for seekable bodies. prepare_body can bypass it.
stream = io.BytesIO(b'abcdef')
req = requests.Request('POST', 'http://example.invalid/').prepare()
req.prepare_content_length(stream)
out['file_body'] = matches_length(req.headers, '6') and stream.tell() == 0
print('M8R2_RESULT=' + json.dumps(out, sort_keys=True))
'''


def checked(result, probes):
    """A crash, timeout, successful early exit or arbitrary assertion cannot cast a vote."""
    data = dict(result)
    data['failed_probes'] = []
    if result['status'] != 'pass':
        if result['status'] == 'fail':
            data['status'] = 'test_error'
        return data
    try:
        line = result['tail'].strip().splitlines()[-1]
        if not line.startswith(MARK):
            raise ValueError
        outcomes = json.loads(line[len(MARK):])
        if (not isinstance(outcomes, dict) or set(outcomes) != set(probes) | {'file_body'}
                or not all(type(x) is bool for x in outcomes.values())):
            raise ValueError
    except (KeyError, IndexError, ValueError):
        data['status'] = 'protocol_error'
        return data
    data['failed_probes'] = sorted(k for k, ok in outcomes.items() if not ok)
    if data['failed_probes']:
        data['status'] = 'fail'
    return data


def original_failures(probes):
    return sorted(set(probes) - REGRESSIONS)


def reference_edit(case):
    # Offline only. Equivalent to https://github.com/psf/requests/pull/1142/files
    old = method(case)
    default = "        self.headers['Content-Length'] = '0'\n"
    if old.count(default) != 1:
        raise ValueError('Unexpected base method')
    new = old.replace(default, '') + "\n        elif self.method not in ('GET', 'HEAD'):\n    " + default.rstrip()
    ast.parse(textwrap.dedent(new))
    return dict(old=old, new=new)


async def calibrate(case, n, core, timeout, sandbox):
    """Do not add the reference patch to the online case, prompts or feedback."""
    ref = reference_edit(case)
    probes = {**triggers(n), **GUARDS}
    delete = dict(old=ref['old'], new=SIGNATURE + "        self.headers.pop('Content-Length', None)")
    controls = [('base', dict(old='', new=''), original_failures(probes)),
                ('reference', ref, []),
                ('delete_all', delete, sorted([*GUARDS, 'file_body']))]
    report = dict(case=case['id'], image=case['image_id'], suite=digest(harness(probes)), controls={})
    for name, edit, expected in controls:
        result = checked(await sandbox(case, [core], dict(edit, test=harness(probes)), timeout), probes)
        actual = result['failed_probes']
        if result['status'] != ('fail' if expected else 'pass') or actual != expected:
            raise ValueError(f'v2 control {name}: expected {expected}, got {result["status"]} '
                             f'{actual}. Inspect local Docker output: {result.get("tail","")[-600:]}')
        report['controls'][name] = actual
    return report


def probes_for(n, role, slot, variant):
    bank = triggers(n)
    if role == 'feedback':
        return {**bank, **GUARDS}
    name = f'{slot}_{variant}'
    return {name: bank[name], **GUARDS}


def prompt(case, i, last):
    approaches = ('Minimize the diff.', 'Consider missing versus known body length.',
                  'Review method and header edge cases.', 'Review file positions and branch ordering.')
    return (
        'Repair the method below. Return a JSON object only, with exactly two fields. '
        '"body": the complete Python method BODY as a string with escaped newlines, '
        'no def, no imports, no tests, no markdown. Start at column zero, use four-space steps. '
        '"test": "plain" or "query" to choose the offline Request.prepare() input for your '
        f'{"GET" if i % 2 == 0 else "HEAD"} case. Consider both GET and HEAD. Preserve '
        'existing behavior for bodies, '
        'explicit headers, seek/tell and other methods. Only use self.method, self.headers, '
        'body, str, len, hasattr and existing method operations. '
        + approaches[i % len(approaches)] + '\nIssue: ' + case['issue'][:1800]
        + '\nOriginal method:\n' + method(case) + '\n' + last)


def parse(text, case):
    """Constrain edits to a single method. Docker isolation is still required."""
    try:
        obj = json.loads(text[text.index('{'):text.rindex('}')+1])
        if (not isinstance(obj, dict) or set(obj) != {'body', 'test'}
                or obj['test'] not in VARIANTS or not isinstance(obj['body'], str)
                or not 0 < len(obj['body']) <= 2000):
            return None
        body = textwrap.dedent(obj['body'].strip('\n')).rstrip()
        old = method(case)
        new = SIGNATURE + textwrap.indent(body, ' '*8)
        tree = ast.parse(textwrap.dedent(new))
        if len(tree.body) != 1 or new == old:
            return None
        func = tree.body[0]
        for stmt in func.body:
            for node in ast.walk(stmt):
                if not isinstance(node, (
                    ast.If, ast.Return, ast.Expr, ast.Assign, ast.Delete, ast.Pass,
                    ast.Compare, ast.BoolOp, ast.And, ast.Or, ast.Not, ast.UnaryOp,
                    ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Eq, ast.NotEq,
                    ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Tuple, ast.List, ast.Set,
                    ast.Name, ast.Constant, ast.Call, ast.Attribute, ast.Subscript,
                    ast.Load, ast.Store, ast.Del, ast.IfExp,
                )):
                    return None
                if isinstance(node, ast.Attribute) and node.attr not in (
                        'headers', 'method', 'get', 'pop', 'seek', 'tell', 'upper', 'lower'):
                    return None
                if isinstance(node, ast.Name) and node.id not in (
                        'body', 'self', 'str', 'len', 'hasattr', 'length', 'method'):
                    return None
        return dict(old=old, new=new, test=obj['test'])
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None


def feedback(edit, result):
    detail = (', '.join(result['failed_probes']) if result['status'] == 'fail'
              else result['status'] + ' ' + result.get('tail', '')[-350:])
    return ('Previous body:\n' + edit['new'][len(SIGNATURE):] +
            '\nFailed offline checks: ' + detail +
            '\nNumbered checks are bodyless GET (even) and HEAD (odd). '
            'Check default headers, preserve explicit length, empty POST, byte lengths '
            'and file length/rewind. Correct the previous body. Return body and test as JSON.')


def fingerprint(edit):
    return digest(ast.dump(ast.parse(textwrap.dedent(edit['new']))))
