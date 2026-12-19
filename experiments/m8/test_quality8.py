"""M8-R v2 protocol tests. No Docker, GPU or execution of generated patches."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import quality8 as q
import repair8
import report8
import run_m8
import runtime8

CASE = dict(id=q.CASE, base=q.BASE, file='requests/models.py', image_id='fixture',
            issue='unwanted content length', offset=388,
            source=q.SIGNATURE + """        self.headers['Content-Length'] = '0'
        if hasattr(body, 'seek') and hasattr(body, 'tell'):
            body.seek(0, 2)
            self.headers['Content-Length'] = str(body.tell())
            body.seek(0, 0)
        elif body is not None:
            self.headers['Content-Length'] = str(len(body))

    def prepare_auth(self, auth):
        pass
""")
DELETE = "self.headers.pop('Content-Length', None)"
GOOD = q.reference_edit(CASE)['new'][len(q.SIGNATURE):]


class CachedHeaders(dict):
    """Emulate Requests 22623bd8 after the first case-insensitive lookup.

    Inherited dict.pop removes the entry but bypasses index invalidation.
    """
    def __init__(self, headers):
        super().__init__(headers)
        self.index = {key.lower(): key for key in self}

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.index[key.lower()] = key

    def __contains__(self, key):
        return key.lower() in self.index

    def get(self, key, default=None):
        if key not in self:
            return default
        return self[self.index[key.lower()]]


class Request:
    """Small test double for the fixed harness, including legacy None semantics."""
    def __init__(self, method, url, headers=None, **kwargs):
        self.method = method
        self.headers = CachedHeaders(headers or {})
        self.data = kwargs.get('data', {})
        if self.data is None:
            raise AssertionError('Explicit None takes the stream path')

    def prepare(self):
        self.prepare_content_length(self.data or None)
        return self

    def prepare_content_length(self, body):
        if self.mode == 'delete':
            self.headers.pop('Content-Length', None)
            return
        if self.mode == 'base' or self.method not in ('GET','HEAD'):
            self.headers['Content-Length'] = '0'
        if hasattr(body, 'tell'):
            body.seek(0,2)
            self.headers['Content-Length'] = str(body.tell())
            body.seek(0,0)
        elif body:
            self.headers['Content-Length'] = str(len(body))


async def sandbox(case, mask, pair, timeout):
    # Run only our known fixed harness against synthetic data, never pair['new'].
    if pair['old']:
        ast.parse(q.textwrap.dedent(pair['new']))
    probes = ast.literal_eval(pair['test'].splitlines()[0].split(' = ',1)[1])
    assert pair['test'] == q.harness(probes)
    mode = 'base' if not pair['old'] else 'delete' if DELETE in pair['new'] else 'reference'
    cls = type('Prepared', (Request,), {'mode':mode})
    stub = SimpleNamespace(Request=cls, models=SimpleNamespace(__file__='requests/models.py'))
    with patch.dict(sys.modules, requests=stub), contextlib.redirect_stdout(io.StringIO()) as buf:
        exec(q.harness(probes), {})
    return dict(status='pass',tail=buf.getvalue()[-1000:])


class Protocol(unittest.IsolatedAsyncioTestCase):
    async def test_stale_header_index_after_pop(self):
        headers = CachedHeaders({'Content-Length':'100'})
        headers.pop('Content-Length', None)
        with self.assertRaises(KeyError):
            headers.get('Content-Length')
        probes = {'get_explicit': q.GUARDS['get_explicit']}
        pair = dict(old=q.method(CASE), new=q.SIGNATURE+'        '+DELETE, test=q.harness(probes))
        result = q.checked(await sandbox(CASE,[4],pair,45),probes)
        self.assertEqual(result['status'],'fail')
        self.assertEqual(result['failed_probes'],['file_body','get_explicit'])

    def test_restrict(self):
        for body in ['import os', 'return self.__dict__', 'exec("pass")', 'def bad(): pass',
                     'pass\n\ndef bad(): pass', 'pass\nraise Exception()']:
            self.assertIsNone(q.parse(json.dumps(dict(body=body,test='plain')),CASE))
        self.assertIsNone(q.parse(json.dumps(dict(body=DELETE,test='assert False')),CASE))
        self.assertIsNone(q.parse(json.dumps(dict(old='x',new='y',test='assert True')),CASE))
        edit = q.parse(json.dumps(dict(body=GOOD,test='query')),CASE)
        self.assertEqual(edit['new'],q.reference_edit(CASE)['new'])
        self.assertNotIn(edit['new'],q.prompt(CASE,0,''))
        with self.assertRaises(ValueError):
            q.method(dict(CASE,base='wrong'))

    def test_result(self):
        for tail in ('AssertionError', q.MARK+'{}', q.MARK+'{"file_body":1}', 'ok'):
            self.assertEqual(q.checked(dict(status='pass',tail=tail),{})['status'],'protocol_error')
        self.assertEqual(q.checked(dict(status='fail',tail='AssertionError'),{})['status'],'test_error')
        self.assertEqual(q.checked(dict(status='timeout'),{})['status'],'timeout')

    def test_output_formats(self):
        body = q.textwrap.dedent(GOOD)
        wrapped = q.SIGNATURE + GOOD
        for text, form, variant in [
            ('```python\n'+body+'\n```','python_block','plain'),
            (json.dumps(dict(body=wrapped,test='query')),'json_method','query'),
            ('```json\n'+json.dumps(dict(body=body,test='plain'))+'\n```','json','plain'),
            ('```py\n'+wrapped+'\n```','python_block_method','plain')]:
            edit,reason = q.parse_detail(text,CASE)
            self.assertEqual(reason,form)
            self.assertEqual(edit,dict(q.reference_edit(CASE),test=variant))
        for src in ['def unrelated(self, body):\n    return',
                    'def prepare_content_length(self, body):\n    return\npass',
                    'def prepare_content_length(self, body):\n    import os',
                    'def prepare_content_length(self, body):\n    def nested(): pass',
                    '@other\ndef prepare_content_length(self, body):\n    pass',
                    'def prepare_content_length(self, body=1):\n    pass',
                    'pass\n```\n```python\npass', 'self.__dict__', 'exec("pass")']:
            for text in ('```python\n'+src+'\n```',json.dumps(dict(body=src,test='plain'))):
                self.assertIsNone(q.parse(text,CASE),src)

    def test_specific_feedback(self):
        message = q.feedback(q.reference_edit(CASE),dict(status='fail',
                             failed_probes=['0_plain','1_query','post_empty','get_bytes','file_body']))
        for fragment in ('bodyless GET','bodyless HEAD',"Content-Length='0'",
                         "Content-Length='4'",'rewind'):
            self.assertIn(fragment,message)

    async def test_controls(self):
        for n in (2,4,10):
            checks = (await q.calibrate(CASE,n,4,45,sandbox))['controls']
            self.assertEqual(len(checks['base']),2*n+1)
            self.assertFalse(checks['reference'])
            self.assertEqual(set(checks['delete_all']),set(q.GUARDS)|{'file_body'})
        async def crash(*args):
            return dict(status='fail',tail='AssertionError')
        with self.assertRaises(ValueError):
            await q.calibrate(CASE,4,4,45,crash)

    def test_cli(self):
        self.assertEqual(run_m8.arguments(['--stage','r1','--quality','v2']).root.name,'v2')
        self.assertEqual(run_m8.arguments(['--stage','r1']).root.name,'v1')
        for options in (['--limit','2'],['--root',str(runtime8.ROOT/'outputs/m8r/v1')]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_m8.arguments(['--stage','r1','--quality','v2',*options])

    async def workflow(self,root,bodies,policy='S',reference=None,tool=sandbox):
        args = run_m8.arguments(['--stage','r2' if reference else 'r1','--quality','v2'])
        async def generate(engine,prompt,key,seed,limit,zero):
            if key.endswith('-select'):
                self.assertNotIn('(1, 4,',prompt)  # duplicate AST removed from selection
                return '0',dict(output_tokens=1)
            slot,turn = map(int,key.split('-gen')[1].split('-'))
            if turn:
                self.assertIn('post_bytes' if bodies[slot] else 'Invalid reply',prompt)
            text = json.dumps(dict(body=bodies[slot],test='query' if slot%2 else 'plain'))
            return text,dict(output_tokens=50)
        async def replay(engine,rec,key,zero):
            return dict(output_tokens=rec['length'])
        spec = run_m8.plans(args)[0]
        spec.update(policy=policy,label=policy)
        row = dict(spec=spec,attempt=policy,status='ok',monitor_ok=True)
        path = root/args.stage/'private'/policy
        with patch.object(runtime8,'replay_request',replay):
            await repair8.execute(row,dict(tool=[4,5]),None,args,[CASE],path,reference,tool,generate)
        rec = json.loads((path/'artifacts.json').read_text())
        row['artifact_hash'] = runtime8.digest(rec)
        folder = root/args.stage
        (folder/'attempts').mkdir(exist_ok=True)
        report8.save(folder/'attempts'/f'{policy}.json',row)
        return row, rec

    async def test_zero_votes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row,rec = await self.workflow(root,[DELETE]*4)
            self.assertEqual(row['issues'][0]['decision'],'zero_votes')
            self.assertEqual(row['metrics']['checks'],16)
            self.assertFalse(row['metrics']['complete'])
            self.assertIsNone(rec[q.CASE]['final'])
            self.assertNotIn('-select',rec[q.CASE])
            with self.assertRaises(ValueError):
                run_m8.reference(root,[CASE],'v2')

    async def test_no_valid_patch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row,rec = await self.workflow(root,['']*4)
            self.assertEqual(row['issues'][0]['decision'],'no_valid_patch')
            self.assertEqual(row['metrics']['checks'],0)
            self.assertEqual(row['metrics']['invalid_generations'],8)
            with contextlib.redirect_stdout(io.StringIO()):
                info = report8.summarize(root/'r1',[row['spec']])
            self.assertEqual(info['no_valid_patch'],1)
            self.assertEqual(info['zero_votes'],0)
            self.assertEqual((root/'r1/parsing.csv').read_text().count('body_size_or_type'),8)

    async def test_missing_control_cannot_win(self):
        async def wrong_base(case, mask, pair, timeout):
            if not pair['old'] and "'1_query'" in pair['test']:
                return dict(status='fail',tail='AssertionError')
            return await sandbox(case,mask,pair,timeout)
        with TemporaryDirectory() as tmp:
            row, rec = await self.workflow(Path(tmp),[GOOD]*4,tool=wrong_base)
            self.assertEqual(row['issues'][0]['votes'],[3]*4)
            self.assertEqual(row['issues'][0]['decision'],'no_full_pass')
            self.assertFalse(row['metrics']['complete'])
            self.assertIsNone(rec[q.CASE]['final'])

    async def test_qualified_and_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row,rec = await self.workflow(root,[GOOD,GOOD,DELETE,DELETE])
            self.assertEqual(row['issues'][0]['votes'],[4,4,0,0])
            self.assertTrue(row['metrics']['complete'])
            self.assertEqual(row['metrics']['unique_patches'],2)
            self.assertEqual(row['metrics']['distinguishing_tests'],4)
            self.assertEqual(row['metrics']['qualified_candidates'],2)
            self.assertEqual(row['metrics']['checks'],16)
            with contextlib.redirect_stdout(io.StringIO()):
                info = report8.summarize(root/'r1',[row['spec']])
            self.assertTrue(info['passed'])
            self.assertTrue((root/'r1/quality.csv').exists())
            self.assertEqual(run_m8.reference(root,[CASE],'v2'),rec)
            for policy in run_m8.R_POLICIES:
                replay,_ = await self.workflow(root,None,policy,rec)
                self.assertEqual(row['work'],replay['work'])
                self.assertTrue(replay['metrics']['complete'])
            async def drift(*args):
                result = await sandbox(*args)
                result['tail'] = result['tail'].replace('"get_bytes": false','"get_bytes": true')
                return result
            replay,_ = await self.workflow(root,None,'J',rec,drift)
            self.assertGreater(replay['metrics']['changed_tests'],0)
            self.assertFalse(replay['metrics']['complete'])


if __name__=='__main__':
    unittest.main()
