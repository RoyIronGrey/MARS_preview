"""Offline plumbing tests. No CUDA, downloads, model, or container required."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import policy
import offline8
import repair8
import report8
import run_m8
import runtime8
import sandbox8
import stream8


class TestProtocol(unittest.TestCase):
    def test_matrix(self):
        for stage,count in dict(pilot=3,train=4,a=9,b=12,r1=1,r2=7,r3=7).items():
            a = run_m8.arguments(['--stage',stage])
            rows = run_m8.plans(a)
            self.assertEqual(len(rows),count)
            self.assertEqual(len({r['id'] for r in rows}),count)
            self.assertTrue(all(r['trace']==rows[0]['trace'] for r in rows))
        a = run_m8.arguments(['--stage','b','--errors',*policy.ERRORS])
        self.assertEqual(len(set(r['id'] for r in run_m8.plans(a))),3*len(policy.ERRORS))

    def test_state(self):
        for size in (2,4,8):
            state = dict(cores=[0]*size,slots=[0]*size,p=.4,seed=1,cpu=1,gpu=1,gap=8)
            for err in policy.ERRORS:
                for name in policy.BASE:
                    a,m = policy.decide(state,name,err)
                    self.assertIn(a,policy.ACTIONS)
                    self.assertEqual(a,policy.decide(state,name,err)[0])
            self.assertEqual(state['cores'],[0]*size)

    def test_dataset(self):
        x = dict(instance_id='psf__requests-1',repo='psf/requests',base_commit='abc',
                 problem_statement='bug',patch='--- a/src/foo.py\n+++ b/src/foo.py\n@@ -2 +2 @@\n-a\n+b')
        c = sandbox8.select([x],1)[0]
        self.assertEqual(c['file'],'src/foo.py')
        self.assertNotIn('patch',c)
        self.assertIn('psf_1776_requests',c['image'])
        cmd = sandbox8.command('test','foo',[4])
        for flag in ('--network=none','--read-only','--cap-drop=ALL','--user=65534:65534','--pull=never'):
            self.assertIn(flag,cmd)
        compile(sandbox8.INNER,'container','exec')
        self.assertIsNone(repair8.parse('{"bad": true}',dict(source='foo')))

    def test_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.json'
            obj = {i:(0,i) for i in range(12)}
            run_m8.locked(path,obj)
            run_m8.locked(path,obj)
            with self.assertRaises(ValueError):
                run_m8.locked(path,{1:2})

    def test_export(self):
        d = offline8.patch_text(dict(source='x=0\n',file='a.py',offset=20),
                                dict(old='x=0',new='x=1'))
        self.assertIn('@@ -20 +20 @@',d)
        self.assertIn('+x=1',d)


class TestRunners(unittest.IsolatedAsyncioTestCase):
    async def test_stream(self):
        class Engine:
            async def request(self,key,tag,zero,n):
                await asyncio.sleep(0)
                return dict(output_tokens=n,prompt_hash=runtime8.digest([key,tag]))
        async def cpu(cfg,role,mask):
            await asyncio.sleep(0)
            return dict(sha=role)
        args = run_m8.arguments(['--stage','a','--slots','2','--cpu','2','--gap','.001'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'exp'
            folder = root/'a'
            (folder/'attempts').mkdir(parents=True)
            plan = [s for s in run_m8.plans(args) if s['policy'] in ('risk','A_now')]
            for i,spec in enumerate(plan):
                spec['trace'][0]['branch'] = True
                row = dict(spec=spec,monitor_ok=True,status='ok')
                await stream8.execute(row,dict(tool=[4,5]),Engine(),args,cpu)
                self.assertEqual(len(row['roots']),4)
                self.assertTrue(any(e['role']=='B2' for e in row['events']))
                for e in row['events']:
                    for other in row['events']:
                        if e['kind']==other['kind'] and e['end']<=other['end'] and e is not other:
                            if min(e['end'],other['end'])>max(e['start'],other['start']):
                                self.assertFalse(set(e['mask'])&set(other['mask']))
                report8.save(folder/'attempts'/f'{i}.json',row)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(report8.summarize(folder,plan,'A_now')['passed'])
                report8.benchmark(folder,root/'c',1)
                report8.pack(root)
            self.assertTrue((root/'c/overhead.csv').is_file())
            row['work'] = []
            report8.save(folder/'attempts'/'1.json',row)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(report8.summarize(folder,plan)['passed'])

    async def test_repair(self):
        async def test(c,mask,pair,timeout):
            await asyncio.sleep(0)
            if pair['old']:
                return dict(status='pass',tail='')
            return dict(status='fail',tail='AssertionError')
        async def generate(engine,prompt,key,seed,limit,zero):
            if '-gen1' in key:
                await asyncio.sleep(.03)
            text = '0' if key.endswith('select') else json.dumps(dict(old='x=0',new='x=1',test='assert True'))
            return text,dict(output_tokens=8)
        async def replay(engine,rec,key,zero):
            return dict(output_tokens=rec['length'])
        cases = [dict(id=str(i),source='x=0',file='abc.py',issue='fix') for i in range(2)]
        args = run_m8.arguments(['--stage','r2','--candidates','2'])
        with tempfile.TemporaryDirectory() as tmp,patch.object(runtime8,'replay_request',replay):
            for p in [*run_m8.R_POLICIES,'replay']:
                row = dict(spec=dict(policy=p,seed=1))
                path = Path(tmp)/p
                refs = json.loads((Path(tmp)/'S/artifacts.json').read_text()) if p=='replay' else None
                await repair8.execute(row,dict(tool=[4,5]),None,args,cases,path,refs,test,generate)
                m = row['metrics']
                self.assertEqual(m['checks'],8)
                edges,sinks = offline8.dependencies(row['events'])
                self.assertEqual(len(sinks),2)
                self.assertEqual(set(edges['0-v0-1']),{'0-base0','0-base1'})
                self.assertTrue(m['complete'])
                if p=='S':
                    self.assertEqual(m['early'],0)
                    work = row['work']
                if p=='E':
                    self.assertGreater(m['early'],0)
                self.assertEqual(row['work'],work)


if __name__=='__main__':
    unittest.main()
