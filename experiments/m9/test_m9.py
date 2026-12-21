"""Deterministic offline integration checks. Never execute generated methods."""
import asyncio
import contextlib
import csv
import io
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
from pathlib import Path
import tarfile
import tempfile
import unittest

import run_m9 as app
import workflow9 as w
from test_quality22 import sandbox, GOOD, DELETE, CASE, reply


class Launcher(unittest.TestCase):
    def test_wait_then_launch(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            args=app.options(['--stage','all','--resume','--interval','2','--samples','1'])
            args.root=Path(tmp)
            lock=SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *_:None)
            with patch.object(app,'options',return_value=args), patch.object(app.os,'chdir'), \
                    patch.dict(os.environ,CONDA_DEFAULT_ENV='mars-a100'), \
                    patch.object(sys,'platform','linux'), patch.dict(sys.modules,fcntl=lock), \
                    patch.object(app.gate,'load',return_value={'session':'GPU-id'}), \
                    patch.object(app.gate,'monitor_env',return_value={}), \
                    patch.object(app.gate,'verify_model'),patch.object(app,'identity',return_value={}), \
                    patch.object(app,'prepare',AsyncMock(return_value=CASE)), \
                    patch.object(app,'calibrate',AsyncMock(return_value={'suites':{}})), \
                    patch.object(app.gate,'query',side_effect=[(9,80),(40,80),(39,80)]), \
                    patch.object(app.gate,'session',return_value={}),patch.object(app.time,'sleep'), \
                    patch.object(app.gate,'run_command',return_value=(0,False)) as launch:
                with self.assertRaises(SystemExit) as exc:
                    app.main()
                self.assertEqual(exc.exception.code,0)
                launch.assert_called_once()
                cmd,env,pattern=launch.call_args.args
                self.assertIn('--worker',cmd)
                self.assertEqual(env['M9_ADMITTED'],'GPU-id')
                self.assertEqual(pattern,'^M9 TRIAL ')


class M9(unittest.IsolatedAsyncioTestCase):
    def test_plans(self):
        plans=app.plans(app.options([]))
        self.assertEqual(len(plans['pilot']),4)
        self.assertEqual(len(plans['main']),12)
        self.assertEqual({s['seed'] for s in plans['main']},{801,802,803})
        for seed in (800,801,802,803):
            self.assertEqual({s['arm'] for s in plans['main']+plans['pilot'] if s['seed']==seed}, set('ABCD'))
        for flag in (['--batch','../m8'],['--reps','0'],['--interval','0'],['--min-free-gib','nan']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                app.options(flag)

    async def test_controls(self):
        controls=await w.calibrate(CASE,sandbox)
        self.assertEqual(len(controls['suites']),4)
        self.assertEqual(controls['suites']['holdout']['controls']['reference'],[])

    async def trial(self,arm,mode='rescue',deadline=30):
        spec=dict(arm=arm,seed=801,id='801-'+arm,deadline_s=deadline)
        row=dict(spec=spec,status='ok',monitor_ok=True,attempt=spec['id'])
        private={}
        async def generate(engine,prompt,key,seed,limit,zero):
            self.assertNotIn('held_',prompt)
            self.assertNotIn('elevenchars',prompt)
            if key.endswith('-select'):
                text='0'
            else:
                i,k=map(int,key.split('-gen')[1].split('-'))
                if i in (1,3):
                    await asyncio.sleep(.02)
                if 'additional offline check' in prompt:
                    self.assertIn("body='data'",prompt)
                    text=json.dumps(dict(body=GOOD,test='query' if mode=='change' and i==0 else 'plain'))
                else:
                    text=reply(DELETE if i in (1,3) else 'pass')
                if mode=='bad':
                    text='bad'
            return text,dict(input_tokens=10,output_tokens=12,output_hash=w.digest(text),
                             prompt_hash=w.digest(prompt))

        async def tool(case,mask,edit,timeout):
            # Only the trusted fixed harness runs against the Request double.
            result=await sandbox(case,mask,edit,timeout)
            test=edit['test']
            if 'get_bytes_plain' in test and 'pass' in edit['new'] and 'file_body' not in test:
                result['tail']=result['tail'].replace('"get_bytes_plain": true','"get_bytes_plain": false')
            if mode=='change' and 'get_bytes_query' in test and edit['old'] and 'file_body' not in test:
                result['tail']=result['tail'].replace('"get_bytes_query": true','"get_bytes_query": false')
            if mode=='holdout' and 'held_' in test:
                result['tail']=result['tail'].replace('"held_get_body_query": true','"held_get_body_query": false')
            if mode=='timeout' and 'held_' in test:
                return dict(status='timeout',tail='')
            return result
        await asyncio.wait_for(w.execute(row,CASE,None,private,generate,tool),10)
        self.assertLessEqual(row['metrics']['output_tokens'],w.TOKEN_CAP)
        self.assertTrue(all(x['calls']<=5 and x['turns']<=3 for x in row['candidates']))
        self.assertNotIn('Previous body:',json.dumps(row))
        return row

    async def test_factorial_and_report(self):
        rows=[await self.trial(a) for a in 'ABCD']
        self.assertEqual(len({r['initial'] for r in rows}),1)
        for r in rows:
            a=r['spec']['arm']
            m=r['metrics']
            self.assertEqual(m['checks'],16)
            self.assertEqual(m['early_checks']>0,a in 'BD')
            self.assertEqual(m['first_failure_s']<m['last_freeze_s'],a in 'BD')
            self.assertEqual(m['initial_local'],2)
            self.assertEqual(m['rejected'],2)
            self.assertEqual(m['repair_attempts'],2 if a in 'CD' else 0)
            self.assertEqual(m['rescued'],2 if a in 'CD' else 0)
            self.assertEqual(m['rechecks'],8 if a in 'CD' else 0)
            self.assertEqual(m['success'],a in 'CD')
            self.assertEqual(m['repairs_before_freeze']>0,a=='D')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)/'experiment'
            folder=root/'pilot'
            (folder/'attempts').mkdir(parents=True)
            (folder/'private').mkdir()
            (folder/'private/artifacts.json').write_text('{}')
            plan=[r['spec'] for r in rows]
            for r in rows:
                app.out.save(folder/'attempts'/(r['attempt']+'.json'),r)
            self.assertTrue(app.report9.summarize(folder,plan)['pilot_ready'])
            app.check_pilot(root)
            with (folder/'contrasts.csv').open() as f:
                pairs=list(csv.DictReader(f))
            self.assertEqual([p['baseline']+p['treatment'] for p in pairs if p['strict_time_pair']=='True'],['AB','CD'])
            self.assertEqual(len(app.report9.completed(folder)),4)
            app.out.pack(root)
            with tarfile.open(root.with_name('experiment-summary.tar.gz')) as t:
                self.assertFalse(any('private' in k for k in t.getnames()))
                self.assertIn('pilot/interactions.csv',t.getnames())

    async def test_changed_column_invalidates_votes(self):
        row=await self.trial('D','change')
        self.assertEqual(row['metrics']['rechecks'],12)
        self.assertEqual(row['candidates'][2]['final_checks'][0],'fail')
        self.assertEqual(row['metrics']['eligible'],0)
        self.assertFalse(row['metrics']['success'])
        self.assertEqual(len([e for e in row['events'] if e['role']=='base']),5)

    async def test_holdout_and_deadline(self):
        result=(await self.trial('C','holdout'))['metrics']
        self.assertEqual((result['regression'],result['holdout']),('pass','fail'))
        self.assertFalse(result['success'])
        self.assertFalse((await self.trial('D','timeout'))['metrics']['valid'])
        result=(await self.trial('C',deadline=0))['metrics']
        self.assertTrue(result['success'])
        self.assertFalse(result['within_budget'])

    async def test_bad_replies_do_not_hang(self):
        row=await self.trial('D','bad')
        self.assertFalse(row['metrics']['success'])
        self.assertEqual(row['metrics']['checks'],0)
        self.assertTrue(all(t['calls']==3 for t in row['candidates']))


if __name__=='__main__':
    unittest.main()
