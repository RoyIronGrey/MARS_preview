"""Deterministic tests. No candidate execution, network, Docker or CUDA."""
import ast
import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, AsyncMock

import run_m10 as app
import workflow10 as w
import tasks10 as tasks
from test_quality22 import sandbox, GOOD, DELETE, CASE, reply

POINT_CASE=dict(id=tasks.POINT,base=tasks.POINT_BASE,file='sympy/geometry/point.py',
                issue='distance',image_id='fixture',
                source='    def distance(self, p):\n        return sqrt(sum([1]))\n    def taxicab_distance(self, p):')
POINT_BODY='a = self.args\nb = p.args if isinstance(p, Point) else tuple(p)\nreturn sqrt(sum((x-y)**2 for x,y in zip(a+(0,)*len(b), b+(0,)*len(a))))'


async def point_double(case,mask,pair,timeout):
    probes=ast.literal_eval(pair['test'].splitlines()[0].split(' = ',1)[1])
    assert pair['test']==tasks.point_program(probes)
    vals={k:[str(tasks.squared(p,not bool(pair['old'])))] for k,p in probes.items()}
    flags={k:v==[str(tasks.squared(probes[k]))] for k,v in vals.items()}
    return dict(status='pass',tail='M8R23_OBS='+json.dumps(vals)+'\nM8R2_RESULT='+json.dumps(flags))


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
                    patch.object(app,'controls_for',AsyncMock(return_value={'suites':{}})), \
                    patch.object(app.gate,'query',side_effect=[(9,80),(40,80),(39,80)]), \
                    patch.object(app.gate,'session',return_value={}),patch.object(app.time,'sleep'), \
                    patch.object(app.gate,'run_command',return_value=(0,False)) as launch:
                with self.assertRaises(SystemExit) as exc:
                    app.main()
                self.assertEqual(exc.exception.code,0)
                launch.assert_called_once()
                cmd,env,pattern=launch.call_args.args
                self.assertIn('--worker',cmd)
                self.assertEqual(env['M10_ADMITTED'],'GPU-id')
                self.assertEqual(pattern,'^M10 TRIAL ')



class Protocol(unittest.IsolatedAsyncioTestCase):
    def test_plans(self):
        self.assertEqual([len(v) for v in app.plans(app.options([])).values()],[3,9,6,18])
        mixed=app.plans(app.options(['--suite','mixed','--reps','1']))
        self.assertEqual(len(mixed['a']),6)
        self.assertEqual({s['arm'] for s in mixed['b']},set('BCFPQJ'))
        self.assertEqual(len({w.digest(s['jobs']) for s in mixed['b']}),1)
        self.assertEqual(len({x['case'] for x in mixed['b'][0]['jobs']}),2)
        for args in [['--batch','../x'],['--min-free-gib','nan'],['--concurrency','1']]:
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                app.options(args)

    async def test_controls_and_observations(self):
        self.assertIn('verify',await tasks.Task(CASE).calibrate(sandbox))
        t=tasks.Task(POINT_CASE)
        self.assertIn('holdout',await t.calibrate(point_double))
        self.assertTrue(t.parse(reply(POINT_BODY),POINT_CASE)[0])
        for body in ('import os\nreturn 2','return self.__class__','return open("file")'):
            self.assertIsNone(t.parse(reply(body),POINT_CASE)[0])
        for tail in ['', 'M8R23_OBS={"f":["1"]}\nend','M8R23_OBS={"f":["script"]}\nend']:
            result=dict(status='fail',failed_probes=['f'],tail=tail)
            tasks.observe(result,{'f':('GET',None,None,'1')},False)
            self.assertEqual(result['status'],'protocol_error')

    def test_dispatch(self):
        for kind,role in [('cpu','trigger_check'),('gpu','repair')]:
            jobs=[dict(kind=kind,role='normal'),dict(kind=kind,role=role)]
            for cpu in (False,True):
                for gpu in (False,True):
                    selected=w.priority(cpu,gpu)(jobs,[],0)
                    self.assertIs(selected,jobs[int(cpu if kind=='cpu' else gpu)])

    async def trial(self,arm,mode='good',many=False,mixed=False):
        plan=app.plans(app.options(['--reps','1','--suite','mixed' if mixed else 'requests']))
        spec=next(s for s in plan['b' if many else 'a'] if s['arm']==arm)
        row=dict(spec=spec,status='ok',monitor_ok=True,attempt=spec['id'])
        private={}
        async def generate(engine,prompt,key,seed,limit,zero):
            self.assertNotIn('held_',prompt)
            self.assertNotIn('elevenchars',prompt)
            await asyncio.sleep(.001)
            if key.endswith('-select'):
                text='0'
            elif tasks.POINT in key:
                text=reply(POINT_BODY)
            else:
                i=int(key.split('-gen')[1][0])
                if 'additional offline check' in prompt:
                    self.assertEqual('Observed failure' in prompt,arm!='L')
                    self.assertEqual('Preserve these passing' in prompt,arm not in 'LO')
                    text=reply(DELETE if mode=='regress' else GOOD)
                else:
                    if i in (1,3):
                        await asyncio.sleep(.006)
                    text=reply(DELETE if i in (1,3) else 'pass')
            return text,dict(prompt_hash=w.digest(prompt),output_hash=w.digest(text),input_tokens=25,output_tokens=10)

        async def tool(case,mask,edit,timeout):
            await asyncio.sleep(.001)
            if case['id']==tasks.POINT:
                return await point_double(case,mask,edit,timeout)
            result=await sandbox(case,mask,edit,timeout)
            if 'get_bytes_plain' in edit['test'] and 'pass' in edit['new']:
                lines=result['tail'].splitlines()
                lines[-1]='M8R2_RESULT='+json.dumps({'get_bytes_plain':False})
                lines[-2]='M8R23_OBS='+json.dumps({'get_bytes_plain':[]})
                result['tail']='\n'.join(lines)
            if 'held_' in edit['test'] and mode=='holdout':
                result['tail']=result['tail'].replace('"held_get_body_query": true','"held_get_body_query": false')
            return result
        await asyncio.wait_for(w.execute(row,{tasks.REQUESTS:CASE,tasks.POINT:POINT_CASE},
                                         None,private,generate,tool),15)
        self.assertNotIn('Previous body:',json.dumps(row))
        self.assertTrue(row['metrics']['valid'])
        for j in row['jobs']:
            self.assertEqual(j['metrics']['checks'],16)
            self.assertLessEqual(j['metrics']['output_tokens'],w.TOKEN_CAP)
            self.assertTrue(all(c['calls']<=5 and c['turns']<=3 for c in j['candidates']))
        for kind in ('cpu','gpu'):
            for slot in range(4,8) if kind=='cpu' else range(4):
                times=sorted((e['start'],e['end']) for e in row['events'] if e['kind']==kind and slot in e['mask'])
                self.assertTrue(all(x[1]<=y[0] for x,y in zip(times,times[1:])))
        return row

    async def test_feedback_and_rollback(self):
        rows=[await self.trial(a) for a in 'LOG']
        self.assertEqual(len({r['initial'] for r in rows}),1)
        self.assertTrue(all(r['metrics']['trigger_fixed']==2 and r['metrics']['repaired_success']==1 for r in rows))
        r=await self.trial('G','regress')
        self.assertEqual(r['metrics']['regressed'],2)
        self.assertEqual(r['metrics']['promoted'],0)
        self.assertEqual(r['jobs'][0]['candidates'][0]['final_checks'],['fail','pass','pass','pass'])
        r=await self.trial('G','holdout')
        self.assertEqual(r['metrics']['rescued'],2)
        self.assertFalse(r['metrics']['success'])

    async def test_wave_reporting_and_resume(self):
        rows=[await self.trial(a,many=True,mixed=True) for a in 'BCFPQJ']
        self.assertEqual(len({r['work'] for r in rows[1:]}),1)
        self.assertEqual(rows[0]['metrics']['repair_attempts'],0)
        self.assertEqual(rows[1]['metrics']['success'],3)
        self.assertEqual(rows[1]['metrics']['repaired_success'],2)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(tmp)/'v1/b'
            (folder/'attempts').mkdir(parents=True)
            (folder/'private').mkdir()
            app.out.save(folder/'private/artifacts.json',{'secret':'hidden'})
            for r in rows:
                app.out.save(folder/'attempts'/(r['attempt']+'.json'),r)
            app.out.save(folder/'attempts/failed.json',dict(status='failed'))
            self.assertEqual(len(app.report10.completed(folder)),6)
            summary=app.report10.summarize(folder,[r['spec'] for r in rows])
            self.assertEqual(summary['strict_blocks'],1)
            self.assertEqual(summary['failed_attempts'],1)
            app.out.pack(folder.parent)
            with tarfile.open(Path(tmp)/'v1-summary.tar.gz') as z:
                self.assertNotIn('b/private/artifacts.json',z.getnames())
                self.assertIn('b/contrasts.csv',z.getnames())

    async def test_interrupted_quality(self):
        args=app.options(['--stage','quality','--resume','--reps','1'])
        schedule=app.plans(args)
        stages=app.STAGES[args.stage]
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            args.root=Path(tmp)
            rows=[await self.trial(arm) for arm in 'LOG']
            for name in stages:
                folder=args.root/name/'attempts'
                folder.mkdir(parents=True)
                for spec in schedule[name]:
                    row=next(r for r in rows if r['spec']['arm']==spec['arm'])
                    app.out.save(folder/(spec['id']+'.json'),dict(row,spec=spec))
                missing=app.remaining(args,stages,schedule)
                self.assertEqual(missing,['a'] if name=='pilot' else [])
            self.assertTrue(app.gate.load(args.root/'a/summary.json')['ready_for_b'])
            self.assertTrue((args.root/'a/by_case.csv').is_file())
            app.require(args,'b_pilot')

    def test_timeout_or_missing_free_memory(self):
        a=app.options(['--timeout','1','--interval','2'])
        with patch.object(app.gate,'query',return_value=(8,80)),patch.object(app.gate,'session') as session, \
                patch.object(app.time,'monotonic',side_effect=[1,1,1,3]),patch.object(app.time,'sleep'), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(app.gate.wait(a,'GPU-id',{}),124)
            session.assert_not_called()

    def test_gate(self):
        a=app.options([])
        with tempfile.TemporaryDirectory() as tmp:
            a.root=Path(tmp)
            with self.assertRaises(SystemExit):
                app.require(a,'a')
            for stage in ('pilot','a'):
                (a.root/stage).mkdir()
                app.out.save(a.root/stage/'summary.json',dict(clean=True,ready_for_b=False))
            with self.assertRaises(SystemExit):
                app.require(a,'b_pilot')
            a.allow_zero=True
            app.require(a,'b_pilot')
            with self.assertRaises(SystemExit):
                app.require(a,'b')


if __name__=='__main__':
    unittest.main()
