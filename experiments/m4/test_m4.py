"""Offline M4 regression tests. No driver, engine, compiler or M2 output required."""
import asyncio
from collections import Counter
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import tarfile
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_m4 as runner
import m4_design as d
import m4_stream as c
from test_m3 import REF, simulated, settings, snapshot

COST = dict(A_now=10.,A_delay=20.,B_now=12.,B_delay=9.)


def training():
    return [dict(block_id=g[0]['block_id'],state=g[0]['state'],rep=g[0]['rep'],**COST)
            for g in d.groups(d.plan('a')).values()]


def frozen():
    cal = dict(settings(),c_steps={'early':1,'late':2},delay_s=2.7,trace_contention=True)
    return dict(cal=cal,bounds={str(n):dict(busy=dict(served=[[7,2]]*n,used=[17*n+1,n],
                     total=10000,block_size=16)) for n in (2,3)})


def configs():
    return {k:dict(src='fixture',compiler='cc',tool=[4,5,6,7],steps=3,
                   syntax_sha=f'syntax{k}',sources=[]) for k in (8,16,24)}


async def simulate(path,cfg,r,cal,observer):
    await simulated(path,cfg,r,cal,observer)
    count = cal['background_count']
    shot = dict(snapshot(True),running=count,served=[7]*count,free=9999-17*count)
    r['admission']['initial'] = shot
    when = .001+(cal['delay_s'] if r['gate']=='delay' else 0.)
    r['admission'].update(admitted=when,planned=when)
    r['gpu']['N'].update(submit=when,scheduled=when+.01,output_tokens=cal['n_tokens'])
    r['tools']['B']['sha'] = cfg['syntax_sha']
    r['background'] = [dict(v,request_id=f'bg{i}',last_token=1.,done=1.01,
                           output_tokens=cal['bg_tokens']) for i,v in enumerate(r['background'][:count])]
    for role,g in r['gpu'].items():
        g.update(request_id=role,queued=g['submit']+.001)
    r['full_frames'] = []


class Tests(unittest.TestCase):
    def test_williams(self):
        for stage,n in [('a',4),('b',8)]:
            plan = d.plan(stage,n)
            self.assertEqual(plan,d.plan(stage,n))
            self.assertEqual(len(plan),16*4*n)
            for s in d.STATES:
                orders = [[r['config'] for r in rows] for rows in d.groups(plan).values()
                          if rows[0]['state']==s]
                for pos in zip(*orders):
                    self.assertEqual(Counter(pos),Counter(dict.fromkeys(d.ACTIONS,n//4)))
                pairs = Counter(pair for seq in orders for pair in itertools.pairwise(seq))
                self.assertEqual(sorted(pairs.values()),[n//4]*12)
        def sequence(stage):
            return [(x['state'],x['config']) for x in d.plan(stage,4)]
        self.assertNotEqual(sequence('a'),sequence('b'))

    def test_stream_schedule(self):
        blocks = list(d.groups(d.stream_plan()).values())
        self.assertEqual(len(blocks),6)
        self.assertEqual({v['state'] for g in blocks for v in g[0]['trace']},set(d.STATES))
        for g in blocks:
            self.assertEqual(len({d.fingerprint(r['trace']) for r in g}),1)
        for pos in zip(*blocks):
            self.assertEqual(set(r['config'] for r in pos),set(d.POLICIES))

    def test_train_holdout(self):
        train = training()
        model = d.fit(train)
        p = model['choices']['anchor']
        self.assertEqual(p['joint'],'B_delay')
        self.assertEqual(p['sequential'],'A_now')
        self.assertEqual(p['independent'],'B_now')
        held = [dict(b,block_id=b['block_id'].replace('a-','b-',1),B_delay=30.) for b in train]
        with self.assertRaises(ValueError):
            d.fit(held)
        _,summary = d.heldout(held,model)
        ind = next(r for r in summary if r['policy']=='independent')
        self.assertEqual(ind['different'],len(held))
        self.assertEqual(ind['gain_s'],-18.)
        self.assertEqual(ind['low95_s'],-18.)
        self.assertEqual(model,d.fit(train))

    def test_m3b_example(self):
        cost = dict(zip(d.ACTIONS,[58.825,60.700,59.599,55.523]))
        choice = d.select(cost,'A_now')
        self.assertEqual(choice['joint'],choice['independent'])
        self.assertEqual(choice['joint'],'B_delay')
        self.assertEqual(choice['sequential'],'A_now')

    def test_short_background_and_shards(self):
        async def go():
            for row in d.plan('pilot'):
                errors = await runner.snapshot_trial(None,row,configs(),REF,frozen(),None)
                self.assertFalse(errors)
                self.assertFalse(row['metrics']['slot_contested'])
                self.assertEqual(row['metrics']['bg_count'],d.STATES[row['state']]['background_count'])
        with patch.object(runner,'execute',simulate):
            asyncio.run(go())

    def test_block_resume_and_archive(self):
        plan = d.plan('pilot')[:8]
        calls = []
        async def execute(*args):
            calls.append(args[2]['run_no'])
            if len(calls)==6:
                raise RuntimeError('stopped')
            await simulate(*args)
        with tempfile.TemporaryDirectory() as temp, patch.object(runner,'execute',execute), \
                patch.object(runner,'ambient',return_value={}),redirect_stdout(io.StringIO()):
            root = Path(temp)/'v1'
            root.mkdir()
            def run(session):
                asyncio.run(runner.run_stage(root,'pilot',plan,configs(),REF,frozen(),None,session,0,None))
            with self.assertRaisesRegex(RuntimeError,'stopped'):
                run('first')
            self.assertEqual(d.read(root/'pilot/summary.json')['accepted'],4)
            run('second')
            run('third')
            self.assertEqual(len(calls),10)
            self.assertEqual(calls[6:], [x['run_no'] for x in plan[4:]])
            with tarfile.open(root.with_name('v1-summary.tar.gz')) as t:
                info = json.load(t.extractfile('pilot/summary.json'))
                self.assertEqual((info['accepted'],info['failed']),(8,1))
                self.assertEqual(len(t.extractfile('pilot/runs.jsonl').readlines()),10)
            plan[0]['state'] = 'changed'
            with self.assertRaisesRegex(ValueError,'Changed plan'):
                run('fourth')

    def test_trial_to_frozen_policy_to_test(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            model = None
            for stage in ('a','b'):
                out = root/stage
                out.mkdir()
                plan = d.plan(stage,4)
                rows = [dict(r,status='ok',attempt='one',session='s',reason='',
                             metrics=dict(j_s=COST[r['config']],slot_first='N',slot_contested=True))
                        for r in plan]
                result = runner.summarize(out,plan,rows,model)
                self.assertTrue(result['passed'])
                model = d.read(root/'a/policy.json')
            self.assertEqual(result['policy_id'],d.fingerprint(model))
            self.assertTrue((root/'b/heldout.csv').exists())

    def test_live_stream_with_mock_workers(self):
        class Proc:
            returncode = 0
            def __init__(self,role):
                self.role = role
                self.stdin = SimpleNamespace(write=lambda data:None,close=lambda:None)
            async def wait(self):
                return 0

        async def worker(folder,spec,procs):
            p = Proc(folder.name[-1])
            procs.append(p)
            return p

        async def collect(p,mask,start):
            await c.until(start+(.025 if p.role=='C' else .005))
            return dict(sha=dict(A='build',B='syntax16',C='early')[p.role],returned=monotonic()-start)

        class Engine:
            def __init__(self):
                self.llm = SimpleNamespace(engine_core=self)
            async def call_utility_async(self,name):
                return dict(num_gpu_blocks=10000,num_free_blocks=9999,block_size=16)
            async def request(self,label,evidence,zero,length):
                t = monotonic()-zero
                await asyncio.sleep(.05)
                return dict(submit=t,scheduled=t+.001,done=monotonic()-zero,output_tokens=length)

        row = dict(config='now_only',trace=[dict(state='anchor',arrival_s=t) for t in (0.,.01)])
        with patch.object(c,'worker',worker),patch.object(c,'collect',collect):
            asyncio.run(c.stream(Path('.'),row,configs(),frozen()['cal'],Engine(),d.fit(training())))
        u,v = row['waves']
        self.assertGreaterEqual(u['gpu']['A']['submit'],u['cpu_start_s']+.025)
        self.assertGreaterEqual(v['cpu_start_s'],u['cpu_start_s']+.025)
        self.assertLess(v['gpu']['N']['submit'],v['cpu_start_s'])
        self.assertEqual(row['metrics']['overlapping_arrivals'],1)
        rows = [dict(row,config=p,block_id='c-1') for p in d.POLICIES]
        _,stats = d.stream_stats({'c-1':rows})
        self.assertTrue(all(x['same_actions']==1 and x['gain_s']==0 for x in stats))

    def test_smoke_resume_and_lazy_engine(self):
        calls = []
        class Engine:
            def __init__(self,cfg):
                calls.append('load')
            async def warm(self):
                return {}
            def close(self):
                calls.append('close')
        async def fake_stream(path,row,configs,cal,engine,model):
            row['metrics'] = dict(overlapping_arrivals=1)
            row['decisions'] = [model['choices'][x['state']][row['config']] for x in row['trace']]
        async def baseline(obs,cal):
            return dict(bounds=frozen()['bounds'][str(cal['background_count'])])
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), \
                patch.object(runner,'stream',fake_stream),patch.object(runner,'execute',simulate), \
                patch.object(runner,'ambient',return_value={}),patch.object(runner,'calibrate_state',baseline), \
                patch.object(runner,'Observer',lambda e:SimpleNamespace(engine=e)), \
                patch.object(runner.gpu,'preflight',return_value={}),patch.object(runner.gpu,'Engine',Engine):
            root = Path(temp)/'v1'
            root.mkdir()
            plans = dict(stream_pilot=d.stream_smoke()[0],pilot=d.plan('pilot'))
            for _ in range(2):
                asyncio.run(runner.run(root,plans,configs(),REF,frozen()['cal'],0))
            self.assertEqual(calls,['load','close'])
            self.assertEqual(d.read(root/'stream_pilot/summary.json')['decisions'],['B_delay','A_now'])
            self.assertEqual(d.read(root/'pilot/summary.json')['accepted'],16)


if __name__=='__main__':
    unittest.main()
