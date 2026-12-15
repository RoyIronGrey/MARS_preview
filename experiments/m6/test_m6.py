"""M6 offline checks. No model, compiler, archive or CUDA required."""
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

import run_m6 as cli
import m6_design as d
import m6_stream as s
import m6_sensitivity as b
import m6_dags as c


def fit():
    tools = {f'{state}/{a}/{role}':v for state in ('fast_B','bg512','n256','long_gate')
             for a in 'AB' for role,v in zip('ABC',(5.3,3.65,4.3) if a=='A' else (10.,1.91,4.3))}
    return dict(service={str(n):n*.027 for n in (64,256,339,512)},tools=tools)


class Proc:
    returncode = 0
    async def wait(self):
        return 0


async def fake_prepare(path,procs,*args):
    p = Proc()
    procs.append(p)
    return p


async def fake_launch(proc,role,cfg,cal,mask,start,zero):
    end = start+(.126 if role=='A' else .005)
    await s.until(end)
    return dict(sha='ok',mask=mask,returned=end-start,target_s=start-zero,release_s=end-zero)


class Engine:
    def __init__(self,*args):
        self.llm = SimpleNamespace(engine_core=self)
        self.busy = self.peak = self.seq = 0

    async def call_utility_async(self,*args):
        return dict(num_gpu_blocks=10000,num_free_blocks=9800,block_size=16)

    async def request(self,label,evidence,zero,n):
        start = monotonic()-zero
        self.seq += 1
        rid = str(self.seq)
        self.busy += 1
        self.peak = max(self.busy,self.peak)
        await asyncio.sleep(.003)
        self.busy -= 1
        end = monotonic()-zero
        return dict(request_id=rid,submit=start,queued=start,scheduled=start,last_token=end,done=end,
                    output_hash='gpu',cached=0,input_tokens=256,output_tokens=n)


class Tests(unittest.TestCase):
    def test_plans(self):
        plans = cli.plans_for('all',4)
        self.assertEqual({s:len(x) for s,x in plans.items()},
                         dict(pilot=12,c_pilot=1,noise=32,a=336,c=24))
        self.assertEqual(cli.plans_for('b',4),{})
        self.assertEqual(len(cli.plans_for('a',8)['a']),672)
        for gap in d.GAPS:
            seqs = []
            for block in d.groups(plans['a']).values():
                if block[0]['gap']!=gap:
                    continue
                self.assertEqual([x['action'] for x in block[:6]],[x['action'] for x in block[6:]])
                self.assertEqual(set(r['action'] for r in block[:6] if r['control']),set(d.MAIN))
                seqs.append([r['action'] for r in block[:6] if not r['control']])
            self.assertTrue(all(len(set(pos))==4 for pos in zip(*seqs)))
            self.assertEqual(len({pair for order in seqs for pair in itertools.pairwise(order)}),12)

    def test_masks(self):
        a = s.masks('A',[4,5,6,7])
        other = s.masks('B',[4,5,6,7])
        self.assertEqual(s.blockers('tool',a,other,'B'),['A','B'])
        self.assertEqual(s.blockers('tool',other,other,'B'),['B'])
        self.assertEqual(s.blockers('wave',other,other,'B'),list('ABC'))

    def test_stream(self):
        cfg = {16:dict(tool=[4,5,6,7])}
        cal = dict(tool_hashes=dict(A='a',B='b'))
        async def go(mode):
            row = next(x for x in d.schedule('pilot') if x['action']=='B_now' and x['mode']==mode)
            row['trace'][1]['arrival_s'] = row['gap'] = .065
            # Shorten only the synthetic follower delay in this timing test.
            with patch.dict(s.STATES['long_gate'],scale=0.):
                await s.execute(Path('.'),row,cfg,cal,Engine())
                row['counts'] = {g['request_id']:g['output_tokens'] for g in row['waves'][0]['gpu'].values()
                                 if g['last_token']<row['gap']}
                s.validate(row,dict(choices={'long_gate':dict(joint='B_delay')}))
            return row
        with patch.object(s,'prepare',fake_prepare),patch.object(s,'launch',fake_launch):
            for mode in ('wave','tool'):
                row = asyncio.run(go(mode))
                first,second = row['waves']
                self.assertEqual(second['tools']['B']['target_s']<first['tools']['A']['release_s'],mode=='tool')
                self.assertGreaterEqual(second['tools']['A']['target_s'],first['tools']['A']['release_s'])

    def test_zero_perturbation(self):
        for state in d.prev.TARGETS:
            for action in d.ACTIONS:
                for gap in d.prev.TEST:
                    noise = b.draw(b.random.Random(1),'clean',0,0)
                    self.assertAlmostEqual(b.predict(fit(),state,action,gap,noise),
                                           d.simulate(fit(),state,action,gap)['total_s'])

    def test_error_bounds(self):
        self.assertEqual(b.draw(b.random.Random(1),'gap',4,-1)[2],-4)
        for axis,levels in b.LEVELS.items():
            for sign in (-1,0,1):
                noise = b.draw(b.random.Random(1),axis,max(levels),sign)
                self.assertGreater(b.predict(fit(),'fast_B','A_now',3,noise),0.)

    def test_dags(self):
        for block in d.groups(c.schedule()).values():
            self.assertEqual(len({d.fingerprint(r['trace']) for r in block}),1)
            self.assertEqual(len(block),4)
            for r in block:
                self.assertEqual(len(c.predict(r,fit(),set())),r['n'])
        item = c.schedule(True)[0]
        expanded = {i for i,x in enumerate(item['trace']) if x['kind']=='branch'}
        self.assertEqual(len(c.graph(item['trace'],expanded))-len(c.graph(item['trace'],set())),4)

    def test_live_dag_mock(self):
        item = c.schedule(True)[0]
        engine = Engine()
        cfg = {k:dict(tool=[4,5,6,7]) for k in (8,16)}
        with patch.object(c,'prepare',fake_prepare),patch.object(c,'launch',fake_launch), \
                patch.object(c,'branch',return_value=True):
            asyncio.run(c.execute(Path('.'),item,cfg,{},engine,fit()))
        self.assertEqual(item['metrics']['extended'],2)
        self.assertEqual(engine.peak,2)
        self.assertGreater(item['metrics']['predict_ms'],0)
        for flow in item['flows']:
            self.assertGreater(flow['completion_s'],0.)

    def test_stats(self):
        plan = d.schedule('a')
        for x in plan:
            gain = x['action']=='B_delay'
            cur = 30-int(gain)
            total = 60+8*int(gain and x['mode']=='wave')
            x['metrics'] = dict(current_s=cur,total_s=total,future_s=total-cur,next_beta_s=1,
                                next_b_start_s=0,next_beta_submit_s=1,beta_first=True)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'a'
            out.mkdir()
            data = d.summarize_a(plan,out)
            self.assertTrue(all((r['screen']=='above_noise')==(r['mode']=='wave') for r in data))
            self.assertEqual(len(data),14)

    def test_resume(self):
        plan = d.schedule('pilot')
        calls = []
        async def execute(path,row,*args):
            calls.append(row['run_no'])
            if len(calls)==6:
                raise RuntimeError('interrupt')
            row['metrics'] = dict(current_s=1,total_s=2,future_s=1,next_beta_s=1,
                                  next_b_start_s=0,next_beta_submit_s=1,beta_first=True,max_lag_s=.001)
        async def warm(self):
            return {}
        src = dict(source=dict(cal=dict(engine=dict(model='fake')),model={}))
        progress = SimpleNamespace(begin=lambda r:None,end=lambda:{})
        with tempfile.TemporaryDirectory() as temp,redirect_stdout(io.StringIO()), \
                patch.object(cli,'ambient',return_value={}),patch.object(s,'execute',execute), \
                patch.object(s,'validate'),patch.object(d.prev,'Progress',return_value=progress), \
                patch.object(cli.gpu,'preflight',return_value={}),patch.object(cli.gpu,'Engine',Engine), \
                patch.object(Engine,'warm',warm,create=True),patch.object(Engine,'close',lambda e:None,create=True):
            root = Path(temp)/'v1'
            root.mkdir()
            def go():
                asyncio.run(cli.run(root,dict(pilot=plan),{},src,{}))
            with self.assertRaisesRegex(RuntimeError,'interrupt'):
                go()
            self.assertEqual(d.read(root/'pilot/summary.json')['accepted'],0)
            go()
            go()
            self.assertEqual(len(calls),18)
            with tarfile.open(root.parent/'v1-summary.tar.gz') as archive:
                self.assertEqual(json.load(archive.extractfile('pilot/summary.json'))['accepted'],12)


if __name__=='__main__':
    unittest.main()
