"""M7 offline checks. No model, compiler, archive or CUDA required."""
import asyncio
import csv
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

import run_m7 as cli
import m7_design as d
import m7_stream as s
import m7_models as models
import m7_dags as c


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


CFG = {i:dict(tool=[4,5,6,7],shards=i) for i in (8,16)}


def fake_data(rows):
    for r in rows:
        winner = d.ACTIONS[0 if r['gate']=='now' else 1]
        j = 20. if r['action']==winner else 30.
        r.update(metrics=dict(total_s=j,current_s=j/2,makespan_s=10.,max_lag_s=.001,
                              next_b_start_s=.1,beta_first=True),
                 waves=[dict(arrival_s=0.,gpu=dict(N=dict(done=2.)))]*2)


class TestM7(unittest.TestCase):
    def test_plan(self):
        p = cli.plans_for('all',4)
        self.assertEqual({k:len(v) for k,v in p.items()},dict(pilot=12,b_pilot=1,a=1440,b=48))
        self.assertEqual(cli.plans_for('c',4),{})
        self.assertEqual(len(d.grouped(p['a'],'scenario')),90)
        for g in d.grouped(p['a'],'scenario').values():
            self.assertEqual([x['split'] for x in g[::4]],['select','select','score','score'])
            self.assertTrue(all(len(set(r['action'] for r in g[j::4]))==4 for j in range(4)))
            pairs = [x for b in d.groups(g).values() for x in itertools.pairwise(r['action'] for r in b)]
            self.assertEqual(len(set(pairs)),12)
        for g in d.grouped(p['b'],'graph_id').values():
            self.assertEqual(len({d.fingerprint(r['trace']) for r in g}),1)
            self.assertEqual(len({tuple(r['order']) for r in g}),2)
            for block in d.groups(g).values():
                self.assertEqual(len({r['config'] for r in block}),4)
                self.assertEqual(len({tuple(r['order']) for r in block}),1)

    def test_stream(self):
        for k,state in enumerate(['fast_B','n256','bg512']):
            row = next(r for r in d.schedule('pilot',4) if r['state']==state and r['action']=='B_now')
            row['gap'] = row['trace'][1]['arrival_s'] = .06
            async def prep(path,procs,cfg,*args):
                if path.name.endswith('B'):
                    self.assertEqual(cfg['shards'],8 if state=='fast_B' and path.name=='0-B' else 16)
                return await fake_prepare(path,procs)
            with patch.object(s,'prepare',prep),patch.object(s,'launch',fake_launch), \
                    patch.dict(d.STATES['long_gate'],scale=.004):
                asyncio.run(s.execute(Path('.'),row,CFG,{},Engine()))
                s.validate(row,CFG)
            self.assertEqual(row['waves'][1]['gpu']['N']['output_tokens'],row['length'])
            self.assertEqual(row['decisions'][1],'B_'+row['gate'])
            row['waves'][1]['gpu']['N']['output_tokens'] = -1
            with self.assertRaisesRegex(ValueError,'Token budget'):
                s.validate(row,CFG)

    def test_order(self):
        r = next(x for x in c.schedule() if x['n']==16 and x['slots']==2)
        engine = Engine()
        with patch.object(c,'prepare',fake_prepare),patch.object(c,'launch',fake_launch):
            asyncio.run(c.execute(Path('.'),r,CFG,{},engine,fit()))
        self.assertEqual(engine.peak,2)
        self.assertEqual(r['order'],r['order_submit'])
        r['order'].reverse()
        with self.assertRaisesRegex(ValueError,'permutation'):
            c.check_order(r)

    def test_b(self):
        rows = c.schedule()
        for r in rows:
            pred = c.ordered_prediction(r,fit(),set())
            r['flows'] = [dict(completion_s=v+1,predicted_s=v,known_path_s=v) for v in pred]
            r['metrics'] = dict(queued_matches=True,scheduled_matches=True)
        with tempfile.TemporaryDirectory() as temp:
            summary = models.score_b(Path(temp),rows,fit())
            self.assertEqual(summary['workflows'],448)
            self.assertAlmostEqual(summary['mae_s']['fifo'],1.)
            self.assertEqual(summary['graphs'],6)
            self.assertTrue((Path(temp)/'resource_edges.csv').stat().st_size>1000)

    def test_honest_split(self):
        rows = d.schedule('a',4)
        fake_data(rows)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            result = d.score_a(folder,rows)
            self.assertEqual(result['fixed_s'],25.)
            self.assertEqual(result['gain_pct'],20.)
            for r in rows:
                if r['split']=='score':
                    r['metrics']['total_s'] = 50-r['metrics']['total_s']
            altered = d.score_a(folder,rows)
            self.assertEqual(altered['selected'],result['selected'])
            self.assertAlmostEqual(altered['gain_pct'],-20.)

    def test_offline(self):
        rows = d.schedule('a',4)
        fake_data(rows)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            info = models.score_c(folder,rows)
            self.assertEqual(len(info['metrics']),8)
            with (folder/'predictions.csv').open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data),720)
            for r in info['metrics']:
                if r['objective']!='fixed':
                    self.assertGreater(r['gain_pct'],0)

    def test_resume(self):
        plan = d.schedule('pilot',4)
        calls = []
        async def execute(path,row,*args):
            calls.append(row['run_no'])
            if len(calls)==6:
                raise RuntimeError('interrupted')
            fake_data([row])
        async def warm(self):
            return {}
        ref = dict(source=dict(cal=dict(engine=dict(model='fake'))),fit=fit())
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()), \
                patch.object(cli,'ambient',return_value={}),patch.object(s,'execute',execute), \
                patch.object(s,'validate'),patch.object(cli.gpu,'preflight',return_value={}), \
                patch.object(cli.gpu,'Engine',Engine),patch.object(Engine,'warm',warm,create=True), \
                patch.object(Engine,'close',lambda e:None,create=True):
            root = Path(tmp)/'v1'
            root.mkdir()
            def go():
                asyncio.run(cli.run(root,dict(pilot=plan),{},ref,{}))
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                go()
            self.assertEqual(d.read(root/'pilot/summary.json')['accepted'],4)
            go()
            go()
            self.assertEqual(len(calls),14)
            with tarfile.open(root.parent/'v1-summary.tar.gz') as z:
                self.assertEqual(json.load(z.extractfile('pilot/summary.json'))['accepted'],12)


if __name__=='__main__':
    unittest.main()
