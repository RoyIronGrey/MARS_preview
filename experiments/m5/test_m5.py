"""M5 offline tests. No CUDA or model required."""
import asyncio
from collections import Counter
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_m5 as cli
import m5_design as d
import m5_predict as pred
import m5_report as report


def baseline():
    choices = {s:dict(joint='B_delay',independent='A_delay' if s=='fast_B' else 'B_now',fixed='A_now')
               for s in d.STATES}
    choices['short_gate']['joint'] = 'A_now'
    return dict(choices=choices,means={s:dict(zip(d.ACTIONS,[12,11,10,9])) for s in d.STATES})


MODEL = baseline()


def fixture(item):
    r = dict(item,attempt='s',session='s',status='ok',reason='',counts={},waves=[],
             decisions=d.actions(item,MODEL))
    for i,tr in enumerate(r['trace']):
        spec = d.STATES[tr['state']]
        act = r['decisions'][i]
        t = tr['arrival_s']
        g = {}
        lengths = dict(A=64,B=64,N=spec['n_tokens'],**{f'bg{j}':spec['bg_tokens'] for j in range(3)})
        for k,n in lengths.items():
            q = t+dict(A=6.,B=3.,N=2.7*spec['scale'] if act.endswith('delay') else 0.).get(k,0.)
            rid = f'{i}-{k}'
            g[k] = dict(request_id=rid,submit=q,queued=q+.001,scheduled=q+.01,
                        last_token=q+.01+n*.004,done=q+.02+n*.004,cached=0,input_tokens=256,output_tokens=n)
            if i==0:
                r['counts'][rid] = min(n,max(0,int((r['gap']-q-.01)/.004)))
        r['waves'].append(dict(tr,gpu=g,cpu_start_s=t+.01,decision=act,
                               tools={k:dict(returned=v) for k,v in zip('ABC',(5,2,4))}))
    r['metrics'] = dict(max_lag_s=.002,makespan_s=t+7.,mean_n_s=4.,tokens_per_s=100.)
    d.measure(r,MODEL)
    return r


class Tests(unittest.TestCase):
    def test_plan(self):
        for stage,n in [('pilot',15),('a',440),('c',240)]:
            plan = d.schedule(stage,MODEL)
            self.assertEqual(len(plan),n)
            self.assertEqual(plan,d.schedule(stage,MODEL))
            seqs = {}
            for key,items in d.groups(plan).items():
                self.assertEqual(len(items),5)
                self.assertEqual(len({d.fingerprint(x['trace']) for x in items}),1)
                self.assertEqual(len({tuple(d.actions(x,MODEL)[1:]) for x in items}),1)
                seq = [x['action'] for x in items if not x['control']]
                seqs.setdefault(items[0]['scenario'],[]).append(seq)
                self.assertEqual(set(seq),set(d.ACTIONS))
            if stage!='pilot':
                for seq in seqs.values():
                    self.assertTrue(all(len(set(pos))==4 for pos in zip(*seq)))
                    self.assertEqual(len(set(pair for x in seq for pair in itertools.pairwise(x))),12)

    def test_progress(self):
        messages = iter([SimpleNamespace(timestamp=t,outputs=[SimpleNamespace(request_id='n',new_token_ids=[1,2])])
                         for t in (4.,4.9,5.)])
        async def get():
            return next(messages)
        core = SimpleNamespace(get_output_async=get)
        controller = d.Progress(SimpleNamespace(llm=SimpleNamespace(engine_core=core)))
        controller.begin(dict(zero=3.,gap=2))
        for _ in range(3):
            asyncio.run(core.get_output_async())
        self.assertEqual(controller.end(),{'n':4})
        controller.begin({})
        self.assertEqual(controller.end(),{})

    def test_snapshot(self):
        req = [dict(queued=0.,scheduled=1.,last_token=x) for x in (3.,4.,5.,6.)]
        self.assertEqual(d.snapshot(req,2.)['slot_wait_s'],1.)
        self.assertEqual(d.snapshot(req,3.)['slot_wait_s'],0.)
        self.assertEqual(d.snapshot(req,.5)['queued'],4)

    def test_validation(self):
        r = fixture(d.schedule('pilot',MODEL)[0])
        self.assertAlmostEqual(r['metrics']['total_s'],sum(r['costs']))
        r['waves'][1]['decision'] = 'wrong'
        with self.assertRaises(ValueError):
            d.measure(r,MODEL)
        r = fixture(d.schedule('pilot',MODEL)[0])
        r['counts'] = {}
        with self.assertRaises(ValueError):
            d.measure(r,MODEL)

    def test_reversal_and_duplicate(self):
        rows = [fixture(x) for x in d.schedule('a',MODEL) if x['scenario']=='c1_replay']
        for r in rows:
            j = r['action']=='B_delay'
            r['metrics'].update(current_s=5 if j else 8,future_s=10 if j else 4,total_s=15 if j else 12)
        valid = d.groups(rows)
        contrast = report.pairs(valid,MODEL)
        item, = report.effects(contrast,4)
        self.assertEqual(item['screen'],'reversal_above_noise')
        self.assertEqual(item['current_s'],3.)
        self.assertEqual(item['future_s'],-6.)
        for r in rows:
            if r['control']:
                r['metrics']['total_s'] += 7.
        item, = report.effects(report.pairs(valid,MODEL),4)
        self.assertEqual(item['screen'],'direction_only')

    def test_fit_and_full_reports(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            train = [fixture(x) for x in d.schedule('a',MODEL)]
            model = pred.train(train,MODEL,root)
            self.assertEqual(len(model['choices']),12)
            test = [fixture(x) for x in d.schedule('c',MODEL)]
            with self.assertRaises(ValueError):
                pred.fit(pred.primary(test))
            for r in train:
                if r['control'] or r['scenario']=='c1_replay':
                    r['metrics']['total_s'] += 999
            self.assertEqual(model,pred.train(train,MODEL,root))
            c = root/'c'
            c.mkdir()
            report.summarize(c,d.schedule('c',MODEL),test,MODEL,model)
            self.assertTrue(d.read(c/'summary.json')['passed'])
            scores,stats = report.score(d.groups(test),model)
            self.assertEqual(len(scores),48*9)
            self.assertEqual(len(stats),18)
            for s in stats:
                if s['policy']=='lookahead':
                    self.assertEqual(s['gain_s'],0)
                if s['policy']=='oracle':
                    self.assertLessEqual(s['gain_s'],0)

    def test_cv_isolation(self):
        data = pred.primary([fixture(x) for x in d.schedule('a',MODEL)])
        exclude = [r for r in data if r['gap']!=8]
        model = pred.fit(exclude)
        self.assertNotIn('8',model['grid']['bg512/A_now'])
        result = pred.predict(model,'bg512','A_now',8)
        self.assertEqual(set(result),{'analytic','blind','interpolation'})
        self.assertGreaterEqual(result['analytic']['next_cpu_s'],0.)
        curve = model['grid']['bg512/A_now']
        self.assertAlmostEqual(result['interpolation']['total_s'],
                               (curve['6']['total_s']+curve['10']['total_s'])/2)
        self.assertAlmostEqual(pred.predict(model,'bg512','A_now',1)['interpolation']['total_s'],
                               curve['2']['total_s'])

    def test_resume(self):
        plan = d.schedule('pilot',MODEL)[:10]
        calls = []
        progress = SimpleNamespace()
        progress.begin = lambda row:None
        progress.end = lambda:progress.counts
        async def engine(path,r,configs,cal,device,model):
            out = fixture(r)
            calls.append(r['run_no'])
            progress.counts = out['counts']
            if len(calls)==7:
                raise RuntimeError('interrupted')
            for k in ('decisions','metrics','waves'):
                r[k] = out[k]
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), \
                patch.object(cli,'ambient',return_value={}),patch.object(cli,'stream',engine):
            root = Path(temp)/'v1'
            root.mkdir()
            def run(session):
                history = cli.history_for(root/'pilot',plan,'original')
                asyncio.run(cli.run_stage(root,'pilot',plan,history,'original',{},
                            dict(model=MODEL,cal={}),None,progress,session))
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                run('one')
            self.assertEqual(d.read(root/'pilot/summary.json')['accepted'],5)
            run('two')
            run('three')
            self.assertEqual(len(calls),12)
            with tarfile.open(root.with_name('v1-summary.tar.gz')) as t:
                info = json.load(t.extractfile('pilot/summary.json'))
                self.assertEqual((info['accepted'],info['failed']),(10,1))
                self.assertIn('pilot/waves.csv',t.getnames())
            with self.assertRaises(ValueError):
                cli.history_for(root/'pilot',plan,'changed')

    def test_offline_b_and_frozen_c(self):
        loads = []
        class Engine:
            def __init__(self,opts):
                loads.append('load')
            async def warm(self):
                return {}
            def close(self):
                loads.append('close')

        progress = SimpleNamespace(begin=lambda r:None,end=lambda:progress.counts)
        async def execute(path,r,configs,cal,device,model):
            out = fixture(r)
            progress.counts = out['counts']
            for k in ('decisions','metrics','waves'):
                r[k] = out[k]
        plans = {s:d.schedule(s,MODEL) for s in ('pilot','a','c')}
        source = dict(model=MODEL,cal=dict(engine=dict(model='fake')))
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), \
                patch.object(cli,'stream',execute),patch.object(d,'Progress',return_value=progress), \
                patch.object(cli.gpu,'Engine',Engine),patch.object(cli.gpu,'preflight',return_value={}), \
                patch.object(cli,'ambient',return_value={}),patch.object(cli,'append',quick_append):
            root = Path(temp)/'v1'
            root.mkdir()
            def run(stages):
                asyncio.run(cli.run(root,stages,plans,{},source,{}))
            run(d.STAGES[:2])
            run(d.STAGES[:3])
            self.assertEqual(loads,['load','close'])
            policy = d.read(root/'b/policy.json')
            run(d.STAGES)
            self.assertEqual(loads,['load','close']*2)
            self.assertEqual(d.read(root/'c/summary.json')['policy_id'],d.fingerprint(policy))
            self.assertEqual(d.read(root/'c/summary.json')['accepted'],240)
            with tarfile.open(root.with_name('v1-summary.tar.gz')) as t:
                self.assertTrue({'a/effects.csv','b/cv_errors.csv','c/policies.csv'}.issubset(t.getnames()))


def quick_append(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row)+'\n')


if __name__=='__main__':
    unittest.main()
