"""M3-B offline checks. No CUDA driver, engine install or local model required."""
import asyncio
from collections import Counter
import itertools
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import competition as exp
import run_m3b as cli
import run_m3 as runner
import m3_trial as trial
from m3_design import gpu, read, bounds
from test_m3 import simulated, REF, settings, snapshot


def state():
    return dict(snapshot(True),running=3,served=[7,6,6],remaining=[332,333,333],free=9948)


def frozen():
    return dict(settings(),engine=dict(max_num_seqs=4,model='local'),delay_s=2.7,
                background_count=3,trace_contention=True,busy_min_tokens=6,
                bounds=bounds({'busy':[state()]*3},3))


async def simulate(folder,cfg,r,cal,observer):
    await simulated(folder,cfg,r,cal,observer)
    r['admission']['initial'] = state()
    r['background'] = [dict(g,request_id=f'bg{i}') for i,g in enumerate(r['background'][:3])]
    req = r['gpu']
    for k,g in req.items():
        g['request_id'] = k
    delay = cal['delay_s'] if r['gate']=='delay' else 0
    req['N']['submit'] = r['admission']['admitted'] = r['admission']['planned'] = .001+delay
    first = 'B' if req['B']['submit']<req['N']['submit'] else 'N'
    last = 'N' if first=='B' else 'B'
    start = req[first]['submit']+.01
    end = start+(1.8 if first=='B' else 9.)
    req[first].update(scheduled=start,last_token=end,done=end+.001)
    req[last].update(scheduled=end+.01,last_token=end+2,done=end+2.001)
    for k,g in req.items():
        g.update(queued=g['submit']+.001,queue_s=g['scheduled']-g['submit']-.001)
    r['full_frames'] = [(req[last]['queued']+.02,1,['bg0','bg1','bg2',first])]


class TestCompetition(unittest.TestCase):
    def test_balanced_order(self):
        self.assertEqual([len(exp.schedule(k)) for k in runner.STAGES],[8,32,64])
        blocks = exp.stats.groups(exp.schedule('full'))
        for scene in exp.SCENES:
            seqs = [[x['config'] for x in b] for b in blocks.values() if b[0]['scenario']==scene]
            self.assertEqual(len(seqs),8)
            for pos in zip(*seqs):
                self.assertEqual(list(Counter(pos).values()),[2]*4)
            pairs = Counter(pair for seq in seqs for pair in itertools.pairwise(seq))
            self.assertEqual(sorted(pairs.values()),[2]*12)
        for block in exp.stats.groups(exp.schedule('noise')).values():
            self.assertEqual(len(block),2)
            self.assertEqual(block[0]['config'],block[1]['config'])

    def test_cpu_calibration(self):
        rows = [dict(phase=phase,action=a,b_s=3.7 if a=='A' else 1.9)
                for phase,a in cli.cpu_plan()]
        self.assertTrue(cli.calibration_summary(rows,2.7)['all_bracket'])
        self.assertFalse(cli.calibration_summary(rows,4.)['median_bracket'])
        rows[0]['b_s']=2.8
        self.assertFalse(cli.calibration_summary(rows,2.7)['all_bracket'])
        self.assertTrue(cli.calibration_summary(rows,2.7)['median_bracket'])

    def test_cpu_resume(self):
        calls = []
        async def cpu(path,cfg,action,scene,cal):
            calls.append(action)
            if len(calls)==3:
                raise RuntimeError('interrupt')
            b = dict(sha='syntax',mask=[5] if action=='A' else [5,6],
                     returned=3.7 if action=='A' else 1.9)
            return dict(skew_s=0.,max_offset_s=0.,tools=dict(
                A=dict(sha='build'),B=b,C=dict(sha=scene.split('_')[0])))
        with tempfile.TemporaryDirectory() as tmp,patch.object(cli,'run_trial',cpu),patch('builtins.print'):
            def go():
                return asyncio.run(cli.calibrate(Path(tmp),dict(syntax_sha='syntax'),
                                                 dict(cal=frozen()),2.7))
            with self.assertRaisesRegex(RuntimeError,'interrupt'):
                go()
            self.assertTrue(go()['all_bracket'])
            self.assertTrue(go()['median_bracket'])
            self.assertEqual(len(calls),9)

    def test_real_observer_three_of_four(self):
        class Core:
            async def call_utility_async(self,method):
                return dict(num_gpu_blocks=10000,num_free_blocks=9999,block_size=16)
            async def get_output_async(self):
                return self.next

        class Engine:
            def __init__(self):
                self.llm = SimpleNamespace(engine_core=Core())
                self.labels = []

            async def request(self,label,evidence,zero,length):
                self.labels.append(label)
                if len(self.labels)==3:
                    await self.frame(self.labels,3,0,zero)

            async def frame(self,labels,n,w,ts):
                core = self.llm.engine_core
                core.next = SimpleNamespace(
                    outputs=[SimpleNamespace(request_id=k,new_token_ids=[1]*6) for k in labels],
                    timestamp=ts,scheduler_stats=SimpleNamespace(
                        num_running_reqs=n,num_waiting_reqs=w,kv_cache_usage=51/9999))
                await core.get_output_async()
        async def check():
            eng = Engine()
            obs = trial.Observer(eng)
            async with asyncio.TaskGroup() as tasks:
                zero,_,origin = await obs.begin(tasks,True,frozen())
                shot = await obs.snapshot(zero,True,frozen())
            self.assertEqual(eng.labels,['bg0','bg1','bg2'])
            self.assertEqual(gpu.SLOTS,4)
            self.assertEqual(shot['running'],3)
            self.assertEqual(shot['required'],2*20+4*38)
            self.assertEqual(shot['total']-shot['free'],52)
            self.assertFalse(exp.design.snapshot_errors(shot,frozen()['bounds']['busy']))
            await eng.frame(eng.labels+['N'],4,1,zero+2.)
            self.assertEqual(obs.full_frames,[(2.,1,['bg0','bg1','bg2','N'])])
            obs.reset()
            self.assertFalse(obs.full_frames)
            self.assertEqual(obs.background_count,4)
            self.assertLess(origin,zero)
        asyncio.run(check())

    def test_no_cherry_picking(self):
        r = next(x for x in exp.schedule('pilot') if x['action']=='B' and x['gate']=='delay')
        cal = frozen()
        asyncio.run(simulate(None,None,r,cal,None))
        m,bad = exp.evaluate(r,REF,cal)
        self.assertFalse(bad)
        self.assertEqual(m['slot_first'],'B')
        self.assertTrue(m['slot_contested'])
        self.assertEqual(m['j_s'],m['ab_s']+m['n_s']+27)
        r['full_frames'] = [(2.8,1,['bg0','bg1','bg2','N'])]
        m,bad = exp.evaluate(r,REF,cal)
        self.assertFalse(m['slot_contested'])
        self.assertFalse(bad)
        r['gpu']['B']['scheduled']=r['gpu']['N']['scheduled']
        self.assertEqual(exp.evaluate(r,REF,cal)[0]['slot_first'],'tie')
        r['admission']['initial']['running']=4
        self.assertIn('initial_state.running',exp.evaluate(r,REF,cal)[1])
        r['background'].pop()
        with self.assertRaises(ValueError):
            exp.evaluate(r,REF,cal)

    def test_pilot_control(self):
        blocks = exp.stats.groups(exp.schedule('pilot'))
        for block in blocks.values():
            for r in block:
                cal = dict(frozen(),delay_s=exp.SHORT_S)
                asyncio.run(simulate(None,None,r,cal,None))
                r['metrics'],bad = exp.evaluate(r,REF,cal)
                self.assertFalse(bad)
        _,pattern = exp.score_slots(blocks,exp.SHORT_S)
        self.assertTrue(all(p['all_N']==1 and p['three_N_one_B']==0 for p in pattern.values()))

    def test_holdout(self):
        # On held-out row 0 the training set prefers B_delay while the held-out
        # cost prefers A_now. Inspect losses, not an oracle selected on the same row.
        rows = [dict(scenario='early_busy',block_id=i,j_A_now=8.,j_A_delay=11.,
                     j_B_now=20.,j_B_delay=30. if i==0 else 7.) for i in range(8)]
        tests,gains = exp.held_out(rows)
        self.assertEqual(tests[0]['joint'],'B_delay')
        self.assertEqual(tests[0]['independent'],'A_delay')
        self.assertEqual(tests[0]['gain_vs_now_s'],-22.)
        self.assertEqual(gains['early_busy']['folds'],8)

    def test_full_run_interruption_and_archive(self):
        calls = []
        async def measure(folder,cfg,row,cal,obs):
            calls.append(row['run_no'])
            await simulate(folder,cfg,row,cal,obs)
            if len(calls)==6:
                raise RuntimeError('interrupt')
        class Engine:
            def __init__(self,config):pass
            async def warm(self):return []
            async def request(self,*args):return {}
            def close(self):pass
        async def calibrate(obs,cal):return dict(bounds=frozen()['bounds'])
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'execute',measure), \
                patch.object(runner,'ambient',return_value={}),patch.object(runner,'Observer'), \
                patch.object(runner,'calibrate_state',calibrate),patch.object(gpu,'Engine',Engine), \
                patch.object(gpu,'preflight',return_value={}),patch('builtins.print'):
            root=Path(tmp)/'race'
            root.mkdir()
            def go():
                asyncio.run(runner.run(root,{},REF,frozen(),runner.STAGES,2,experiment=exp))
            with self.assertRaisesRegex(RuntimeError,'interrupt'):
                go()
            self.assertEqual(read(root/'pilot/summary.json')['accepted'],4)
            go()
            self.assertEqual(len(calls),106)
            summary = read(root/'full/summary.json')
            self.assertEqual(summary['valid_blocks'],16)
            self.assertEqual(summary['slot_patterns']['late_busy']['three_N_one_B'],8)
            self.assertEqual(len(read(root/'noise/summary.json')['noise95_s']),2)
            self.assertEqual(summary['heldout']['late_busy']['folds'],8)
            with tarfile.open(root.parent/'race-summary.tar.gz') as z:
                for name in ['full/slots.csv','full/heldout.csv','full/effects.csv','pilot/runs.jsonl']:
                    self.assertIn(name,z.getnames())
                self.assertFalse(any('trials/' in k for k in z.getnames()))
            go()
            self.assertEqual(len(calls),106)


if __name__=='__main__':
    unittest.main()
