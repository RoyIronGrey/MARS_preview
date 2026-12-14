"""Offline protocol, lifecycle and failure tests. No engine, model or CUDA required."""
import asyncio
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_m3 as run
import m3_design as d
import m3_report as stats
import m3_trial as trial


def snapshot(busy):
    n = 4 if busy else 0
    return dict(running=n,waiting=0,served=[7]*n,remaining=[332]*n,blocked='',
                total=10000,block_size=16,free=9999-17*n,taken_s=.0001)


def settings():
    return dict(early=4.,late=9.,A1=10.,A2=5.,B1=3.,bg_tokens=339,n_tokens=339,
                delay_s=.3,tool_hashes=dict(A='build',B='test'),engine=dict(model='local'),
                c_hashes=dict(early='early',late='late'),
                bounds=d.bounds({s:[snapshot(s=='busy')]*3 for s in ('busy','free')}))


REF = dict(base=dict(syntax_sha='syntax'),prompts=dict(free=['A','B'],busy=['A','B']+['bg']*4))


async def simulated(folder,cfg,r,cal,observer):
    a,b = (5,3) if r['action']=='A' else (10,1.5)
    when,load = r['scenario'].split('_')
    c = cal[when]
    delayed = r['gate']=='delay'
    admitted = .001+(.3 if delayed else 0.)
    def request(submit,done,tag,length=64):
        return dict(submit=submit,done=done,scheduled=submit+.01,queue_s=.005,
                    input_tokens=256,output_tokens=length,prompt_hash=tag,cached=0,
                    last_token=done-.01)
    token_hash = hashlib.sha256(str(d.gpu.tokens('N',d.N_EVIDENCE)).encode()).hexdigest()
    r.update(skew_s=0.,max_offset_s=0.,
             tools={'A':dict(sha='build',returned=a),'B':dict(sha='syntax',returned=b),
                    'C':dict(sha=when,returned=c)},
             admission=dict(arrival=0.,eligible=.001,planned=admitted,admitted=admitted,
                            capacity_blocked=False,initial=snapshot(load=='busy')),
             gpu={'A':request(max(a,c),12+int(delayed)*3*int(a==5),'A'),
                  'B':request(b,5+int(b<2),'B'),
                  'N':request(admitted,11+admitted,token_hash,339)},
             background=[dict(request(-.34,9,'bg',339),first_token=-.19)]*4 if load=='busy' else [])


class Tests(unittest.TestCase):
    def test_trial_barrier_and_join(self):
        calls = []

        class Proc:
            returncode = 0
            def __init__(self,role):
                self.role = role
                self.stdin = SimpleNamespace(write=lambda data:None,close=lambda:None)
            async def wait(self):
                return 0

        async def fake_worker(folder,spec,procs):
            p = Proc(folder.name)
            procs.append(p)
            return p

        async def fake_collect(p,mask,zero):
            await trial.until(zero+{'A':.01,'B':.01,'C':.03}[p.role])
            calls.append('return '+p.role)
            return dict(start=0.,returned=monotonic()-zero)

        class Engine:
            async def request(self,role,*args):
                calls.append('infer '+role)
                return dict(done=1.)

        class FakeObserver:
            engine = Engine()
            async def begin(self,tasks,busy,cal):
                return monotonic()+.01,None,None
            async def snapshot(self,zero,busy,cal):
                await trial.until(zero)
                return snapshot(False)

        with patch.object(trial,'worker',fake_worker),patch.object(trial,'collect',fake_collect):
            row = dict(action='A',gate='now',scenario='early_free')
            cfg = dict(tool=[4,5,6,7],src='',compiler='',syntax_sha='',sources=[],steps=10)
            cal = dict(settings(),c_steps={'early':50})
            asyncio.run(trial.execute(Path('.'),cfg,row,cal,FakeObserver()))
            self.assertEqual(set(row['gpu']),set('ABN'))
            for role in 'AB':
                self.assertLess(calls.index('return '+role),calls.index('infer '+role))
            self.assertLess(calls.index('return C'),calls.index('infer A'))
            self.assertEqual(row['admission']['planned'],row['admission']['eligible'])

    def test_plan(self):
        self.assertEqual([len(d.schedule(s)) for s in run.STAGES],[16,64,128])
        for b in stats.groups(d.schedule('full')).values():
            self.assertEqual({(x['action'],x['gate']) for x in b},set(d.ACTIONS))
        for b in stats.groups(d.schedule('noise')).values():
            self.assertEqual(len({x['config'] for x in b}),1)
            self.assertEqual(len(b),2)

    def test_clock_and_budget(self):
        ticks = [dict(event='mars_m3_eval',mono_ns=i*1000000,slots=1,backlog=1,
                      budget_blocks=9) for i in (1,2,4,7)]
        with self.assertRaises(ValueError):
            d.interval_ticks(ticks[:3])
        timing = d.interval_ticks(ticks)
        self.assertEqual(timing['median_s'],.002)
        self.assertEqual(d.delay_seconds('double',timing,settings()),.004)
        self.assertAlmostEqual(d.delay_seconds('stress',timing,settings()),.3)
        kv = dict(num_gpu_blocks=1000,num_free_blocks=999,block_size=16)
        self.assertFalse(d.capacity(kv,settings(),True)['blocked'])
        self.assertEqual(d.capacity(kv,settings(),True,4)['blocked'],'window')
        kv['num_free_blocks'] = 50
        self.assertEqual(d.capacity(kv,settings(),True)['blocked'],'kv')

    def test_observer_and_timer(self):
        class Core:
            async def get_output_async(self):
                return SimpleNamespace(outputs=[SimpleNamespace(request_id='bg'+str(i),
                    new_token_ids=[0]*7) for i in range(4)],
                    scheduler_stats=SimpleNamespace(num_running_reqs=4,num_waiting_reqs=0,
                                                    kv_cache_usage=68/9999))
            async def call_utility_async(self,name):
                return dict(block_size=16,num_gpu_blocks=10000,num_free_blocks=9931)
        async def check():
            core = Core()
            async def request(role,evidence,zero,length):
                return monotonic()-zero
            observer = trial.Observer(SimpleNamespace(llm=SimpleNamespace(engine_core=core),
                                                      request=request))
            observer.idle = await core.call_utility_async('get_kv_cache_stats')
            await core.get_output_async()
            log = {}
            result = await trial.admit(observer,dict(settings(),delay_s=.01),
                                       monotonic(),True,'delay',log)
            self.assertGreaterEqual(result,.01)
            self.assertEqual(log['arrival'],0.)
            self.assertFalse(d.mismatch(log['initial'],settings()['bounds']['busy']))
            log['initial']['served'][1] = 20
            self.assertTrue(d.mismatch(log['initial'],settings()['bounds']['busy']))
        asyncio.run(check())

    def test_busy_progress_barrier(self):
        # The v1 failure state can never trigger the new barrier. KV and token
        # samples at release must belong to the same scheduler update.
        class Core:
            def __init__(self):
                self.reads = 0
            async def get_output_async(self):
                return self.output
            async def call_utility_async(self,name):
                self.reads += 1
                return dict(block_size=16,num_gpu_blocks=19588,num_free_blocks=19587)

        async def check():
            core = Core()
            async def background(zero,length):
                for increments in ([4,3,3,3],[3,3,3,3]):
                    core.output = SimpleNamespace(
                        outputs=[SimpleNamespace(request_id=f'm2-{i}-bg{i}',new_token_ids=[0]*x)
                                 for i,x in enumerate(increments)],
                        scheduler_stats=SimpleNamespace(num_running_reqs=4,num_waiting_reqs=0,
                                                       kv_cache_usage=1-19519/19587))
                    await core.get_output_async()
                    if increments[0]==4:
                        self.assertFalse(observer.ready.is_set())
                        await asyncio.sleep(.002)
                return []
            observer = trial.Observer(SimpleNamespace(llm=SimpleNamespace(engine_core=core),
                                                      background=background))
            async with asyncio.TaskGroup() as tasks:
                zero,_,origin = await observer.begin(tasks,True,settings())
                self.assertLess(origin,zero)
                shot = await observer.snapshot(zero,True,settings())
            self.assertEqual(core.reads,1)
            self.assertEqual(shot['served'],[7,6,6,6])
            self.assertEqual(shot['total']-shot['free'],69)
            limits = dict(used=[69,4],served=[[7,2],[6,2],[6,2],[6,2]],total=19588,block_size=16)
            self.assertFalse(d.mismatch(shot,limits))
            self.assertEqual(d.snapshot_errors(dict(shot,served=[4,3,3,3]),limits),['served'])
            self.assertEqual(d.snapshot_errors(dict(shot,free=19500),limits),['kv_used'])
            observer.reset()
            self.assertFalse(observer.ready.is_set())
        asyncio.run(check())

    def test_background_clock(self):
        request = dict(submit=.01,queued=.02,scheduled=.03,first_token=.10,
                       last_token=9.4,done=9.41,queue_s=.01,latency_s=9.4)
        shifted, = trial.relative_background([request],100,100.35)
        self.assertAlmostEqual(shifted['submit'],-.34)
        self.assertAlmostEqual(shifted['done'],9.06)
        self.assertEqual(shifted['latency_s'],9.4)
        self.assertEqual(shifted['queue_s'],.01)

    def test_metric(self):
        cal = settings()
        r = next(x for x in d.schedule('pilot') if x['scenario']=='late_busy')
        asyncio.run(simulated(None,None,r,cal,None))
        m,bad = d.evaluate(r,REF,cal)
        self.assertFalse(bad)
        self.assertEqual(m['bg_s'],36)
        self.assertEqual(m['j_s'],m['ab_s']+36+r['gpu']['N']['done'])
        r['admission']['arrival'] = .2
        self.assertIn('admission',d.evaluate(r,REF,cal)[1])
        r['gpu']['N']['cached'] = 1
        with self.assertRaises(ValueError):
            d.evaluate(r,REF,cal)

    def test_no_stitch(self):
        p = d.schedule('pilot')[:4]
        history = [dict(x,attempt=str(i//2),status='ok') for i,x in enumerate(p)]
        self.assertFalse(stats.completed(p,history))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'runs.jsonl'
            path.write_bytes(b'{"ok":1}\n{')
            self.assertEqual(stats.load_history(path),[{'ok':1}])
            self.assertTrue(list(path.parent.glob('partial-*.json')))

    def test_noise_and_first_stage(self):
        b = dict(scenario='late_free',j_s_now=-1.,j_s_delay=1.,A_admit_s_shift=.1,
                 B_admit_s_shift=.1,A_n_submit_s_shift=.1,B_n_submit_s_shift=.1)
        def classify(noise):
            return stats.effects([b]*8,{'late_free':noise},.1)[0]['result']
        self.assertEqual(classify(.1),'reversal')
        self.assertEqual(classify(2),'within_noise')
        b['j_s_now'] = 2.
        self.assertEqual(classify(.1),'same_direction')
        b['A_n_submit_s_shift'] = -.01
        self.assertEqual(classify(.1),'unresolved_release')

    def test_all_and_resume(self):
        calls = []
        async def fake(folder,cfg,row,cal,observer):
            await simulated(folder,cfg,row,cal,observer)
            calls.append(row['run_no'])
            if len(calls)==1:
                row['skew_s'] = .1
            if len(calls)==10:
                raise RuntimeError('test interruption')
        class Engine:
            def __init__(self,config):
                pass
            async def warm(self):
                return []
            async def background(self,zero,length):
                return []
            def close(self):
                pass
        async def calibrate(observer,cal):
            return {'bounds':settings()['bounds']}
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'execute',fake), \
                patch.object(run,'ambient',return_value={}),patch.object(run,'Observer'), \
                patch.object(run,'calibrate_state',calibrate),patch.object(d.gpu,'Engine',Engine), \
                patch.object(d.gpu,'preflight',return_value={}),patch('builtins.print'):
            root = Path(tmp)/'main'
            root.mkdir()
            def go():
                asyncio.run(run.run(root,{},REF,settings(),run.STAGES,2))
            with self.assertRaisesRegex(RuntimeError,'test interruption'):
                go()
            self.assertEqual(d.read(root/'pilot/summary.json')['accepted'],4)
            go()
            self.assertEqual(len(calls),208+4+2)
            self.assertEqual(d.read(root/'full/summary.json')['valid_blocks'],32)
            self.assertEqual(set(d.read(root/'full/summary.json')['results'].values()),{'reversal'})
            with tarfile.open(root.parent/'main-summary.tar.gz') as t:
                self.assertIn('full/effects.csv',t.getnames())
                self.assertFalse(any('trials/' in name for name in t.getnames()))
            go()
            self.assertEqual(len(calls),214)


if __name__=='__main__':
    unittest.main()
