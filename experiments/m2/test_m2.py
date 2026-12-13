"""CPU-only protocol tests. No fake results are written to experiment outputs."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
from xml.etree import ElementTree

import gpu
import protocol
import report
import run_m2
import trial


def mock_trial(action,scenario,cal,real_gpu):
    phase,pressure = scenario.split('_')
    a,b = (6,8) if action=='A' else (10,6)
    c = cal.get(phase,0.)
    masks = trial.masks(action,[4,5,6,7])
    tools = {k:dict(returned=v,mask=masks[k],sha=k) for k,v in zip('AB',(a,b))}
    if c:
        tools['C'] = dict(returned=c)
    bg = []
    queries = {}
    if real_gpu:
        busy = pressure=='busy'
        if busy:
            bg = [dict(scheduled=-.2,last_token=9.,latency_s=9.2)]*4
        for r,ready in [('A',max(a,c)),('B',b)]:
            start = max(ready,9.) if busy else ready
            queries[r] = dict(submit=ready,scheduled=start,done=start+.5,queue_s=start-ready,
                              wait_s=start-ready,prompt_hash=r)
    return dict(tools=tools,gpu=queries,background=bg,skew_s=0.,max_offset_s=0.)


class ProtocolTests(unittest.TestCase):
    def test_example(self):
        self.assertEqual([(protocol.analytic(c,g,'A'),protocol.analytic(c,g,'B'))
                          for c,g in [(5,0),(9,0),(5,9),(9,9)]],
                         [(14,16),(17,16),(18,19),(18,19)])

    def test_plan(self):
        rows = protocol.schedule('full')
        self.assertEqual(len(rows),64)
        for cell in protocol.CELLS:
            sub = [r for r in rows if r['scenario']==cell]
            self.assertEqual({r['rep'] for r in sub},set('12345678'))
        self.assertEqual(len(protocol.schedule('pilot')),8)
        self.assertEqual(len(protocol.schedule('calibrate')),16)

    def test_masks(self):
        for action in 'AB':
            m = trial.masks(action,[4,5,6,7])
            self.assertEqual(m[action][-1],6)
            self.assertEqual(m['C'],[7])
            self.assertEqual(sorted(m['A']+m['B']),[4,5,6])

    def test_timing_and_callback(self):
        calls,events = [],{}
        proc = NS(_update_stats_from_finished=lambda *x:calls.append(x))
        gpu.capture(proc,events)
        proc._update_stats_from_finished(NS(request_id='X',stats=NS(
            queued_ts=20.,scheduled_ts=22.,first_token_ts=23.,last_token_ts=24.)),1,2)
        self.assertEqual(len(calls),1)
        t = gpu.timings(events['X'],19.,25.,17.)
        self.assertEqual((t['scheduled'],t['queue_s'],t['wait_s'],t['done']),(5,2,3,8))
        with self.assertRaises(RuntimeError):
            gpu.timings((0.,0.,1.,2.),10.,11.,9.)

    def test_pressure_must_be_observed(self):
        cal = dict(late=9,wait_gate=.1,A2=6)
        row = dict(mock_trial('B','late_busy',cal,True),scenario='late_busy',action='B')
        metrics,bad = protocol.evaluate(row,cal,row['background'])
        self.assertFalse(bad)
        self.assertEqual(metrics['start_sum_s'],19)
        row['gpu']['B']['queue_s']=0.
        row['background'][0]['last_token']=4.
        row['skew_s']=.2
        bad = protocol.evaluate(row,cal,row['background'])[1]
        self.assertTrue({'launch_skew','busy_not_delayed','burst_missed_B'} <= set(bad))

    def test_inference_requires_engine_stats_and_no_cached_tokens(self):
        engine = object.__new__(gpu.Engine)
        engine.count,engine.events,engine.params = 0,{},NS
        async def generate(prompt,params,rid):
            self.assertEqual(params.extra_args['job_id'],rid)
            self.assertEqual(params.max_tokens,64)
            if engine.count!=2:
                engine.events[rid]=(10.,11.,12.,13.)
            yield NS(finished=True,outputs=[NS(token_ids=[1]*64,finish_reason='length')],
                     prompt_token_ids=prompt['prompt_token_ids'],num_cached_tokens=16 if engine.count==3 else 0)
        engine.llm=NS(generate=generate)
        with patch.object(gpu,'monotonic',side_effect=[9.,14.]*3):
            result=asyncio.run(engine.request('A','fixed',8.))
            self.assertEqual((result['scheduled'],result['done']),(3.,6.))
            with self.assertRaisesRegex(RuntimeError,'Missing V1'):
                asyncio.run(engine.request('A','fixed',8.))
            with self.assertRaisesRegex(ValueError,'token/cache'):
                asyncio.run(engine.request('A','fixed',8.))

    def test_partial_retry(self):
        rows = [dict(session='a',block_id='1',run_no=r) for r in '12']
        self.assertEqual(list(report.latest(rows+[dict(rows[1],session='b')])),['2'])

    def test_end_to_end_protocol_and_resume(self):
        calls = []
        class Engine:
            def __init__(self,*args):
                pass

            async def warm(self):
                return [dict(queue_s=.001)]

            async def fit(self,*args):
                return dict(tokens=800,baseline=await self.background())

            async def background(self,*args):
                return [dict(latency_s=9.2)]*4

            def close(self):
                pass

        async def execute(folder,config,action,scenario,cal,engine,length):
            calls.append(scenario)
            return mock_trial(action,scenario,cal,bool(engine))

        with tempfile.TemporaryDirectory() as tmp, patch.object(run_m2,'run_trial',execute), \
                patch.object(run_m2.w,'prepare'),patch.object(run_m2,'ambient',return_value={}), \
                patch.object(gpu,'preflight',return_value={}),patch.object(gpu,'Engine',Engine), \
                patch('builtins.print'):
            root = Path(tmp)
            for mode in ['calibrate','pilot','full','full']:
                args=NS(mode=mode,model=root/'model',branch='timer',batch='v1',bg_tokens=None,
                        resume=(root/mode).exists())
                out=root/mode
                asyncio.run(run_m2.execute(args,dict(compiler='gcc'),[],out,root/'calibrate',
                                           root/'pilot',protocol.schedule(mode)))
                summary=run_m2.read(out/'summary.json')
                self.assertTrue(summary['passed'])
            self.assertEqual(len(calls),16+8+64)
            self.assertEqual(summary['valid_pairs'],32)
            ElementTree.parse(out/'effects.svg')
            rows=list(map(json.loads,(out/'runs.jsonl').read_text().splitlines()))
            pairs=report.pair_rows(rows)
            scores={r['scenario']:r['d_finish_sum_s'] for r in pairs}
            self.assertEqual(scores['early_free'],-2)
            self.assertEqual(scores['late_free'],1.0)
            self.assertEqual(scores['late_busy'],-1)
            self.assertTrue((root/'full-summary.tar.gz').is_file())
            rows[0].update(status='invalid',reason='burst_missed_B')
            self.assertFalse(report.pair_rows(rows)[0]['valid'])


if __name__=='__main__':
    unittest.main()
