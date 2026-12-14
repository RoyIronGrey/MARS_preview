"""Offline tests for the supplementary design; no model or archive is required."""
import asyncio
from collections import Counter
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import run_controls as run
import analysis
from design import (DEFAULT, MATRIX, FixedInputs, schedule, pending, protocol,
                    check, read, gpu)


def request(i, t, length=64):
    return dict(input_tokens=256,output_tokens=length,cached=0,prompt_hash=str(i),
                scheduled=t,submit=t,done=t+.5,queue_s=0.,wait_s=0.)


def simulated(path,cfg,action,scene,cal,engine=None,bg=None,c_only=None):
    when,load = scene.split('_')
    a,b = (5.,3.) if action=='A' else (10.,1.5)
    c = cal[when] if not c_only else 3.
    tools = {'A':dict(returned=a,sha='build'),
             'B':dict(returned=b,sha=cfg['partner'])}
    if cfg['branch']=='timer':
        tools['C']=dict(returned=c,kind='timer')
    else:
        steps=c_only or cal['c_steps'][when]
        tools['C']=dict(returned=3.*steps/cfg['steps'],sha=str(steps),mask=[7])
    queries = {}
    background = []
    if engine:
        queries = dict(A=request('A',max(a,c)),B=request('B',b))
        if load=='busy':
            background=[dict(request(i,-.25,bg),latency_s=9.5,last_token=9.) for i in range(4)]
            for g in queries.values():
                delay=max(0,9.-g['submit'])
                g.update(wait_s=delay,queue_s=delay,scheduled=g['submit']+delay,done=g['done']+delay)
    return dict(tools=tools,gpu=queries,background=background,max_offset_s=0.,skew_s=0.)


def anchor():
    settings=dict(early=4.,late=9.,A2=5.,wait_gate=.1,bg_tokens=339,
                  engine=dict(model='fake'),tool_hashes={'A':'build','B':'test'})
    return dict(prompts={'free':['A','B'],'busy':['A','B','0','1','2','3']},
                settings=settings,pairs=[])


class Controls(unittest.TestCase):
    def test_counterbalance(self):
        for arms in [DEFAULT,MATRIX]:
            rows=schedule('full',arms)
            self.assertEqual(len(rows),len(arms)*64)
            self.assertEqual(len({r['run_no'] for r in rows}),len(rows))
            for cell in protocol.CELLS:
                firsts=[r['arm'] for r in rows[::2*len(arms)] if r['scenario']==cell]
                self.assertEqual(Counter(firsts),Counter({arm:8//len(arms) for arm in arms}))
            for arm in arms:
                self.assertEqual([r['source_no'] for r in rows if r['arm']==arm],
                                 [str(x) for x in range(181,245)])

    def test_retry_whole_cluster(self):
        plan=schedule('full',DEFAULT)
        old=[dict(r,session='01',status='ok') for r in plan[:8]]
        new=[dict(plan[4],session='02',status='ok')]
        active,todo=pending(plan,old+new)
        self.assertEqual(len(active),5)
        self.assertIn(plan[4]['cluster'],todo)
        self.assertNotIn(plan[0]['cluster'],todo)

    def test_constant_prompt(self):
        class Mock:
            async def request(self,role,data,zero):
                return data
        wrapper=FixedInputs(Mock(),anchor()['settings'])
        self.assertEqual(asyncio.run(wrapper.request('B','syntax|ok',1.)),'test|ok')

    def test_drift_visible_and_prompt_mismatch_fatal(self):
        ref=anchor()
        cal=ref['settings']
        cfg=dict(branch='timer',partner='syntax')
        row=dict(simulated('',cfg,'A','late_free',cal,True),arm='syntax-timer',
                 scenario='late_free',action='A')
        row['tools']['C']['returned']=8.5
        row['gpu']['A']['submit']=8.5
        self.assertIn('C_calibration_drift',check(row,ref,'syntax',cal,'pilot')[1])
        self.assertFalse(check(row,ref,'syntax',cal,'full')[1])
        row['gpu']['A']['prompt_hash']='changed'
        with self.assertRaisesRegex(ValueError,'prompt'):
            check(row,ref,'syntax',cal,'pilot')

    def test_paired_interaction(self):
        pairs=[]
        for i,arm in enumerate(MATRIX):
            for n in range(8):
                pairs.append(dict(arm=arm,cluster=n,valid=True,scenario='late_free',
                                  d_ready_sum_s=i,d_finish_sum_s=[0,1,2,5][i],d_makespan_s=-1))
        values=analysis.compare(MATRIX,pairs,[])
        self.assertEqual(next(x['estimate'] for x in values if x['contrast']=='interaction'
                              and x['metric']=='d_finish_sum_s'),2)

    def test_end_to_end(self):
        calls=[]
        async def trial(*args,**kwargs):
            calls.append(1)
            return simulated(*args,**kwargs)

        class Engine:
            def __init__(self,config):
                pass
            async def warm(self):
                return []
            async def background(self,zero,length):
                return [dict(latency_s=9.5)]*4
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as d, patch.object(run,'run_trial',trial), \
                patch.object(gpu,'preflight',return_value={}),patch.object(gpu,'Engine',Engine), \
                patch.object(run,'ambient',return_value={}),patch('builtins.print'):
            root=Path(d)/'v1'
            cfg=dict(steps=16000000,syntax_sha='syntax')
            ref=anchor()
            for stage in ['cpu','pilot','full','full']:
                asyncio.run(run.execute_stage(root,cfg,DEFAULT,ref,stage,True))
                self.assertTrue(read(root/stage/'summary.json')['passed'])
            self.assertEqual(len(calls),5+8+16+128)
            self.assertEqual(read(root/'full/summary.json')['valid_pairs'],64)
            with tarfile.open(root.with_name('v1-summary.tar.gz')) as t:
                self.assertIn('full/effects.csv',t.getnames())
                self.assertNotIn('full/trials',t.getnames())


if __name__=='__main__':
    unittest.main()
