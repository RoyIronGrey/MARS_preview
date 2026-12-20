"""No Docker, GPU, or execution of candidate source. Uses the trusted test double."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import quality8 as q
import quality22 as v22
import quality23 as v
import repair8
import report8
import run_m8
import runtime8
from test_quality22 import sandbox, reply, CASE, DELETE, GOOD


def args(*extra):
    return run_m8.arguments(['--quality','v2.3',*extra])


class Test23(unittest.IsolatedAsyncioTestCase):
    def test_plan(self):
        a=args('--stage','r1','--reps','3')
        self.assertEqual(a.root.name,'v2-3')
        schedule=run_m8.plans(a)
        self.assertEqual(len(schedule),9)
        for j in range(3):
            self.assertEqual({s['arm'] for s in schedule[j::3]},set('ABC'))
            block=schedule[3*j:3*j+3]
            self.assertEqual({s['seed'] for s in block},{801+j})
            self.assertEqual({s['policy'] for s in block},{'S'})
        self.assertEqual(len({s['id'] for s in schedule}),9)
        for flags in (['--stage','r2'],['--stage','r1','--arm','A'],
                      ['--stage','r1','--gpu-fraction','0.7'],
                      ['--stage','r1','--root',str(runtime8.ROOT/'outputs/m8r/v2-2')]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                args(*flags)

    async def test_calibration(self):
        info=await v22.calibrate(CASE,4,45,sandbox,observer=v.observe)
        original=await v22.calibrate(CASE,4,45,sandbox)
        for key in ('cross','regression'):
            self.assertEqual(info['suites'][key],original['suites'][key])
        self.assertEqual(info['suites']['feedback']['controls'],
                         original['suites']['feedback']['controls'])

    def test_observed(self):
        values={'0_plain':['0'],'post_bytes':['0'],'get_explicit':[]}
        def check(x):
            result=dict(status='fail',failed_probes=list(values),
                        tail='M8R23_OBS='+json.dumps(x)+'\nM8R2_RESULT={}\n')
            v.observe(result)
            return result
        data=check(values)['observations']
        self.assertEqual([x['error'] for x in data.values()],['unexpected','missing','wrong_value'])
        repeated=check(dict(values,get_explicit=['1','2']))
        self.assertEqual(repeated['observations']['get_explicit']['error'],'duplicate')
        for bad in ({},dict(values,get_explicit=['100']),dict(values,get_explicit=['raw text'])):
            self.assertEqual(check(bad)['status'],'protocol_error')

    async def experiment(self,root,spec,ref=None,drift=False):
        config=args('--stage','r2','--arm',spec['arm']) if ref else args('--stage','r1')
        folder=root/('r2' if ref else 'r1-d' if spec['arm']=='D' else 'r1')
        row=dict(spec=spec,attempt=spec['id'],status='ok',monitor_ok=True)
        path=folder/'private'/spec['id']

        async def generate(engine,prompt,key,seed,limit,zero):
            self.assertNotIn('final_head_bytes',prompt)
            self.assertNotIn('head_explicit',prompt)
            if key.endswith('-select'):
                text='0'
            else:
                slot,t=map(int,key.split('-gen')[1].split('-'))
                self.assertEqual('Observed local' in prompt,t>0 and spec['arm']!='A')
                self.assertEqual('Same failure on' in prompt,t==2 and spec['arm']!='A')
                changed='identical Python syntax trees' in prompt
                self.assertEqual(changed,t==2 and spec['arm']=='C')
                text=reply(GOOD if changed else DELETE)
            return text,dict(input_tokens=50,output_tokens=10)

        async def replay(engine,rec,key,zero):
            return dict(input_tokens=50,output_tokens=rec['length'])

        async def tool(case,mask,pair,timeout):
            result=await sandbox(case,mask,pair,timeout)
            if drift and 'M8R23_OBS=' in pair['test']:
                result['tail']=result['tail'].replace('"get_explicit": []','"get_explicit": ["0"]')
            return result

        with patch.object(runtime8,'replay_request',replay):
            await repair8.execute(row,dict(tool=[4,5,6,7]),None,config,[CASE],path,ref,tool,generate)
        capture=json.loads((path/'artifacts.json').read_text())
        row['artifact_hash']=runtime8.digest(capture)
        (folder/'attempts').mkdir(exist_ok=True)
        report8.save(folder/'attempts'/(spec['id']+'.json'),row)
        return row,capture

    async def test_arms_and_replay(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'study'
            plan=run_m8.plans(args('--stage','r1'))
            captures={}
            for spec in plan:
                arm=spec['arm']
                row,captures[arm]=await self.experiment(root,spec)
                m=row['metrics']
                self.assertEqual(m['complete'],arm=='C')
                self.assertEqual(m['repeated_tokens'],40 if arm=='C' else 80)
                self.assertEqual(m['progress_tokens'],40 if arm=='C' else 0)
                self.assertEqual(m['interventions'],4 if arm=='C' else 0)
                self.assertEqual(m['passed_after_intervention'],m['interventions'])
                self.assertEqual(m['gpu_output_tokens'],130 if arm=='C' else 120)
                self.assertEqual(m['checks'],16)
            a,b,c=[captures[k][q.CASE] for k in 'ABC']
            self.assertEqual(a['-gen0-0'],b['-gen0-0'])
            self.assertEqual(b['-gen0-1'],c['-gen0-1'])
            self.assertNotEqual(b['-gen0-2'],c['-gen0-2'])
            with contextlib.redirect_stdout(io.StringIO()):
                report=report8.summarize(root/'r1',plan)
            self.assertTrue(report['collection_complete'])
            self.assertFalse(report['passed'])
            self.assertEqual(report['ready_for_r2'],[dict(arm='C',seed=801)])
            with self.assertRaises(ValueError):
                run_m8.reference(root,[CASE],v.VERSION,'B',801)
            refs=run_m8.reference(root,[CASE],v.VERSION,'C',801)
            r2plan=run_m8.plans(args('--stage','r2','--arm','C'))
            for spec in r2plan:
                row,_=await self.experiment(root,spec,refs)
                self.assertTrue(row['metrics']['complete'])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(report8.summarize(root/'r2',r2plan)['passed'])
            row,_=await self.experiment(root,r2plan[0],refs,True)
            self.assertFalse(row['metrics']['complete'])
            self.assertGreater(row['metrics']['changed_tests'],0)
            dplan=run_m8.plans(args('--stage','r1','--arm','D'))
            profile=dict(quality=v.VERSION,model=dict(path=str((root/'model').resolve())),
                         engine=dict(model='x',gpu_memory_utilization=.3))
            report8.save(root/'profile.json',profile)
            with self.assertRaises(ValueError):
                v.check_alt(root,root/'model',dplan,'r1')
            v.check_alt(root,root/'other',dplan,'r1')
            with self.assertRaises(ValueError):
                v.check_design(root,dict(profile,engine=dict(gpu_memory_utilization=.5)))
            _,d=await self.experiment(root,dplan[0])
            self.assertEqual(d[q.CASE]['-gen0-2'],b['-gen0-2'])
            v.compare(root)
            with (root/'arms.csv').open() as f:
                summary=list(csv.DictReader(f))
            self.assertEqual(len(summary),4)
            self.assertEqual(summary[0]['gpu_slot_s_per_success'],'')
            self.assertEqual(summary[2]['successes'],'1')
            with (root/'contrasts.csv').open() as f:
                diffs=list(csv.DictReader(f))
            self.assertEqual(len(diffs),4)
            self.assertTrue(all(d['same_first_prompts']==d['same_first_outputs']=='True' for d in diffs))
            with contextlib.redirect_stdout(io.StringIO()):
                report8.pack(root)
            with tarfile.open(root.with_name('study-summary.tar.gz')) as tar:
                self.assertIn('r1/progress.csv',tar.getnames())
                self.assertFalse(any('private' in n for n in tar.getnames()))


if __name__=='__main__':
    unittest.main()
