"""Offline tests for M8-R 2.2. No generated candidate is executed."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import quality8 as q
import quality22 as v
import offline8
import repair8
import report8
import run_m8
import runtime8
from test_quality8 import CASE, GOOD, DELETE, Request


async def sandbox(case, mask, pair, timeout):
    """Exercise only the trusted harness with a small Request double."""
    probes = ast.literal_eval(pair['test'].splitlines()[0].split(' = ',1)[1])
    with_file = 'file_body' in pair['test']
    observe = 'M8R23_OBS=' in pair['test']
    assert pair['test']==q.harness(probes,with_file=with_file,observe=observe)
    mode = 'base' if not pair['old'] else 'delete' if DELETE in pair['new'] else 'reference'

    class Prepared(Request):
        def prepare_content_length(self, body):
            super().prepare_content_length(body)
            if 'skip_head' in pair['new'] and self.method=='HEAD' and body is None:
                self.headers['Content-Length']='0'
            if 'skip_file' in pair['new'] and hasattr(body,'seek'):
                self.headers['Content-Length']='0'
    Prepared.mode = mode
    stub = SimpleNamespace(Request=Prepared,models=SimpleNamespace(__file__='requests/models.py'))
    with patch.dict(sys.modules,requests=stub),contextlib.redirect_stdout(io.StringIO()) as buf:
        exec(q.harness(probes,with_file=with_file,observe=observe),{})
    return dict(status='pass',tail=buf.getvalue()[-1000:])


def reply(body):
    return json.dumps(dict(body=body,test='plain'))


class Test22(unittest.IsolatedAsyncioTestCase):
    def test_defaults(self):
        args = run_m8.arguments(['--stage','r1','--quality',v.VERSION])
        self.assertEqual((args.turns,args.format_retries,args.candidates,args.root.name),(3,2,4,'v2-2'))
        self.assertEqual(run_m8.arguments(['--stage','r1','--quality','v2']).turns,2)
        for flags in (['--limit','2'],['--turns','4'],['--format-retries','-1'],
                      ['--root',str(runtime8.ROOT/'outputs/m8r/v2-1')]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                run_m8.arguments(['--stage','r1','--quality',v.VERSION,*flags])

    def test_mixed(self):
        fence=chr(96)*3
        mixed=fence+'python\n'+DELETE+'\n'+fence+'\n\n'
        edit,form=v.parse_detail(mixed+reply('    '+DELETE),CASE)
        self.assertEqual(form,'matched_code_json')
        self.assertEqual(edit['test'],'plain')
        self.assertEqual(v.parse_detail(mixed+reply(GOOD),CASE),(None,'conflicting_blocks'))
        self.assertIsNone(v.parse_detail(mixed.replace(DELETE,'import os')+reply(GOOD),CASE)[0])
        crlf=reply((q.SIGNATURE+GOOD).replace('\n','\r\n'))
        edit,form=v.parse_detail(fence+'json\n'+crlf+'\n'+fence,CASE)
        self.assertIn('normalized',form)
        self.assertEqual(edit['new'],q.reference_edit(CASE)['new'])

    async def test_controls(self):
        controls=await v.calibrate(CASE,4,45,sandbox)
        self.assertEqual(set(controls['suites']),{'feedback','cross','regression'})
        for suite in controls['suites'].values():
            self.assertFalse(suite['controls']['reference'])
            self.assertTrue(suite['controls']['delete_all'])
        self.assertNotIn('file_body',q.harness(v.LOCAL,with_file=False))
        for variant in q.VARIANTS:
            cols=[v.column(i,variant) for i in range(4)]
            self.assertEqual(len(set(x for col in cols for x in col.values())),4)
            for col in cols:
                self.assertTrue(set(col.values()).isdisjoint(v.LOCAL.values()))
        async def broken(*args):
            return dict(status='fail',tail='AssertionError')
        with self.assertRaises(ValueError):
            await v.calibrate(CASE,4,45,broken)

    async def workflow(self,root,policy='S',reference=None,tool=sandbox,answers=None):
        stage='r2' if reference else 'r1'
        args=run_m8.arguments(['--quality',v.VERSION,'--stage',stage])
        spec=next(s for s in run_m8.plans(args) if s['policy']==policy)
        row=dict(spec=spec,attempt=policy,status='ok',monitor_ok=True)
        if answers is None:
            answers=[[reply(GOOD)], [reply(GOOD+'\n        # skip_head')],
                     ['bad',reply(DELETE),'invalid',reply(DELETE),reply(GOOD)],
                     [reply(DELETE)]*3]

        async def generate(engine,prompt,key,seed,limit,zero):
            if key.endswith('-select'):
                return '0',dict(output_tokens=1)
            i,t=map(int,key.split('-gen')[1].split('-'))
            for hidden in ('head_explicit','final_patch_bytes','file_body','get_bytes_'):
                self.assertNotIn(hidden,prompt)
            if i==2 and t==3:
                self.assertIn('post_bytes',prompt)
                self.assertIn('Invalid reply',prompt)
            return answers[i][t],dict(output_tokens=10)

        async def replay(engine,rec,key,zero):
            return dict(output_tokens=rec['length'])
        folder=root/stage
        path=folder/'private'/policy
        with patch.object(runtime8,'replay_request',replay):
            await repair8.execute(row,dict(tool=[4,5,6,7]),None,args,[CASE],path,reference,tool,generate)
        rec=json.loads((path/'artifacts.json').read_text())
        row['artifact_hash']=runtime8.digest(rec)
        (folder/'attempts').mkdir(exist_ok=True)
        report8.save(folder/'attempts'/f'{policy}.json',row)
        return row,rec

    async def test_feedback_and_replay(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            row,ref=await self.workflow(root)
            metrics=row['metrics']
            self.assertTrue(metrics['complete'])
            self.assertEqual(metrics['format_retries'],2)
            self.assertEqual(metrics['retry_tokens'],20)
            self.assertEqual(metrics['functional_turns'],8)
            self.assertEqual(metrics['checks'],16)
            self.assertEqual(metrics['local_passed'],3)
            self.assertEqual(row['issues'][0]['newly_rejected_ids'],[1])
            self.assertEqual(row['issues'][0]['votes'],[4,2,4,1])
            self.assertEqual(ref[q.CASE]['shortlist'],[0])
            edges,sinks=offline8.dependencies(row['events'])
            self.assertEqual(sinks,[q.CASE+'-regression'])
            self.assertEqual(edges[sinks[0]],[q.CASE+'-select'])
            self.assertEqual(run_m8.reference(root,[CASE],v.VERSION),ref)
            with contextlib.redirect_stdout(io.StringIO()):
                info=report8.summarize(root/'r1',[row['spec']])
                report8.pack(root)
            self.assertEqual(info['regression_passed'],1)
            self.assertIn('regression',(root/'r1/probes.csv').read_text())
            with tarfile.open(root.with_name(root.name+'-summary.tar.gz')) as tar:
                self.assertFalse(any('private' in name for name in tar.getnames()))
            for policy in run_m8.R_POLICIES:
                replay,_=await self.workflow(root,policy,ref)
                self.assertTrue(replay['metrics']['complete'])
                self.assertEqual(replay['work'],row['work'])
            async def drift(case,mask,pair,timeout):
                r=await sandbox(case,mask,pair,timeout)
                r['tail']=r['tail'].replace('"post_empty_plain": true','"post_empty_plain": false')
                return r
            replay,_=await self.workflow(root,'J',ref,drift)
            self.assertFalse(replay['metrics']['complete'])
            self.assertGreater(replay['metrics']['changed_tests'],0)
            self.assertEqual(len(replay['events']),len(row['events']))

    async def test_fail_closed(self):
        for answers,reason in [([reply(GOOD+'\n        # skip_file')],'regression_failed'),
                               (['bad']*3,'no_valid_patch'),
                               ([reply(GOOD+'\n        # skip_head')],'no_full_pass')]:
            with TemporaryDirectory() as tmp:
                root=Path(tmp)
                row,rec=await self.workflow(root,answers=[answers]*4)
                self.assertFalse(row['metrics']['complete'])
                self.assertEqual(row['issues'][0]['decision'],reason)
                self.assertIsNone(rec[q.CASE]['final'])
                with self.assertRaises(ValueError):
                    run_m8.reference(root,[CASE],v.VERSION)


if __name__=='__main__':
    unittest.main()
