"""Offline scheduling tests using mock GPU requests. No performance claims."""
import asyncio
import unittest
from unittest.mock import patch
import run_review as r


class Review(unittest.IsolatedAsyncioTestCase):
    async def test_replay(self):
        args = r.arguments(['--stage','compare','--cpu','2','--slots','2'])
        self.assertEqual(len(r.schedule(args)),14)
        data = {name:dict(files=i+1,name=name) for i,name in enumerate(r.scan.GROUPS[0])}

        async def cpu(name,core):
            await asyncio.sleep(.06 if name=='v1' else .002)
            return dict(data[name],cpu_s=0.,core=core)

        async def generate(engine,prompt,key,seed,limit,zero):
            return key,dict(output_tokens=1,prompt_hash=r.digest(prompt),scheduled=r.time.monotonic()-zero)

        async def replay(engine,rec,key,zero):
            await asyncio.sleep(0)
            return dict(output_tokens=1,prompt_hash=r.digest(rec['prompt']),scheduled=r.time.monotonic()-zero)

        with patch.object(r,'text_request',generate),patch.object(r,'replay_request',replay):
            capture = dict(spec=dict(indices=[0],label='E'))
            records = await r.trial(capture,None,args,data,worker=cpu)
            for label in 'SECGIKJ':
                row = dict(spec=dict(indices=[0],label=label))
                await r.trial(row,None,args,data,records,cpu)
                self.assertEqual(row['work'],capture['work'])
                self.assertEqual(len(row['events']),10)
                self.assertEqual(row['metrics']['files'],10)
                if label=='S':
                    self.assertEqual(row['metrics']['early_reviews'],0)
                if label=='E':
                    self.assertGreater(row['metrics']['early_reviews'],0)
            records['0-plan']['length'] = 9
            with self.assertRaises(ExceptionGroup):
                await r.trial(capture,None,args,data,records,cpu)


if __name__=='__main__':
    unittest.main()
