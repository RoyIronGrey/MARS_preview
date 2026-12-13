"""CPU experiment invariants; run with python -m unittest discover -s experiments/m1."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import analyze
import measure
import run
import workloads as w


class CalibrationTests(unittest.TestCase):
    def test_numeric_oracle_and_missing_shards(self):
        for i in [0, 16, 127, 255]:
            x = w.SEED ^ i
            for _ in range(10003+i):
                x = (x*(1664525+4*i) + 1013904223+2*i) % (1 << 32)
            self.assertEqual(w.reference(i, 10003+i), x)
        line = f'0 {w.reference(0, 10)}\n'.encode()
        for result in (line, line*2, b'0 42\n1 5\n'):
            with self.assertRaises(ValueError):
                w.verify(result, 0, 2, 10)

    def test_protocol_and_controls_are_separate(self):
        plan = run.schedule('full')
        main = [r for r in plan if r['phase'] == 'measure' and r['stage'] == 'M1']
        self.assertEqual([int(r['run_no']) for r in main], list(range(1, 181)))
        self.assertEqual(len(set(r['run_no'] for r in plan)), len(plan))
        for kind in ['build', 'test']:
            for size in ['S', 'M', 'L']:
                for load in ['solo', 'shared']:
                    scenario = [r for r in main if r['scenario'] == f'{kind}_{size}_{load}']
                    for k in [1, 2, 4]:
                        self.assertEqual({r['rep'] for r in scenario if r['config'] == f'cores={k}'},
                                         set('12345'))
        self.assertFalse(any(r['stage'] == 'M1' for r in run.schedule('syntax')))

    def test_shared_physical_core_is_rejected(self):
        with patch.object(measure.os, 'sched_getaffinity', return_value={0, 40}, create=True), \
                patch.object(Path, 'read_text', return_value='0'):
            with self.assertRaisesRegex(ValueError, 'duplicate physical core'):
                measure.check_topology([[0], [40]])

    def records(self):
        values = []
        for row in run.schedule('smoke'):
            k = int(row['config'][-1])
            values.append(dict(row, session='one', profile_id='test', status='ok', cores=k,
                               output_sha256='ok', total_s=8/k+0.1, cpu_s=8+k,
                               wall_s=8/k))
        return values

    def test_failed_block_excluded_and_new_attempt_cannot_mix(self):
        records = self.records()
        block = next(r for r in records if r['phase'] == 'measure')
        block['status'] = 'failed'
        _, pairs, _ = analyze.summarize(records)
        self.assertEqual(len(pairs), 2)
        retry = dict(block, status='ok', session='two')
        active = analyze.latest_block_rows(records + [retry])
        self.assertEqual([r for r in active if r['block_id'] == retry['block_id']], [retry])

    def test_paired_differences_are_computed_before_aggregation(self):
        records = []
        for rep, (x, y) in enumerate([(10, 9), (12, 1), (20, 19)]):
            for k, value in [(1, x), (2, y), (4, 0.5)]:
                records.append(dict(phase='measure', status='ok', scenario='build_M_shared',
                                    cores=k, block_id=str(rep), wall_s=value, total_s=value,
                                    cpu_s=value*k, output_sha256='ok'))
        effects = analyze.summarize(records)[2]
        self.assertEqual(effects[0]['median_wall_saved_s'], 1)
        records[1]['output_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'outputs differ'):
            analyze.summarize(records)

    def test_noise_and_overhead_gate_requires_complete_controls(self):
        records = []
        for row in run.schedule('full'):
            if row['scenario'] not in ('noop_S_solo', 'build_S_solo'):
                continue
            k = int(row['config'][-1])
            t = 0.01 if row['stage'] == 'control' else 8/k
            records.append(dict(row, status='ok', cores=k, output_sha256='ok',
                                wall_s=t, total_s=t, cpu_s=t*k))

        def decision():
            return next(r['above_noise_and_noop'] for r in analyze.summarize(records)[2]
                        if r['scenario'] == 'build_S_solo' and r['change'] == '1->2')

        self.assertIs(decision(), True)
        next(r for r in records if r['phase'] == 'noise')['total_s'] += 6
        self.assertIs(decision(), False)
        next(r for r in records if r['phase'] == 'measure' and
             r['stage'] == 'control')['status'] = 'failed'
        self.assertIsNone(decision())

    def test_partial_archive_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            analyze.write_csv(folder/'schedule.csv', run.schedule('smoke'))
            (folder/'profile.json').write_text('{"profile_id":"test"}')
            (folder/'runs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.records()[:-1]))
            with patch('builtins.print'):
                self.assertFalse(analyze.analyze(folder))
            with (folder/'results.csv').open() as f:
                self.assertEqual(list(csv.DictReader(f))[-1]['status'], 'missing')
            ElementTree.parse(folder/'response.svg')


if __name__ == '__main__':
    unittest.main()
