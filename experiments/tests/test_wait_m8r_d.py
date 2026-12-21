"""Offline tests with fake NVML, CUDA preflight and D runner."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import wait_m8r_d as w


class WaitTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(min_free_gib=30, samples=2, interval=5, timeout=0,
                                    check_only=False, retries=3, model=w.MODEL)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def simulate(self, free, results):
        with patch.object(w, 'query', side_effect=[(n, 80) for n in free]) as query, \
                patch.object(w, 'session', return_value={'ready': '1'}) as session, \
                patch.object(w, 'run_d', side_effect=results) as run, \
                patch.object(w.time, 'sleep') as sleep:
            code = w.wait(self.args, 'GPU-0', {})
        return code, query, session, run, sleep

    def test_stable_and_recheck(self):
        code, query, session, run, _ = self.simulate(
            [31, 20, 30, 32, 12, 20, 31, 32, 30], [(0, False)])
        self.assertEqual(code, 0)
        self.assertEqual(query.call_count, 9)
        session.assert_called_once()
        run.assert_called_once_with(w.MODEL, {'ready': '1'})

    def test_no_cuda_while_waiting(self):
        self.args.timeout = 4
        with patch.object(w.time, 'monotonic', side_effect=[0, 0, 0, 4]):
            code, _, session, run, _ = self.simulate([0], [])
        self.assertEqual(code, 124)
        session.assert_not_called()
        run.assert_not_called()
        self.args.check_only = True
        self.args.samples = 1
        _, _, session, run, _ = self.simulate([70], [])
        session.assert_not_called()
        run.assert_not_called()

    def test_retry(self):
        code, _, _, run, sleep = self.simulate([31]*6, [(1, True), (0, False)])
        self.assertEqual((code, run.call_count), (0, 2))
        sleep.assert_any_call(30)
        self.args.retries = 1
        code, _, _, run, _ = self.simulate([31]*6, [(1, True), (1, True)])
        self.assertEqual((code, run.call_count), (1, 2))
        code, _, _, run, _ = self.simulate([31]*3, [(2, False)])
        self.assertEqual((code, run.call_count), (2, 1))

    def test_startup_race(self):
        with patch.object(w, 'query', side_effect=[(f, 80) for f in (33, 33, 10, 35, 35, 35)]), \
                patch.object(w, 'session', side_effect=[subprocess.CalledProcessError(1, 'probe'), {}]), \
                patch.object(w, 'run_d', return_value=(0, False)) as run, patch.object(w.time, 'sleep'):
            self.assertEqual(w.wait(self.args, 'GPU-0', {}), 0)
            run.assert_called_once()

    def test_gpus(self):
        with patch.object(subprocess, 'check_output') as smi:
            smi.return_value = 'GPU-a, NVIDIA A100 80GB PCIe, 30720, 81920\n'
            self.assertEqual(w.query('GPU-a', {}), (30, 80))
            with self.assertRaises(ValueError):
                w.query('GPU-b', {})
            smi.return_value = 'GPU-a, Tesla V100, 1000, 32768\n'
            with self.assertRaises(ValueError):
                w.query('GPU-a', {})
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='1'), self.assertRaises(ValueError):
            w.monitor_env('GPU-a')

    def test_session(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'session.json'
            p.write_text(json.dumps({'session':dict(uuid='GPU-a', nvml_ok=True)}))
            data = b'\0'.join([b'/bin',b'/fix',str(p).encode(),b'/fix',b''])
            with patch.object(subprocess, 'check_output', return_value=data):
                self.assertEqual(w.session('GPU-a', {})['MARS_NVML_REPORT'], str(p))
                with self.assertRaises(ValueError):
                    w.session('GPU-b', {})

    def test_duplicate_launcher(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(w, 'ROOT', Path(folder)), \
                patch.dict(os.environ, CONDA_DEFAULT_ENV='mars-a100'), \
                patch.object(w, 'baseline', return_value='GPU-a'), \
                patch.object(w, 'RUNNER', __file__), patch.object(w, 'verify_model') as verify, \
                patch.object(sys, 'argv', ['wait_m8r_d.py']), patch.object(sys, 'platform', 'linux'), \
                patch.dict(sys.modules, fcntl=SimpleNamespace(LOCK_EX=2, LOCK_NB=4,
                           flock=Mock(side_effect=BlockingIOError))), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            w.main()
        verify.assert_not_called()

    def test_d_runner(self):
        with patch.object(subprocess, 'Popen') as spawn:
            child = spawn.return_value.__enter__.return_value
            child.wait.return_value = 1
            for lines, retry in [(['CUDA out of memory'], True),
                                 (['[1/3] r1 issue-0-0-D','CUDA out of memory'], False),
                                 (['Docker failure'], False)]:
                child.stdout = lines
                self.assertEqual(w.run_d(w.MODEL, {}), (1, retry))
            cmd = spawn.call_args.args[0]
            self.assertIn('--resume', cmd)
            self.assertEqual(cmd[cmd.index('--gpu-fraction')+1], '0.3')
            self.assertEqual(cmd[cmd.index('--arm')+1], 'D')


if __name__ == '__main__':
    unittest.main()
