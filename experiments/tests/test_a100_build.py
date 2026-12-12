"""CPU-only checks for build failure handling; no installs or CUDA calls."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'experiments/scripts/build_a100_vllm.sh'
spec = importlib.util.spec_from_file_location('check_server', SCRIPT.with_name('check_server.py'))
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class RuntimeReportTests(unittest.TestCase):
    def setUp(self):
        self.good = {
            'cuda_available': True,
            'vllm_file': str(ROOT / 'vllm-continuum/vllm/__init__.py'),
            'fa2': {'import_ok': True}, 'fa3': {'import_ok': True},
            'platform': {'is_cuda': True},
            'core_extensions': {name: {'import_ok': True} for name in
                                ('vllm._C', 'vllm._moe_C', 'vllm.cumem_allocator')},
        }

    def probe(self, data, returncode=0):
        output = {'returncode': returncode, 'stderr': 'diagnostic',
                  'stdout': 'MARS_RUNTIME_JSON=' + json.dumps(data)}
        def fake_command(argv, **kwargs):
            compile(argv[-1], '<runtime child>', 'exec')
            return output
        with patch.object(server, 'command', side_effect=fake_command):
            return server.runtime_probe(ROOT)

    def test_success_requires_all_checks(self):
        self.assertTrue(self.probe(self.good)['probe_ok'])

    def test_native_failure_after_json_is_failure(self):
        self.assertFalse(self.probe(self.good, 139)['probe_ok'])

    def test_missing_extension_or_cuda_platform_is_failure(self):
        for key in ('extension', 'platform', 'checkout'):
            with self.subTest(key=key):
                data = copy.deepcopy(self.good)
                if key == 'extension':
                    del data['core_extensions']['vllm._C']
                elif key == 'platform':
                    data['platform']['is_cuda'] = False
                else:
                    data['vllm_file'] = str(ROOT / 'other-install/vllm/__init__.py')
                self.assertFalse(self.probe(data)['probe_ok'])

    def test_timeout_without_report_is_failure(self):
        with patch.object(server, 'command', return_value={'returncode': None, 'error': 'timeout'}):
            self.assertFalse(server.runtime_probe(ROOT)['probe_ok'])


BASH = shutil.which('bash')
if not BASH and os.name == 'nt':
    candidate = Path(r'C:\Program Files\Git\bin\bash.exe')
    if candidate.is_file():
        BASH = str(candidate)


@unittest.skipUnless(BASH, 'Bash is needed for shell failure-handling checks')
class BuildScriptTests(unittest.TestCase):
    def test_shell_syntax(self):
        result = subprocess.run([BASH, '--noprofile', '--norc', '-n', str(SCRIPT)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def run_mock(self, mode, environment='mars-a100', fail=''):
        (ROOT / 'outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'outputs', prefix='build-test-') as temp:
            root = Path(temp)
            script = root / 'experiments/scripts/build_a100_vllm.sh'
            script.parent.mkdir(parents=True)
            shutil.copyfile(SCRIPT, script)
            trace = root / 'commands.txt'
            env = os.environ.copy()
            env.update(TEST_SCRIPT=script.as_posix(), TEST_TRACE=trace.as_posix(),
                       TEST_FAIL=fail, CONDA_DEFAULT_ENV=environment,
                       CONDA_PREFIX=(root / 'envs/mars-a100').as_posix(), TEST_MODE=mode)
            env.pop('GIT_HTTP_LOW_SPEED_LIMIT', None)
            env.pop('GIT_HTTP_LOW_SPEED_TIME', None)
            harness = r'''
uname() { case "$1" in -s) echo Linux ;; -m) echo x86_64 ;; esac; }
git() { echo mock-commit; }
df() { echo mock-disk; }
python() {
  if [[ "$1" == - ]]; then cat >/dev/null; return 0; fi
  printf 'jobs=%s git_limit=%s git_time=%s args=%s\n' "$MAX_JOBS" "$GIT_HTTP_LOW_SPEED_LIMIT" "$GIT_HTTP_LOW_SPEED_TIME" "$*" >> "$TEST_TRACE"
  if [[ "$TEST_FAIL" == deps && "$*" == *requirements/build.txt* ]]; then return 17; fi
  if [[ "$TEST_FAIL" == build && "$*" == *' -e '* ]]; then return 19; fi
  return 0
}
source "$TEST_SCRIPT" "$TEST_MODE"
'''
            result = subprocess.run([BASH, '--noprofile', '--norc', '-c', harness],
                                    env=env, capture_output=True, text=True)
            return result, trace.read_text() if trace.exists() else ''

    def test_wrong_environment_stops_before_pip(self):
        result, trace = self.run_mock('--deps-only', environment='ogbn-papers')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(trace, '')

    def test_dependency_failure_prevents_build(self):
        result, trace = self.run_mock('all', fail='deps')
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertNotIn(' -e ', trace)

    def test_deps_only_does_not_build(self):
        result, trace = self.run_mock('--deps-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('requirements/cuda.txt', trace)
        self.assertNotIn(' -e ', trace)

    def test_build_failure_stops_before_runtime_probe(self):
        result, trace = self.run_mock('--build-only', fail='build')
        self.assertEqual(result.returncode, 19, result.stderr)
        self.assertIn('--no-build-isolation --no-deps', trace)
        self.assertIn('jobs=4 ', trace)
        self.assertIn('git_limit=1 git_time=180 ', trace)
        self.assertNotIn('--runtime', trace)


if __name__ == '__main__':
    unittest.main()
