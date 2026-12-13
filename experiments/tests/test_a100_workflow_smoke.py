"""Validate tool-loop evidence and actual CPU file tools; never load a model/GPU."""
import importlib.util
import json
from pathlib import Path
import queue
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'scripts'))
import run_a100_workflow_smoke as smoke


class WorkflowEvidenceTests(unittest.TestCase):
    def make_run(self, root):
        tasks = smoke.tasks_for(1)
        marker = tasks[0]['workspace_init'][0]['content'].strip()
        out = root / 'driver' / 'run'
        workspace = out / 'workspaces' / 'req_00000000'
        workspace.mkdir(parents=True)
        (workspace / 'answer.txt').write_text(marker, encoding='utf-8')
        gpu = {'completion_tokens': 10, 'text': 'CPU-test fixture; no GPU was run'}
        trace = {'request_id': 'req_00000000', 'dataset_request_id': tasks[0]['request_id'],
                 'error': None, 'rounds': [
            {'gpu': gpu, 'action': {'action': 'tool', 'tool': 'read_file', 'path': 'evidence.txt'},
             'tool': {'tool_rc': 0, 'venv_rc': 0, 'command_results': [{'rc': 0, 'stdout_tail': marker}]}},
            {'gpu': gpu, 'action': {'action': 'tool', 'tool': 'write_file', 'path': 'answer.txt'},
             'tool': {'tool_rc': 0, 'venv_rc': 0}},
            {'gpu': gpu, 'action': {'action': 'final'}}]}
        return tasks, out, workspace, trace

    def validate(self, root, out, tasks, trace):
        (out / 'traces.jsonl').write_text(json.dumps(trace) + '\n', encoding='utf-8')
        return smoke.validate_run(root, tasks)

    def test_success_requires_file_and_tool_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks, out, _, trace = self.make_run(root)
            self.assertTrue(self.validate(root, out, tasks, trace)[0]['marker_matches'])

    def test_premature_final_does_not_count_as_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks, out, _, trace = self.make_run(root)
            trace['rounds'] = trace['rounds'][-1:]
            with self.assertRaisesRegex(ValueError, 'read/write sequence'):
                self.validate(root, out, tasks, trace)

    def test_failed_tool_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks, out, _, trace = self.make_run(root)
            trace['rounds'][0]['tool']['tool_rc'] = 125
            with self.assertRaisesRegex(ValueError, 'failed or synthetic'):
                self.validate(root, out, tasks, trace)

    def test_wrong_answer_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks, out, workspace, trace = self.make_run(root)
            (workspace / 'answer.txt').write_text('incorrect', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'missing/wrong answer'):
                self.validate(root, out, tasks, trace)

    def test_missing_task_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks, out, _, trace = self.make_run(root)
            with self.assertRaisesRegex(ValueError, 'Missing task traces'):
                self.validate(root, out, smoke.tasks_for(2), trace)

    def test_missing_return_gpu_turn_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tasks, out, _, trace = self.make_run(root)
            trace['rounds'][-1]['gpu'] = None
            with self.assertRaisesRegex(ValueError, 'missing actual GPU turn'):
                self.validate(root, out, tasks, trace)

    def test_marker_is_not_in_model_prompt_and_tasks_repeat_identically(self):
        tasks = smoke.tasks_for(4)
        self.assertEqual(tasks, smoke.tasks_for(4))
        for task in tasks:
            self.assertNotIn(task['workspace_init'][0]['content'].strip(), task['payload']['text'])


class CpuAndBudgetTests(unittest.TestCase):
    def test_physical_siblings_cannot_be_split_between_groups(self):
        with self.assertRaisesRegex(ValueError, 'physical cores'):
            smoke.check_cpu_sets({0}, {40}, {0, 40}, {0: (0, 0), 40: (0, 0)})

    def test_allowed_different_physical_cores(self):
        smoke.check_cpu_sets({0, 1}, {4, 5}, set(range(6)), {i: (0, i) for i in range(6)})

    def test_cpu_outside_allowance_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'CPU allowance'):
            smoke.check_cpu_sets({0}, {4}, {0, 1}, {0: (0, 0), 4: (0, 4)})

    def test_command_keeps_the_small_engine_budget(self):
        args = types.SimpleNamespace(model='/local/model', policy='mars', requests=2,
                                     cpu_gpu='0-3', cpu_tool='4-5')
        cmd = smoke.build_command(args, Path('/run'))
        for flag, value in [('--gpu-memory-utilization', '0.30'), ('--max-num-seqs', '4'),
                            ('--max-num-batched-tokens', '1024'), ('--max-model-len', '4096')]:
            self.assertEqual(cmd[cmd.index(flag) + 1], value)


class ActualFileToolTests(unittest.TestCase):
    def test_upstream_worker_reads_and_writes_without_creating_a_venv(self):
        pool_dir = BASE / 'replay/vllm_tool_baseline'
        sys.path.insert(0, str(pool_dir))
        try:
            import tool_pool
        finally:
            sys.path.remove(str(pool_dir))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = 'actual-cpu-file-tool-check'
            (root / 'evidence.txt').write_text(marker, encoding='utf-8')
            tasks, results, ready = queue.Queue(), queue.Queue(), queue.Queue()
            for number, action in enumerate([
                {'tool': 'read_file', 'path': 'evidence.txt'},
                {'tool': 'write_file', 'path': 'answer.txt', 'content': marker}]
            ):
                tasks.put({'task_id': str(number), 'spec': {'workspace_dir': str(root),
                           'request_id': 'cpu-check', 'round_id': number, 'action': action}})
            tasks.put(None)
            cfg = tool_pool.ToolPoolConfig(cpu_cores=[0], venv_root=root / 'venvs',
                                           tool_env_mode='workspace_venv', sleep_s=0)
            with patch.object(tool_pool, '_set_affinity'), patch.dict('os.environ'):
                tool_pool._tool_worker(0, tasks, results, ready, cfg)
            first, second = results.get_nowait(), results.get_nowait()
            self.assertEqual(first['command_results'][0]['stdout_tail'], marker)
            self.assertEqual((first['tool_rc'], second['tool_rc']), (0, 0))
            self.assertEqual((root / 'answer.txt').read_text(), marker)
            self.assertFalse((root / '.venv').exists())


if __name__ == '__main__':
    unittest.main()
