"""Run the real discovery function with mocked NVML and CUDA; no GPU required."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import types
from typing import Optional
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'vllm-continuum/vllm/platforms/__init__.py'
CUDA_PLATFORM = 'vllm.platforms.cuda.CudaPlatform'


class NVMLError_LibRmVersionMismatch(Exception):
    pass


class CudaDiscoveryTests(unittest.TestCase):
    def setUp(self):
        source = ast.parse(SOURCE.read_text())
        function = next(node for node in source.body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == 'cuda_platform_plugin')
        self.cpu_build = False
        self.logger = Mock()
        namespace = {'Optional': Optional, 'logger': self.logger,
                     'vllm_version_matches_substr': lambda value: self.cpu_build}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), 'exec'),
             namespace)
        self.discover = namespace['cuda_platform_plugin']
        self.nvml = Mock()
        self.nvml.nvmlInit.side_effect = NVMLError_LibRmVersionMismatch('test mismatch')
        self.nvml.nvmlDeviceGetCount.return_value = 1
        self.torch = types.ModuleType('torch')
        self.torch.version = types.SimpleNamespace(cuda='12.8')
        self.torch.cuda = types.SimpleNamespace(is_available=Mock(return_value=True),
                                               device_count=Mock(return_value=1))

    def probe(self, jetson=False):
        vllm = types.ModuleType('vllm')
        vllm.__path__ = []
        utils = types.ModuleType('vllm.utils')
        utils.import_pynvml = lambda: self.nvml
        modules = {'vllm': vllm, 'vllm.utils': utils, 'torch': self.torch}
        with patch.dict(sys.modules, modules), \
             patch('os.path.isfile', return_value=jetson), \
             patch('os.path.exists', return_value=False):
            return self.discover()

    def test_nvml_error_with_working_cuda_selects_cuda(self):
        self.assertEqual(self.probe(), CUDA_PLATFORM)
        self.torch.cuda.is_available.assert_called_once()
        self.logger.warning.assert_called_once()

    def test_cpu_vllm_build_does_not_activate_cuda(self):
        self.cpu_build = True
        self.assertIsNone(self.probe())
        self.torch.cuda.is_available.assert_not_called()

    def test_cpu_torch_build_does_not_activate_cuda(self):
        self.torch.version.cuda = None
        self.assertIsNone(self.probe())
        self.torch.cuda.is_available.assert_not_called()

    def test_unavailable_cuda_does_not_activate(self):
        self.torch.cuda.is_available.return_value = False
        self.assertIsNone(self.probe())

    def test_empty_cuda_visibility_does_not_activate(self):
        self.torch.cuda.device_count.return_value = 0
        self.assertIsNone(self.probe())

    def test_healthy_nvml_keeps_existing_path(self):
        self.nvml.nvmlInit.side_effect = None
        self.assertEqual(self.probe(), CUDA_PLATFORM)
        self.nvml.nvmlShutdown.assert_called_once()
        self.torch.cuda.is_available.assert_not_called()

    def test_healthy_nvml_without_devices_does_not_fallback(self):
        self.nvml.nvmlInit.side_effect = None
        self.nvml.nvmlDeviceGetCount.return_value = 0
        self.assertIsNone(self.probe())
        self.torch.cuda.is_available.assert_not_called()

    def test_non_nvml_errors_still_propagate(self):
        self.nvml.nvmlInit.side_effect = ValueError('unrelated error')
        with self.assertRaises(ValueError):
            self.probe()

    def test_existing_jetson_fallback_is_preserved(self):
        self.assertEqual(self.probe(jetson=True), CUDA_PLATFORM)
        self.torch.cuda.is_available.assert_not_called()


if __name__ == '__main__':
    unittest.main()
