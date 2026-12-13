"""Local metadata and GPU selection tests; no checkpoints or GPUs are loaded."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/smoke_local_model.py'
spec = importlib.util.spec_from_file_location('smoke_local_model', SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class ModelMetadataTests(unittest.TestCase):
    def make_model(self, root):
        (root / 'config.json').write_text(json.dumps({'architectures': ['Qwen2ForCausalLM'],
                                                      'model_type': 'qwen2'}))
        (root / 'tokenizer_config.json').write_text('{}')
        (root / 'tokenizer.json').write_text('{}')
        (root / 'model.safetensors').write_bytes(b'unit-test-placeholder')

    def test_single_file_model_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_model(root)
            info = smoke.inspect_model(root)
            self.assertEqual(info['weight_files'], 1)
            self.assertIsNone(info['quantization_config'])

    def test_missing_shard_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_model(root)
            (root / 'model.safetensors.index.json').write_text(
                json.dumps({'weight_map': {'layer': 'missing.safetensors'}}))
            with self.assertRaisesRegex(ValueError, 'Missing weight shard'):
                smoke.inspect_model(root)

    def test_lfs_pointer_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_model(root)
            (root / 'model.safetensors').write_text('version https://git-lfs.github.com/spec/v1\n')
            with self.assertRaisesRegex(ValueError, 'LFS pointer'):
                smoke.inspect_model(root)

    def test_embedding_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_model(root)
            (root / 'config.json').write_text(json.dumps({'architectures': ['Qwen3Model']}))
            with self.assertRaisesRegex(ValueError, 'text generation'):
                smoke.inspect_model(root)

    def test_empty_weight_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_model(root)
            (root / 'model.safetensors').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'Empty weight file'):
                smoke.inspect_model(root)

    def test_quantization_metadata_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_model(root)
            config = {'architectures': ['Qwen2ForCausalLM'], 'quantization_config': {'quant_method': 'awq'}}
            (root / 'config.json').write_text(json.dumps(config))
            self.assertEqual(smoke.inspect_model(root)['quantization_config']['quant_method'], 'awq')


class GpuSelectionTests(unittest.TestCase):
    def torch(self, name='NVIDIA A100 80GB PCIe', major=8, count=1, free=70):
        props = types.SimpleNamespace(name=name, major=major, minor=0)
        return types.SimpleNamespace(cuda=types.SimpleNamespace(
            is_available=lambda: True, device_count=lambda: count,
            get_device_properties=lambda index: props,
            mem_get_info=lambda index: (free * 1024**3, 80 * 1024**3)))

    def test_a100_selected(self):
        self.assertEqual(smoke.check_a100(self.torch(), 0.3)['capability'], [8, 0])

    def test_v100_is_rejected_before_model_load(self):
        with self.assertRaisesRegex(ValueError, 'Expected A100'):
            smoke.check_a100(self.torch(name='Tesla V100', major=7), 0.3)

    def test_unmasked_dual_gpu_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'exactly one A100'):
            smoke.check_a100(self.torch(count=2), 0.3)

    def test_insufficient_free_memory_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'startup budget'):
            smoke.check_a100(self.torch(free=10), 0.3)


if __name__ == '__main__':
    unittest.main()
