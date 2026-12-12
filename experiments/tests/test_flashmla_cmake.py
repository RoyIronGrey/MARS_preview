"""Exercise the real FlashMLA CMake guard with downloads and GPU builds mocked."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CMAKE = os.environ.get('MARS_TEST_CMAKE') or shutil.which('cmake')

DRIVER = r'''
cmake_minimum_required(VERSION 3.26)
set(TEST_TRACE "${CMAKE_CURRENT_LIST_DIR}/trace.txt")
file(WRITE "${TEST_TRACE}" "")
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/modules")
include("${VLLM_SOURCE}/cmake/utils.cmake")

function(FetchContent_Declare name)
  file(APPEND "${TEST_TRACE}" "declare:${name}:${ARGN}\n")
  set(flashmla_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/fake-source" PARENT_SCOPE)
endfunction()
function(FetchContent_MakeAvailable name)
  file(APPEND "${TEST_TRACE}" "fetch:${name}\n")
endfunction()
function(add_custom_target name)
  file(APPEND "${TEST_TRACE}" "custom:${name}\n")
endfunction()
function(set_gencode_flags_for_srcs)
endfunction()
function(define_gpu_extension_target name)
  file(APPEND "${TEST_TRACE}" "extension:${name}\n")
endfunction()

set(CUDA_ARCHS "${TEST_ARCHS}")
set(CMAKE_CUDA_COMPILER_VERSION "${TEST_CUDA}")
include("${VLLM_SOURCE}/cmake/external_projects/flashmla.cmake")
file(APPEND "${TEST_TRACE}" "parent-continued\n")
'''


@unittest.skipUnless(CMAKE, 'CMake >=3.26 is required for guard tests')
class FlashMlaGuardTests(unittest.TestCase):
    def configure(self, arches, cuda='12.8.93', local=False):
        (ROOT / 'outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'outputs', prefix='flashmla-test-') as temp:
            root = Path(temp)
            (root / 'modules').mkdir()
            (root / 'modules/FetchContent.cmake').write_text('# Downloads are mocked.\n')
            driver = root / 'driver.cmake'
            driver.write_text(DRIVER)
            argv = [CMAKE, '-DVLLM_SOURCE=' + (ROOT / 'vllm-continuum').as_posix(),
                    '-DTEST_ARCHS=' + arches, '-DTEST_CUDA=' + cuda]
            if local:
                argv.append('-DFLASH_MLA_SRC_DIR=' + (root / 'existing-source').as_posix())
            argv.extend(['-P', str(driver)])
            env = os.environ.copy()
            env.pop('FLASH_MLA_SRC_DIR', None)
            result = subprocess.run(argv, env=env, cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            trace = (root / 'trace.txt').read_text()
            self.assertIn('parent-continued', trace)
            return trace, result.stdout

    def test_a100_skips_fetch_and_keeps_empty_target(self):
        trace, output = self.configure('8.0')
        self.assertNotIn('declare:', trace)
        self.assertNotIn('fetch:', trace)
        self.assertIn('custom:_flashmla_C', trace)
        self.assertNotIn('extension:', trace)
        self.assertIn('Skipping FlashMLA source download', output)

    def test_hopper_preserves_pinned_fetch_and_extension(self):
        trace, _ = self.configure('9.0')
        self.assertIn('fetch:flashmla', trace)
        self.assertIn('a757314c04eedd166e329e846c820eb1bdd702de', trace)
        self.assertIn('extension:_flashmla_C', trace)
        self.assertNotIn('custom:', trace)

    def test_mixed_architectures_still_build_for_hopper(self):
        trace, _ = self.configure('8.0;9.0')
        self.assertIn('fetch:flashmla', trace)
        self.assertIn('extension:_flashmla_C', trace)

    def test_unsupported_cuda_skips_fetch(self):
        trace, _ = self.configure('9.0', cuda='12.2.0')
        self.assertNotIn('fetch:', trace)
        self.assertIn('custom:_flashmla_C', trace)

    def test_hopper_preserves_local_source_override(self):
        trace, _ = self.configure('9.0', local=True)
        self.assertIn('SOURCE_DIR;', trace)
        self.assertNotIn('GIT_REPOSITORY', trace)
        self.assertIn('extension:_flashmla_C', trace)


if __name__ == '__main__':
    unittest.main()
