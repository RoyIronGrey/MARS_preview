"""Offline Bash and Python probe tests. No network access or real GPUs."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]/'scripts'/'mars_nvml.sh'
SCRIPT = SOURCE.read_text(encoding='utf-8')
PROBE = SCRIPT.split("<<'PY'\n", 1)[1].split('\nPY\n',1)[0]


class SessionTests(unittest.TestCase):
    def probe(self, folder, platform='NvmlCudaPlatform', cuda_uuid='123'):
        nv = NS(nvmlInit=lambda:None, nvmlShutdown=lambda:None,
                nvmlSystemGetDriverVersion=lambda:'580.178.04',
                nvmlDeviceGetHandleByUUID=lambda uuid:0,
                nvmlDeviceGetName=lambda _:b'NVIDIA A100',
                nvmlDeviceGetMemoryInfo=lambda _:NS(free=1024**3),
                nvmlDeviceGetUtilizationRates=lambda _:NS(gpu=12))
        modules = {'torch':NS(cuda=NS(device_count=lambda:1,
                   get_device_properties=lambda _:NS(name='NVIDIA A100',uuid=cuda_uuid)),
                   ones=lambda *a,**k:NS(item=lambda:1)),
                   'vllm.utils':NS(import_pynvml=lambda:nv),
                   'vllm.platforms':NS(current_platform=NS(get_device_uuid=lambda _: 'GPU-123'))}
        path = Path(folder)/'probe.json'
        path.write_text(json.dumps(dict(gpu_query=dict(returncode=0),gpus=[{}],
            runtime=dict(probe_ok=True,vllm_from_this_checkout=True,visible_gpus=[{}],
                         platform={'class':platform}),
            cuda_probe=dict(compute_ok=True,process_returncode=0,device_0=dict(
                            name='NVIDIA A100',capability=[8,0])))))
        with patch.dict(sys.modules,modules),patch.object(sys,'argv',['-',str(path),'580.178.04','local']), \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(PROBE,str(SOURCE),'exec'),{})
        return json.loads(path.read_text())['session']

    def test_probe(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(self.probe(td)['nvml_ok'])
            with self.assertRaisesRegex(SystemExit,'fallback'):
                self.probe(td,'NonNvmlCudaPlatform')
            with self.assertRaisesRegex(SystemExit,'UUID mismatch'):
                self.probe(td,cuda_uuid='456')

    def test_bash(self):
        bash = os.environ.get('TEST_GIT_BASH') or shutil.which('bash')
        if not bash:
            self.skipTest('Bash unavailable')
        with tempfile.TemporaryDirectory() as td:
            # Substitute only the kernel file, all binaries are fixtures on a private PATH.
            root = Path(td)
            scripts = root/'experiments/scripts'
            scripts.mkdir(parents=True)
            (scripts/'check_server.py').touch()
            (scripts/'mars_nvml.sh').write_text(SCRIPT.replace('/sys/module/nvidia/version',
                '$HOME/kernel'),encoding='utf8',newline='\n')
            init = r'''
set -eu
export HOME="$PWD" CONDA_DEFAULT_ENV=mars-a100 LD_LIBRARY_PATH=/existing
unset CUDA_VISIBLE_DEVICES LD_PRELOAD
export PATH="$HOME/bin:/usr/bin:/bin"
s=experiments/scripts/mars_nvml.sh
fix=$HOME/nvml-fix-580.178.04
lib=$fix/usr/lib/x86_64-linux-gnu
mkdir -p bin "$fix/usr/bin" "$lib"
echo 580.178.04 >kernel
printf '#!/bin/bash\n[[ -e "$HOME/healthy" ]]\n' >bin/nvidia-smi
printf '#!/bin/bash\n[[ "$LD_LIBRARY_PATH" == *nvml-fix* ]]\n' >"$fix/usr/bin/nvidia-smi"
printf '#!/bin/bash\n[[ ! -e "$HOME/fail" ]]\n' >bin/python
chmod +x bin/* "$fix/usr/bin/nvidia-smi"
touch "$lib/libnvidia-ml.so.580.178.04"
ln "$lib/libnvidia-ml.so.580.178.04" "$lib/libnvidia-ml.so.1"
if bash "$s"; then exit 10; fi
alias nvidia-smi='echo nvml-fix-580.178.04'
source "$s"
[[ $NVML_FIX == "$fix" && $CUDA_VISIBLE_DEVICES == 0 && -f $MARS_NVML_REPORT ]]
if alias nvidia-smi 2>/dev/null; then exit 11; fi
old=$PATH
source "$s"
[[ $PATH == "$old" && $LD_LIBRARY_PATH == "$lib:/existing" ]]
echo 580.196.07 >kernel
if source "$s"; then exit 12; fi
touch healthy
source "$s"
[[ $LD_LIBRARY_PATH == /existing && $PATH != *nvml-fix* ]]
touch fail
if source "$s"; then exit 13; fi
[[ $LD_LIBRARY_PATH == /existing ]]
export CUDA_VISIBLE_DEVICES=1
if source "$s"; then exit 14; fi
[[ $CUDA_VISIBLE_DEVICES == 1 ]]
'''
            proc = subprocess.run([bash,'--noprofile','--norc','-c',init],cwd=root,
                                  text=True,capture_output=True,timeout=45)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)


if __name__=='__main__':
    unittest.main()
