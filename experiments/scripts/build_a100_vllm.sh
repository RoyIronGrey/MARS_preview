#!/usr/bin/env bash
# Run with bash after activating the already validated mars-a100 environment.
set -Eeuo pipefail

mode="${1:-all}"
case "$mode" in
  all|--deps-only|--build-only|--check-only) ;;
  *) echo 'Usage: bash experiments/scripts/build_a100_vllm.sh [--check-only|--deps-only|--build-only]' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Expected at most one mode argument.' >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
  echo 'This build recipe requires Linux x86_64.' >&2; exit 2;
}
[[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-}" == mars-a100 ]] || {
  echo 'Activate mars-a100 before running this script.' >&2; exit 2;
}

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source_dir="$repo_root/vllm-continuum"
constraints="$repo_root/experiments/configs/a100-build-constraints.txt"
log_dir="$repo_root/outputs/a100-build"
stage=preflight
trap 'status=$?; printf "Stage %s failed (exit %s). Logs: %s\n" "$stage" "$status" "$log_dir" >&2; exit "$status"' ERR

# These exports affect this script and its children, not the calling shell.
export PATH="$CONDA_PREFIX/bin:$PATH"
export CUDA_HOME="$CONDA_PREFIX"
export CUDAToolkit_ROOT="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_TOOLKIT_ROOT_DIR="$CUDAToolkit_ROOT"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export CUDAHOSTCXX="$CXX"
export MAX_JOBS=4 NVCC_THREADS=1 TORCH_CUDA_ARCH_LIST=8.0
export VLLM_TARGET_DEVICE=cuda VLLM_USE_PRECOMPILED=0
unset VLLM_PRECOMPILED_WHEEL_LOCATION
# Bound HTTP Git transfers that stop delivering data; inherited by CMake fetches.
# Preserve caller overrides and leave Git's persistent configuration unchanged.
export GIT_HTTP_LOW_SPEED_LIMIT="${GIT_HTTP_LOW_SPEED_LIMIT:-1}"
export GIT_HTTP_LOW_SPEED_TIME="${GIT_HTTP_LOW_SPEED_TIME:-180}"

python - <<'PY'
import importlib.metadata as metadata
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

def require(condition, message):
    if not condition:
        raise SystemExit(message)

prefix = Path(os.environ['CONDA_PREFIX']).resolve()
require(Path(sys.prefix).resolve() == prefix, 'Python is outside CONDA_PREFIX.')
require(platform.python_implementation() == 'CPython' and sys.version_info[:2] == (3, 12),
        'Expected CPython 3.12.')
import torch
for name, expected in [('torch', '2.8.0+cu128'), ('torchvision', '0.23.0+cu128'),
                       ('torchaudio', '2.8.0+cu128')]:
    actual = metadata.version(name)
    require(actual == expected, f'{name}: expected {expected}, found {actual}.')
require(torch.version.cuda == '12.8', 'Expected the CUDA 12.8 PyTorch runtime.')
require(tuple(map(int, metadata.version('pip').split('.')[:2])) >= (25, 2),
        'Pip >=25.2 is required for download resume options.')
for key in ('CC', 'CXX', 'CUDACXX'):
    require(Path(os.environ[key]).is_file(), f'Missing compiler: {os.environ[key]}')
toolkit = Path(os.environ['CUDAToolkit_ROOT'])
for path in (toolkit / 'include/cuda.h', toolkit / 'lib/libcudart.so'):
    require(path.is_file(), f'Missing CUDA development file: {path}')
nvcc = subprocess.check_output([os.environ['CUDACXX'], '--version'], text=True)
require(re.search(r'release 12\.8\b', nvcc), 'Expected nvcc 12.8.')
gcc = subprocess.check_output([os.environ['CXX'], '-dumpversion'], text=True).strip()
require(gcc.split('.')[0] == '12', f'Expected G++ 12, found {gcc}.')
cmake = subprocess.check_output(['cmake', '--version'], text=True).splitlines()[0]
version = tuple(map(int, cmake.split()[2].split('.')[:2]))
require((3, 26) <= version < (4, 0), f'Unexpected CMake: {cmake}')
print(f'Preflight passed: Python {platform.python_version()}, Torch {torch.__version__}, '
      f'nvcc 12.8, G++ {gcc}, {cmake}', flush=True)
PY
[[ "$mode" != --check-only ]] || exit 0

mkdir -p "$log_dir"
printf '\n=== %s mode=%s ===\n' "$(date -Is)" "$mode" | tee -a "$log_dir/session.log"
git -C "$repo_root" rev-parse HEAD | tee -a "$log_dir/session.log"
df -h "$repo_root" "$CONDA_PREFIX" | tee -a "$log_dir/session.log"

# All torch wheels are already installed; resolve other packages from PyPI.
# --isolated ignores pip user settings; use explicit network options here.
pip_options=(--isolated --disable-pip-version-check --timeout 180 --retries 5 --resume-retries 5)
if [[ "$mode" != --build-only ]]; then
  stage=dependencies
  python -m pip "${pip_options[@]}" install --index-url https://pypi.org/simple \
    -c "$constraints" -r "$source_dir/requirements/build.txt" \
    -r "$source_dir/requirements/cuda.txt" 2>&1 | tee -a "$log_dir/deps.log"
  python -m pip check 2>&1 | tee -a "$log_dir/deps.log"
  echo 'Dependency installation completed.'
fi
[[ "$mode" != --deps-only ]] || exit 0

stage=build
python -m pip check 2>&1 | tee -a "$log_dir/build.log"
python -m pip "${pip_options[@]}" install --index-url https://pypi.org/simple \
  -c "$constraints" --no-build-isolation --no-deps -v -e "$source_dir" \
  2>&1 | tee -a "$log_dir/build.log"
python -m pip check 2>&1 | tee -a "$log_dir/build.log"
python -m pip freeze > "$log_dir/pip-freeze.txt"

stage=runtime-validation
python "$repo_root/experiments/scripts/check_server.py" --runtime > "$log_dir/runtime.json"
python - "$log_dir/runtime.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    report = json.load(handle)['runtime']
print(json.dumps(report, indent=2), flush=True)
if not report.get('probe_ok'):
    raise SystemExit('Source installation completed, but runtime validation failed. '
                     'Review runtime.json before loading a model.')
PY
echo "Source installation and import/platform checks passed. Logs: $log_dir"
echo 'No model was downloaded or loaded; model execution is still unverified.'
