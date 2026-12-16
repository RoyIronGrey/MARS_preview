#!/usr/bin/env bash
# Ubuntu 22.04 x86_64. Use "source" inside the SSH/tmux shell that will run MARS.
if [[ -z ${BASH_VERSION:-} ]]; then
    echo 'Use Bash and source this script.' >&2
    return 2 2>/dev/null || exit 2
fi
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo 'Run: source experiments/scripts/mars_nvml.sh [--prepare]' >&2
    exit 2
fi

_mars_nvml_strip() {
    local value=$1 skip=$2 entry result='' sep=''
    while :; do
        entry=${value%%:*}
        if [[ -n $entry && $entry != "$skip" ]]; then
            result+="$sep$entry"
            sep=:
        fi
        [[ $value == *:* ]] || break
        value=${value#*:}
    done
    printf '%s' "$result"
}

_mars_nvml_prepare() (
    # Isolated staging area. Never install a driver, extract libcuda or overwrite files.
    set -o pipefail
    umask 077
    local fix=$1 stage pkg url sha
    url='https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/libnvidia-compute-580_580.178.04-1ubuntu1_amd64.deb'
    sha=fa75f7696a957669c0c67992df584a3dd3d6e6a30ea15754ac4a0dfeab7ae3b8
    if [[ -e $fix || -L $fix ]]; then
        echo "Incomplete directory $fix. Inspect it first. No files overwritten." >&2
        return 1
    fi
    stage=$(mktemp -d "$HOME/.mars-nvml.XXXXXXXX") || return 1
    pkg=$stage/nvidia.deb
    printf 'Staging NVIDIA files in %s\n' "$stage" >&2
    wget --timeout=45 --tries=3 -O "$pkg" "$url" || return 1
    printf '%s  %s\n' "$sha" "$pkg" | sha256sum -c - || return 1
    dpkg-deb --fsys-tarfile "$pkg" | tar -xf - -C "$stage" \
        ./usr/bin/nvidia-smi \
        ./usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 \
        ./usr/lib/x86_64-linux-gnu/libnvidia-ml.so.580.178.04 || return 1
    mv -Tn -- "$stage" "$fix" && [[ ! -e $stage ]]
)

_mars_nvml_session() {
    local root kernel fix bin lib path0 ld0 newpath newld mode=system log
    local version=580.178.04
    if [[ $# -gt 1 || ( $# == 1 && $1 != --prepare ) ]]; then
        echo 'Usage: source experiments/scripts/mars_nvml.sh [--prepare]' >&2
        return 2
    fi
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P) || return 1
    [[ -f $root/experiments/scripts/check_server.py ]] || {
        echo 'Place this script under MARS/experiments/scripts/.' >&2
        return 1
    }
    if [[ ${CUDA_VISIBLE_DEVICES-0} != 0 ]]; then
        echo 'CUDA_VISIBLE_DEVICES already restricts devices. Use your assigned A100 shell (device 0).' >&2
        return 1
    fi
    if [[ ${LD_PRELOAD:-} == *libnvidia-ml* ]]; then
        echo 'Conflicting NVML in LD_PRELOAD. Check the current shell first.' >&2
        return 1
    fi
    if [[ ${CONDA_DEFAULT_ENV:-} != mars-a100 ]]; then
        if ! declare -F conda >/dev/null; then
            [[ -r $HOME/anaconda3/etc/profile.d/conda.sh ]] || {
                echo 'Initialize Conda and activate mars-a100 first.' >&2
                return 1
            }
            source "$HOME/anaconda3/etc/profile.d/conda.sh" || return 1
        fi
        conda activate mars-a100 || return 1
    fi
    [[ ${CONDA_DEFAULT_ENV:-} == mars-a100 ]] || return 1
    if [[ -r /sys/module/nvidia/version ]]; then
        kernel=$(< /sys/module/nvidia/version)
    elif [[ -r /proc/driver/nvidia/version ]]; then
        kernel=$(sed -nE 's/^NVRM version:.*Module[[:space:]]+([0-9.]+).*/\1/p' /proc/driver/nvidia/version)
    else
        echo 'Cannot read the running NVIDIA module version.' >&2
        return 1
    fi
    [[ $kernel =~ ^[0-9]+(\.[0-9]+)+$ ]] || { echo "Unknown NVIDIA version $kernel" >&2; return 1; }
    fix="$HOME/nvml-fix-$version"
    bin="$fix/usr/bin"
    lib="$fix/usr/lib/x86_64-linux-gnu"
    path0=$(_mars_nvml_strip "$PATH" "$bin") || return 1
    ld0=$(_mars_nvml_strip "${LD_LIBRARY_PATH:-}" "$lib") || return 1
    newpath=$path0
    newld=$ld0
    # Check an actual subprocess, bypassing any interactive alias.
    if ! env PATH="$path0" LD_LIBRARY_PATH="$ld0" nvidia-smi -L >/dev/null 2>&1; then
        if [[ $kernel != "$version" ]]; then
            echo "System NVML failed. Kernel $kernel does not match $version. Refusing the old library." >&2
            return 1
        fi
        if [[ ! -e $fix && ${1:-} == --prepare ]]; then
            _mars_nvml_prepare "$fix" || return 1
        fi
        if [[ ! -x $bin/nvidia-smi || ! -r $lib/libnvidia-ml.so.$version ||
              ! $lib/libnvidia-ml.so.1 -ef $lib/libnvidia-ml.so.$version ]]; then
            echo "Missing or mismatched NVML files in $fix." >&2
            echo "If absent: source '$root/experiments/scripts/mars_nvml.sh' --prepare" >&2
            return 1
        fi
        if compgen -G "$lib/libcuda.so*" >/dev/null; then
            echo "Unexpected libcuda in $lib. Use the NVML-only directory." >&2
            return 1
        fi
        mode=local
        newpath="$bin:$path0"
        newld="$lib${ld0:+:$ld0}"
    fi

    mkdir -p "$root/outputs/nvml" || return 1
    log=$(mktemp "$root/outputs/nvml/session-$(date +%Y%m%d-%H%M%S)-XXXXXX.json") || return 1
    printf 'Kernel %s | NVML %s | log %s\n' "$kernel" "$mode" "$log"
    # Export into a test subshell first. Failure leaves the shell's NVML selection alone.
    (
        export PATH="$newpath" CUDA_VISIBLE_DEVICES=0
        if [[ -n $newld ]]; then export LD_LIBRARY_PATH="$newld"; else unset LD_LIBRARY_PATH; fi
        cd "$root" || exit 1
        command nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv || exit 1
        command python experiments/scripts/check_server.py --runtime --cuda-probe > "$log" || exit 1
        command python - "$log" "$kernel" "$mode" <<'PY'
import json, sys
from pathlib import Path
log, kernel, mode = sys.argv[1:]
path = Path(log)
r = json.loads(path.read_text())
runtime, probe = r['runtime'], r['cuda_probe']
def require(ok, reason):
    if not ok:
        raise SystemExit(f'{reason}. See {path}')
require(r['gpu_query']['returncode'] == 0 and r['gpus'], 'NVML inventory failed')
require(runtime.get('probe_ok') and runtime.get('vllm_from_this_checkout'), 'Repository vLLM probe failed')
require(runtime['platform']['class'] == 'NvmlCudaPlatform', 'NVML fallback detected')
require(probe.get('compute_ok') and probe.get('process_returncode') == 0, 'CUDA probe failed')
require(len(runtime['visible_gpus']) == 1 and 'A100' in probe['device_0']['name']
        and probe['device_0']['capability'] == [8, 0], 'Expected one visible CUDA A100')
import torch
from vllm.utils import import_pynvml
from vllm.platforms import current_platform
nv = import_pynvml()
def text(x):
    return x.decode() if isinstance(x, bytes) else str(x)
def canonical(x):
    return text(x).lower().removeprefix('gpu-').replace('-', '')
nv.nvmlInit()
try:
    driver = text(nv.nvmlSystemGetDriverVersion())
    require(driver == kernel, 'NVML and kernel driver versions differ')
    uuid = text(current_platform.get_device_uuid(0))
    handle = nv.nvmlDeviceGetHandleByUUID(uuid)
    name = text(nv.nvmlDeviceGetName(handle))
    require('A100' in name and torch.cuda.device_count() == 1, 'vLLM selected the wrong GPU')
    props = torch.cuda.get_device_properties(0)
    require('A100' in props.name, 'CUDA selected the wrong GPU')
    cuda_uuid = getattr(props, 'uuid', None)
    if cuda_uuid is not None:
        require(canonical(cuda_uuid) == canonical(uuid), 'CUDA and vLLM GPU UUID mismatch')
    mem = nv.nvmlDeviceGetMemoryInfo(handle)
    util = nv.nvmlDeviceGetUtilizationRates(handle)
    require(torch.ones(1, device='cuda:0').item() == 1, 'CUDA with NVML failed')
    r['session'] = dict(mode=mode, kernel=kernel, driver=driver, uuid=uuid, gpu=name,
                        cuda_uuid_checked=cuda_uuid is not None, free_mib=mem.free//2**20,
                        utilization_pct=util.gpu, nvml_ok=True)
    path.write_text(json.dumps(r, ensure_ascii=False, indent=2)+'\n')
    print(f'NvmlCudaPlatform | {uuid} | {name} | free {mem.free//2**20} MiB | GPU {util.gpu}%')
finally:
    nv.nvmlShutdown()
PY
    ) || { echo "NVML/CUDA check failed. Do not start experiments. Report: $log" >&2; return 1; }

    export PATH="$newpath" CUDA_VISIBLE_DEVICES=0 MARS_NVML_REPORT="$log"
    if [[ -n $newld ]]; then export LD_LIBRARY_PATH="$newld"; else unset LD_LIBRARY_PATH; fi
    if [[ $mode == local ]]; then export NVML_FIX="$fix"; else unset NVML_FIX; fi
    if alias nvidia-smi 2>/dev/null | grep -Fq 'nvml-fix-580.178.04'; then
        unalias nvidia-smi
    fi
    hash -r
    printf 'MARS NVML READY | CUDA_VISIBLE_DEVICES=0 | %s\n' "$MARS_NVML_REPORT"
}

unset MARS_NVML_REPORT
if _mars_nvml_session "$@"; then
    unset -f _mars_nvml_session _mars_nvml_strip _mars_nvml_prepare
    return 0
else
    unset -f _mars_nvml_session _mars_nvml_strip _mars_nvml_prepare
    return 1
fi
