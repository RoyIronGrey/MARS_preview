#!/usr/bin/env python3
"""Collect a read-only MARS server report; no installs, downloads, or model loads."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def command(argv: list[str], timeout: int = 15) -> dict:
    try:
        result = subprocess.run(argv, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"returncode": None, "error": str(error)}


def memory_gib() -> dict:
    path = Path("/proc/meminfo")
    if platform.system() != "Linux" or not path.is_file():
        return {"note": "Host memory collection is supported on Linux."}
    fields = {}
    for line in path.read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            fields[key] = round(int(value.split()[0]) / 1024**2, 2)
    return fields


def gpu_inventory(result: dict) -> list[dict]:
    if result.get("returncode") != 0:
        return []
    gpus = []
    for row in csv.reader(io.StringIO(result["stdout"])):
        if len(row) != 5:
            continue
        index, name, total, free, driver = (value.strip() for value in row)
        gpus.append({"index": index, "name": name, "memory_total_mib": total,
                     "memory_free_mib": free, "driver_version": driver})
    return gpus


def runtime_probe(root: Path) -> dict:
    # A separate process contains native import failures and uses the active env.
    probe = r'''
import importlib, json
data = {}
try:
    import torch
    data["torch"] = torch.__version__
    data["torch_cuda"] = torch.version.cuda
    data["cuda_available"] = torch.cuda.is_available()
    data["visible_gpus"] = [
        {"name": torch.cuda.get_device_name(i),
         "capability": list(torch.cuda.get_device_capability(i))}
        for i in range(torch.cuda.device_count())
    ]
except Exception as error:
    data["torch_error"] = str(error)
try:
    import vllm
    data["vllm_file"] = vllm.__file__
except Exception as error:
    data["vllm_error"] = str(error)
for version in (2, 3):
    name = "vllm.vllm_flash_attn._vllm_fa%d_C" % version
    try:
        module = importlib.import_module(name)
        data["fa%d" % version] = {"import_ok": True, "file": module.__file__}
    except Exception as error:
        data["fa%d" % version] = {"import_ok": False, "error": str(error)}
data["core_extensions"] = {}
for name in ("vllm._C", "vllm._moe_C", "vllm.cumem_allocator"):
    try:
        module = importlib.import_module(name)
        data["core_extensions"][name] = {"import_ok": True, "file": module.__file__}
    except Exception as error:
        data["core_extensions"][name] = {"import_ok": False, "error": str(error)}
try:
    from vllm.platforms import current_platform
    data["platform"] = {
        "class": type(current_platform).__name__,
        "device_type": current_platform.device_type,
        "is_cuda": current_platform.is_cuda(),
    }
except Exception as error:
    data["platform_error"] = str(error)
print("MARS_RUNTIME_JSON=" + json.dumps(data))
'''
    result = command([sys.executable, "-c", probe], timeout=90)
    for line in reversed(result.get("stdout", "").splitlines()):
        if line.startswith("MARS_RUNTIME_JSON="):
            data = json.loads(line.split("=", 1)[1])
            imported = data.get("vllm_file")
            data["vllm_from_this_checkout"] = bool(
                imported and (root / "vllm-continuum").resolve()
                in Path(imported).resolve().parents
            )
            data["process_returncode"] = result["returncode"]
            if result.get("stderr"):
                data["diagnostics"] = result["stderr"]
            required_extensions = ("vllm._C", "vllm._moe_C", "vllm.cumem_allocator")
            data["probe_ok"] = bool(
                result["returncode"] == 0
                and data["vllm_from_this_checkout"]
                and data.get("cuda_available")
                and data.get("platform", {}).get("is_cuda")
                and data.get("fa2", {}).get("import_ok")
                and data.get("fa3", {}).get("import_ok")
                and all(data.get("core_extensions", {}).get(name, {}).get("import_ok")
                        for name in required_extensions)
            )
            return data
    return {"probe_ok": False, "probe_failed": result}


def cuda_probe() -> dict:
    """Check the active environment's CUDA runtime in an isolated process."""
    probe = r'''
import json, os
# This setting affects only this short-lived probe, not the user's environment.
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"
data = {"model_loaded": False, "compute_ok": False}
try:
    import torch
    data["torch"] = torch.__version__
    data["torch_cuda"] = torch.version.cuda
    data["cuda_available"] = torch.cuda.is_available()
    if data["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        data["device_0"] = {
            "name": props.name,
            "total_memory_gib": round(props.total_memory / 1024**3, 2),
            "capability": list(torch.cuda.get_device_capability(0)),
        }
        x = torch.ones((16, 16), device="cuda:0", dtype=torch.float32)
        result = (x @ x).sum().item()
        torch.cuda.synchronize()
        data["compute_result"] = result
        data["compute_ok"] = result == 4096.0
    else:
        data["error"] = "CUDA runtime is not available in this Python environment."
except Exception as error:
    data["error"] = str(error)
print("MARS_CUDA_JSON=" + json.dumps(data))
'''
    result = command([sys.executable, "-c", probe], timeout=60)
    for line in reversed(result.get("stdout", "").splitlines()):
        if line.startswith("MARS_CUDA_JSON="):
            data = json.loads(line.split("=", 1)[1])
            data["process_returncode"] = result["returncode"]
            if result.get("stderr"):
                data["diagnostics"] = result["stderr"]
            # Native failures can occur even after Python has printed a report.
            data["compute_ok"] = bool(data.get("compute_ok") and result["returncode"] == 0)
            return data
    return {"compute_ok": False, "probe_failed": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true",
                        help="Also import active PyTorch/vLLM and CUDA extensions; no model load.")
    parser.add_argument("--cuda-probe", action="store_true",
                        help="Run a tiny PyTorch CUDA calculation, independent of NVML/vLLM; no model load.")
    args = parser.parse_args()
    root = next((parent for parent in Path(__file__).resolve().parents
                 if (parent / "vllm-continuum").is_dir()), Path.cwd())
    allowed = (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
               else list(range(os.cpu_count() or 1)))
    engine = allowed[:2]
    tools = allowed[2:6]
    smi = command(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version",
                   "--format=csv,noheader,nounits"])
    disk = shutil.disk_usage(root)
    warnings = []
    if platform.system() != "Linux":
        warnings.append("This checkout is on a non-Linux host. Run this report again on the Linux GPU server.")
    gpus = gpu_inventory(smi)
    if not gpus:
        warnings.append("NVML/nvidia-smi inventory is unavailable; this does not establish whether CUDA computation works. Use --cuda-probe separately.")
        warnings.append("GPU process occupancy cannot be verified through nvidia-smi. Do not assume a shared GPU is idle.")
    if not tools:
        warnings.append("Insufficient allowed CPUs for separate engine/tool CPU sets.")
    workload = root / "benchmark/hybrid_workloads/test_workload.jsonl"
    workload_status = {"exists": workload.is_file()}
    if workload.is_file():
        with workload.open(encoding="utf-8") as handle:
            first = handle.readline()
        pointer = first.startswith("version https://git-lfs.github.com/spec/v1")
        workload_status.update(bytes=workload.stat().st_size, lfs_pointer=pointer)
        if pointer:
            warnings.append("Workload is an LFS pointer. Install Git LFS and run git lfs pull.")
    report = {
        "purpose": "Environment inventory, not a successful MARS GPU execution test",
        "checkout_commit": command(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "os": {"system": platform.system(), "release": platform.release(),
               "machine": platform.machine()},
        "python": platform.python_version(),
        "cpu": {"logical_count": os.cpu_count(), "allowed_ids": allowed,
                "suggested_CPU_GPU": ",".join(map(str, engine)),
                "suggested_CPU_TOOL": ",".join(map(str, tools)),
                "note": "Logical CPU sets only; inspect lscpu -e=CPU,CORE,SOCKET,NODE before measurements."},
        "host_memory_gib": memory_gib(),
        "disk_gib": {"free": round(disk.free / 1024**3, 2),
                     "total": round(disk.total / 1024**3, 2)},
        "gpu_query": smi, "gpus": gpus,
        "loaded_nvidia_kernel_driver": (
            Path("/proc/driver/nvidia/version").read_text().strip()
            if platform.system() == "Linux" and Path("/proc/driver/nvidia/version").is_file()
            else None
        ),
        "nvcc": command(["nvcc", "--version"]),
        "git_lfs": command(["git", "lfs", "version"]),
        "conda_available": shutil.which("conda") is not None,
        "workload": workload_status,
        "warnings": warnings,
    }
    if args.runtime:
        report["runtime"] = runtime_probe(root)
    if args.cuda_probe:
        report["cuda_probe"] = cuda_probe()
        if not gpus and report["cuda_probe"].get("compute_ok"):
            if report.get("runtime", {}).get("probe_ok"):
                warnings.append("CUDA computation and vLLM import/platform checks passed while NVML inventory failed. Model execution remains unverified.")
            else:
                warnings.append("The tiny CUDA computation passed while NVML inventory failed. MARS platform detection and model execution still require validation.")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
