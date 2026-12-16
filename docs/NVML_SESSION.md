# SSH 重连后启用 MARS 的 NVML 监测

适用于原 Ubuntu 22.04 x86_64 服务器、Bash、mars-a100 环境和已确认的 CUDA 设备 0（A100 80 GB）。共享服务器先确认有使用权限和可用时段。检查会短暂创建 CUDA 上下文，不加载模型。

## 日常使用

在实际启动实验的终端内执行。使用 tmux 时，先进入目标窗格。重新连接仍在运行的任务时，已有进程的环境不会改变。

```bash
cd ~/complexity_analysis/Agent_Scheduling/MARS &&
source experiments/scripts/mars_nvml.sh &&
command nvidia-smi
```

脚本会激活 mars-a100，必要时读取 `~/anaconda3/etc/profile.d/conda.sh`。使用其他 Conda 安装位置时可先自行激活。必须使用 `source` 才能把变量留在当前 Bash 会话。无需修改 .bashrc。脚本不会写系统目录、安装驱动、重启服务器或改变其他用户的任务。

成功时显示 `MARS NVML READY`。详细记录写入 `outputs/nvml/session-*.json`。本次报告可通过以下命令查看。

```bash
python -c 'import json,os; r=json.load(open(os.environ["MARS_NVML_REPORT"])); print(r["session"]); print(r["runtime"]["platform"]); print(r["cuda_probe"]["compute_ok"])'
```

## 工作方式和异常

1. 读取内核实际加载的 NVIDIA 模块版本，先去除旧修复目录后测试原环境。系统 NVML 恢复可用时优先使用系统环境。只有在管理查询失败且内核版本为 580.178.04 时才启用 `~/nvml-fix-580.178.04/usr/bin` 和 `usr/lib/x86_64-linux-gnu`。若已设置与设备 0 不同的 CUDA 可见性，脚本会停止并保留现有限制。
2. 先在子进程核对 nvidia-smi、当前仓库扩展、NvmlCudaPlatform、vLLM 内置的 pynvml、显存、利用率、CUDA 小计算和设备名称。PyTorch 提供 UUID 时要求与 vLLM 一致。NVML 能枚举两张卡很正常，实验进程只暴露 A100。旧的 NonNvmlCudaPlatform 回退不能通过这个检查。
3. 全部通过后再导出环境并移除旧方案中指向该修复目录的 nvidia-smi 别名。反复执行不会重复追加同一目录。每次检查只记录瞬时值，实验期间仍需按同一 GPU UUID 采样。检查失败时不会设置本次成功报告变量，请先查看报错再决定是否启动任务。
4. 若目录完全缺失且驱动仍匹配，可在仓库根目录执行下方一次性准备命令。它按之前的固定包链接和 SHA-256 校验，仅提取 nvidia-smi、NVML 和对应软链接。需要 wget、dpkg-deb、tar 和 sha256sum。已有但不完整的目录不会被覆盖，若库目录含 libcuda 也会停止。

```bash
source experiments/scripts/mars_nvml.sh --prepare
```

若服务器更新后内核版本变了且管理查询仍失败，保留当前系统状态，重新确认已加载模块与匹配的用户态库。不要强制复用旧版库。恢复 NVML 会改变 vLLM 平台检测路径，跨版本比较前需要重测相同基线。
