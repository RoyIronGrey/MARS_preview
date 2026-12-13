# A100 服务器检查与分阶段安装

依据：用户提供的服务器报告。更新日期：2026-12-13。环境、工具链、源码编译、扩展导入、CUDA 平台识别和实际模型单请求均已通过。[A100_LOCAL_MODEL.md](A100_LOCAL_MODEL.md) 已记录生成结果及后续工作流准备检查，不重复编译。

## 已通过

- 服务器已克隆准备分支，报告中的源码提交为 `56fed99389b8418aaca94ec59e2a701b64ee637e`。
- Ubuntu 22.04.5 LTS，x86_64，80 个可见逻辑 CPU。
- 主存约 629.27 GiB，报告时可用约 421.11 GiB。
- 服务器有 A100 80GB PCIe 和 V100 32GB；当前仅暴露 A100，PyTorch 报告总显存 79.25 GiB，计算能力 8.0。
- 现有 `ogbn-papers` 环境：Python 3.9.21、PyTorch 2.4.0+cu121。
- 16×16 CUDA 矩阵乘法输出 4096.0，`compute_ok` 为 true。
- Git LFS 可用，测试工作负载 35,414,232 字节，已取得实际内容，并非 LFS 指针。
- 新报告源码为 `0c7358c03fd5ea8d45d8ec93ff831282e28a04da`。独立的 `mars-a100` 环境中，CPython 3.12.16、PyTorch 2.8.0+cu128、CUDA runtime 12.8 已通过相同矩阵计算，输出 4096.0，子进程返回 0；识别到 A100 80GB PCIe，计算能力 8.0。
- 工具链重试安装后已收到实测：nvcc 位于 `mars-a100/bin/`，版本 12.8.93；G++ 12.4.0，CMake 3.31.8；环境内 CUDA 头文件、libcudart 和 CUDA_HOME 均正确，安装后的 CUDA 小计算再次通过。

后续服务器在源码 `7861bb4` 下确认扩展导入、`NonNvmlCudaPlatform` 识别和 CUDA 小计算通过；源码 `dd6e1c8` 下成功加载 Qwen2.5-7B 并生成 11 token；源码 `b46e0aa` 下 FCFS/MARS 在 1/2/4 个工作流下全部通过，六组共 14 个工作流均完成三轮文件工具往返。资源压力和正式性能实验尚未执行。

## 当前约束

- NVML 用户库为 580.196，已加载 NVIDIA 内核模块为 580.178.04；nvidia-smi 返回版本不匹配错误。
- 保持公用服务器的驱动、内核模块和系统 CUDA 不变；保持原 GNN 环境不变。
- 系统原 nvcc 为 11.5.119；阶段 2 已添加环境内的 12.8.93 编译器。后续构建显式设置 CUDA_HOME 和编译器路径，避免引用系统 11.5。
- 最新报告所在文件系统约剩余 184.20 GiB；这不是所有磁盘或 Conda 缓存目录的容量。工具链安装前查看环境和缓存所在磁盘，暂不下载大模型。
- NVML 故障使 GPU 其他进程占用不可见；需按服务器已有的共享/预约方式确认使用时段。

## 阶段 1：独立 PyTorch 运行环境

本阶段已在服务器验证通过。以下创建命令保留供首次部署参考，现有服务器直接转到阶段 2。

配置文件：[experiments/configs/a100-runtime.yml](../experiments/configs/a100-runtime.yml)。

该环境命名为 `mars-a100`，显式选择 CPython 3.12、PyTorch 2.8.0 的 cu128 wheel，与仓库当前固定的 torch 版本一致。通过 Conda/Pip 安装用户环境，不安装系统驱动、不修改系统 nvcc、不下载模型、不编译 vLLM。

在服务器已克隆的 MARS 根目录运行：

```bash
git pull --ff-only
conda env create -f experiments/configs/a100-runtime.yml
```

如果同名环境已经存在，不删除或覆盖；先检查它的 Python/Torch 版本再决定是否复用。环境创建成功后：

```bash
conda activate mars-a100
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda)"
python experiments/scripts/check_server.py --cuda-probe
```

预期 Python 位于新环境目录，Torch 为 2.8.0+cu128，torch.version.cuda 为 12.8；CUDA 小计算仍为 `compute_ok: true`。NVML 警告可以继续存在，但不能忽略 CUDA 计算失败。

如果创建过程中网络或包解析失败，停在首次错误处保留输出，不更改原 `ogbn-papers` 环境。这里不需要 sudo，也不需要管理员重启机器。

### 已遇到：Conda 完成，Pip 找不到 torch

首次安装（源码 `e83702c`）已完成 Conda 事务，但 Pip 报 `No matching distribution found for torch==2.8.0 (from versions: none)`。环境已创建，PyTorch 尚未装好，不要重复创建或删除环境。

源码更新至 `73dc40a` 后的服务器诊断进一步确认：

- 实际解释器为 `/home/yunzhen/anaconda3/envs/mars-a100/bin/python`，CPython 3.12.16、x86_64，glibc 2.35；Pip 26.3.1。这些条件对应官方 CPython 3.12 / manylinux_2_28_x86_64 wheel，先前担心的解释器实现不匹配并未出现。
- `/whl/cu128/torch/` 先读超时，重试收到 HTTP 200 后仍未能在 30 秒读超时限制内完成读取；Pip 随后跳过该索引。因此，当前阻塞点是索引访问超时，并非已经验证了 torch 版本或驱动不兼容。
- `/whl/cu128/pip/` 的 403 属于 Pip 自身版本检查；它不是 torch 下载地址，使用 `--disable-pip-version-check` 取消这次无关查询。

[PyTorch 官方索引](https://download.pytorch.org/whl/cu128/torch/) 提供目标 wheel。先沿用官方源，在现有环境续装：提高 socket 读超时至 180 秒，允许连接和未完成下载各重试 5 次，保留 Pip 缓存，并将详细日志写入已被 Git 忽略的 `outputs/`。这些选项只作用于本次命令，不修改全局 Pip 配置或系统软件。

```bash
git pull --ff-only
conda activate mars-a100
mkdir -p outputs
python -m pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128 \
  --timeout 180 --retries 5 --resume-retries 5 \
  --disable-pip-version-check --log outputs/torch-install.log
```

只有上一条安装成功后，再运行：

```bash
python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.version.cuda)"
python experiments/scripts/check_server.py --cuda-probe
```

上述续装后，服务器已报告 Torch 为 `2.8.0+cu128`、CUDA 为 `12.8`、`compute_ok` 为 true，本次下载问题已解决。重部署时如仍失败，可提供 `tail -n 80 outputs/torch-install.log` 的输出；Pip 的 `--log` 会追加日志，保留本次运行末尾的错误。更长超时不能保证链路可用，持续失败时再针对实际失败域名准备下载或离线安装方案，不反复重建环境。

选项语义见 [Pip 官方文档](https://pip.pypa.io/en/stable/cli/pip/#general-options)。后续 MARS 扩展仍需匹配仓库固定的 torch/CUDA 栈。

## 阶段 2：现有环境内的编译工具链

配置文件：[experiments/configs/a100-toolchain.yml](../experiments/configs/a100-toolchain.yml)。沿用上游 CUDA toolkit 12.8.1，并选择 GCC/G++ 12、CMake 3.26.1 至 3.x、Ninja、Git 和 pkg-config。GCC 12 位于 NVIDIA CUDA 12.8 支持的宿主编译器范围内；显式固定版本用于避免求解时引入不受 CUDA 12.8 支持的新编译器。

本阶段仅更新 `mars-a100` 的 Conda 包，不安装 Python 推理依赖、不编译 vLLM、不下载模型。配置没有 Pip 部分，不请求重新安装已验证的 torch；Conda 仍可能调整该环境的用户空间库，安装后需再次检查 torch/CUDA。系统驱动、系统 nvcc 和原 `ogbn-papers` 环境不变。

NVML 仍然失效，可能影响 Conda 的 `__cuda` 虚拟包探测。这里根据已经实际成功的 cu128 计算，仅为本条 Conda 命令设置 `CONDA_OVERRIDE_CUDA=12.8`。这个选项影响依赖求解，不修复 NVML、不安装驱动，也不替代后续运行验证；不要在未经 CUDA 验证的其他机器上直接套用。

在服务器 MARS 根目录运行：

```bash
git pull --ff-only
conda activate mars-a100
df -h . "$CONDA_PREFIX"
mkdir -p outputs
conda info --json > outputs/conda-before-toolchain.json
CONDA_OVERRIDE_CUDA=12.8 \
CONDA_FETCH_THREADS=1 \
CONDA_REMOTE_CONNECT_TIMEOUT_SECS=60 \
CONDA_REMOTE_READ_TIMEOUT_SECS=300 \
CONDA_REMOTE_MAX_RETRIES=8 \
conda env update -n mars-a100 \
  -f experiments/configs/a100-toolchain.yml
```

`conda info --json` 中的 `pkgs_dirs` 是 Conda 缓存位置；如果不在上述磁盘，可对对应目录另行 `df -h`。不要加入 `--prune`，也不要运行上游另建 `mars` 的一键脚本。如果求解或下载失败，保留错误，先不执行后面的检查。

### 本次下载中断与重试

服务器日志显示 `Solving environment: done`，随后 `libnvjitlink-12.8.93-h5888daf_1.conda` 下载不完整：Content-Length 为 30,128,577 字节，实际收到 11,026,432 字节，报 `Downloaded bytes did not match Content-Length`；日志最后还有 `CondaSignalInterrupt: Signal interrupt SIGINT`。当前日志没有进入 `Preparing/Verifying/Executing transaction`，不能认定工具链已经安装完成。

上方命令已针对这个情况改为单线程下载，连接超时 60 秒、读取超时 300 秒、HTTP 连接最多重试 8 次。环境变量只作用于这一条 Conda 命令，不写入 `.condarc`。参数说明见 [Conda 官方配置文档](https://docs.conda.io/projects/conda/en/stable/configuration.html)。连接重试不能保证所有传输中断都被自动恢复；结果仍以命令输出为准。

直接在原环境重跑这条更新命令，先让 Conda 检查和复用缓存中的完整包。保留缓存，不重建环境，也不清理整个 `pkgs/`；本次不手工删除下载文件。等待命令完成并返回 shell 提示符后，再执行其他命令。正常情况下需看到 `Executing transaction: done` 且命令成功退出，才进入下方工具链检查。

若再次失败，请提供最后一个错误的完整内容和包 URL。如果仍是同一个 libnvjitlink 包，再针对这个具体文件处理缓存或准备校验后的单包下载；不通过跳过长度或校验检查来安装残缺文件。

### 工具链检查（仅在安装成功后执行）

只有安装成功后，重新激活以运行新编译器的激活钩子，再核对工具链：

```bash
conda deactivate
conda activate mars-a100
export CUDA_HOME="$CONDA_PREFIX"
export CUDAToolkit_ROOT="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_TOOLKIT_ROOT_DIR="$CUDAToolkit_ROOT"

command -v nvcc
"$CUDA_HOME/bin/nvcc" --version
printf 'CC=%s\nCXX=%s\n' "$CC" "$CXX"
"$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" --version
ls -l "$CUDAToolkit_ROOT/include/cuda.h" "$CUDAToolkit_ROOT/lib/libcudart.so"
cmake --version
python -c "import torch; from torch.utils.cpp_extension import CUDA_HOME; print('Torch:', torch.__version__); print('Runtime CUDA:', torch.version.cuda); print('Build CUDA_HOME:', CUDA_HOME)"
python experiments/scripts/check_server.py --cuda-probe
```

成功判据：nvcc 路径位于 `mars-a100` 内且版本为 12.8，G++ 为 12.x，目标头文件和 libcudart 存在，CMake 为 3.x，Torch 仍为 2.8.0+cu128，`CUDA_HOME` 指向该环境，CUDA 小计算继续成功。服务器已提供满足这些条件的输出。export 只影响当前终端，后续构建脚本会再次设置。

本机仅检查配置与命令，无法在 Windows 上验证服务器的 Conda 求解或 CUDA 编译。

## 后续阶段

1. 按 [A100_BUILD.md](A100_BUILD.md) 运行 `bash experiments/scripts/build_a100_vllm.sh`。在同一环境安装仓库的 Python 构建与 CUDA 依赖，保留 torch 2.8.0+cu128，再编译 MARS 修改版 vLLM；编译并行数固定为 4，目标架构为 8.0。
2. 导入检查和 CUDA 平台发现检查。源码发现 NVML 失败时的平台识别风险需在实际环境中定位；必要时再做最小、可测试的源码适配。
3. 验证成功后选择模型和短上下文，先单请求，再比较 FCFS 与 MARS。

不要在阶段 1 前直接调用上游一键安装脚本：它会在 NVML 查询失败后识别到系统 nvcc 11.5，默认配置下在版本检查处退出；手动覆盖版本选择后则会创建另外一个环境并继续全量构建。分阶段能更早判断新 PyTorch 栈是否可用。

## 依据

- [PyTorch 官方 2.8.0 历史安装命令](https://pytorch.org/get-started/previous-versions/#v280)：提供 cu128 wheel。
- [NVIDIA CUDA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)：较新的驱动通过向后兼容支持 CUDA 12.x 应用；具体扩展仍需实际验证。
- [NVIDIA CUDA 12.8.1 Linux 安装指南](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html#host-compiler-support-policy)：x86_64 支持 GCC 6.x 至 14.x。
- [Conda-forge CUDA 文档](https://conda-forge.org/docs/user/cuda/)：CUDA 包、虚拟包探测与 `CONDA_OVERRIDE_CUDA`。
