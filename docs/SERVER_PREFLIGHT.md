# A100 服务器首次检查与下一步

依据：用户在服务器执行 `check_server.py --cuda-probe` 后提供的报告。记录日期：2026-12-12。

## 已通过

- 服务器已克隆准备分支，报告中的源码提交为 `56fed99389b8418aaca94ec59e2a701b64ee637e`。
- Ubuntu 22.04.5 LTS，x86_64，80 个可见逻辑 CPU。
- 主存约 629.27 GiB，报告时可用约 421.11 GiB。
- 一张 NVIDIA A100 80GB PCIe，PyTorch 报告总显存 79.25 GiB，计算能力 8.0。
- 现有 `ogbn-papers` 环境：Python 3.9.21、PyTorch 2.4.0+cu121。
- 16×16 CUDA 矩阵乘法输出 4096.0，`compute_ok` 为 true。
- Git LFS 可用，测试工作负载 35,414,232 字节，已取得实际内容，并非 LFS 指针。

以上仅证明现有 PyTorch 环境的小计算成功，不代表 MARS 或新环境已经运行成功。

## 当前约束

- NVML 用户库为 580.196，已加载 NVIDIA 内核模块为 580.178.04；nvidia-smi 返回版本不匹配错误。
- 保持公用服务器的驱动、内核模块和系统 CUDA 不变；保持原 GNN 环境不变。
- 当前 PATH 中的 nvcc 是 11.5.119。它不是 `torch.version.cuda`，不能用它编译此仓库所要求的 cu128 栈。
- 报告所在文件系统约剩余 196.06 GiB；这不是所有磁盘或 Conda 缓存目录的容量。先检查新环境所在位置，暂不下载大模型。
- NVML 故障使 GPU 其他进程占用不可见；需按服务器已有的共享/预约方式确认使用时段。

## 阶段 1：独立 PyTorch 运行环境

配置文件：[experiments/configs/a100-runtime.yml](../experiments/configs/a100-runtime.yml)。

该环境命名为 `mars-a100`，使用 Python 3.12、PyTorch 2.8.0 的 cu128 wheel，与仓库当前固定的 torch 版本一致。通过 Conda/Pip 安装用户环境，不安装系统驱动、不修改系统 nvcc、不下载模型、不编译 vLLM。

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

## 后续阶段

1. 新运行环境检查成功后，在同一环境安装用户级 CUDA 12.8 工具链和构建依赖，显式指向该环境内的 nvcc，避免引用系统 11.5。
2. 源码编译 MARS 修改版 vLLM，而非直接 pip 安装普通 vllm。源码发现 NVML 失败时的平台识别风险需在新环境中定位；必要时再做最小、可测试的源码适配。
3. 导入检查成功后选择模型和短上下文，先单请求，再比较 FCFS 与 MARS。

不要在阶段 1 前直接调用上游一键安装脚本：它会在 NVML 查询失败后识别到系统 nvcc 11.5，默认配置下在版本检查处退出；手动覆盖版本选择后则会创建另外一个环境并继续全量构建。分阶段能更早判断新 PyTorch 栈是否可用。

## 依据

- [PyTorch 官方 2.8.0 历史安装命令](https://pytorch.org/get-started/previous-versions/#v280)：提供 cu128 wheel。
- [NVIDIA CUDA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)：较新的驱动通过向后兼容支持 CUDA 12.x 应用；具体扩展仍需实际验证。
