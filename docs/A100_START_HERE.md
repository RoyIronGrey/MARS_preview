# A100 上的 MARS：先检查，再跑小规模基线

准备日期：2026-12-12。

## 当前源码

- 官方来源：https://github.com/Afterglow231/MARS_preview
- 本次克隆的上游提交：`d2e34d007ad2013b4a2513efdb9b2f9b606369f6`。
- 本地准备分支：`setup/a100-baseline`。
- 这里只增加环境检查与说明；MARS 调度算法和上游安装脚本未修改。
- 当前电脑是 Windows，尚未访问服务器，也未完成 A100 编译或 GPU 实验。
- 已迁移到：`D:\Codex_workspace\Agent_Scheduling\MARS`；旧目录保留。
- 用户已确认：Ubuntu 22.04.5 LTS、单张 A100 80 GB、约 629 GB 主存。
- GitHub Fork：`https://github.com/RoyIronGrey/MARS_preview.git`；准备分支已上传，服务器已克隆并通过旧环境的 CUDA 小计算检查，尚未验证 MARS。
- 最新环境诊断与分阶段命令见 [SERVER_PREFLIGHT.md](SERVER_PREFLIGHT.md)。当前先创建 `mars-a100` 运行环境，不执行下方原一键编译流程。

## 公用服务器的 NVML 错误

目前 `nvidia-smi` 返回 `Failed to initialize NVML: Driver/library version mismatch`，并报告 NVML 库版本 580.196。这是库版本信息，不能据此推断当前已加载的内核驱动版本，也不能证明 cu128 可用。

本阶段保持系统驱动、系统 CUDA、内核模块和现有 `ogbn-papers` 环境不变。先在已经能使用计算卡的环境中运行下面的检查，不安装新包：

```bash
conda activate ogbn-papers
mkdir -p outputs
python experiments/scripts/check_server.py --cuda-probe > outputs/server_info_cuda.json
cat outputs/server_info_cuda.json
```

`--cuda-probe` 在独立子进程中使用当前环境的 PyTorch，执行一个 16×16 的矩阵乘法；会创建 CUDA 上下文并占用少量显存，不加载模型。脚本将 NVML 查询失败和 CUDA 计算结果分开记录。`compute_ok: true` 仅证明该环境能执行这个小计算，不能证明新的 PyTorch/CUDA 组合或 MARS 已经兼容。

代码检查还发现两层不同逻辑：`vllm/platforms/cuda.py` 包含 `NonNvmlCudaPlatform`，但 `vllm/platforms/__init__.py` 的 CUDA 平台自动发现仍先查询 NVML，常规 A100 主机在这里可能无法被识别。因此，PyTorch 计算成功之后，仍需单独验证 MARS 的平台发现；本次迁移没有对核心平台检测打补丁或伪造 NVML 结果。

共享 GPU 的占用情况也不能由失败的 nvidia-smi 查询判断。正式跑模型前，按服务器现有的资源分配方式确认使用时段，不能将“查询不到其他进程”当成“无人使用”。先保留上述报告中的 `/proc/driver/nvidia/version` 内容，决定独立用户环境应采用何种软件栈，再进行安装。

## 能不能运行

629 GB 是主存，不能直接替代显存。A100 是源码支持的计算架构之一，但上游 README 主要验证 H100/H200，因此必须实际检查驱动、构建与模型加载。

| 硬件情况 | 第一阶段建议 |
| --- | --- |
| 单张 A100 40 GB | 从可放入显存的小型、未量化模型和 4K 上下文开始；不要直接使用默认 30B 模型 |
| 单张 A100 80 GB | 小模型验证后再评估 30B BF16；约 60 GB 的权重之外还要留激活、工作区与 KV 空间 |
| 多张 A100 | 可在单卡验证后研究 tensor parallel；先确认数量、互联和模型支持 |

以上是容量估算，不是已完成的兼容性测试。MoE 的激活参数量不等于需要加载的总权重。第一阶段也不采用 CPU 权重卸载，以免引入不同于基线的性能因素。

## 1. 收集服务器信息，不安装任何软件

在 Linux 服务器、该项目根目录运行：

```bash
mkdir -p outputs
python3 experiments/scripts/check_server.py > outputs/server_info.json
cat outputs/server_info.json
cat /etc/os-release
lscpu -e=CPU,CORE,SOCKET,NODE
```

脚本只读取硬件、工具版本、Git 提交与工作负载文件状态，不下载模型、不安装依赖、不启动 GPU 实验。它不收集密钥或环境变量。输出中的警告不等于安装失败；缺少 conda、nvcc 等信息用于决定下一步。

如果尚未把项目传到服务器，也可以先提供：

```bash
nvidia-smi
free -h
df -h .
cat /etc/os-release
```

## 2. Git 同步方式

个人 Fork `https://github.com/RoyIronGrey/MARS_preview.git` 已核实；准备分支已上传，服务器已成功克隆。`origin` 指向个人仓库，`upstream` 指向官方仓库。本机 Windows 系统代理为 `127.0.0.1:10809`，已仅对当前 Git 仓库设置相同 HTTP 代理；该地址不适用于服务器，也不写入受版本控制的配置。

确认个人 Fork 后，本地设置 `upstream` 为官方仓库，`origin` 为个人仓库；本地修改、提交、推送，再由服务器拉取同一个分支或具体提交。通过克隆方式下载，以保留 Git 历史。工作负载使用 Git LFS，首次克隆及同步后检查文件是否仍是指针。

```bash
git clone --branch setup/a100-baseline https://github.com/RoyIronGrey/MARS_preview.git MARS
cd MARS
git lfs install --local
git lfs pull
git switch setup/a100-baseline
git rev-parse HEAD
```

仅当准备分支已推送到个人仓库后，才能切换该分支。后续同步：

```bash
git pull --ff-only
git lfs pull
git rev-parse HEAD
```

模型权重、虚拟环境、编译产物和原始实验结果留在服务器。`outputs/` 已被上游忽略。实验时记录源码提交、模型版本和完整命令。

## 3. 安装路线：先验证独立运行环境

已收到服务器报告：旧环境的 CUDA 小计算通过，加载的内核驱动为 580.178.04，系统 nvcc 为 11.5。现在执行：

```bash
git pull --ff-only
conda env create -f experiments/configs/a100-runtime.yml
conda activate mars-a100
python experiments/scripts/check_server.py --cuda-probe
```

如果环境已存在，不覆盖。服务器已完成 Conda 创建，最新诊断确认 CPython/架构匹配，Pip 读取 torch 官方索引超时；请使用 [SERVER_PREFLIGHT.md 中的续装步骤](SERVER_PREFLIGHT.md#已遇到conda-完成pip-找不到-torch)，提高超时并保留下载日志，不要重复创建。详细版本和成功判据也见该文档。待新环境 CUDA 计算通过后，再安装对应的用户级编译工具链并构建 MARS。

### 原一键安装流程，仅保留参考

下面是上游安装方法的参考，不是当前阶段需要执行的命令。它创建的 `mars` 与当前阶段的 `mars-a100` 是两个不同环境，不能在新环境检查通过后再次误用它创建重复环境。

上游安装脚本默认 Python 3.10，而 README/OpenHands 使用 Python 3.12。新建实验环境时显式指定版本。上游固定 PyTorch 2.8.0、cu128，源码编译会安装 CUDA toolkit 12.8.1；先核对 NVIDIA 驱动是否能承载该软件栈。

```bash
cd vllm-continuum
PYTHON_VERSION=3.12 MODE=source TORCH_CUDA_TAG=cu128 \
  CUDA_VERSION_OVERRIDE=12.8 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=8 \
  bash scripts/create_continuum_vllm_conda_env.sh
conda activate mars
cd ..
python experiments/scripts/check_server.py --runtime > outputs/runtime_info.json
```

CUDA_VERSION_OVERRIDE 只选择安装配置，不升级驱动、也不证明驱动兼容。若驱动不满足要求，先解决环境兼容性。不要为了通过检查直接覆盖系统 CUDA 或驱动。

`--runtime` 会在当前 Python 环境中导入 PyTorch/vLLM 和 FlashAttention 扩展，但不加载模型。必须确认 `vllm_from_this_checkout` 为 true、CUDA 可见，以及扩展导入成功。上游启动器检查 FA2 和 FA3 两个扩展，因此按其源码安装；不要安装普通 pip vllm 替代 MARS 修改版。A100 的默认注意力版本在源码中选择 FA2。

## 4. 实验顺序

1. 确认模型能够加载，单次推理正常。
2. 使用已核验资源完整的少量任务，先跑 FCFS，再跑 MARS。
3. 在相同模型、上下文、CPU 绑定、任务和负载下比较两种策略。
4. 再逐步增加并发、上下文和请求数量，保存事件与汇总信息。

上游默认最大上下文为 262144，且 CPU 绑定假设存在核 `0-1,16-23`。起步时应使用短上下文，并按服务器实际可用核集合配置互不重叠的 CPU_GPU/CPU_TOOL；正式测量还应避免绑定到同一物理核的两个超线程。

工作负载通过 Git LFS 获取后，先检查所需外部任务资产：

```bash
python experiments/scripts/validate_agent_cli_workload.py \
  --tasks benchmark/hybrid_workloads/test_workload.jsonl \
  --benchmark-root "$PWD/benchmark" --max-requests 5
```

这是上游的资产检查器，不能替代任务依赖和运行正确性检查。预览版并不包含所有资产；缺失输入造成的快速失败，不能计作优化收益。也不要直接截取长上下文任务并把结果视作原论文复现。

以下为配置模板，`MODEL_PATH`、`TASKS_PATH`、`CPU_GPU`、`CPU_TOOL` 需先按环境检查结果填写。`TASKS_PATH` 应指向资源齐备、适配短上下文的任务子集。先依次执行，不能同时占用同一张 GPU：

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_FLASH_ATTN_VERSION=2 \
MODEL_PATH=/实际模型目录 TASKS_PATH=/已验证任务子集.jsonl \
CPU_GPU=0-1 CPU_TOOL=2-5 MAX_MODEL_LEN=4096 \
NUM_REQUESTS=5 RPS=0.05 ENFORCE_EAGER=1 SCHEDULING_POLICY=fcfs \
  bash experiments/scripts/run_baseline_continuum.sh

CUDA_VISIBLE_DEVICES=0 VLLM_FLASH_ATTN_VERSION=2 \
MODEL_PATH=/实际模型目录 TASKS_PATH=/已验证任务子集.jsonl \
CPU_GPU=0-1 CPU_TOOL=2-5 MAX_MODEL_LEN=4096 \
NUM_REQUESTS=5 RPS=0.05 ENFORCE_EAGER=1 SCHEDULING_POLICY=mars \
  bash experiments/scripts/run_baseline_continuum.sh
```

这只是低负载连通测试，不要求产生加速，也不等于论文性能复现。选择模型、确认资源并取得实际输出后，再形成适合该 A100 的固定运行配置。
