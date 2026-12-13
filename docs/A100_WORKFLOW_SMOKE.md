# A100 上的最小多轮工具工作流

更新日期：2026-12-13。Qwen2.5-7B 单请求和 FCFS/MARS 在 1、2、4 个工作流下的工具往返均已在服务器通过。基础部署与小并发功能检查已完成，接下来进入资源压力与收益空间测量设计。

## 2/4 工作流复核：四组全部通过

新增四组共 12 个工作流，本机重新执行结果验证器，核对任务/结果文件、trace、任务哈希、返回码、请求数量和事件中的策略。各请求均为 read_file → write_file → final 三轮，答案标记正确，没有 `gpu_error`、`request_error` 或 `request_task_error` 事件。加上此前 n=1 的两组，共 14 个工作流全部通过。

| 同批工作流数 | 策略 | 通过数 | 平均端到端时延（秒） | 每工作流平均工具执行（毫秒） | 平均工具等待（毫秒） | 推理调用在途峰值 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | FCFS | 2/2 | 2.176381 | 4.176 | 1.822 | 2 |
| 2 | MARS | 2/2 | 2.142435 | 4.102 | 3.427 | 2 |
| 4 | FCFS | 4/4 | 2.389393 | 3.955 | 1.795 | 4 |
| 4 | MARS | 4/4 | 2.357198 | 3.983 | 1.818 | 4 |

在途峰值由各推理调用的提交到返回区间重叠数计算，确认多请求重叠提交与执行流程；它不是 GPU kernel 同时执行数。模型、FP16、TP=1、30% 显存预算、4096 上下文、4 个引擎序列、1024 批次 token、前缀缓存和 CPU 绑定均保持一致。同一 n 的两策略任务文件哈希一致，执行源码均为 `b46e0aa`。

MARS 分别产生 2/4 个真实准入事件，选择模式全部是 `low_pressure_fcfs`，控制器和推理往返正常；这批任务没有覆盖高压力准入分支。准入时记录的 KV 使用率均为 0，这是启动提交时的快照，不能当作全程 KV 峰值。当前文件工具只需数毫秒，且没有多次重复试验，表中时延不用于声称性能加速。

本机汇总文件为 `outputs/a100-workflow-smoke/review-n1-n2-n4.json` 和同名 CSV，保留所有六组结果、任务哈希、源码提交、事件计数及缓存命中记录。原始目录和这些汇总均不上传 Git：

- `1797126048676867395-fcfs-n2`、`1797126132339942653-mars-n2`
- `1797126214864429217-fcfs-n4`、`1797126298819235792-mars-n4`

## 单工作流实测：两种策略均通过

用户提供了完整目录，执行源码均为 `b46e0aa00fb5c6516277d4fc5c269ae7b77f2e9b`。本机重新运行结果验证器，核对真实 trace、答案文件和任务 SHA-256，结果与服务器的 `validation.json` 一致。

| 项目 | FCFS | MARS |
| --- | --- | --- |
| 运行目录编号 | `1797124918282119388-fcfs-n1` | `1797125001805972115-mars-n1` |
| `functional_ok` / 驱动器返回码 | `true` / 0 | `true` / 0 |
| 动作序列 | read_file → write_file → final | read_file → write_file → final |
| 答案标记核对 | 通过 | 通过 |
| 工作流端到端时延 | 1.999713 秒 | 2.020951 秒 |
| 工具执行累计时长 | 3.061 毫秒 | 3.007 毫秒 |
| 工具等待累计时长 | 4.344 毫秒 | 2.430 毫秒 |
| 各轮缓存命中 token 数 | 0、288、768 | 0、288、752 |
| `mars_admit` 事件数 | 0 | 1 |

两次任务文件 SHA-256 均为 `2e2e2fe43f968c94b974982d951e6a3281b16cd9749186ac81b113b5716c78ce`。`events.jsonl` 确认调度进程 affinity 为 `0-3`，文件工具 worker 分别绑定 CPU 4、5。MARS 的实际准入事件为 `selection_mode: low_pressure_fcfs`，符合其低压力分支；没有触发压力驱动的窗口收缩或 KV 争用。后续两轮均出现缓存命中，工具结束后能继续推理。

每轮 GPU trace 的 `finish_reason: abort` 来自驱动器在检测到完整 JSON 后主动停止剩余生成；两项工作流最终均到达 `final`，`error` 为 null。NVML、缺少 FlashInfer、eager graph 和退出阶段 NCCL 警告没有阻断这两次功能检查。

这里每种策略只有一个样本，文件工具很轻；约 21 毫秒的端到端差异不能用来判断调度优劣。相同任务文件也不意味着后续 prompt 的 token 完全相同：工具返回中包含时间戳、随机 task ID 和 PID 等动态元数据，例如第二轮 prompt 为 729/725 token。后续正式性能比较需要控制输入差异、负载、重复次数和共享服务器干扰。本次权重加载均约 25 秒，与之前约 146 秒的记录不同，不能据此归因调度策略。

## 已核对的任务资产和 CPU

用户在服务器检查原工作负载的前 5 项，得到 7 个缺失路径、12 次引用，包括 SWE-bench 的 pvlib 仓库缓存，以及 GitTaskBench 的 AnimeGANv3/FunASR 源码、输入和 groundtruth。这说明这 5 项不能直接作为当前基线；不是 CUDA 或模型加载失败，也不能由此推断其余任务是否齐全。

服务器 CPU 有 2 个 socket/NUMA node、40 个物理核、80 个逻辑 CPU。`0–39` 与 `40–79` 分别成对共享物理核，例如 `0/40`。起步只用 socket 0 上的 GPU 进程 CPU `0–3`、工具 CPU `4–5`；两组不共享物理核。脚本核对当前 CPU allowance 和 sysfs 拓扑，拒绝分组重叠或越界。这里没有验证 GPU 与 NUMA node 的物理连接，也不声称此绑定是性能最优配置。

## 功能检查内容

使用上游 `experiments/replay/vllm_tool_baseline/run_experiment.py` 及真实 `ToolPool`：

1. 由脚本生成自包含的 `mas_task_v1` 任务和各请求独立的 `evidence.txt`，标记不放入模型提示。
2. 模型输出 `read_file` 动作，CPU worker 读取标记并返回。
3. 模型根据工具结果输出 `write_file` 动作，将标记写入 `answer.txt`。
4. 模型再次返回 `final`。
5. 核对每个请求的 GPU 轮次、真实工具调用及返回码、先读后写顺序、final 和磁盘上的答案。仅有驱动器零退出码或 `request_done` 不算通过。

该任务使用单独的精简 system prompt、真实文件工具和独立工作目录，不需要外部数据、pip 安装、venv 创建或 HTTP 服务；没有改写原始论文任务/提示。这是任务驱动器功能检查，还没有接入 OpenHands/Codex/OpenCode 原生前端。文件工具很轻，不用于证明 CPU 密集工具加速或资源弹性。

| 两种策略共同设置 | 值 |
| --- | --- |
| 模型与设备 | 已有 Qwen2.5-7B，唯一可见 GPU 必须为 A100，TP=1，FP16 |
| 显存预算 | 总显存 30%，启动前用 CUDA runtime 检查剩余显存 |
| 上下文、引擎并发上限、批次 token | 4096、4、1024 |
| 前缀缓存、CUDA graph | 两种策略均开启前缀缓存，eager 模式关闭 graph |
| 请求与轮次 | 默认 1 个工作流，最多 6 轮，每轮最多输出 192 token |
| 工具 CPU/运行方式 | `4–5`，每核一个 worker，真实文件读写，额外 sleep 为 0 |
| 到达与随机性 | burst，seed=42，temperature=0；相同请求数生成相同任务内容 |

本次只给上游任务驱动器补充可选的 `--max-num-seqs` 和 `--max-num-batched-tokens` 参数；不传时保留原引擎默认行为。未改动 FCFS/MARS 调度算法。

## 服务器命令

拉取后依次运行；第一项失败时 `&&` 会阻止继续启动下一项。每项都会单独加载模型，之前实测加载约需 146 秒，终端会持续显示引擎日志。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
conda activate mars-a100 &&
git -c http.version=HTTP/1.1 pull --ff-only &&
CUDA_VISIBLE_DEVICES=0 python experiments/scripts/run_a100_workflow_smoke.py \
  --model /data_priv/yunzhen/models/qwen2.5-7b-instruct --policy fcfs --run &&
CUDA_VISIBLE_DEVICES=0 python experiments/scripts/run_a100_workflow_smoke.py \
  --model /data_priv/yunzhen/models/qwen2.5-7b-instruct --policy mars --run
```

去掉 `--run` 只打印计划，不加载模型、初始化 GPU 或生成文件。两项均通过后再分别加 `--requests 2`、`--requests 4` 逐步检查并发，不同时运行两种策略。

以下四项检查已通过，命令保留供复跑。顺序为 n=2 FCFS/MARS、n=4 FCFS/MARS。子 shell 中的 `set -e` 使任意失败停止本批，不退出交互式终端；仍使用现有脚本，无需重新编译。

```bash
(
  set -e
  cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
  conda activate mars-a100
  for n in 2 4; do
    for policy in fcfs mars; do
      CUDA_VISIBLE_DEVICES=0 python experiments/scripts/run_a100_workflow_smoke.py \
        --model /data_priv/yunzhen/models/qwen2.5-7b-instruct \
        --requests "$n" --policy "$policy" --run
    done
  done
)
```

每项检查独立加载模型并写入新目录；成功要求所有请求均完成真实文件工具往返并核对标记。四项现已全部通过，接下来进入具有可测 CPU/GPU 压力的任务选择和性能设计。

每次写入独立的 `outputs/a100-workflow-smoke/<唯一编号>-<策略>-n<请求数>/`：

- `validation.json`：源码提交、任务 SHA-256、设备/模型、完整命令、`functional_ok`、逐任务结果或错误。
- `driver.log`：完整引擎/工具终端日志；`gpu-probe.log` 保存启动前的小进程设备检查。
- `tasks.jsonl`、`system-prompt.txt`：本次精确输入。
- `driver/<驱动器时间戳>/`：原始 `events.jsonl`、`traces.jsonl`、`summary.json` 及 `workspaces/`。

成功须为脚本返回 0 且 `functional_ok: true`，每项任务 `marker_matches: true`。若失败，提供 `validation.json` 和 `driver.log`，保留工作目录。先前单请求测试与这份新检查使用不同输出文件，不覆盖先前成功证据。

1/2/4 工作流实测均已通过。本机没有执行 GPU 推理，结果依据用户提供的原始文件和离线复核。

## 下一阶段：资源压力与收益空间

下一阶段目标是形成可解释的瓶颈和可利用的资源响应，延续“动态 Agent 工作流资源协同调度”的研究方向。以下是待实施的测量设计，尚无对应压力实验或收益结论。

1. 选择零外部资产或资产齐备的真实 CPU 工具，如仓库检索、文件解析、代码检查。先独立测量输入规模、可支持的线程/进程数与耗时关系，再接入 GPU/工具往返；用真实计算测量 CPU 开销，不用固定 sleep 代替。
2. 区分 GPU 驱动进程和工具池的 CPU 预算。正式测量前检查推理侧 4/8 个物理核的敏感性，避免把驱动/调度线程 CPU 不足误判为工具竞争；按可用资源固定双方的物理核和共享条件。
3. 设计“短/长上下文 × 轻/重 CPU 工具”的四类负载。逐步提高并发或显式限制 KV 缓存容量，直到出现可观测的工具排队或 KV 压力；KV 缓存容量与总进程显存占比是不同控制量。当前 4 个短工作流和准入窗口上限 4 还不足以验证压力下的准入收益。
4. 对齐 FCFS/MARS 的输入、资源预算和工具返回内容，记录全程 KV 使用/命中/重计算、各阶段排队、任务成功和超时。固定随机性并重复运行，控制顺序和共享 GPU 干扰；之后才讨论是否存在独立调度器无法消除的协同收益。

原生 OpenHands/Codex/OpenCode 前端和原论文性能仍未复现。先完成这些测量，再设计新的工具资源分配或联合准入策略。
