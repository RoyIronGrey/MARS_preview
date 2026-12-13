# A100 上的最小多轮工具工作流

更新日期：2026-12-13。Qwen2.5-7B 单请求已通过；本页准备任务驱动器的多轮功能检查，服务器实际运行结果待确认。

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

每次写入独立的 `outputs/a100-workflow-smoke/<唯一编号>-<策略>-n<请求数>/`：

- `validation.json`：源码提交、任务 SHA-256、设备/模型、完整命令、`functional_ok`、逐任务结果或错误。
- `driver.log`：完整引擎/工具终端日志；`gpu-probe.log` 保存启动前的小进程设备检查。
- `tasks.jsonl`、`system-prompt.txt`：本次精确输入。
- `driver/<驱动器时间戳>/`：原始 `events.jsonl`、`traces.jsonl`、`summary.json` 及 `workspaces/`。

成功须为脚本返回 0 且 `functional_ok: true`，每项任务 `marker_matches: true`。若失败，提供 `validation.json` 和 `driver.log`，保留工作目录。先前单请求测试与这份新检查使用不同输出文件，不覆盖先前成功证据。

单工作流和短文件工具不必产生调度收益。本机只能验证 CPU 工具和结果检查逻辑，实际 A100/MARS 多轮结果待服务器执行；通过后再选择资产完整的真实任务，测量工具等待、GPU 等待、前缀复用、失败率及完整工作流延迟。
