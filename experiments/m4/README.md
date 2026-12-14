# M4　混合负载下分核与准入的增量收益

主问题是同样可见的负载状态、同样的四个候选动作下，按联合成本选择能否超过边际分开选择。沿用 M2 的真实构建、语法检查与计算工具，以及 MARS V1 本地单卡引擎。使用固定长度的合成提示和生成预算，控制器位于实验驱动层。无需改动 vLLM、更新驱动、重编译或下载模型。

## 运行

沿用之前的 Linux A100 服务器、CPU 0–7 与 mars-a100 环境。仅在共享 A100 有可用额度时运行。仍会检查本地模型、CUDA 设备、显存、CPU 拓扑、编译器和 M2 输入指纹。M2 到 M4 共用进程锁。默认需要 outputs/m2-controls/matrix-v1-summary.tar.gz 或同目录下的 matrix-v1/。可用 --reference 指定归档或目录。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
conda activate mars-a100
git -c http.version=HTTP/1.1 pull --ff-only
export CUDA_VISIBLE_DEVICES=0
python experiments/m4/test_m4.py -v
python experiments/m4/run_m4.py --stage all --plan-only
python experiments/m4/run_m4.py --stage pilot --resume
cat outputs/m4/v1/calibration.json
cat outputs/m4/v1/stream_pilot/summary.json
cat outputs/m4/v1/pilot/summary.json
cat outputs/m4/v1/pilot/blocks.csv
```

--plan-only 只读 M2 归档并打印计划，既不创建批次也不加载 GPU。pilot 自动完成 8 次独立 CPU 校准、2/3 条后台各自的初态校准、一次双波连续到达试跑、4 个四动作区组。也可单独运行 --stage calibrate 或 --stage stream_pilot。检查 median_bracket 为 true、两份试跑 passed 为 true、pilot 接受 16 次且有 4 个完整区组。stream_pilot 的 overlapping_arrivals 预期为 1。顺序不同、没有竞争或收益为负的样本均保留。

正式运行前可先在 tmux 中开启持久会话，确保其中已进入 MARS 并激活环境。默认只需一条命令。

```bash
mkdir -p outputs/m4
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u experiments/m4/run_m4.py --stage all --resume 2>&1 | tee -a outputs/m4/v1.log
```

如果希望分开执行，各命令会跳过此前完成的区组。不要并行启动。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m4/run_m4.py --stage a --resume
cat outputs/m4/v1/a/choices.csv
CUDA_VISIBLE_DEVICES=0 python experiments/m4/run_m4.py --stage b --resume
cat outputs/m4/v1/b/policies.csv
CUDA_VISIBLE_DEVICES=0 python experiments/m4/run_m4.py --stage c --resume
cat outputs/m4/v1/c/policies.csv
```

同批次中断后使用相同参数及 --resume。保留所有记录，只重做未完成的整个区组。快照阶段时序校验失败时默认重试两次。若超限，先读对应阶段 attempts.csv 和 runs.jsonl。引擎、工具签名或进程错误立即中止。更换代码、参考数据、延迟或轮数应另开 --batch。若资源有限，可从第一次试跑起始终加 --batch compact --test-rounds 4，将 B 阶段缩至 256 次，区间精度也会下降。

每阶段汇总后更新 outputs/m4/v1-summary.tar.gz，包含配置、脚本摘要、逐次记录、时间戳和表格，不含编译产物及模型。可回传这一份文件。断电时以阶段 runs.jsonl 为续跑依据。原始工具目录保留在服务器，建议事先用 df -h . 和 df -i . 检查空间与 inode。

## A　筛选与训练

16 个预定状态各 4 个区组，每组完整测量 A_now、A_delay、B_now、B_delay，共 256 次。每轮打乱状态，四动作按 Williams 顺序平衡，每个位置和每个有向相邻对出现一次。pilot 不参与训练。主目标 J 是从共同零点起 α、β、N 和所有后台请求的剩余完成时间之和，含 N 的准入等待。不同状态后台数可以不同，收益按同一状态、同一区组配对计算。

- anchor 沿用 M3-B 的早汇合、N 和后台各 339 个生成 token、三条后台流、16 组语法检查，另设晚汇合。
- N 或后台长度分别扫描 64、128、256、512。后台长度含零点之前生成的少量 token，实际剩余量存入 admission.initial.remaining。两条后台时有两个空闲槽。短后台提前结束有效。slot_contested 沿用 M3-B 的严格竞争帧条件，仅用来解释机制，不能推断两个空闲槽时所有可能的排队。
- B 分为前 8 组、全部 16 组、全部再加前 8 组。分别校验源文件摘要。B 的 GPU 续算提示固定，以便隔离 CPU 工作量变化。C 有早晚两种真实计算规模。mixed 是晚汇合、N 128、后台 256、两条后台、B 8 组。
- 默认延迟为 2.7 秒，须在独立校准的完整 B 双核与单核中位数之间。short_gate、long_gate 使用基准的 0.5 和 1.5 倍。若校准失败，在新批次按校准数据选定 --delay-s，不能按正式结果调参。每个状态提供一个固定的延迟选项和立即准入。
- a/states.csv 的 D = J(A) − J(B)，I = D(now) − D(delay)，low95_s 和 high95_s 对应 I。每状态只有四组，用于筛查，不作正式反转判定。a/policy.json 锁定训练摘要与各状态动作。

## B　独立测试轮次

同 16 个状态重新交错执行，每状态 8 个完整四动作区组，共 512 次。仅查 A 冻结的选择，所有策略在相同实测区组中取对应动作的成本。测试涵盖已知状态的新测量，不评价未见状态外推。所有状态均计入，不按有无竞争或训练结果筛选。

| 策略 | 动作来源 |
|---|---|
| joint | 该状态训练均值最低的组合 |
| independent | 同一训练成本矩阵中，分别选行均值和列均值最低的分核、准入 |
| sequential | 先在立即准入下选分核，再固定分核选准入 |
| now_only | 立即准入下的最优分核 |
| fixed | 跨状态训练均值最小的固定动作标签 |
| B_delay | 固定给 B 加核并采用该状态规定的延迟 |

主比较读 b/policies.csv 的 independent 行。gain_s 为对照成本减联合成本，正值有利于联合，gain_pct 以对照均值归一化。检查 disagreement_rate 和 gain_when_different_s。若动作一致，配对收益严格为零。以包含所有状态的完整测试轮次为单位做 5,000 次配对 Bootstrap，区间只反映固定策略在该批次的波动。heldout.csv 按区组保留所有选择，states.csv 中的事后最优动作不会进入策略。

## C　连续到达与服务质量

6 条预定轨迹，每条以平衡顺序各跑 6 种策略，共 36 次独立执行。每条轨迹含 4 波工作流，分别在 0/7/16/24 或 0/10/18/28 秒到达。覆盖全部 16 个状态。每波同时到达后台请求、N 和有工具依赖的 α、β。单个四核工具池按波次 FIFO 使用，上一波工具全部完成后即可释放，无需等待 GPU。各波使用同一引擎并可重叠，波间不清空。启动前按全轨迹保守核对 KV 余量。每条轨迹单独排空，完整区组包括同一轨迹的全部策略。

沿用 A 的固定查表策略，输入为到达时已给定的工作量标签与预算。C 中后台是新增流量，活跃 GPU 占用随执行变化，策略没有使用未来实测时间或实时 GPU 队列。该阶段检验从受控初态迁移到连续到达时的表现，尚未覆盖开放式 Agent 语义、真实长度预测和自适应反馈。

主指标为 α、β、N 从计划到达至完成的平均时间。c/policies.csv 的 gain_s 取对照减联合，以完整轨迹配对重采样。same_actions 为两策略动作序列相同的轨迹数，这些轨迹的实测差别包含运行噪声。检查 overlapping_arrivals、max_lag_s、n_wait_s、makespan_s、jobs_per_s、tokens_per_s。jobs_per_s 和 tokens_per_s 包含后台。pooled_p95_s 与 pooled_n_p95_s 分别汇总每策略 72 个前台请求和 24 个 N。p95_foreground_s 是逐轨迹 P95 的均值，每轨迹只有 12 个前台请求。10/20/30 秒超限率仅作描述，未指定生产服务等级目标。waves.csv 保存到达和完成时间，runs.jsonl 保存每条请求的引擎事件、工具信息与排队细节。
