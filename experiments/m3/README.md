# M3　新根准入能否改变额外 CPU 核的最优归属

这组受控实验复用 M2 四组同期实验里的 Syntax-Tool、A100 单卡、Qwen2.5-7B 和仓库内的 MARS V1。外层采用固定四根窗口和保守 KV 预算，主动操纵一个新根的放行时间。独立校准流走原 MARS 外层驱动，正式实验只测一次续推，不运行完整 Agent 规划器，也不声称重现在线工作流中的反转频率。

## 服务器运行

默认批次现为 `v2`。忙态按后台生成进度对齐，零点前完成 KV 容量预检。旧版 v1 使用固定的 250 ms 提前量，两种协议的初始状态不同，保留原目录并分开分析。更新后直接执行以下命令，v2 会重新做独立校准和 16 次试跑。

在有 A100 使用额度的时段执行。沿用现有编译和 Conda 环境，默认读取 `outputs/m2-controls/matrix-v1-summary.tar.gz`，若归档不存在则读取 `outputs/m2-controls/matrix-v1/`。可用 `--reference` 指定四组同期归档或目录。无需解压或重跑 M2。只用 GPU 0，保持 CPU 0–7 的原有拓扑。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
conda activate mars-a100
export CUDA_VISIBLE_DEVICES=0
python experiments/m3/run_m3.py --plan-only
python experiments/m3/run_m3.py --stage pilot --resume
cat outputs/m3/v2/main/pilot/summary.json
```

试跑通过后，建议在 tmux 内继续。每次重新连接或新建 tmux 后先进入同一路径，激活该环境并设置 CUDA_VISIBLE_DEVICES。

```bash
python experiments/m3/run_m3.py --stage all --resume
cat outputs/m3/v2/main/full/summary.json
```

加 `--resume` 既可首次启动，也可在中断后继续。已完成的整组会跳过。每个阶段自动补齐未完成的前序阶段。若要一次完成，直接运行上面的 all 命令。想单独停在噪声校准完成后可用 `--stage noise --resume`。脚本与 M2 共用执行锁。请勿并发启动两个实验。

- **独立校准**　自动启动已有的四根 MARS 功能负载，只有该子进程启用 MARS_M3_TRACE_EVAL。取非空队列、有剩余槽位和 KV 预算的连续评估时刻之差的中位数。一次四根突发只有三个间隔，代表该校准流，不能当成所有负载的普遍周期。校准数据在同一个 batch 内复用。
- **试跑**　四场景各取原表的第一个四动作区组，共 16 次。看 passed、valid_blocks=4 和实际 N 提交时间差。每种动作仅一次，不能用于判断反转。release_separated 只描述平均方向，不作为剔除样本的条件。
- **噪声校准**　每场景每动作做两组同动作重复，共 32 对、64 次。按场景计算 |ΔJ| 的最近秩 95 分位。每场景只有 8 对，这等于样本最大值，属于保守的筛查标准。
- **正式测量**　按原顺序表第 245–372 次执行，每场景 8 个区组，每组四动作，合计 128 次。每个间隔共 208 次测量，另有独立校准、初始状态探测、预热和必要重试。各阶段观测相互独立，不重复记入正式结果。

### 间隔敏感性

若打印 near-zero（本实现预设中位间隔 <10 ms），或主实验无法区分实际放行差，另跑 stress。它使用 M2 参考组较短单核时间的 10%，本次约 0.346 秒。半倍、双倍属于独立敏感性实验。每条命令均有独立的 208 次测量，建议主实验后按需顺序执行。

```bash
python experiments/m3/run_m3.py --interval stress --stage all --resume
python experiments/m3/run_m3.py --interval half --stage all --resume
python experiments/m3/run_m3.py --interval double --stage all --resume
```

不同间隔分开报告，不用 stress 替换主实验。默认 N 输入 256 token，输出 339 token，与 M2 单条后台输出等长。改变 N 长度时使用新批次，例如 `--batch n512 --n-tokens 512`，此后恢复也要带同样参数。不要在同一批次中修改环境、脚本、引擎配置、参考归档或 Git 提交。

## 如何解释结果

- 固定零点为 A、B 工具启动目标时刻，同时 N 已进入外部等待队列。α 等 A 和 C，β 等 B。A、B 分别在核 4 和 5，共享一个可分配的核 6，真实 C 在核 7。A、B 两个根已经活跃。早晚 C 分别使用 M2 冻结的固定计算量，目标约 4.327 和 9.191 秒。
- 忙态使用 4 条各 339 token 的后台请求，占用 GPU 序列槽，不占外部根窗口。根据 v1 试跑的校准中心 [7,6,6,6]，固定等最慢的一条也交付 6 个 token，再留 10 ms 通知工具进程共同零点。等待超过 5 秒会中止。校准和正式测量都按此执行。用 bg_lead_s 记录实际提前量，所有背景时间戳换算回共同零点。空闲、繁忙均使用 max_num_seqs=4。禁用前缀复用，固定提示及长度。每次先等前一次全部结束。
- 起跑前查询 KV 容量，按 90% 目标扣除保留块，再保守预留 A、B、N 和整个背景流需要的块。忙态零点采用 V1 最新输出的 token 数、队列统计与 KV 占用率，按当前引擎排除空块后的容量换算可用块。空闲时复用本次起跑前的容量检查。记录 kv_source 与 stats_s。资格检查通过后 now 立即放行，delay 定时等待冻结间隔。两者都记录到达、首次合格、计划、实际准入、GPU 提交、排队、首次调度和完成。资格检查耗时也计入 J。处于容量阻塞时不强行提交。
- 首次加载后分别做三次空闲与繁忙状态探测。每条请求在零点的交付量至少 6 个 token，按各自中位数 ±2 校验。若三次校准的最大绝对偏差加 1 大于 2，停止校准。KV 用量按最大绝对偏差加 1 设置容差，至少每个背景请求 1 个块。核对队列计数、KV 容量及块大小，C 偏差上限 3%。工具启动误差与前台提交偏差上限 50 ms。初态失配会打印快照和具体原因，例如 initial_state.served 或 initial_state.kv_used。失配保留整组并重跑，默认最多额外两组。硬错误终止并保留日志。不得依据收益方向重试。
- J 为从共同零点到 α、β、N、所有背景请求分别完成本轮推理的时间之和。计入 N 的准入前等待，排除背景在零点之前已消耗的时间。另报前台二者之和、N、背景、最后完成时间等分量。
- D(g) = J(A,g) − J(B,g)，负值选 A，正值选 B。I = D(now) − D(delay)。每个区组先求差再按区组做 5,000 次 Bootstrap。正式阶段仅在两种分核下 N 准入及提交位移的 95% 区间下界均为正、两项 D 的均值异号且绝对值均超过噪声带时标记 reversal。其余可为 unresolved_release、within_noise 或 same_direction。I 非零本身不足以认定反转。极短间隔可能受 Python 定时器分辨率与 GPU 查询抖动影响，需同时阅读目标和实测位移。

## 文件与恢复

每阶段结束自动打包。主实验回传 `outputs/m3/v2/main-summary.tar.gz`。压力组回传 `outputs/m3/v2/stress-summary.tar.gz`。其他间隔同理。归档不含模型、编译产物或工作目录。若中途硬中断，先原命令加 --resume，未完成的整组从头开始，跨会话不会拼接。所有尝试都在 runs.jsonl 中。超过重试限制时检查 attempts.csv 的 reason 和 frozen.json 的校准状态，确认环境稳定后按原命令恢复。需要重新校准时使用新 --batch。

主要查看 full/effects.csv 中的 j_s_now、j_s_delay、j_s_interaction、noise95_s 和 result。full/blocks.csv 记录四动作逐组代价。results.csv 仅列完整有效区组，attempts.csv 和 runs.jsonl 含全部尝试。检查 progress 可运行以下命令。

```bash
wc -l outputs/m3/v2/main/*/runs.jsonl
tail -n 1 outputs/m3/v2/main/full/runs.jsonl | python -m json.tool
```

## 离线测试

```bash
python experiments/m3/test_m3.py -v
```

使用模拟引擎检查时序、四动作计分、同动作噪声、历史保留、断点恢复与归档。真实引擎、CPU 亲和性及实际排队需要服务器试跑验证。
