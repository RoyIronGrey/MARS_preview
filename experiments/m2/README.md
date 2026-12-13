# M2 · 额外核给谁，能让两个工作流更早完成下一轮推理？

在单机 Linux 上复用 M1 的数值内核、编译验证和语法检查器，以及当前仓库的 vLLM V1 AsyncLLM 引擎和 MARS 调度策略。受控起点是 A、B 都已就绪，终点是两个根任务都完成下一轮固定长度生成。实验驱动直接控制后续请求提交，未启动完整 Agent 规划器或外层根任务准入控制。背景流由实验驱动施加。准入干预属于 M3。

## 先做 CPU 校准

在服务器的 MARS 根目录使用已配置的 mars-a100 环境。无需重新编译 vLLM 或修改驱动。首次执行使用新目录，默认根目录为 `outputs/m2`。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
conda activate mars-a100 &&
git -c http.version=HTTP/1.1 pull --ff-only &&
python -m unittest discover -s experiments/m2 -v &&
python experiments/m2/run_m2.py --mode smoke &&
python experiments/m2/run_m2.py --mode calibrate
```

- smoke 运行一对完整的 Build-L 和 Test-L，不加载模型。检查输出为 `passed: True`（Python 字典会带引号），两次均为 ok。
- calibrate 共 16 次，含两个预热动作、五对同步启动的 CPU 实测、early 和 late 各一对汇合检查。应见 16 个 ok、两对有效汇合检查。实际工具 C 另加一次单独定标。查看 `outputs/m2/test-timer/calibrate/calibration.json` 中的 A1、A2、B1、B2、early、late，单位均为秒。若两任务没有同时受益或 CPU 试验不合格，后续 GPU 阶段会拒绝使用该批配置。
- 原方案解析例可用 `python experiments/m2/run_m2.py --mode full --plan-only` 离线核对。应显示 64 行及 (14,16)、(17,16)、(18,19)、(18,19)。这些数字仅验证公式。
- 主机、内核、代码提交、脚本、CPU、编译器或输入变化后使用 `--root outputs/m2-r2` 重新校准。对该批所有命令都传相同的根目录和方案选项。不要同时运行多个实验。

## A100 试跑与正式采集

选择共享 A100 可用的时段。既有预检要求只暴露设备 0，并通过 PyTorch 确认是 A100、空闲显存至少达到总量的 30%。预检无法确定其他用户是否即将分配显存。仅使用本地权重 `/data_priv/yunzhen/models/qwen2.5-7b-instruct`，可用 `--model` 覆盖。不要在进程外禁用统计。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m2/run_m2.py --mode pilot
```

pilot 选择顺序表中每个场景首次出现的一对，共 8 次，单独保存。只在 8 次均通过且 4 对有效时使用同一批编号启动 full。正式采集会在新的引擎中重新预热和测背景基线，沿用 pilot 冻结的输出长度、排队门槛和 CPU 校准。两阶段均用一个常驻引擎串行推进各次试验，每次等前一轮所有前景及背景推理结束。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m2/run_m2.py --mode full
```

full 按 `plan.csv` 中原 M2 第 181–244 行执行。四个场景 early_free、late_free、early_busy、late_busy 各 8 对，每对交换加核对象，共 64 次。通过时显示 64 个 ok、32 个有效配对。未通过时仍保留全部观测。

仅对 full 的意外中断或执行错误追加 `--resume`，先确认旧进程已经停止。脚本核对实验配置，整对重跑未完成或执行失败的区组，保留历史尝试和每次会话的背景基线。已执行但操纵无效的区组标为 invalid，不用续跑覆盖。若进程被强制关闭，可能来不及打包，停止后可独立汇总。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m2/run_m2.py --mode full --resume
python experiments/m2/report.py outputs/m2/test-timer/full-v1
```

## 预设的补充实验

同一脚本支持三种补充组合。替换 B 时加 `--partner syntax`，用真实必要计算 C 时加 `--branch tool`，也可以同时传两者。每组单独校准、试跑、统计，保留主实验。下面的 Bash 函数按顺序执行一组，任一步失败即停止该组。

```bash
run_mars_m2_variant() {
    python experiments/m2/run_m2.py --mode calibrate "$@" &&
    CUDA_VISIBLE_DEVICES=0 python experiments/m2/run_m2.py --mode pilot "$@" &&
    CUDA_VISIBLE_DEVICES=0 python experiments/m2/run_m2.py --mode full "$@"
}

# 在主实验完成后按需要分别运行
run_mars_m2_variant --partner syntax
run_mars_m2_variant --branch tool
run_mars_m2_variant --partner syntax --branch tool
```

输出目录分别为 `syntax-timer`、`test-tool`、`syntax-tool`。每组 full 都是独立的 64 次，不能将四个配置的样本池化成同一组。

## 时间线与控制变量

1. 控制进程和引擎绑定 CPU 0–3。工具进程先设置亲和性、准备独立目录、发回 ready，由控制器下发统一的 Linux monotonic 零点。每个后代继承掩码，并行度与掩码大小一致。A 固定 CPU 4，B 固定 CPU 5，额外的 6 交替分给 A 或 B。CPU 7 留给 C。启动偏差和相对零点的偏移都不得超过 50 ms。按约 25 ms 间隔抽查进程树。亲和性不会阻止其他用户使用同一物理核。
2. A 为 256 个独立计算单元加主程序，每次重新编译并链接。B 默认 128 个独立测试分片，每片 1600 万步。Syntax 使用库中实际 Python 源文件的 16 个分片并校验摘要。工具的 wall、cpu_s 仅覆盖工作本体。returned 是从公共零点到父进程收到正确性校验后的结果，包含校验和传输，用于汇合与定标。
3. 用同步启动校准所得的 A 双核耗时中位数乘 0.8 得 early，late 取 A2 + 0.75 × (A1 − A2)。timer 以异步事件实现，不占用计算核。tool 在 CPU 7 串行计算 128 个分片，按单独探测的速度确定并冻结两档迭代数，必须通过独立验证。记录真实完成时刻，偏离目标超过 15% 且超过 50 ms 标为无效。若实际等待关系变化，原样保留，不按最终收益筛选。
4. 甲待 A 和 C 均验证完成后提交，乙待 B 返回立即提交。每个请求有独立 job_id，固定 256 个输入 token 和 64 个输出 token，输入由工具摘要和成功标志确定。两种分配下核对输入一致。前缀缓存禁用，要求命中数为零。输出长短不取决于语义，生成结果不用于评价模型质量。记录提交、引擎入队、首次调度、首 token、末 token 和上层收到完成事件的相对时刻。首次调度来自当前引擎的 RequestStateStats，并非 GPU kernel 的开始时间。时钟不一致、统计缺失、长度或缓存异常会报错。
5. busy 通过与前景共享的四个序列槽位产生排队。提前 250 ms 请求四条等长背景流，pilot 用短探测估算覆盖 late 时刻的长度，另测无前景时的背景服务。每一对使用完全相同的背景 token。忙态要求所有背景在零点前已调度，最早结束时间至少覆盖校准 A2 和当前 B 提交，且 B 的引擎排队时间超过门槛。门槛取 100 ms 和预热最大排队加 50 ms 中的较大者。free 两条前景的排队都应不超过门槛。用实际 A/B 时间核查 busy 对两条路径的影响，不假设所有请求一起被阻塞。

### 出现无效场景时

查看 `results.csv` 的 reason。`launch_skew` 或 `dispatch_A/B` 表示启动或提交偏差过大，`C_off_target` 表示 C 到达时刻漂移。`burst_missed_B`、`burst_shorter_than_A2` 和 `busy_not_delayed` 表明忙态没有达标。`free_not_idle` 表明空闲对照不满足条件。先查看 `bg_fit.json`、背景实际时间及排队数据。若背景过短，可在保持模型长度预算的前提下另开一批，在 pilot 指定 `--batch v2 --bg-tokens N`（N 为 64 至 3840 的整数），后续 full 只需 `--batch v2`。若未达到排队条件，不能宣称已验证 GPU 忙闲效应。不要用是否出现预期反转选择背景长度。

## 输出与读图

每阶段自动生成同级 `*-summary.tar.gz`。主实验建议回传 `outputs/m2/test-timer/` 下的 `calibrate-summary.tar.gz`、`pilot-v1-summary.tar.gz` 和 `full-v1-summary.tar.gz`。不含模型和编译产物。

- `profile.json`、`calibration.json`、`baseline-*.json`、`schedule.csv` 记录配置和预设。`runs.jsonl` 保留历史和所有工具、背景与推理事件。`results.csv` 按计划列出最近区组。`summary.json` 汇总完整性。
- `paired.csv` 使用同一场景同一区组的 A 加核减 B 加核。负值表示给 A 加核时对应耗时更小。tools_sum 是两工具返回时刻之和，ready_sum 是 max(A,C)+B，start_sum 是两次首次调度之和，finish_sum 是两根下一轮完成时刻之和，makespan 是较晚完成时刻。bg_delta 为本次背景时延和减本会话背景独跑基线，只作干扰诊断。
- `effects.csv` 给出含无效操纵的完整配对均值、有效配对数量及其均值和中位数。至少 5 对才计算基于 5000 次配对差重采样的 95% 百分位区间。`effects.svg` 展示各场景的有效配对结果。每种场景只有 8 对，先检查操纵、区间和方向一致性，再讨论反转。不要用模拟算例或不完整试验代替实测结果。
