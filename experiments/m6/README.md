# M6　跨波资源释放、预测误差和并发 DAG

M5 的 bg512、间隔 7 秒是观察数据后选出的现象。M6-A 重新采样，先检验这个点，再探索相邻间隔。M6-B 使用旧数据做离线压力测试。M6-C 检查简化预测器面对较大工作流时的误差和耗时。

## 在原 A100 服务器上运行

使用原 mars-a100 环境、M5 的模型路径和本地 vLLM，无需重新编译。确认共享 GPU 可用，不要并行跑本项目的其他实验。默认读取已完成的 `outputs/m5/v1-summary.tar.gz`，也支持 `outputs/m5/v1/` 内的同名包或已展开目录。若路径不同，所有命令传同一个 `--reference 路径`。无需解压或重跑 M5。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
conda activate mars-a100
git -c http.version=HTTP/1.1 pull --ff-only
export CUDA_VISIBLE_DEVICES=0
python experiments/m6/run_m6.py --stage all --plan-only
python experiments/m6/run_m6.py --stage pilot --resume
python experiments/m6/run_m6.py --stage noise --resume
cat outputs/m6/v1/noise/summary.json
```

pilot 自动检查 CPU 负载，要求 2.7 秒位于双核和单核 B 的实测中位数之间。pilot 和 c_pilot 应分别通过 12 和 1 条，noise 应通过 32 条。通过表示轨迹和完整性检查合格，效应是否成立要看下文的判据。可用 `--stage calibrate` 单独检查 CPU。

根据独立 noise 阶段选择 A 的轮数。两种释放方式各用四个区组，取配对总差的样本标准差 s，按 (1.96 s / 0.5)² 向上取 4 的倍数，取两种方式的较大值。以 0.5 秒半宽做粗略规划，小样本下不保证统计功效。建议超过 12 时先检查服务器干扰，不要用正式结果反复调轮数。

```bash
rounds=$(python -c 'import json; r=json.load(open("outputs/m6/v1/noise/summary.json")); assert r["passed"]; print(r["rounds_hint"])')
case "$rounds" in
  4|8|12) python experiments/m6/run_m6.py --stage a --rounds "$rounds" --resume ;;
  *) echo "Inspect noise/summary.json and noise/effects.csv before A" ;;
esac
```

B 和 C 可以独立执行。B 无需 GPU。C 会先补齐 c_pilot。每个阶段结束都会刷新同一个归档。

```bash
python experiments/m6/run_m6.py --stage b --resume
python experiments/m6/run_m6.py --stage c --resume
ls -lh outputs/m6/v1-summary.tar.gz
```

- 首次启动 A 即锁定轮数。若直接运行 `--stage all`，B 先执行，A 默认 4 轮，不会自动采用 noise 建议。推荐分阶段运行。
- 中断后原命令加 `--resume`，或直接重发上面的命令。只复用同一次尝试中全部动作齐全的区组，剩余区组从头执行。重连后重新激活环境并设置 GPU。请保留服务器上的完整输出目录，压缩包供分析使用。
- 默认批次为 v1。需要变更轮数、脚本、输入或重新校准时使用新的 `--batch v2`，之后所有命令及读取路径同步改为 v2。程序保留失败尝试和环境信息。查看各阶段的 `attempts.csv`、`runs.jsonl` 和 `summary.json` 排查异常。
- 本地测试命令为 `python experiments/m6/test_m6.py -v`，使用模拟引擎和工具。真实 GPU 结果以服务器为准。

## A　首波吃亏能否换来两波总收益

首波 bg512，第二波 long_gate 固定执行 B_delay，新请求 N 相对第二波到达延迟 4.05 秒。主检验间隔为 7 秒，另测 5、6、6.5、7.5、8、9 秒。四个主动作交叉组合额外 CPU 核给 A 或 B、首波 N 立即或延迟 2.7 秒。每种释放方式额外重复 A_now 和 B_delay 各一次，只估计噪声。每轮 84 条，4 轮共 336 条。

- wave 等首波三个工具全部返回，整池释放。tool 只等待与本工具核集合相交的首波工具返回。两种方式保持绑核、前后依赖和请求预算相同。不会迁移到其他空闲核。
- 每个区组覆盖两种方式，动作次序相同，方式顺序逐轮交换。主动作每四轮平衡顺序和相邻组合。计时从各波约定到达开始，J 是 A、B、N 三个前台请求完成时间之和，包含提交前等待。
- `a/effects.csv` 的 current_s、future_s、total_s 均为 B_delay 减 A_now。首波负、两波总和正，表示 A_now 首波吃亏但总成本更低。每个间隔分别计算区组配对均值和 5000 次重采样区间。两项方向都正确、95% 区间排除零且均值绝对值超过同动作重复差的 P95 才记 above_noise。每区组取两个动作重复差绝对值的较大值。小样本 P95 常等于最大值，区间仅作筛查。其他间隔为探索性结果。
- cpu_now 和 cpu_delay 是固定准入时 B 减 A，gate_A 和 gate_B 是固定分核时 delay 减 now，interaction 是 cpu_now 减 cpu_delay。总成本反转本身不能证明分核与准入存在交互。
- `a/release_effect.csv` 报告同区组 wave 总收益减 tool 总收益及区间。若仅 wave 有明显收益且差值区间为正，要优先考虑整池屏障的影响。
- `a/mechanism.csv` 按动作汇总。first_pool_free_s 是首波所有工具返回的时间，next_b_start_s 为第二波 B 的计划启动偏移，beta_minus_n_submit_s 为负表示 β 先提交。beta_first 为 β 先获调度的比例。beta_slot_wait_s 用 β 提交时已调度且未产出末 token 的请求估算满槽剩余等待，实际排队另看 next_beta_queue_s。n_p95_s 合并两波 N，尾部样本较少。逐次时间戳保存在 runs.jsonl。

## B　仅扰动决策输入

以 M5-C 的 12 个场景、48 个区组为评分集，固定 M5 拟合结果。零误差时逐动作核对模拟 J 和选择。单独扰动 CPU 时长 ±5/10/20/40%、输出长度 ±10/20/40/80%、到达间隔 ±0.5/1/2/4 秒、GPU 速度 ±5/10/20%。输出长度对服务时长采用线性近似，间隔最小为零。每档测两个系统性偏差端点和 256 次均匀扰动。各候选动作共享同一组误差。只用未扰动的实测结果评分。

查看 `b/sensitivity.csv` 和 `b/scenarios.csv`。loss_pct 是相对零扰动解析策略的平均 J 增幅，change_rate 为换动作比例。unseen 排除训练时出现的 16 秒间隔。抽样次数不增加独立实测区组数。结果不代表线上真实误差分布。

## C　并发图预测

4、8、16 条工作流同时到达，每档两套固定随机图。每套图配对比较 2 或 4 个 CPU 工具核和 2 或 4 个 GPU 在途请求上限，共 24 条轨迹。GPU 由前端信号量限制，底层始终为同一 A100 的四槽引擎。

工作流含线性链、并行工具汇合、按语法工具返回摘要与种子决定是否增加一轮推理和工具。使用真实模型和 CPU 工具，图和分支规则为受控合成负载。执行时动态启动 CPU 进程，启动成本计入实测。预测器用 M5 的服务时间和 FIFO 离散事件模型。

查看 `c/scaling.csv`、`c/flows.csv`。mae_s 在执行前假定没有可选轮次。known_path_mae_s 事后只告知实际分支路径，用来分离路径不确定性。predict_ms 为预热后 20 次单图预测耗时中位数，不含搜索多个动作或部署调度器的成本。cpu_setup_s 包括启动和 10 毫秒同步准备。每档仅两套图，适合判断误差来源和后续实验规模。
