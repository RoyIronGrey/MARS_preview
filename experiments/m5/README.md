# M5　首波决策对后续工作流的影响

问题是首波采用 M4 的局部最优动作时，它节省的时间能否抵消后续排队代价。M5 沿用 M4 的真实 CPU 工具、单卡 MARS/V1 引擎和固定生成预算。只在实验目录新增代码，原引擎与 M4 归档保持不变。

## 服务器运行

使用已验证的 Linux A100 环境和逻辑 CPU 0–7。默认读取 outputs/m4/v1-summary.tar.gz，找不到时读 outputs/m4/v1/ 或其中的 v1-summary.tar.gz。也可用 --reference 指向 M4 的归档或目录。无需再跑 M2、M4，仍须保留原源码、编译器、模型和环境。只在共享 GPU 有配额时运行，不要与 M2 至 M4 并行。程序使用同一把文件锁。建议在 tmux 中运行正式实验。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
conda activate mars-a100
git -c http.version=HTTP/1.1 pull --ff-only
export CUDA_VISIBLE_DEVICES=0
python experiments/m5/test_m5.py -v
python experiments/m5/run_m5.py --stage all --plan-only
df -h .
df -i .
python -u experiments/m5/run_m5.py --stage pilot --resume
cat outputs/m5/v1/calibration.json
cat outputs/m5/v1/pilot/summary.json
cat outputs/m5/v1/pilot/pairs.csv
```

计划模式不加载 GPU，不创建输出。pilot 包含 8 次独立 CPU 校准、一次引擎预热、3 个区组共 15 条轨迹。也可先用 --stage calibrate 单独做 CPU 校准。要求完整 B 的双核和单核返回时间中位数夹住 2.7 秒。检查 median_bracket 为 true，pilot 的 passed 为 true、accepted 为 15、valid_blocks 和 controls 均为 3。查看 results.csv 的 active、remaining_tokens、max_lag_s，关注过大的到达偏差。pilot 不判定反转，不用于拟合。每次试跑的数值不需要重复 M4 的方向。

```bash
# 分阶段执行
CUDA_VISIBLE_DEVICES=0 python -u experiments/m5/run_m5.py --stage a --resume
cat outputs/m5/v1/a/effects.csv
python experiments/m5/run_m5.py --stage b --resume
cat outputs/m5/v1/b/cv_errors.csv
cat outputs/m5/v1/b/choices.csv
CUDA_VISIBLE_DEVICES=0 python -u experiments/m5/run_m5.py --stage c --resume
cat outputs/m5/v1/c/policies.csv
cat outputs/m5/v1/c/errors.csv
```

或在试跑后直接执行到 C，重复使用已完成部分。

```bash
mkdir -p outputs/m5
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u experiments/m5/run_m5.py --stage all --resume 2>&1 | tee -a outputs/m5/v1.log
```

使用 --resume 重入同批次，保留所有尝试，未完成的五条轨迹整组重测。工具、事件或令牌校验错误将停止。先检查阶段目录 attempts.csv 和 runs.jsonl。到达抖动、无槽位竞争、负收益不会被用于删样。不要按结果选择重跑。更换提交、配置、轮数、参考数据或脚本后另开 --batch。默认 --rounds 4，可从试跑开始统一传 --batch r8 --rounds 8，正式阶段样本翻倍。试跑和 A 共用 CPU 校准。独立运行 B 要求 A 已完成，不创建推理引擎。C 运行至该阶段，自动补齐缺少的 A 并验证 B 的冻结策略。

每阶段汇总后更新 outputs/m5/v1-summary.tar.gz。包括完整配置、计划、原始 JSONL、引擎事件、尝试、预测和统计表。无需拷贝服务器上的编译产物。更改批次时替换路径里的 v1。

## A　受控干预和同动作对照

- 首波三种状态分别为 bg512、n256、fast_B。后续波固定为 long_gate，采用 M4 联合选择 B_delay，延迟 4.05 秒。到达间隔取 2、4、6、8、10、12、16 秒。每次运行从空引擎开始，波内及波间共用同一四核工具池与四个 GPU 序列槽，波间不排空。到达时刻由单调时钟确定。
- 额外单列 c1_replay，复用 M4-C 第 1 条轨迹的 0/7/16/24 秒到达和 bg512、long_gate、short_gate、anchor 负载。只替换首波动作。后三波固定 B_delay、A_now、B_delay。四波样本单独报告，不进入两波预测与策略训练。
- 每个区组含首波四个动作，分别为 A_now、A_delay、B_now、B_delay。主动作相对顺序按 Williams 设计平衡。随机位置另插一条同动作重复，轮流重复 M4 的 joint 与 independent。仅作噪声估计，不参与拟合和收益计算。A 共 22 种场景 × 4 轮 × 5 次 = 440 条轨迹。
- 对每波，J 为 α、β 和 N 从该波计划到达至完成的时间之和。包含工具排队、准入等待及推理，后台产生干扰，未计入前台目标。J_total = J_current + J_future，未来项包括所有后续波。在 pairs.csv 中节省 = M4 independent 的代价减 M4 joint 的代价，正数有利于局部联合策略。每行还给出每波收益，以及同动作重复的绝对差。
- effects.csv 以场景内完整区组做 5,000 次重采样。current_s > 0 且 total_s < 0 代表方向反转。reversal_above_noise 还要求两个区间均不跨零，且两项均值绝对值分别超过同场景重复对绝对差的最近秩 P95。4 或 8 对时该门槛是最大值。direction_only 只满足方向，opposite_blocks 统计单区组反转。多个场景的小样本筛查没有多重检验校正，解释时须报告全部场景。
- results.csv 的 active 与 queued 取第二波到达时的首波引擎事件，slot_wait_s 为当时四槽都忙时到首个当前占槽请求最后 token 的间隔，否则为 0，不代表新请求一定立即执行。remaining_tokens 是首波全部预算减引擎在到达前已交付 token 数，含未提交及排队请求。next_cpu_s 为第二波计划到达到 CPU 启动屏障的间隔，含 10 毫秒同步开销。next_queue_s 是第二波 α、β、N 排队到首次调度的平均时长。next_n_wait_s 还含 N 的准入等待。

## B　可预测性

使用 336 条主两波轨迹。按到达间隔做七折验证，验证某间隔时将全部状态、动作和轮次中该间隔的记录一起留出，禁止从留出记录读实际工具时长、GPU 占用或完成时间来预测。输入是已知的负载标签、动作和计划到达间隔。

1. blind 在每个状态和动作内对训练间隔取等权均值。
2. analytic 使用训练中位工具时长、按输出长度估计的服务时长、单个四核 FIFO 工具池和四槽 FIFO 推理近似，模拟依赖、N 放行与下一次释放。忽略批次交互、调度优先级和额外提交成本，剩余 token 采用匀速解码估计。
3. interpolation 逐状态和动作对相邻训练间隔的结果线性插值，超出范围使用最近端点。

cv_errors.csv 报告 MAE、RMSE 和预测减实际的均值，remaining_tokens 的单位为 token，其余为秒。cv_predictions.csv 保留逐条结果。使用全 A 训练数据在任何 C 轨迹测量前冻结 b/policy.json 和 choices.csv。前瞻主策略预先指定为插值模型最小化两波成本之和，不按测试成绩改选模型。

## C　前瞻收益和经验上限

重新采集 3 个状态 × 4 个间隔 × 4 轮 × 5 次 = 240 条轨迹。3、7、11 秒是两波训练未见间隔，16 秒是已知间隔的新测量。M4 c-1 和 M5 四波复现不用于训练。每个区组用四个实测主动作评价全部策略，公共动作共享同一条测量，去除相同动作独立执行引入的虚假策略差。结果为受控反事实对比，未计在线预测开销，不代表未知到达流的在线性能。

| 策略 | 首波动作依据 |
|---|---|
| fixed | M4-A 跨状态固定动作 |
| independent | M4-A 分核和准入分别取边际最小 |
| conditional | M4-A 先按边际均值选 CPU，再在给定 CPU 下选准入 |
| myopic | M4-A 当前状态最优组合 |
| blind | M5-A 忽略间隔，按两波总成本选动作 |
| analytic | 四槽排队近似预测两波总成本 |
| current_only | M5-A 同一插值模型，仅最小化首波代价 |
| lookahead | M5-A 插值预测两波总成本 |
| oracle | 同一测试区组实测最低成本，含噪声选择偏差，仅作乐观上限 |

c/policies.csv 分别给出 all 与 unseen。gain_s = 对照两波总成本 − lookahead 两波总成本，正数有利于前瞻。重点比较 myopic、current_only 和 blind，oracle 行的负收益绝对值表示距经验上限的差距。95% 区间重采样完整轮次。P95 前台和 N 时延汇集该策略全部对应请求，吞吐量包含后台。c/heldout.csv、c/errors.csv、c/predictions.csv 支持逐区组复核。A、C 的 waves.csv 和 runs.jsonl 可定位后续代价来自哪些请求。
