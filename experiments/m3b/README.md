# M3-B　N 和 B 竞争最后一个 GPU 序列槽

保持 MARS V1 单卡引擎的 `max_num_seqs=4`，让三条各 339 token 的后台请求先开始解码。第四个槽位由引擎实际调度。CPU 额外核给 A 或 B，N 已在共同零点到达，满足资格时立即提交或等待固定间隔。α 等构建 A 和真实计算 C，β 等语法检查 B。早、晚汇合分别沿用 M2 约 4.327 和 9.191 秒的目标。前台 α、β 均为 256 输入和 64 输出 token，N 为 256 输入和 339 输出 token。

## 在 A100 服务器运行

与现有 M2、M3 使用同一个 Linux 环境和 CPU 0–7。沿用仓库中已编译的 vLLM 扩展。默认从 `outputs/m2-controls/matrix-v1-summary.tar.gz` 或同名目录 `matrix-v1/` 读入原工具摘要和配置，路径变化可传 `--reference`。无需下载模型或重新跑 M2、M3。请在有 GPU 使用额度时运行。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
conda activate mars-a100
export CUDA_VISIBLE_DEVICES=0
git -c http.version=HTTP/1.1 pull --ff-only
python experiments/m3b/run_m3b.py --stage all --plan-only
python experiments/m3b/run_m3b.py --stage pilot --resume
cat outputs/m3b/v1/race/calibration.json
cat outputs/m3b/v1/race/pilot/summary.json
cat outputs/m3b/v1/race/pilot/slots.csv
```

默认间隔 `race` 为 2.7 秒。每个批次先独立执行 8 次 CPU 检查，同时运行三个工具，早晚汇合与两种分核各重复两次。只想做这一步可传 `--stage calibrate --resume`。程序检查固定延迟能否落在 B 双核与单核返回时间的两个中位数之间（median_bracket），另报能否分开全部样本（all_bracket）。单次扰动不触发删样或调整延迟。若两个中位数没有夹住目标，程序在加载 GPU 前停下。先检查是否有资源干扰。如需更改延迟，在看正式结果前按独立校准预定新值，另开批次，例如 `--batch v2 --delay-s 2.8`。同批次的后续命令保持参数一致。

试跑包含早晚汇合各一个四动作区组。先看 passed、accepted=8、valid_blocks=2，再检查 slots.csv 的 first_N、first_B、contested 和 overlap_mean_s。预期的抢槽顺序如下。

| 额外核 | N 准入 | 预期首先被调度 | 原因 |
|---|---|---|---|
| A | now | N | N 先到 |
| A | delay | N | B 只有一核，通常晚于 2.7 秒 |
| B | now | N | N 先到 |
| B | delay | B | B 双核通常早于 2.7 秒 |

若两场景的 three_N_one_B 均为 1，说明试跑中出现了预期的竞争模式。若为 0，查看 results.csv 中每个动作的 slot_first、matching_frames 和 n_minus_b_submit_s。passed 只表示数据通过质量检查。保留不符合预期的结果，不能因先后顺序、代价或反转与预期不同而重跑。只要时序与校准条件有效，正式统计包含所有完整区组。

## 正式实验和短延迟对照

建议在 tmux 中顺序运行。同一批次先完成 race，再做 short。重新登录时先进入仓库根目录、激活 mars-a100 并设置 CUDA_VISIBLE_DEVICES=0。

```bash
python experiments/m3b/run_m3b.py --stage all --resume
cat outputs/m3b/v1/race/full/summary.json
cat outputs/m3b/v1/race/full/slots.csv

python experiments/m3b/run_m3b.py --interval short --stage all --resume
cat outputs/m3b/v1/short/full/summary.json
```

short 固定为旧 M3 v2 测得的 0.004189415 秒，三条后台流和其余参数与 race 相同。短延迟下预期四动作均为 N 优先（all_N）。不要直接将旧的四后台请求实验当作三后台请求的短延迟对照。两个间隔单独估计，运行会话不同，跨间隔差异需要考虑时段波动。

每个间隔先试跑 8 次，再做 32 次同动作噪声测量、64 次正式测量，共 104 次，额外包含预热与初态校准。两间隔共享独立 CPU 检查。中断后用完全相同的参数加 --resume。未完成区组整体重做，已通过的整组跳过。原始尝试存在 runs.jsonl。每个阶段结束自动打包，主实验回传 `outputs/m3b/v1/race-summary.tar.gz`，短延迟对照回传 `outputs/m3b/v1/short-summary.tar.gz`。不要并行启动 M2、M3 或 M3-B。批次会核查 Git 提交和脚本摘要，跨版本时另开批次，原有 M3 输出目录不变。

## 证据和指标

1. **初态**　每条后台流至少交付 6 个 token 后通知工具共同零点。核对 3 个运行、0 个等待、KV 容量、三条后台输入、工具摘要和实际启动误差。沿用外部四根窗口和保守 KV 上限。该窗口独立于四个 GPU 序列槽。GPU 序列槽指 vLLM 并发序列名额。
2. **实际竞争**　按引擎首次 SCHEDULED 事件判定首个前台请求。并列、A 先进入和背景已先释放单独记录。若 B 或 N 先进入，另一请求已经在队列中，并且该时间段内至少一个引擎输出帧同时满足运行数为 4、有等待者、三条后台和胜者共同生成 token，才记为 slot_contested。full_frames 存相对零点的引擎时间、等待计数和实际输出请求 ID 列表。contended_s 是按事件计算的重叠窗口，matching_frames 是对应的直接证据数量。
3. **分核反转和交互效应**　J 为从零点起 α、β、N、三条后台流的本轮剩余完成时间之和，包含 N 的准入前等待。每个场景 8 个正式四动作区组。每个动作在四个位置各两次，任意有向相邻动作对出现两次。D(g) = J(A,g) − J(B,g)，负数偏向 A。I = D(now) − D(delay)。full/effects.csv 给出按完整区组 5,000 次重采样的均值与区间。reversal 需要两种分核下实际放行与提交位移均可分辨、两项 D 均值异号且绝对值均超过同场景噪声带。噪声带采用 8 对同动作绝对差的最近秩 95 分位，等于最大值。I 的区间不含零并不自动意味着分核反转。
4. **联合决策收益**　full/heldout.csv 按场景每次留出一个完整区组，仅在另外七组选择四动作中平均 J 最小的组合。比较两个对照。independent 按各自边际平均成本分别选择分核与准入，now_only 在立即准入下选择较优分核。gain_vs_independent_s 和 gain_vs_now_s 为留出组中对照 J 减联合 J，正值表示联合选择节省时间。交叉验证样本共用训练数据，只作收益空间筛查。真实在线收益、反转频率和完整工作流性能仍需另测。

离线验证可运行 `python experiments/m3b/test_m3b.py -v`，模拟数据不写入正式结果目录。
