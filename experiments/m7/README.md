# M7　动态联合调度的可获收益、跨工作流竞争与训练目标

## 运行

原 A100 服务器和 mars-a100 环境即可。使用 M5 的本地模型、四槽引擎和 CPU 绑核配置，沿用 M6 的按工具释放方式。依赖 NumPy。默认读取已经完成的 `outputs/m5/v1-summary.tar.gz`，也支持其位于 `outputs/m5/v1/` 或展开目录。可用 `--reference` 指定其他位置。M6 的汇总包不参与拟合，M7 也不改写 M5 或 M6 数据。

在共享卡有可用时间窗口时执行。长任务建议在 tmux 内启动。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS
conda activate mars-a100
git -c http.version=HTTP/1.1 pull --ff-only
export CUDA_VISIBLE_DEVICES=0
python experiments/m7/run_m7.py --stage all --rounds 4 --plan-only
python experiments/m7/run_m7.py --stage pilot --resume
cat outputs/m7/v1/pilot/summary.json
cat outputs/m7/v1/b_pilot/summary.json
```

预实验自动检查 2.7 秒是否介于 B 的双核与单核耗时中位数之间。预期 pilot 为 12/12，b_pilot 为 1/1，两者 passed 为 true。预实验不计入正式结果。若校准未通过，先查共享负载和 calibration.json，重新校准用新的批次。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m7/run_m7.py --stage all --rounds 4 --resume
```

或者按阶段分别执行，任选一种方式。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m7/run_m7.py --stage a --rounds 4 --resume
CUDA_VISIBLE_DEVICES=0 python experiments/m7/run_m7.py --stage b --resume
python experiments/m7/run_m7.py --stage c --resume
```

- all 顺序为 pilot、b_pilot、A、B、C。A 和 B 可以单独运行，自动检查相应预实验。C 只依赖完整 A，在 CPU 上执行。切勿在同一仓库并行运行这些实验。
- 轮数可取 4、8、12，默认 4。轮数在首次启动 A 时冻结。程序锁定参考数据、配置、代码和计划。变更后用新批次，例如每条命令均附带 `--batch v2`。
- 每条执行记录追加至对应 runs.jsonl。每 12 个完整区组、阶段结束和常规异常退出时刷新汇总。中断后用同一命令加 `--resume`，保留同一次尝试中完整的区组，整组重跑未完成部分。正式 A 每区组四个动作，正式 B 每区组四种预算。累计行数可包含失败和废弃记录，完成数以 summary.json 为准。
- 输出为 `outputs/m7/v1/` 和 `outputs/m7/v1-summary.tar.gz`。后者供分析，服务器上保留完整目录用于恢复。复核可运行 `python experiments/m7/test_m7.py -v`，使用模拟引擎，无需 GPU。

## M7-A　选择和评分分离

首波为 bg512、fast_B 或 n256，波间隔为 3、7、9、11、16 秒。第二波保持 long_gate 三个背景请求各 339 token、额外核给 B，只改变 N 的准入时刻（立即或延迟 4.05 秒）和生成预算（64、339、512 token）。第一波四动作交叉改变额外核给 A/B、N 立即或延迟 2.7 秒。两波均按工具占用的核集合释放。每轮随机排列 90 个场景，每四轮平衡动作位置及相邻顺序。每轮共 360 条，默认共 1440 条。

J 为六个前台请求各自完成时刻减所在波次约定到达时刻的总和。前半轮选择全局固定动作和逐场景动作，后半轮分别重放同场景各动作的实测代价。各场景等权。只根据首波实测代价选动作的 first_only 也在选择集确定，首波成本可能受第二波影响。

- `a/policies.csv` 给出平均 J、整条轨迹完工时间和 N 的 P95，含全部固定动作。gain_pct 为固定策略与逐场景策略的评分集 J 之差除以固定策略 J。正值表示逐场景选择节省成本。固定策略在选择集选定，另报评分集最优固定值 score_best_fixed_s 供核对。
- `a/decisions.csv` 按场景记录选择集和评分集代价。stable 为两次选择一致的场景数。descriptive_oracle_s 在评分集内事后选优，只作描述。逐场景查表依赖已知的到达间隔和预算，只刻画同场景重复下可获得的收益。
- `a/paired.csv` 提供留出轮次的配对差。paired_scene_interval_s 按 90 个场景的平均差做 5000 次重采样，条件是已选定的策略。结果只适用于这个场景集合，未覆盖重新训练与跨时段扰动。4 轮每场景仅有 2 轮用于评分，优先看跨场景整体结果。

## M7-B　顺序受控的并发工作流

复用 M6-C 的 6 套图生成规则，4/8/16 并发各两套。每图两种确定性随机排列，每排列测试 2/4 个工具核与 2/4 个前端在途推理请求上限的全部组合，共 48 条轨迹、448 个工作流实例。四种预算共享相同工作流 ID、种子、排列。执行器按计划依次唤醒根节点，校验就绪和提交次序，时间戳相同以实测调用序为准。引擎入队与首次调度次序另行记录，出现差异时查看 queued_mismatches 和 scheduled_mismatches。执行器不强行改变底层引擎调度。

按图留一交叉验证，同图所有排列和资源预算一起留出。单图样本量小，关注消融趋势。查看 `b/models.csv` 的完成时间 MAE 和绝对误差 P95、`b/predictions.csv`、`b/resource_edges.csv`、`b/scaling.csv`。

| 名称 | 预测特征或方法 |
|---|---|
| single | 本工作流类型、分片数、首轮 token 预算 |
| global_stats | 增加资源容量、并发数和全图负载 |
| global_order | 再加入已知启动排名 |
| global_fifo | 再加入资源模拟预测的完成时刻 |
| joint | 在上一组上加入模拟的跨工作流 CPU/GPU 前驱数量、等待和前驱服务时长 |
| fifo | 原 M6 FIFO 解析模型，使用冻结排列 |
| path_diagnostic | 给 FIFO 模型真实分支，事后诊断专用 |

前五组采用同一岭回归。资源边根据计划、M5 拟合时长和有限容量列表调度构建，连接同一资源槽相邻的不同工作流节点，不使用真实开始或完成时刻。joint 与 global_fifo 的差异用于评估资源边是否提供额外信息。此处未训练 GNN。

## M7-C　离线比较决策目标

按波间隔留一、按首波类型留一分别做 5 折和 3 折评估。只使用训练场景前半轮的平均动作成本拟合，在留出场景后半轮评价。输入为两波预算、工具分片数、间隔、第二波准入及其交叉项。假定这些外生信息在决策时可见，未模拟未知到达。标准化仅使用训练折。

- fixed 为各训练折的最佳固定动作。time 用多输出岭回归拟合四个动作的 J，rank 用成对逻辑损失学习动作顺序，regret 最小化 softmax 策略的期望额外代价。三者均用同一特征和线性打分，预测选最低分。只有 time 输出的量纲为秒。
- `c/scores.csv` 给出 J、相对该折固定选择汇总后的收益、相对评分集逐场景最优的平均代价差、动作命中率和成对排序准确率。逐场景预测在 `c/predictions.csv`。两套留出方案分别解释，不能当成独立的 180 个场景。
