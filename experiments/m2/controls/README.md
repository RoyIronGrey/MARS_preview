# M2 补充对照实验

在上轮 Test-Timer 的条件下补齐 Syntax-Timer 和 Test-Tool。默认两组各 64 次正式测量。使用 `--matrix` 可在同一批次交错复测四种组合，供正式的双因素分析。默认模式和四组模式二选一。旧 M2 文件只读，原工具、引擎、统计模块均沿用。

## 运行

在 Linux 服务器 MARS 根目录，激活 mars-a100。以下所有命令默认使用 supplement-v1。请在共享 A100 可用时进入 pilot 和 full。

```bash
python -m unittest discover -s experiments/m2/controls -v &&
python experiments/m2/controls/run_controls.py --plan-only &&
python experiments/m2/controls/run_controls.py --stage cpu
```

CPU 阶段先单测 C，再在 A、B 同时运行时，分别在 early、late 下对加核给 A 或 B 两种动作做定标。每档最多三轮，仅依据 C 时长修正固定迭代数。首次同时满足目标 ±3% 后冻结，后续不靠补睡眠匹配时长。另运行 8 次 CPU 检查，检查两种配置的两档汇合与工具输出。定标探测在 probes.jsonl 中独立保留。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m2/controls/run_controls.py --stage pilot &&
CUDA_VISIBLE_DEVICES=0 python experiments/m2/controls/run_controls.py --stage full
```

pilot 每个场景、每种配置各一对，合计 16 次。full 每个场景、每种配置 8 对，合计 128 次。程序对每阶段打印 passed、planned、ok、invalid、valid_pairs 和 tight_pairs。默认正式阶段应有 64 个有效配对。tight_pairs 仅用于敏感性分析。前置阶段未通过时不会启动下一阶段。

### 在新批次一次运行四组

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m2/controls/run_controls.py --matrix --stage all
```

四组模式共 16 次 CPU 检查、32 次试跑和 256 次正式测量，另有定标和预热。默认输出 `outputs/m2-controls/matrix-v1-summary.tar.gz`。这套方案将另外复测两组旧配置，增加 GPU 时间，优点是可以在同时段对比四种处理。仅需补齐缺失组时运行默认模式即可。

### 恢复与回传

将 `--resume` 追加至被打断的原命令，保持原有参数。完成 CPU 后也可以用下列命令自动跳过已完成的阶段并继续。

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/m2/controls/run_controls.py --stage all --resume
```

四组模式恢复时同样传入 `--matrix`。已完整执行但操纵无效的结果不会被续跑覆盖，若要更换时段整批复测，在所有命令上使用相同的新编号，例如 `--batch v2`。CPU 探测若在冻结前中断，续跑会重新定标。正式试验若中断，按原 M2 区组重跑该区组内所有配置，保留每次尝试。请勿在同一批中切换代码版本、编译器、主机或输入文件。

每个阶段自动更新同一压缩包。默认只需回传 `outputs/m2-controls/supplement-v1-summary.tar.gz`。若进程被强制终止，续跑完成后包才会更新。编译产物保留在服务器的 trials 下，不会打包。建议使用已有 tmux 会话运行，避免 SSH 断线。

## 参考与控制

- 默认读取 `outputs/m2/test-timer/full-v1-summary.tar.gz`，不存在时读取 `outputs/m2/test-timer/full-v1/`。如果位置变化，在各阶段使用 `--reference 路径`，指向 Test-Timer 的原始正式归档或目录。不要传 Syntax-Tool 的归档。计划检查无需加载模型。
- 采用参考组的 early、late、A2、等待门槛、模型及背景 token 数。当前参考值约 4.327/9.191 秒，4 条背景请求各 339 token，提前 250 ms 提交。两组均使用 MARS V1、FP16、单卡、禁用前缀缓存，前景 256 输入和 64 输出 token。背景独跑基线、预热和 GPU 空闲显存仍在每个新会话测量。
- 原来的测试与语法检查有不同的工具输出摘要。为隔离工具类型对 GPU 输入的潜在影响，只有工具实际完成并通过独立校验才放行，固定使用参考组相同的合成 token 序列。分别核验真实工具摘要和 GPU 输入摘要。研究指标是受控工作流时间，不评估模型回答质量。
- 复用原始 32 个区组的场景、动作顺序和随机种子。区组内每种组合的 A、B 两动作相邻，不同组合按场景轮换先后，使每种组合在各位置出现次数相等。各次试验均在上一次背景和前景完全结束后开始。CPU 0–3 为控制与推理，4、5 为 A 和 B，额外核 6，实际 C 在核 7。
- 试跑和 CPU 检查要求 C 偏差不超过 3%。正式测量沿用原协议的 15% 容差、忙闲检查和 50 ms 启动及提交误差限制，另检查首条背景请求的提交误差不超过 50 ms。所有样本保留，敏感性子集另要求两动作 C 偏差都不超过 3%，忙态两次最早背景完成的差值不超过 100 ms。未通过条件时先检查 results.csv 中的 reason，避免根据反转方向挑选参数。

## 结果分析

- `reference.json` 记录参考组参数、输入摘要和配对结果，`cpu/frozen.json` 保存 C 的固定计算量。每阶段的 `runs.jsonl` 记录所有尝试和原始事件，`results.csv` 为每个区组最近一次的执行结果。
- `full/paired.csv` 给出 D = 给 A 加核 − 给 B 加核。负值偏向给 A，正值偏向给 B。c_position = (给 A 时的 C 实际返回时间 − A2) / (A1 − A2)，其中 A1、A2 来自当前配对。A1 ≤ A2 时留空，提前完成时可为负值。不要用该列事后删除不符合预期的样本。
- `full/effects.csv` 给出各组配对差及自助法区间。all_mean 包含操纵无效但执行完整的配对，valid_mean 仅计有效配对，tight_mean 和 tight_n 为附加的严格子集。重点比较 d_finish_sum_s 与 d_makespan_s。
- `full/contrasts.csv` 中 B_at_timer 是 Syntax-Timer 的 D 减 Test-Timer 的 D，C_at_test 是 Test-Tool 的 D 减 Test-Timer 的 D。默认历史对照跨时段，独立重采样，不能排除环境变化。两组新增配置同时改变 B、C，直接相减不能归因于单一因素。旧 Syntax-Tool 用了 320 个背景 token，不混入 339 token 的新对照。
- 四组同期模式另外报告 B_at_tool、C_at_syntax 和交互项 D(Syntax-Tool) − D(Syntax-Timer) − D(Test-Tool) + D(Test-Timer)。先在同一场景同一区组内计算差值，再重采样区组。每项至少 5 个有效区组才给 95% 百分位区间，5000 次重采样。
