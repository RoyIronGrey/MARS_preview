# M10　失败反馈、修订质量与并发工作流调度

M9 中，提前验证可以让两次修订与慢分支重叠，但所有修订都未修复触发错误。M10 先测量多少候选能被修订挽救，再看多条工作流共享 CPU 和 GPU 时能否提高按期通过终验的吞吐量。

## 1. 在服务器上运行

沿用 M9 的 A100、mars-a100 环境、MARS vLLM、Docker 权限、Qwen2.5-Coder-7B-Instruct 和模型校验文件。保留 `outputs/m8r/issues.json` 与 `outputs/m8r/v2-3/profile-d.json`，后者提供 A100 的 UUID。M10 不修改旧结果。以下命令均从 MARS 根目录运行。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
conda activate mars-a100 &&
git -c http.version=HTTP/1.1 pull --ff-only &&
python experiments/m10/test_m10.py -v &&
python experiments/m10/run_m10.py --stage all --plan-only &&
python experiments/m10/run_m10.py --check-only
```

计划和离线测试均无需 GPU。预检验证模型哈希、镜像、固定输入上的原版与参考补丁、实际观测值解析，并读取一次 NVML。即使显存不够，预检也可正常退出。它不加载推理模型。正式启动自动重复必要的校验。

### M10-A

默认只需要已使用过的 requests-1142 镜像。先启动质量实验。一次进程依次执行 pilot 和 a，默认 3 + 9 条，复用同一引擎。

```bash
mkdir -p outputs
nohup python -u experiments/m10/run_m10.py --stage quality --resume \
    --min-free-gib 30 --interval 2 --samples 1 \
    >> outputs/m10-v1-a.log 2>&1 < /dev/null &
echo "Launcher PID $!"
tail -f outputs/m10-v1-a.log
```

Ctrl+C 仅结束上面的 tail。重连后从项目目录查看结果。

```bash
d=outputs/m10/v1
cat "$d/pilot/summary.json"
cat "$d/a/summary.json"
cat "$d/a/arms.csv"
cat "$d/a/by_case.csv"
cat "$d/a/contrasts.csv"
```

若只跑小规模预实验，使用 `--stage pilot`。随后用 `--stage a --resume`。保持其余实验参数一致。

### M10-B

检查 A 的 `ready_for_b`。默认要求 A 的全部记录有效、检查完整、NVML 监测完整，且 G 至少有一条被选中的修订通过回归和留出测试。此门槛用于避免无收益的长实验，不代表统计显著性。若 G 无成功修订，优先分析 A 的失败项。确需收集零成功情况下的资源竞争数据，可在下方命令加 `--allow-zero`，结果会标记 diagnostic。它不能跳过采集完整性检查。

```bash
nohup python -u experiments/m10/run_m10.py --stage scheduling --resume \
    --min-free-gib 30 --interval 2 --samples 1 \
    >> outputs/m10-v1-b.log 2>&1 < /dev/null &
echo "Launcher PID $!"
tail -f outputs/m10-v1-b.log
```

依次执行 b_pilot 和 b，分别 6 和 18 个批次。也可拆为 `--stage b_pilot`、`--stage b`。一次运行四个阶段可以用 `--stage all --resume`，若 A 未达到门槛，会保存结果并停止。

```bash
d=outputs/m10/v1
cat "$d/b_pilot/summary.json"
cat "$d/b/summary.json"
cat "$d/b/arms.csv"
cat "$d/b/contrasts.csv"
cat "$d/b/interactions.csv"
ls -lh outputs/m10/v1-summary.tar.gz
```

### 加入第二道真实任务

`--suite mixed` 使用 Requests-1142 和 SymPy-11618。后者是二维与三维点的距离计算问题，基线文件为 [point.py](https://github.com/sympy/sympy/blob/360290c4c401e386db60723ddb0109ed499c9f6e/sympy/geometry/point.py)。使用官方镜像本地副本，运行器不会自动下载。先检查共享服务器根分区空间和本地任务清单，再决定是否拉取。

```bash
df -h /var/lib/docker
python -c "import json; print([x['id'] for x in json.load(open('outputs/m8r/issues.json'))])"
image=swebench/sweb.eval.x86_64.sympy_1776_sympy-11618:latest
docker image inspect "$image" --format '{{.Id}} {{.Size}}' || docker pull "$image"
python experiments/m10/run_m10.py --suite mixed --batch mixed-v1 --check-only
```

若清单缺少 sympy__sympy-11618，可从本地 MARS/outputs/m8r/issues.json 取同一份包含两个 ID 的清单，备份服务器原文件后再使用。不要改动旧实验的镜像或清理共享存储。每次切换套件使用新批次。

```bash
nohup python -u experiments/m10/run_m10.py --suite mixed --batch mixed-v1 \
    --stage quality --resume --min-free-gib 30 --interval 2 --samples 1 \
    >> outputs/m10-mixed-v1-a.log 2>&1 < /dev/null &
```

混合套件的 pilot、a 各为 6、18 条。确认 `outputs/m10/mixed-v1/a/summary.json` 后，使用同样参数把 quality 改为 scheduling 并更换日志名。B 中交替分配两种任务，每批首个任务随种子轮换。汇总包为 `outputs/m10/mixed-v1-summary.tar.gz`。两道题均为真实 SWE-bench Verified 问题的限定方法修订实验，使用本地固定测试，不能将成功率解释为官方基准解决率。

## 2. 实验协议

每个工作流有四个候选。局部检查通过后初始定稿。原始候选及其测试列始终保留，四列输入一经定稿便固定，修订响应不能替换检查。只对局部通过、交叉检查失败且有剩余轮次的候选追加一次修订。按固定列序等待第一个确定失败，防止 Docker 完成顺序改变反馈内容。无需等所有交叉检查结束才启动修订。修订后重跑局部测试和四项原始检查，须至少修好一项、无原有通过项退化、局部测试全通过才能替换原候选。只有全部局部及交叉检查合格者才能进入终选。选中者还需通过回归和隔离的留出测试。终验结果不会反馈给生成器。

| A 组 | 修订提示 |
|---|---|
| L | M9 风格，上一版代码、失败输入和预期值 |
| O | L 加实际观测及错误标志 |
| G | O 加已通过的局部约束和最小修改提示 |

三组均提前验证，统一执行观测和回退逻辑。L 与 M9 仍有测试协议差异。Requests 记录 Content-Length 实际列表，空列表表示缺失。SymPy 记录距离平方，覆盖点、元组、混合维度和同维度输入。固定测试、参考对照与生成提示分离。每个候选至多 3 次功能尝试和 2 次额外格式重试，每次最多 768 输出 token，终选至多 40，每工作流总上限 15,400。

| B 组 | 释放验证 | 修订 | CPU 队列 | GPU 请求准入 |
|---|---|---|---|---|
| B | 提前 | 关 | FIFO | FIFO |
| C | 全部初始定稿 | G | FIFO | FIFO |
| F | 提前 | G | FIFO | FIFO |
| P | 提前 | G | 触发检查优先 | FIFO |
| Q | 提前 | G | FIFO | 修订优先 |
| J | 提前 | G | 触发检查优先 | 修订优先 |

默认同时释放 3 条工作流，计算资源共用 CPU 核 4–7 和单张 A100 的 4 个逻辑推理槽。每个工具占一个核。CPU 优先项为局部合格、有剩余修订额度的候选对应的第 0 列检查。此列是固定反馈次序的第一项，可能偏向当前任务。GPU 优先项为已经就绪的修订生成。调度只作用于工作流层的就绪队列，不中断已运行的任务，vLLM 内部保持 MARS 策略。等待超过 30 秒的可运行任务享有防饥饿保护。cpu_overrides 和 gpu_overrides 记录实际改变 FIFO 顺序的次数，均为零时需谨慎解释组间差异。

B 每批的工作流同时计时，按工作流索引分配不同随机种子，同一批的六个组共享相同任务和种子。A 的默认正式种子为 801–803，预实验 800。B 另加 10000 × (索引+1) 以区别于 A。每个阶段内轮换组序。计分截止线默认 A 30 秒、B 60 秒，硬超时为 180 秒乘以并发数。可用 --seed、--reps、--concurrency 2 到 6、--deadline、--b-deadline 修改。需在首次 quality 运行时就确定这些参数，后续相同批次保持不变。

## 3. 分析与恢复

- summary.json 中 collection_complete 表示采集完成。clean 还要求所有批次都有合格的初始候选格式、完整检查和监控。功能失败仍记录。若 clean 为 false，先查 attempts 及 test_errors。不要将未完整监测或无效记录纳入调度结论。
- arms.csv 汇总全量记录，by_case.csv 按任务分层，workflows.csv 记录每条延迟与成本，candidates.csv 记录修订触发证据、修复和退化列以及是否回退。trigger_fixed 是修复触发项，rescued 是修订后取得终选资格，repaired_success 是修订选中并通过两套终验。goodput 按截止前通过终验的任务总数除以各批墙钟时长之和计算。单位成功资源开销包含失败成本，零成功时留空。
- contrasts.csv 中差值按处理组减基线。B→F 衡量引入修订的代价，C→F 衡量提前验证。F、P、Q、J 的交互项在 interactions.csv 中按 (J−P)−(Q−F) 计算。只在 strict_time_pair 或 strict_time_block 为 True 时将耗时差解释为相同工作量下的调度差异。否则应同时检查初始候选、修订内容、成功率和成本。三个种子是探索性实验。
- 每次启动先自动检测 NVML 和 GPU UUID，空闲显存达到设定值及引擎最低余量后进行 CUDA 检查，加载前复核。默认轮询 5 秒，连续 2 次，启动期显存竞争最多重试 3 次。上述指令为 2 秒一次、一次达标即启动。--timeout 0 表示无限等待。无独占、预占显存、抢停他人进程或驱动修改。
- 每个批次写入后原子更新结果并打包。SSH 中断后先检查日志，确认进程已退出再重复同一命令并保留 --resume。已采集的功能失败不重跑。进程异常的批次保留失败记录并补跑。每个批次锁定代码提交、源码哈希、机器、镜像、计划和模型，改变这些条件请换 --batch。不要同时启动多个批次。
- 汇总包排除 private 下的原始模型提示、响应、补丁和异常堆栈。私有文件保留于服务器，分析时先传回 v1-summary.tar.gz 即可。
