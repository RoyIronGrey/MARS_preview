# M8 连续多波调度与 M8-R 真实软件修复工作流

**Requests-1142 反馈与重复修复对照实验请阅读 [M8-R v2.3 操作说明](M8R_V23.md)**。使用 `--quality v2.3` 运行 A/B/C，另可选择 D 做模型对照。结果写入 `outputs/m8r/v2-3`。

[M8-R v2.2 操作说明](M8R_V22.md) 介绍局部反馈、四类独立交叉检查和最终回归。使用 `--quality v2.2` 写入 `outputs/m8r/v2-2`。

旧版协议参见 [M8-R v2 操作说明](M8R_V2.md)。带上 `--quality v2` 可启用独立输出、三组对照和固定离线测试。本文第 4 节未带该参数的命令仍运行 v1。不同代码版本的实验目录不能直接续跑。

本目录是单卡第一版实验实现。所有命令均从 MARS 仓库根目录执行。初次运行先用默认配置。运行需要 Python 3.12、已编译的本仓库 vLLM、现有本地 Qwen2.5-7B-Instruct 和可用的 A100。M8-R 另需已有授权的 Docker 环境。

## 1　每个 SSH 或 tmux 窗格

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
git -c http.version=HTTP/1.1 pull --ff-only &&
source experiments/scripts/mars_nvml.sh &&
python experiments/m8/test_m8.py -v
```

先确认 MARS NVML READY、GPU 使用时段和磁盘余量。CPU 0–3 用于引擎，工具从 4 起连续占用指定数量的逻辑核，检查物理核不重复。共享机器上的绑核无法保证独占。每个新 SSH 窗口重新 source。默认模型路径为 /data_priv/yunzhen/models/qwen2.5-7b-instruct，可通过 --model 更改。

```bash
python experiments/m8/native8.py
python experiments/m8/run_m8.py --stage pilot --plan-only
python experiments/m8/run_m8.py --stage pilot --resume
cat outputs/m8/v1/pilot/summary.json
```

native8 单独调用现有原生 MARS 文件工作流，核实 mars_admit、request_done、tool_end 和功能检查，结果在 outputs/a100-workflow-smoke 下。受控 DAG 和多候选任务使用同一仓库的 mars 引擎策略、外部队列与不同任务接口。原生冒烟测试只作功能对照，禁止用它的耗时作为提速分母。

## 2　M8

pilot 有 3 条轨迹，每条 4 波。先检查 accepted=3、passed=true、监控和到达偏差。以下是首轮筛查矩阵。

```bash
python experiments/m8/run_m8.py --stage train --patterns fixed random burst --reps 2 --resume &&
python experiments/m8/run_m8.py --stage a --patterns fixed random burst --reps 3 --resume &&
python experiments/m8/run_m8.py --stage c --source a --reps 10 --resume
cat outputs/m8/v1/a/paired.csv
cat outputs/m8/v1/c/overhead.csv
```

- train 共 24 条，独立种子在四个固定动作中按前台平均响应时间挑选对照。a 共 81 条，含四个固定动作、间隔规则 gap、仅分核 cpu、仅准入 gpu、确定性 look 和风险感知 risk。按相同到达轨迹配对，策略运行顺序随机交错。默认使用相同工作流族的新样本，不宣称跨族泛化。
- 每波释放 A 编译与 C 测试汇合、B 真实 vLLM 源码语法检查、N 新请求和 slots−1 个背景请求。B 首轮生成后按预置随机分支决定是否增加测试与生成。使用 M1、M2 工具进行真实 CPU 计算，GPU 为固定长度受控 token 请求。四种动作把额外核交给 A 或 B，N 立即或延迟 2.7 秒。两核时显式排队，多余核可跨波复用。按工具释放，包含进程启动、校验和清理时间。
- 默认 4 个工具核、4 个真实引擎并发名额、平均 7 秒间隔。支持 --cpu 2/4/8、--slots 2/4/8、--waves 4/8/16、--gap 及 --seed。更换矩阵请使用新 --root，并保持 train 和 a 的预算一致。示例为 `python experiments/m8/run_m8.py --stage pilot --cpu 8 --slots 4 --waves 8 --patterns burst --root outputs/m8/p8 --resume`。
- 每波到达时，前瞻器依据已观测的间隔、已完成分支、CPU 与 GPU 队列和滚动服务倍率，预测有限波次的资源释放。第一波使用 --prior-gap，后续预测不读取真实未来。服务先验来自历史量级，采用简化的独立槽位和固定后续动作近似。risk 对时长与分支采样，以平均成本加 0.25 倍样本最大值评分。--depth 1/2/4、--actions 2/4、--samples 可调。完成事件重新派发队列，已确定的分核与延迟不反复改写。此版未实现可抢占调度、模拟前缀复用、自动剪枝或独立物理干扰注入。
- c 使用已保存的 risk 状态离线测试 18 种深度、动作数和采样数，报告 P50/P95/P99，另看 a 中实际在线开销。可用 --source pilot 在试跑后先测。--resume 会重新生成 c 的派生表。

B 阶段固定外生输入，只改变预测器信息。每种误差组合重跑真实负载，默认四种误差乘三个策略，共 12 条。以下两种规模选一种。

```bash
python experiments/m8/run_m8.py --stage b --resume
# 或者单独运行扩展组
python experiments/m8/run_m8.py --stage b --root outputs/m8/stress --patterns random burst \
  --errors zero gap-4 gap-2 gap-1 gap-0.5 gap+0.5 gap+1 gap+2 gap+4 jitter cpu0.6 cpu1.4 gpu0.6 gpu1.4 branch0.1 branch0.9 no_branch fixed combined --resume
```

zero 保留在线估计误差，只表示不另加扰动。gpu 为预测 GPU 服务时长倍率，覆盖输出长度估计误差的代理。fallback 在采样胜率不足 75% 时回退到 A_now。关注最坏退化、N 的尾延迟和切换次数。不同批次需自行增加重复和新种子，首轮结果只做筛查。

## 3　M8-R 的数据和沙箱

使用 [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) 真实问题，参照 [CodeMonkeys](https://github.com/ScalingIntelligence/codemonkeys) 做单文件、默认四候选、最多两轮的缩小实验。使用参考修改的文件名和旧代码行号作定位提示，模型只看到问题和原始源码片段。没有提供参考补丁内容。属于已知定位条件下的调度实验，不能用来报告原版系统的解决率。

```bash
docker version
df -h . /tmp
docker system df
python experiments/m8/sandbox8.py prepare --limit 12
python experiments/m8/sandbox8.py probe --limit 1 --pull
```

prepare 读取公开数据的 test 切分，按仓库轮转和 ID 选择，保存 outputs/m8r/issues.json。可用 --jsonl 指向本地 test 切分，或直接上传同路径清单。已有清单会复用。仅 probe --pull 下载镜像，先检查单个即可。probe 检查镜像、预置 /testbed、Python、文件、CPU 亲和性和独立副本。出现 Docker 不可用、镜像下载失败或环境不兼容时保留错误，先停止 R 线，M8 可独立执行。

**沙箱边界**　只在获准执行不可信代码的隔离 Docker 节点上运行 R 线。容器禁网、无宿主挂载、只读根目录、非 root、移除 capabilities、限制 CPU、内存、进程数与运行时间。每个测试建立独立临时仓库副本。普通容器仍与宿主共享内核。不要在宿主直接执行生成脚本。评估需区分容器/副本启动与测试本身，结果记录 test_s、setup_s，队列占用包含 Docker 启停。

## 4　M8-R 的阶段

```bash
python experiments/m8/run_m8.py --stage r1 --resume
cat outputs/m8r/v1/r1/summary.json
cat outputs/m8r/v1/r1/results.csv
# 单问题流程通过后再运行
python experiments/m8/run_m8.py --stage r2 --resume
cat outputs/m8r/v1/r2/paired.csv
python experiments/m8/run_m8.py --stage r3 --resume
```

1. r1 逐个 Issue 做 S 策略采集。真实模型生成补丁和带 assert 的脚本，在临时副本执行，失败可反馈给下一轮。每个候选定稿后在未修改版本验证测试是否能触发断言失败。交叉验证后按有效测试票数筛前三，再由 GPU 选择，输出无效时保留回退标志。单个完整四候选矩阵有 16 项。valid、useful_tests、checks、verified_vote、timeouts 分别表示可解析候选数、基线断言失败的脚本数、实际交叉验证次数、获有效票的终选数量与超时数。
2. r2 读取同一根目录 r1 的私有记录，固定每轮提示、候选、反馈路径和生成长度，实际执行模型计算与容器测试。模型生成文本采用已冻结版本。跨策略结果或工作量不一致的区组不会进入配对表。保留不完整 Issue 作诊断。此阶段测量受控重放。
3. r3 真实在线生成和反馈，按策略分组报告结果。生成轨迹发生变化时不能直接归因为调度，严格配对表可能为空。不得只汇报能配对的样本。
4. S 等待所有候选，E 定稿后就绪即执行，C 优先交互测试，G 优先终选推理，I 合并 C 与 G，K 使用按工作阶段估计的剩余路径优先级，J 根据已定稿数量、剩余验证数量、另一资源繁忙度和排队时间联合打分。J 是首版启发式策略。比较 S→E、I→J、K→J，分别观察流程调整和策略增量。
5. 没有完整候选、无有效票、测试超时或工作不匹配会将区组列入 excluded，批次返回非零。已成功执行的低质量轨迹不会被 --resume 选择性重跑。先检查 private 下候选与测试日志。若普遍无法产生有效测试，应调整模型或提示并在新批次完整重测。真实测试返回失败是模型反馈的一部分。

单问题检查后，可在容量允许时扩展到 12 个问题，跨 4 个仓库。首轮建议两个问题同时提交，观察多租户竞争。以下每种并发规模使用独立输出目录。

```bash
python experiments/m8/sandbox8.py probe --limit 12 --pull
python experiments/m8/run_m8.py --stage r1 --limit 12 --root outputs/m8r/n2 --resume
python experiments/m8/run_m8.py --stage r2 --limit 12 --concurrent 2 --reps 2 --root outputs/m8r/n2 --resume
python experiments/m8/run_m8.py --stage r3 --limit 12 --concurrent 2 --root outputs/m8r/n2 --resume
```

导出第一个重复的终选补丁供独立官方评测。生成脚本投票并不保证 Issue 被解决。可选的 CP-SAT 离线求解只在已安装 ortools 的独立 Python 环境运行，读取 r2 实测服务时间、单核和单槽容量、真实逻辑依赖，移除阶段屏障，最小化完成时间和。GPU 批处理可能改变时长，离线最优值只适用于该固定时长模型。status、lower_s、feasible_s 分开保存。运行后另收集 oracle-E.csv。

```bash
python experiments/m8/offline8.py export --stage r1 --policy S
python experiments/m8/offline8.py oracle --stage r2 --policy E --seconds 30
```

## 5　记录与恢复

- 用 --plan-only 检查规模。中断后使用原命令加 --resume ，按已落盘成功轨迹跳过。每个尝试单独原子落盘。进程被强制终止时当前未落盘的一条会重跑。默认单条超时 3600 秒，单个生成测试 45 秒。修改模型、提交、CPU、引擎、题目或代码后换 --root。
- summary.json 的 accepted 为执行成功次数，passed 还要求没有排除区组。results.csv 保存完整区组原始指标，attempts 保存所有落盘尝试。paired.csv 按独立到达轨迹或问题组合聚类，重复取均值，再做 1000 次配对自助抽样。单区组不提供区间。正数表示节省，nvml 视图仅包含监控完整区组。监控记录同一 UUID 的利用率、功耗、时钟、显存、CPU 负载与采样开销。约每秒一次，空闲快照无法保证独占。
- 每阶段结束自动生成同级的 v1-summary.tar.gz，包含计划、环境、时间线、决策、监控、统计和失败记录。R 线 private 下的提示、源码、生成内容和测试输出默认不进包。请在服务器保留 private 用于重放。若只拷贝归档，可以分析统计，无法从归档恢复 r2。
