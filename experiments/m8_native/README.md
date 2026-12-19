# M8-R-Native　无容器的代码审查调度实验

独立入口，不改变原 M8 和基于 Docker 的 SWE-bench 修复任务。只对当前仓库的 16 个 vLLM Python 模块做只读检查。工具是固定的 Python 隔离子进程，执行 AST 解析、内存编译检查、依赖和函数统计，不导入或运行被扫描的源码。生成文本只用于后续推理。无需 sudo、Docker、外部数据或新增系统服务。

## 运行

在 MARS 根目录下执行。若正在续跑旧版 M8，请先完成该批次，旧实验会核对 Git 提交。

```bash
git -c http.version=HTTP/1.1 pull --ff-only &&
source experiments/scripts/mars_nvml.sh &&
python experiments/m8_native/test_review.py -v &&
python experiments/m8_native/run_review.py --stage check &&
python experiments/m8_native/run_review.py --stage pilot --resume
cat outputs/m8r-native/v1/pilot/summary.json
cat outputs/m8r-native/v1/pilot/results.csv
```

check 只做源码检查，可以在没有 GPU 的机器上单独执行。pilot 运行两条计分轨迹，默认两组审查并发、4 个 CPU 工具核、4 个 GPU 槽位。观察 passed、monitor_ok、early_reviews、mean_s 和 GPU/CPU 等待。正常情况下 S 的 early_reviews 为 0，E 是否大于 0 取决于实测。通过后运行完整的受控对照。

```bash
python experiments/m8_native/run_review.py --stage compare --reps 3 --resume
cat outputs/m8r-native/v1/compare/paired.csv
```

同一阶段按原参数加 --resume，跳过已成功落盘的轨迹。修改预算、模型、Git 提交等请换 --root。--cpu 和 --slots 各支持 2、4、8，--concurrent 支持 1 或 2。加 --plan-only 查看运行矩阵。每阶段自动生成 outputs/m8r-native/v1-summary.tar.gz。私有提示与模型回答在阶段的 private 目录，保留在服务器用于断点续跑，不随摘要包导出。

## 证据边界

每个根请求先生成审查清单，再对四个真实模块分别做单核静态检查、由模型基于检查结果生成审查笔记，最后汇总。每个组合先用 E 采集一次，不计入成绩。随后所有策略按相同提示和输出 token 数实际执行推理，后续提示沿用采集文本，固定反馈内容。工具每轮重新运行，独立校验源码、结果、亲和性、提示及 token 数量。没有运行模型生成的测试、补丁或 shell 命令。

S 等所有分支扫描完成再开始模块推理，E 为就绪即执行。C 让文件数较多的模块先扫描，G 优先已汇合的最终请求，I 同时应用 C 与 G。K 按阶段和文件数估计剩余路径。J 按剩余分支、同一根的 GPU 积压及 GPU 占用给两个队列打分。各策略均复用 MARS 仓库的 GPU 引擎。先区分 S 到 E 的流水线收益，再比较 I、K 和 J。每个模块使用一核，改变的是模块派发次序，不测单个工具增核加速。

mean_s 是从批次同时到达到最终汇总完成的平均根延迟。early_reviews 是最后一个扫描结束前实际获 GPU 调度的模块审查数。cpu_s 为子进程计算时间，reserved_core_s 含启动和调度开销。配对表按模块组合聚类，默认正式阶段有两个独立组合，重复三次仍然只有两个组合。正值代表降幅，区间仅作探索。任务结构是人为设定的，不能用本实验推断生产收益、真实 Issue 修复成功率或原生 MARS 端到端加速。
