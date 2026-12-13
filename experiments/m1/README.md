# M1 · CPU 核数对工具耗时的影响

在 MARS 仓库内独立运行，先校准单条命令的响应曲线。脚本不启动 Agent、模型服务或 GPU，避开原工具进程池的单核绑定。M1 的节时不能直接推导出工作流端到端收益。

## 服务器执行

使用 Linux、已配置的 `mars-a100` 环境、Git 和 C++17 编译器。只依赖 Python 标准库，优先使用 Conda 的 `x86_64-conda-linux-gnu-g++`，再尝试 `g++`。在仓库根目录执行。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
conda activate mars-a100 &&
git -c http.version=HTTP/1.1 pull --ff-only &&
python experiments/m1/run.py --mode smoke --output outputs/m1/smoke
```

先看 `14/14 scheduled trials passed`。试跑覆盖小型独立编译、小型竞争测试，各做一组预热、三档测量和一次复测。此时 `above noise and overhead: None` 正常。检查下列输出，`affinity` 应依次对应指定的核数，shared 应有两个干扰 PID。主负载的 `child_observations` 如持续为零，请检查 /proc 访问权限和任务时长，先排查再采集。

```bash
python - <<'PY'
import json
for line in open("outputs/m1/smoke/runs.jsonl"):
    r = json.loads(line)
    if r["phase"] == "measure":
        print(*(r.get(k) for k in ("scenario", "cores", "status", "affinity",
              "interference_pids", "child_observations", "wall_s", "cpu_s")))
PY
```

选择其他用户负载平稳的时段，依次执行。可选的 syntax 使用仓库真实源码做 Python 语法检查，按 16 组并行，只调用 compile()，不导入源码。它单独出表，不能代表 Agent 真实工具调用分布。

```bash
python experiments/m1/run.py --mode full --output outputs/m1/full
# 可选，等上一个任务结束后执行
python experiments/m1/run.py --mode syntax --output outputs/m1/syntax
```

首次执行指定新目录。中断或失败后用原参数追加 `--resume`。重启会重新预热待运行场景，按整个区组重跑缺失或失败的记录。已通过的区组保留，所有尝试写入 `runs.jsonl`。主机、提交、脚本、编译器、参数等变化时应使用新目录。运行时每次试验完成会打印一行，单次工作进程超时默认 300 秒。手动汇总可以查看中途进展，未完成时返回非零状态。

```bash
python experiments/m1/run.py --mode full --output outputs/m1/full --resume
python experiments/m1/analyze.py outputs/m1/full
```

## 协议与可调参数

- 默认 `--control 0-3 --tool 4-7`。工具依次允许 CPU 4、4–5、4–7，编译或分片并行度同步为 1、2、4。启动时检查可用 CPU、物理核和超线程同胞。更换时指定四个工具核，推荐同一 NUMA 节点。亲和性只约束本实验进程，无法排除其他用户。solo 不添加干扰，shared 额外启动两个单线程计算进程，在同一四核池中预热后运行至任务结束。
- 可选 `--cgroup /path/to/delegated-parent` 要求已有授权并在父组启用 cgroup v2 的 CPU 控制器。仅在新建的子组中设置 cpu.max，结束后回收子组。默认不使用，不需要 sudo。
- build 为 16、64、256 个计算单元加统一入口，每次重新编译并链接，固定 `-O2 -fno-lto`，不复用产物，禁用 ccache。test 为同一数值内核的 8、32、128 个独立分片，每片默认 1600 万步。每次计算都按独立参考算法核对输出。若修改 `--steps`，应在所有正式区组保持相同。源码种子固定，顺序种子只用于试验顺序。
- `plan.csv` 保留原始 M1 的 60 个区组、180 条记录。full 共 384 次，额外包括 60 次同档复测、90 次对照（空操作、轻量文件读写和单线程计算）和 54 次预热。syntax 另有 82 次。可用 `--mode full --plan-only` 查看数量。
- `wall_s` 计入命令分发与运行，编译包括链接。创建输入目录、干扰预热及事后正确性校验不计入。`setup_s` 包括可选的子组设置、派生和绑核等启动开销。`total_s = setup_s + wall_s`。`cpu_s` 为被测进程及已回收后代的用户与系统 CPU 核秒，不含干扰进程和采样器。
- 约每 10 毫秒抽查进程树亲和性和 RSS，抽查到越界即失败。采样覆盖校验阶段，可能漏掉短进程或重复计入共享页，缺少 RSS 数据时留空。若已启用内存控制器，还会读取可用的 memory.peak。`ambient` 中的负载和系统压力是共享主机背景信息。

## 结果与回传

`profile.json` 和 `inputs.json` 保存环境、输入和脚本摘要。`schedule.csv` 为实际计划，`results.csv` 列出各区组最近一次记录，含失败原因和文件位置。`levels.csv` 汇总成功样本中位数及最新尝试失败率，`response.svg` 分面绘出耗时与核秒，每幅图单独定标。

`paired.csv` 只使用三档都成功且摘要一致的区组。`effects.csv` 先做组内差，再报告中位数。节时取低核数耗时减高核数耗时，额外核秒的方向相反。每个场景按重复编号轮换复测 1、2、4、1、2 核，合并 5 次绝对差取最近秩 P95（即最大值）。同一竞争条件下有 15 次空操作。两类数据齐全且 5 个区组完整时，`above_noise_and_noop` 表示总节时中位数是否同时超过这两个 P95。它是初筛条件，需结合 `positive_pairs`、失败和负对照判断稳定性。不要根据 M2 结果反选样本。

正式实验应显示 `384/384`。只需回传汇总包，无需复制 trials 下的编译产物。

```bash
tar -czf outputs/m1-full-summary.tar.gz -C outputs/m1/full \
    profile.json inputs.json schedule.csv runs.jsonl results.csv \
    levels.csv paired.csv effects.csv response.svg
```

本地逻辑测试可用 `python -m unittest discover -s experiments/m1 -v`。实际 Linux 绑核和竞争需在目标服务器上用 smoke 验收。
