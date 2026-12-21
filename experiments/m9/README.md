# M9　提前交叉验证能否给修复留出时间

在 psf__requests-1142 上重新采集四组配对轨迹。此前 M8-R D 的约 9 秒窗口来自离线推演。M9 只在实际运行后报告发现时间、修复质量和慢分支延迟。

| 组 | 原始 4×4 交叉检查释放时机 | 根据交叉失败修复 |
|---|---|---|
| A | 所有候选定稿后 | 否 |
| B | 行和列对应的候选都定稿后 | 否 |
| C | 所有候选定稿后 | 是 |
| D | 行和列对应的候选都定稿后 | 是 |

## 服务器操作

沿用原服务器 MARS、mars-a100、已编译的 vLLM、Docker 镜像、outputs/m8r/issues.json 和本地 Qwen2.5-Coder-7B-Instruct（含 SHA256SUMS）。从原 outputs/m8r/v2-3/profile-d.json 读取同一张 A100 的 UUID。无需重新运行 M8。M9 使用新目录。更新代码会改变 HEAD，以后若要续跑旧 M8-R 还需恢复其锁定版本。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
git -c http.version=HTTP/1.1 pull --ff-only &&
conda activate mars-a100 &&
python experiments/m9/test_m9.py -v &&
python experiments/m9/run_m9.py --plan-only
```

可选的 `python experiments/m9/run_m9.py --check-only` 核对模型校验值、Docker 四套对照和一次 NVML 读数，不加载模型。正常启动时也执行这些检查。

```bash
nohup python -u experiments/m9/run_m9.py --stage all --resume \
  --min-free-gib 30 --interval 2 --samples 1 \
  >> outputs/m9-v1.log 2>&1 < /dev/null &
echo "Launcher PID $!"
tail -f outputs/m9-v1.log
```

- 自动处理 NVML。上述命令每 2 秒检查一次，首次满足 30 GiB 后执行 CUDA 与 vLLM 探测，启动前复查，并在引擎创建前复查。默认不指定参数时每 5 秒采样，连过两次。无占位显存、无独占和强制抢占。启动阶段内存竞争默认重试 3 次。等待上限由 --timeout 指定秒数，默认无限。实验中异常会留下失败记录并退出。
- --stage all 在同一引擎中依次跑 pilot（800，四条）和 main（801–803，每种子四条）。每个种子轮换组序。预实验要求 4 条完整、有效、监控正常且各有 16 项原始检查，允许 0 份正确补丁。也可以先 --stage pilot，再 --stage main --resume。默认 --batch v1 --seed 801 --reps 3 --deadline 30。每次用相同参数续跑，同一批次不要并发启动。
- 输出每条轨迹后自动汇总。--resume 跳过采集完成的记录，包含功能失败。未完成记录从该条重跑。若预实验已完整但未达到运行要求，检查错误后用新的 --batch v2 复测，保留原始数据。改变预算、代码或种子计划同样使用新批次。批次名决定目录与归档名。

## 预算与验收

单张 A100，显存比例 0.30，四个 vLLM 逻辑槽，工具核 4–7。每个候选至多 3 次可解析的功能尝试与共用的 2 次额外格式重试，每次最多 768 个输出 token，终选至多 40 个。四组共享 15,400 输出 token 的理论上限，按实际消耗分别报告输入与输出。30 秒为成功计分截止线，超时仍采集到完成，用于评估分支延迟。每条 180 秒硬超时会终止运行。计时包含终选和终验，不含准备与预热。

沿用 M8-R v2.3 D 的初始提示、局部反馈、温度与分支采样种子。局部通过后结束初始生成。对局部通过且交叉功能失败的候选，C/D 在还剩功能轮次时最多追加一次功能尝试。为使反馈不受容器完成顺序左右，按原套件列序 0–3 等待首个确定失败，其余检查继续。第 0 列是带字节 GET，这一点可能有利于当前题，应在其他题和列序上复核。最早发现时刻和实际修复启动时刻分开记录。提示只提供该项输入、预期和上轮代码，不注入参考解、终验或留出输入。

每次有效修改都重新运行局部测试、四项原列检查。若候选改了测试变体，再重验原版对照并刷新整个受影响列。原变体仍作约束。仅局部和原、新列均通过的补丁可进入终选。按 AST 去重后最多选三份，终选无效编号时选第一份。选中补丁在两个独立容器中分别执行原 18 项回归和 6 项全新留出检查，必须全部通过。未通过不改选。留出样例仍来自同一道题，不能代表官方 SWE-bench 解决率。

## 结果

```bash
d=outputs/m9/v1
cat "$d/pilot/summary.json"
cat "$d/main/summary.json"
cat "$d/main/arms.csv"
cat "$d/main/contrasts.csv"
cat "$d/main/interactions.csv"
ls -lh outputs/m9/v1-summary.tar.gz
```

- summary.json 的 collection_complete 表示计划采集完毕。successes 为通过全部验收次数，within_budget 为截止线内通过次数。统计失败成本，零成功时单位成本留空。arms.csv 的 qualified_rescue_rate 分母为局部通过后被交叉淘汰的候选，分子为修改后取得终选资格的候选。repaired_success 才表示修改后被选中且最终验收通过的轨迹。
- results.csv 中 first_failure_s 是局部合格者的首次交叉功能失败，rejection_lead_s 是最后初始定稿时间减去最后一个被淘汰候选首次失败的时间。没有失败则留空。first_repair_s 指实际开始生成修订的时刻，repairs_before_freeze 统计在最后初始定稿前已完成修订、局部测试和必要原版校验的候选数。重验交叉测试另计。
- contrasts.csv 给出同种子的处理组减基线组差值，含四个候选各自的初始定稿延迟变化。B−A 与 D−C 反映两种反馈配置下的调度影响。strict_time_pair 要求监控完整、记录有效、初末方法和实际任务签名匹配。工作量发生变化时应同时解释质量与成本，避免声称纯调度加速。interactions.csv 的交互项为 (D−C)−(B−A)，耗时负值表示允许修复时提前验证带来了更大的时间缩短。
- candidates.csv、attempts/*.json 含分支轨迹、资源时间、校验结果与 NVML 样本。归档排除 private 下的原始提示、回复和补丁。保留服务器私有文件，带回 outputs/m9/v1-summary.tar.gz 即可。
