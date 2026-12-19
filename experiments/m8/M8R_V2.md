# M8-R v2 · Requests-1142 工作流校验

本轮只适配 `psf__requests-1142` 的指定基线，使用已缓存的 SWE-bench 镜像。默认四候选、两轮、四个工具核和四个推理槽。选项 `--quality v2` 启用本流程。输出目录为 `outputs/m8r/v2`。原版 M8、M8-R v1 与 M8-R Native 均有各自入口。代码和目录的指纹有变化时请保留旧数据并使用新目录。

## 1　先单独验证容器

**已在 53bd8d1 上做过 R1 的用户**请保留原先的 v2 目录。更新解析器后，本文所有正式阶段均追加 `--root outputs/m8r/v2-1`。首轮复测建议保持原有配置，四个候选、两轮、seed 801。新版接受单个 Python 围栏内的函数体（测试变体固定为 plain），以及在 JSON 的 body 内包含精确目标函数声明的情况。所有形式都要经过同样的语法和回归检查。模型实际进入反馈后，下一轮提示及工作量会变化，不能拿旧失败轨迹与新轨迹计算调度加速比。

在服务器 MARS 根目录运行。沿用原有 `outputs/m8r/issues.json`，无需下载其他镜像。检查不加载推理引擎、不需要 NVML，也不创建计时批次。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
git -c http.version=HTTP/1.1 pull --ff-only &&
conda activate mars-a100 &&
python experiments/m8/test_quality8.py -v &&
python experiments/m8/run_m8.py --stage r1 --quality v2 --check-only
```

看到 `M8-R v2 controls passed` 即通过。打印的是各对照**预期失败的检查名**。

| 对照 | 默认四候选的预期结果 |
|---|---|
| base | 8 个无请求体 GET/HEAD 变体及 get_explicit 失败，其他回归检查通过 |
| reference | 失败列表为空 |
| delete_all | post_empty、post_bytes、put_bytes、get_explicit、get_bytes、file_body 失败 |

基线见 [Requests 源码](https://github.com/psf/requests/blob/22623bd8c265b78b161542663ee980738441c307/requests/models.py)，参考修改见 [PR #1142](https://github.com/psf/requests/pull/1142/files)。每个正式阶段在计时前重新检查三组结果。不一致时停止，不把对照补丁送给模型或加入候选。受控测试在原有隔离容器内调用 Request.prepare()，不发送请求。显式传 data=None 在这个版本会转换为空列表，故无请求体场景省略 data。文件场景直接调用目标方法验证长度与指针复位。

## 2　R1 真实采集

待 A100 资源可用后，在同一目录执行。每次重新 SSH 登录都重新加载 NVML 会话。

```bash
source experiments/scripts/mars_nvml.sh &&
python experiments/m8/run_m8.py --stage r1 --quality v2 --resume
cat outputs/m8r/v2/r1/summary.json
cat outputs/m8r/v2/r1/quality.csv
cat outputs/m8r/v2/r1/results.csv
```

- 生成只接受 JSON 中的 body 和 test。body 是目标方法的完整函数体，静态限制语法和可访问名称。test 在 plain、query 之间选择。偶数候选的测试列为 GET，奇数为 HEAD。模型不能提供测试脚本。静态检查不替代容器隔离，生成补丁仅在授权的沙箱中执行。
- 每轮反馈覆盖整套测试，失败时返回失败检查名和上轮方法体。每个最终候选在原版上复核对应测试列的精确失败集合。异常退出、任意 AssertionError、缺失结果标记都不能通过复核。
- 每列包含一项复现测试和公共回归检查。正式矩阵保留所有候选的交叉验证。只有最近一次有效补丁的反馈通过且全部列票数拿满的候选才参与终选。相同 AST 在终选选项中保留一份。零票和部分通过均允许留档，不强选答案。
- `summary.json` 的 passed 为批次验收结果。accepted 只代表执行完成。`quality.csv` 中 valid 是解析成功的候选数，unique_patches 按 AST 去重，useful_tests 统计基线复核合格列，distinguishing_tests 统计同时有通过和功能失败的合格列，qualified_candidates 是所有检查通过的候选数。AST 不同仍可能行为相同。四列也可能只覆盖两类近似的请求行为。
- 默认 R1 验收需 valid=4、useful_tests=4、checks=16、qualified_candidates 至少为 1，且无超时或结果协议错误。全部候选都通过时 distinguishing_tests 可以为 0。这种情况适合确认执行通路，不能用于证明存在候选筛选收益。通过本地用例也不能代替 SWE-bench 官方评测。
- 如果未通过，保留 `outputs/m8r/v2-summary.tar.gz` 和服务器上的 private 目录。归档包含失败检查名、时间线和决策，排除 private。中断可加 --resume，已完成但质量未通过的轨迹不会重抽。独立复测可指定 `--seed 802 --root outputs/m8r/v2-seed802`，保留各次尝试。
- 自定义目录 v2-1 对应的归档为 `outputs/m8r/v2-1-summary.tar.gz`。新增的 `r1/parsing.csv` 逐轮记录解析状态和格式或拒绝原因，不导出模型正文。no_valid_patch 表示没有候选进入验证，zero_votes 表示有候选但没有合格票。

## 3　R2 和 R3

仅在本轮 R1 通过后进入下列步骤。使用自定义根目录时后续阶段传入相同的 --root 和候选配置。

```bash
python experiments/m8/run_m8.py --stage r2 --quality v2 --resume &&
cat outputs/m8r/v2/r2/paired.csv
# 另做在线生成对照
python experiments/m8/run_m8.py --stage r3 --quality v2 --resume
```

R2 冻结 R1 的提示、解码长度、候选和反馈路径，重新执行模型计算和沙箱验证。任何测试状态、失败检查集合或最终补丁变化都会导致排除。R3 重新生成，只在工作量与结果匹配时比较策略。v1 与 v2 的生成和测试工作量有差异，避免跨版本推算加速比。单问题仅作通路检查。扩展到其他问题时需要单独提供经过验证的测试和回归对照。
