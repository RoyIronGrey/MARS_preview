# 在共享 A100 上等待 M8-R v2.3 D 组启动

从 ABC 实验时的 MARS 目录执行。启动器不改动 MARS 版本校验，不向其他用户的进程发送信号，不创建占位显存。空闲显存与计算利用率是两项独立指标。只有显存作为启动条件，其他用户可以同时使用该卡。

## 取出独立脚本

ABC 数据会校验 Git 提交号，服务器应保留 e93ef5c。以下命令只获取仓库对象，提取启动器到 outputs，不切换工作树。已有本地拷贝时也可以将 wait_m8r_d.py 直接上传到同一位置。

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
conda activate mars-a100 &&
git -c http.version=HTTP/1.1 fetch origin setup/a100-baseline &&
git show FETCH_HEAD:experiments/scripts/wait_m8r_d.py > outputs/wait_m8r_d.py &&
python outputs/wait_m8r_d.py --check-only
```

检查模式校验 ABC、模型目录中的 SHA256SUMS 与全部分片，再查询一次显存。默认模型为 `/data_priv/yunzhen/models/qwen2.5-coder-7b-instruct`。脚本先尝试系统 nvidia-smi，再尝试当前用户已配置的 580.178.04 NVML 修复目录。检测到可用显存后自动调用原来的 mars_nvml.sh 做 CUDA 和 vLLM 检查。无需提前 source。请不要在等待期间更新工作树。

## 后台等待并运行

```bash
nohup python -u outputs/wait_m8r_d.py --min-free-gib 30 --interval 5 --samples 2 \
  >> outputs/wait-m8r-d.log 2>&1 < /dev/null &
echo "Launcher PID $!"
tail -f outputs/wait-m8r-d.log
```

同一实验目录有文件锁。Ctrl+C 退出 tail 后，后台任务仍在。前台调试时直接执行 `python -u outputs/wait_m8r_d.py`。默认等待不限时，`--timeout 21600` 会限制等待窗口至六小时，已开始的实验不被超时终止。

- 按 ABC 记录的 UUID 监测 A100，默认连续两次至少 30 GiB，启动前复测。实际门槛至少为总显存的 30% 加 2 GiB。连续次数可以调到 1。
- 只有 vLLM 启动后才实际申请显存。检测到启动阶段显存不足或显存分析受到干扰时，默认最多重试三次。已开始正式轨迹后不自动重启，避免掩盖实验错误。其他错误检查日志后修复，再运行原命令。程序带 --resume，已采集的失败样本也保留。
- 显存检查与分配之间有时间差，并发任务仍可能改变空闲量。成功启动不表示独享 GPU。NVML、预热、Docker 对照以及原有预算与 KV 检查均保留。
- D 组使用 B 的反馈和种子 801、802、803，固定 --gpu-fraction 0.30。结果查看 `outputs/m8r/v2-3/r1-d/summary.json` 和 `outputs/m8r/v2-3/contrasts.csv`。带回更新后的 `outputs/m8r/v2-3-summary.tar.gz`。
