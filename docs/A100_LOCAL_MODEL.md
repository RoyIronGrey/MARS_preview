# 复用 EB-RAG 的本地生成模型

记录日期：2026-12-13。服务器已完成 Qwen2.5-7B 的实际权重加载和单请求生成。当前阶段转向多轮 GPU/工具工作流验证，无需重复编译或单请求测试。

## 服务器实测结果：通过

依据用户提供的终端日志及 `outputs/a100-local-model-smoke.json`；执行源码为 `dd6e1c8ac65617593f1ba334f86811d9373d3fea`。

| 项目 | 实际结果 |
| --- | --- |
| 文件检查、模型初始化、推理 | `metadata_check_ok`、`model_loaded`、`inference_ok` 均为 `true` |
| 可见设备 | GPU 0，NVIDIA A100 80GB PCIe，计算能力 8.0；TP=1 |
| 模型 | `/data_priv/yunzhen/models/qwen2.5-7b-instruct`，4 个权重分片，共 14.185 GiB |
| 类型与量化 | `Qwen2ForCausalLM`，`quantization_config: null` |
| 权重与运行精度 | checkpoint 为 BF16，本次显式使用 FP16；日志中的转换提示符合该设置 |
| 实际回答 | `我是来自阿里云的AI助手Qwen。` |
| 输出与终止 | 11 token，`finish_reason: stop` |
| 权重加载 | 日志报告约 14.25 GiB，加载权重耗时 146.25 秒 |
| KV 缓存 | 日志报告可用约 9.36 GiB，容量为 175,328 token |
| 启动前可用显存 | 35.828 / 79.25 GiB；本次预算为总显存的 30% |

NVML 警告仍然存在，但此次 CUDA runtime 发现、权重加载和实际生成均成功。缺少 FlashInfer 时使用 PyTorch 采样；eager 模式关闭 CUDA graph，相关提示与测试配置一致。请求完成后的 signal 15 日志表示 EngineCore 进入退出流程；NCCL 的 `destroy_process_group()` 提示是清理阶段警告，不改变此次生成已成功的结论，但不能仅凭该日志声称所有资源已经释放。

这次只运行了 FCFS 单请求，`max_num_seqs=1`。日志的 `171.22x` 是由 KV 容量推算的数值，不是实测并发数或吞吐。146 秒是冷启动加载时间，不能作为单请求推理延迟。后续 FCFS/MARS 的 1/2/4 工作流均已通过，见 [多轮记录](A100_WORKFLOW_SMOKE.md)；资源压力、原生 Agent 前端和正式性能比较仍待验证。

## 从已有项目找到的路径

本机 `eb-rag/eb-rag-aiot/experiments/motivation_profiling/config.yaml:57` 和 `config.main_eval.yaml:56` 均记录：

```yaml
reader_model: /data_priv/yunzhen/models/qwen2.5-7b-instruct
reader_dtype: float16
reader_backend: vllm
```

同目录的 `scripts/serve_reader_vllm.sh` 也从 `reader_model` 读取路径，并开启 Hugging Face 离线模式。它会激活旧 `eb-rag-vllm` 环境，默认量化设置还是 `awq_marlin`；其他旧文档也保留了 AWQ 描述。当前配置注释则为 FP16 非量化。因此只复用模型路径，实际量化信息从 checkpoint 的 `config.json` 读取，不直接复用旧启动脚本或安装旧 vLLM。

检索模型 `Qwen/Qwen3-Embedding-0.6B` 用于向量编码；首次文本生成测试使用 reader。EB-RAG 的旧配置还确认了该服务器 A100/V100 的 GPU 0/1 分配，与本次实际报告一致。

该模型目录已由服务器脚本检查，并通过实际加载和生成；本机未直接访问服务器文件系统。EB-RAG 源码和环境未修改，也未将其实验数据复制到 MARS。

## 一次本地请求

在服务器 MARS 根目录执行：

```bash
cd /home/yunzhen/complexity_analysis/Agent_Scheduling/MARS &&
conda activate mars-a100 &&
git -c http.version=HTTP/1.1 pull --ff-only &&
CUDA_VISIBLE_DEVICES=0 python experiments/scripts/smoke_local_model.py \
  --model /data_priv/yunzhen/models/qwen2.5-7b-instruct --run
```

脚本会先检查模型目录、config/tokenizer 文件、权重分片索引与文件是否齐全，并拒绝零字节权重和 LFS 指针。文件存在检查不能替代实际加载验证。若只想查看这些信息，去掉 `--run` 即可；该模式不导入 Torch/vLLM、不初始化 GPU。

运行模式固定检查只暴露一张 A100，随后使用本仓库的 editable vLLM、TP=1、FP16、FCFS、1024 上下文、单个请求、最多生成 32 token，关闭 CUDA graph 与前缀缓存。初始显存预算为 30%（A100 报告约 79.25 GiB，总预算约 23.78 GiB），实际峰值仍需运行测量。启动前读取 CUDA runtime 的剩余显存；不足预算时停止，不加载模型或终止其他任务。

Hugging Face/Transformers 离线模式只作用于本次进程；不下载权重、不安装依赖、不启动 HTTP 服务，不影响已有 EB-RAG 服务端口或环境。实际 quantization 由 vLLM 读取本地 checkpoint 配置决定，不强制 AWQ。

结果写入 `outputs/a100-local-model-smoke.json`，每次覆盖这份功能检查报告。检查重点：

- `metadata_check_ok: true`：本地文件布局检查通过。
- `model_loaded: true`：引擎初始化完成。
- `inference_ok: true`、非空 `generated_text` 和 `output_tokens`：一个实际生成请求完成，CUDA 已同步。

失败时也保存 `error`；保留终端的引擎日志与该 JSON。这里只验证功能，不以单条回答判断模型质量，也不报告调度加速或论文性能复现。通过后再接入 Agent 前端和 FCFS/MARS 工作流基线。

本机共 33 项检查通过，其中 10 项覆盖模型文件布局、LFS/缺失/空权重拒绝、量化字段保留、A100/V100 选择及启动显存不足时停止的逻辑；其余覆盖已有构建及平台适配。真实权重加载和推理由用户在服务器执行并提供上述成功结果。

## 下一步：少量多轮工作流

服务器已返回下述检查结果：前 5 项有 7 个缺失路径；CPU 为 40 物理核/80 逻辑 CPU，`0/40` 等成对共享物理核。当前直接转到 [自包含多轮检查](A100_WORKFLOW_SMOKE.md)，无需重复这些准备命令。

使用仓库的 `experiments/replay/vllm_tool_baseline` 任务驱动器验证 GPU → CPU 工具 → GPU 的多轮路径。先核对任务所需本地资产和 CPU 拓扑，再确定短上下文任务子集、互不重叠的 CPU 绑定和固定的 FCFS/MARS 运行配置。

服务器在仓库根目录执行以下准备检查，无需加载模型：

```bash
python experiments/scripts/validate_agent_cli_workload.py \
  --tasks benchmark/hybrid_workloads/test_workload.jsonl \
  --benchmark-root "$PWD/benchmark" --max-requests 5
lscpu -e=CPU,CORE,SOCKET,NODE
```

该资产检查器能发现缺失路径，但不能保证运行依赖齐全或任务成功。若原始任务太长或资产不齐，先使用可自包含的小任务验证工具往返，并明确其属于功能测试。随后按 1、2、4 个工作流逐步验证；FCFS/MARS 依次运行，保持模型、精度、KV/批次预算、前缀缓存和工具环境一致。完成率和实际工具调用应优先核对，共享 GPU 上的小规模测试不用于声称论文加速。
