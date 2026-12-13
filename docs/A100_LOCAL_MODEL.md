# 复用 EB-RAG 的本地生成模型

记录日期：2026-12-13。MARS 源码编译、扩展导入、CUDA 平台识别和小计算已在 A100 上全部通过。下一步是加载实际权重并完成一个生成请求。

## 从已有项目找到的路径

本机 `eb-rag/eb-rag-aiot/experiments/motivation_profiling/config.yaml:57` 和 `config.main_eval.yaml:56` 均记录：

```yaml
reader_model: /data_priv/yunzhen/models/qwen2.5-7b-instruct
reader_dtype: float16
reader_backend: vllm
```

同目录的 `scripts/serve_reader_vllm.sh` 也从 `reader_model` 读取路径，并开启 Hugging Face 离线模式。它会激活旧 `eb-rag-vllm` 环境，默认量化设置还是 `awq_marlin`；其他旧文档也保留了 AWQ 描述。当前配置注释则为 FP16 非量化。因此只复用模型路径，实际量化信息从 checkpoint 的 `config.json` 读取，不直接复用旧启动脚本或安装旧 vLLM。

检索模型 `Qwen/Qwen3-Embedding-0.6B` 用于向量编码；首次文本生成测试使用 reader。EB-RAG 的旧配置还确认了该服务器 A100/V100 的 GPU 0/1 分配，与本次实际报告一致。

以上是配置记录，当前服务器目录与权重完整性还需脚本读取核对；本机没有访问服务器文件系统。EB-RAG 源码和环境未修改，也不会将其实验数据复制到 MARS。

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

本机共 33 项检查通过，其中 10 项覆盖模型文件布局、LFS/缺失/空权重拒绝、量化字段保留、A100/V100 选择及启动显存不足时停止的逻辑；其余覆盖已有构建及平台适配。没有在 Windows 上加载真实权重或执行此推理，实际结果待服务器确认。
