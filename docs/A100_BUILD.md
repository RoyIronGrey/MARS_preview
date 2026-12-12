# A100：编译 MARS 修改版 vLLM

记录日期：2026-12-12。服务器已通过独立环境和工具链检查，现在进入源码构建。

## 已验证的基础环境

- Ubuntu 22.04.5 / x86_64，单张 A100 80GB PCIe，计算能力 8.0。
- `mars-a100`：CPython 3.12.16，Torch 2.8.0+cu128，CUDA runtime 12.8。
- 环境内 nvcc 12.8.93、G++ 12.4.0、CMake 3.31.8；CUDA 头文件和 libcudart 均位于环境内。
- `CUDA_HOME` 为 `/home/yunzhen/anaconda3/envs/mars-a100`。工具链安装后再次执行 CUDA 小计算，输出 4096.0，返回 0。
- NVML 版本不匹配仍然存在，MARS 的平台发现和模型运行尚未验证。

## 执行构建

在 Linux 服务器的 MARS 根目录执行：

```bash
git pull --ff-only
conda activate mars-a100
bash experiments/scripts/build_a100_vllm.sh
```

脚本先核对环境名称、实际 Python 路径、Python/PyTorch 版本及编译工具链，再执行后续步骤。无需重复创建环境或安装 CUDA toolkit，也不需要 sudo。

1. 使用本仓库的 `requirements/build.txt` 和 `requirements/cuda.txt` 安装核心 Python 依赖，包括将 setuptools 调整至仓库要求的 `>=77,<80`。其他依赖从 PyPI 获取；已安装的 Torch/TorchVision/TorchAudio cu128 wheel 通过 [constraints](../experiments/configs/a100-build-constraints.txt) 固定版本。约束冲突会报错停止，不能自动换成其他 torch 或 CPU 版本。这份约束只固定关键版本，不是完整的依赖锁文件。
2. 对本地 `vllm-continuum` 执行 editable 源码安装，使用 `--no-build-isolation --no-deps`；依赖在前一步处理。显式使用环境内 nvcc、GCC/G++、CUDA 开发目录，关闭预编译 wheel，设置 `MAX_JOBS=4`、`NVCC_THREADS=1`、`TORCH_CUDA_ARCH_LIST=8.0`。这些设置仅作用于脚本及子进程。CMake 还会从 GitHub 获取仓库指定提交的依赖源码。
3. 执行 `pip check`、保存 Python 包版本，并检查本仓库 vLLM 的导入路径、核心 CUDA 扩展、FA2/FA3 扩展导入及 CUDA 平台识别。导入 FA3 仅检查动态库能否加载，不代表已经验证 A100 执行 FA3 内核；FA2/FA3 均导入与上游启动脚本的检查一致。

这个阶段不安装 LMCache/Agent 前端、不下载或加载模型。它完成后还需要按实际实验路线安装可选依赖、运行模型请求及工作流基线。

## 查看结果和恢复

脚本遇到错误就停止；日志写入已被 Git 忽略的 `outputs/a100-build/`：

- `session.log`：执行时间、模式、源码提交和磁盘空间。
- `deps.log`：依赖安装与检查，重复执行时追加。
- `build.log`：源码编译与安装、依赖检查，重复执行时追加。
- `pip-freeze.txt`：源码安装后导出的包版本。
- `runtime.json`：最近一次完整环境报告，重点查看其中的 `runtime` 字段。

如果失败，按终端最后显示的阶段提供对应信息：

```bash
# dependencies 阶段：
tail -n 80 outputs/a100-build/deps.log
# build 阶段：
tail -n 100 outputs/a100-build/build.log
# runtime-validation 阶段：
python -c "import json; print(json.dumps(json.load(open('outputs/a100-build/runtime.json'))['runtime'], indent=2))"
```

源码安装成功但平台为 `UnspecifiedPlatform`、`is_cuda` 为 false，或扩展导入失败时，脚本仍会返回失败，并保留安装结果和实际报告。结合 NVML 错误定位后再做最小适配；本次没有修改平台自动发现逻辑，也没有伪造 NVML 查询结果。不要因为导入失败就重新下载 CUDA 或重建环境。

需要分开运行时，可以在同一环境使用：

```bash
bash experiments/scripts/build_a100_vllm.sh --check-only
bash experiments/scripts/build_a100_vllm.sh --deps-only
# 只有依赖安装成功后，或修复源码后复用原依赖时：
bash experiments/scripts/build_a100_vllm.sh --build-only
```

本机 Windows 上已完成 Bash 语法与 9 项模拟/报告测试：错误环境不会安装、依赖失败不会继续编译、构建失败不会继续运行检查、进程异常退出或缺少扩展/平台/源码路径不被报告为通过。未在本机安装这些依赖或执行 CUDA 编译；实际构建和模型运行均待服务器验证。

参考：[vLLM 对已有 PyTorch 的源码构建说明](https://docs.vllm.ai/en/v0.10.1/getting_started/installation/gpu.html#use-an-existing-pytorch-installation)、[Pip install 选项](https://pip.pypa.io/en/stable/cli/pip_install/)。此处依赖版本以本仓库文件为准。
