# A100：编译 MARS 修改版 vLLM

记录日期：2026-12-13。源码编译、安装、扩展导入、CUDA 平台识别、小计算及 Qwen2.5-7B 单请求生成均已通过。[A100_LOCAL_MODEL.md](A100_LOCAL_MODEL.md) 记录实际结果和后续工作流准备检查，无需重新编译。

## 已验证的基础环境

- Ubuntu 22.04.5 / x86_64，服务器有 A100 80GB PCIe 和 V100 32GB；当前检查仅暴露 A100，计算能力 8.0。
- `mars-a100`：CPython 3.12.16，Torch 2.8.0+cu128，CUDA runtime 12.8。
- 环境内 nvcc 12.8.93、G++ 12.4.0、CMake 3.31.8；CUDA 头文件和 libcudart 均位于环境内。
- `CUDA_HOME` 为 `/home/yunzhen/anaconda3/envs/mars-a100`。工具链安装后再次执行 CUDA 小计算，输出 4096.0，返回 0。
- NVML 版本不匹配仍然存在，源码 `7861bb4` 的 `NonNvmlCudaPlatform` 已在服务器验证通过；源码 `dd6e1c8` 下模型已成功加载并生成 11 token。

## 已完成：更新 Python 并检查 CUDA 平台

服务器已提供源码 `7861bb4` 下的结果：唯一可见 GPU 为 A100，`NonNvmlCudaPlatform`、`is_cuda: true`、`probe_ok: true`，CUDA 小计算 `compute_ok: true`。以下保留故障定位与复查命令；当前转到 [本地模型测试](A100_LOCAL_MODEL.md)。

此前日志已确认 `Successfully built vllm`、`Successfully installed vllm-0.1.dev26+g18622fa8c.d20261212` 和 `No broken requirements found`。当时 `_C`、`_moe_C`、`cumem_allocator`、FA2、FA3 均从本仓库导入成功，进程返回 0；平台为 `UnspecifiedPlatform`、`is_cuda: false`，因此脚本在运行验证阶段返回失败。该平台发现问题现已修复，CUDA 扩展无需重编译。

根因与之前 NVML 故障一致：平台发现先调用 NVML，常规 A100 在这一步异常后没有继续检查已可用的 CUDA runtime；而 `cuda.py` 已有 `NonNvmlCudaPlatform`。本次在 NVML 异常分支补充 PyTorch runtime 检查，只有非 CPU 版 vLLM、CUDA 版 Torch、CUDA 可用且可见设备数大于零时才激活现有 CUDA 平台，保留正常 NVML 与 Jetson 行为。NVML 管理查询仍然失败，也没有伪造 GPU 占用情况。

修改仅涉及 Python 文件，editable 安装会加载拉取后的源码；已有 `.so`、Python 依赖和 CUDA toolkit 均复用。不要再用构建脚本进行这次检查。

最新未屏蔽设备的报告还显示第二张 V100：Torch 逻辑设备 0 为 A100，设备 1 为 V100。本轮按该报告先仅暴露设备 0，输出中应只剩 A100；如果实际设备映射不同，先确认分配的 A100 再加载模型。

在服务器 MARS 根目录执行：

```bash
conda activate mars-a100
if git -c http.version=HTTP/1.1 pull --ff-only &&
   grep -Fq 'using CUDA runtime' vllm-continuum/vllm/platforms/__init__.py; then
  mkdir -p outputs
  CUDA_VISIBLE_DEVICES=0 python experiments/scripts/check_server.py \
    --runtime --cuda-probe > outputs/runtime-after-nvml-fallback.json &&
  python -c "import json; r=json.load(open('outputs/runtime-after-nvml-fallback.json')); print(json.dumps({'runtime':r['runtime'], 'cuda_probe':r['cuda_probe']}, indent=2))"
else
  echo 'Code sync failed or runtime fallback fix is absent; check was not started.'
fi
```

预期平台为 `NonNvmlCudaPlatform`、`device_type: cuda`、`is_cuda: true`，`runtime.probe_ok` 和 `cuda_probe.compute_ok` 均为 true，唯一可见设备为 A100。NVML 警告可以继续出现；即使这些检查通过，模型请求、工作流和性能实验仍待验证。

平台适配新增的 9 项发现函数模拟测试覆盖 CPU 包、CUDA 可用性、健康 NVML、非 NVML 异常和 Jetson 原分支；随后服务器也已确认实际平台检查通过。

## 执行构建

以下保留供首次部署或需要重新编译时参考。当前服务器已安装成功，应执行上方 Python 层运行检查。

在 Linux 服务器的 MARS 根目录执行：

```bash
conda activate mars-a100
if git -c http.version=HTTP/1.1 pull --ff-only &&
   git merge-base --is-ancestor ef95bb8 HEAD; then
  git log -1 --oneline
  bash experiments/scripts/build_a100_vllm.sh
else
  echo 'Code sync failed or CUTLASS fix is absent; build was not started.'
fi
```

脚本先核对环境名称、实际 Python 路径、Python/PyTorch 版本及编译工具链，再执行后续步骤。无需重复创建环境或安装 CUDA toolkit，也不需要 sudo。

1. 使用本仓库的 `requirements/build.txt` 和 `requirements/cuda.txt` 安装核心 Python 依赖，包括将 setuptools 调整至仓库要求的 `>=77,<80`。其他依赖从 PyPI 获取；已安装的 Torch/TorchVision/TorchAudio cu128 wheel 通过 [constraints](../experiments/configs/a100-build-constraints.txt) 固定版本。约束冲突会报错停止，不能自动换成其他 torch 或 CPU 版本。这份约束只固定关键版本，不是完整的依赖锁文件。
2. 对本地 `vllm-continuum` 执行 editable 源码安装，使用 `--no-build-isolation --no-deps`；依赖在前一步处理。显式使用环境内 nvcc、GCC/G++、CUDA 开发目录，关闭预编译 wheel，设置 `MAX_JOBS=4`、`NVCC_THREADS=1`、`TORCH_CUDA_ARCH_LIST=8.0`。这些设置仅作用于脚本及子进程。CMake 还会从 GitHub 获取依赖源码；默认 CUTLASS v4.0.0 已改用固定 SHA-256 的官方源码归档，其他依赖仍沿用仓库指定的 Git 提交。
3. 执行 `pip check`、保存 Python 包版本，并检查本仓库 vLLM 的导入路径、核心 CUDA 扩展、FA2/FA3 扩展导入及 CUDA 平台识别。导入 FA3 仅检查动态库能否加载，不代表已经验证 A100 执行 FA3 内核；FA2/FA3 均导入与上游启动脚本的检查一致。

这个阶段不安装 LMCache/Agent 前端、不下载或加载模型。它完成后还需要按实际实验路线安装可选依赖、运行模型请求及工作流基线。

## 查看结果和恢复

脚本遇到错误就停止；日志写入已被 Git 忽略的 `outputs/a100-build/`：

- `session.log`：执行时间、模式、源码提交和磁盘空间。
- `deps.log`：依赖安装与检查，重复执行时追加。
- `build.log`：源码编译与安装、依赖检查，重复执行时追加。
- `pip-freeze.txt`：源码安装后导出的包版本。
- `runtime.json`：最近一次完整环境报告，重点查看其中的 `runtime` 字段。

### 先确认代码同步成功

最新服务器日志开头的 `git pull` 报 `OpenSSL SSL_read ... unexpected eof while reading`，随后脚本记录的提交仍为 `feb738d`，因此该次执行没有取得 CUTLASS 归档修正。独立的多条 shell 命令会在 pull 失败后继续运行后续命令。上方与下方的同步命令现已改成成功才启动构建，并检查提交历史包含 `ef95bb8`；HEAD 可以是它或它的后续提交。

`-c http.version=HTTP/1.1` 只为这次 Git 连接选择协议，不改持久配置、不关闭 TLS 验证，也不保证修复网络 EOF。若仍失败，保留 Git 错误并停止该次构建。同步操作必须在原构建退出后执行。

如果服务器持续无法从 GitHub 拉取，可将本机生成的 `outputs/mars-a100-update.bundle` 通过已有的 SSH/SFTP 连接上传到服务器 MARS 的 `outputs/`，然后执行：

```bash
conda activate mars-a100
if git pull --ff-only ./outputs/mars-a100-update.bundle setup/a100-baseline &&
   git merge-base --is-ancestor ef95bb8 HEAD; then
  git log -1 --oneline
  bash experiments/scripts/build_a100_vllm.sh --build-only
else
  echo 'Offline code sync failed; build was not started.'
fi
```

这个增量 bundle 以服务器已有的 `feb738d` 为前提，包含后续代码提交，不包含环境、模型、Git 本地配置或 CUTLASS 归档。它只解决代码更新传输，CMake 下载外部源码仍需要网络。后续 GitHub 访问恢复时可以继续使用原 origin。

### 停在 Enabling cumem allocator extension 很久

服务器日志已确认 Python 依赖安装完成、`pip check` 通过，CMake 已识别 G++ 12.4.0、CUDA 12.8.93、Torch 及架构 8.0。最后输出为 `Enabling cumem allocator extension.`。随后提供的进程树已确认：CMake 配置持续约 52 分钟，`cutlass-subbuild` 下的 Git 克隆运行约 29 分钟，`cutlass-src` 仅约 21 MiB；当前停在 CUTLASS 获取阶段。这个 Ninja 进程用于依赖下载的子构建，进程列表尚未显示 CUDA 内核编译。

旧的 CMake 下载命令含 `git clone --depth 1 --no-single-branch`；虽然限制了历史深度，仍会获取多个分支的浅历史。现在默认 v4.0.0 改用 [NVIDIA 官方发布版本](https://github.com/NVIDIA/cutlass/releases/tag/v4.0.0) 对应的源码归档，只获取所需版本。新的解压目录为 `.deps/cutlass-v4.0.0-src/`，保留之前未完成的 `.deps/cutlass-src/`。`VLLM_CUTLASS_SRC_DIR` 的本地源码覆盖和自选其他 CUTLASS revision 的 Git 获取方式继续可用。

本机已从官方 `codeload.github.com` 下载并完整读取该归档：32,943,574 字节，6,855 个条目，确认 CUTLASS、CuTe 和 tools/util 必需头文件存在，版本头文件为 4.0.0；计算得到 SHA-256 `44a121c5878827875856c175ebe82e955062e37cd61fcdf31ebe2e8874f2fc5c`，并写入 CMake 的 `URL_HASH`。这是本机对官方归档的实测校验值，服务器仍需成功下载并通过相同校验。归档下载启用 TLS 验证、单次总超时 1800 秒及无活动超时 180 秒；未在本机进行 CUDA 源码编译。

CMake 3.31 在当前项目策略下默认开启 `FETCHCONTENT_QUIET`，下载输出可能一直隐藏到操作失败。现在已关闭这个静默选项，并增加 CUTLASS 获取前后的状态信息。构建脚本也为子进程 Git 设置默认低速中止条件：HTTP 传输速度低于 1 字节/秒持续 180 秒时中止；保留调用者已设的覆盖值，不写 Git 持久配置。这是单次传输的低速条件，并不是整个构建或重试的总时间限制。

先新开一个 SSH 终端，进入同一 MARS 目录，只读检查原任务，不启动第二份构建：

```bash
ps -u "$(id -u)" -o pid,ppid,stat,etime,time,pcpu,args --forest \
  | grep -E '[b]uild_a100_vllm|[p]ip.*vllm|[c]make|[n]inja|[n]vcc|[c]c1plus|[g]it'
du -sh vllm-continuum/.deps/cutlass-* 2>/dev/null
tail -n 20 outputs/a100-build/build.log
```

如果 git clone/fetch/remote-https 位于这份构建的进程树中，则支持依赖下载的判断；间隔一段时间比较目录大小和进程 CPU 时间。持续增长或 index-pack 的 CPU 时间在增加，说明仍有工作进展；nvcc/cc1plus 正在活动则说明已进入编译。单次 CPU 较低不能判定死锁。日志里的 libnvrtc shorthash 与 kineto 警告后仍有后续配置输出，当前证据没有显示它们导致停止。

若确认该构建的下载长期没有进展，可在原构建终端按 Ctrl+C 停止本次任务，等原进程退出后再执行以下命令。不要同时运行两份构建或在原构建仍运行时更新源码：

```bash
conda activate mars-a100
if git -c http.version=HTTP/1.1 pull --ff-only &&
   git merge-base --is-ancestor ef95bb8 HEAD; then
  git log -1 --oneline
  bash experiments/scripts/build_a100_vllm.sh --build-only
else
  echo 'Code sync failed or CUTLASS fix is absent; build was not started.'
fi
```

本轮 Python 依赖已安装成功，因此使用 `--build-only` 复用。保留 `.deps/` 和构建缓存；若 Git 报错，提供最新错误和对应 URL 后再针对性处理。

依据：[CMake FetchContent 日志选项](https://cmake.org/cmake/help/v3.31/module/FetchContent.html#variable:FETCHCONTENT_QUIET)、[Git 低速传输选项](https://git-scm.com/docs/git-config#Documentation/git-config.txt-httplowSpeedLimit)。

### 判断是否正在编译

在第二个 SSH 终端进入 MARS，查看最新日志和当前用户相关进程；不要同时启动新构建：

```bash
tail -n 30 outputs/a100-build/build.log
ps -u "$(id -u)" -o pid,ppid,stat,etime,time,pcpu,args --forest \
  | grep -E '[c]make|[g]it|[n]inja|[n]vcc|[c]c1plus|[c]icc|[p]txas'
```

- `[n/N] Building CUDA object ...`、`Building CXX object ...` 等输出表示已开始编译目标；单个模板密集的编译单元可能在一段时间内没有新日志。
- `nvcc`、`cc1plus`、`cicc` 或 `ptxas` 等编译子进程的 CPU 时间在后续观察中增加，支持仍在计算的判断；不能只凭一次 `%CPU` 为零或日志大小不变判断失败。
- `git clone`、`remote-https` 等进程属于源码获取；只看到 Ninja 不够，需要结合它的子进程和路径。CUTLASS 归档改用 CMake HTTP 下载后，也可能只有 CMake 进程，此时查看下载日志与 `.deps/cutlass-*` 的大小变化。
- `error:`、`FAILED:`、`ninja: build stopped` 或脚本的 `Stage ... failed` 需要保留完整错误定位。编译工作主要由 CPU 执行，GPU 低利用率不能说明编译故障。

### FlashMLA 的 CUTLASS 子模块下载失败

2026-12-13 收到的服务器日志已确认：`VLLM_CUTLASS_SRC_DIR` 指向已上传并解压的本地源码，`CUTLASS sources ready` 通过，Marlin 等源码生成也成功。后续进入 FlashMLA 获取，主仓库重试后取得，但其 `csrc/cutlass` 子模块因 SSL EOF/early EOF 下载失败，CMake 随之中止配置。该次错误发生于依赖获取，尚无 CUDA 内核编译失败的证据。

本仓库固定的 [FlashMLA 提交](https://github.com/vllm-project/FlashMLA/tree/a757314c04eedd166e329e846c820eb1bdd702de) 只支持 Hopper GPU。原 CMake 已有 sm90a/CUDA 条件：A100/8.0 最终只创建空的可选 `_flashmla_C` 目标，但仍会先下载仓库和子模块。现在将完全相同的资格判断提前到下载之前，不符合时保留空目标并返回主 CMake；Hopper 和混合架构的原路径继续保留。这个修改不移除 A100 原本支持的注意力内核。

确认旧构建已退出后，在服务器 MARS 根目录执行。下载判断标记保证同步到本次修正，再保留本地 CUTLASS 路径继续：

```bash
conda activate mars-a100
if git -c http.version=HTTP/1.1 pull --ff-only &&
   grep -Fq 'Skipping FlashMLA source download' vllm-continuum/cmake/external_projects/flashmla.cmake; then
  VLLM_CUTLASS_SRC_DIR="$PWD/outputs/vendor/cutlass-v4.0.0" \
    bash experiments/scripts/build_a100_vllm.sh --build-only
else
  echo 'Code sync failed or FlashMLA fix is absent; build was not started.'
fi
```

A100 预期显示 `Skipping FlashMLA source download`。保留已有环境、CUTLASS 和失败的 `.deps/flashmla-*` 缓存即可，本次无需手工清理缓存。后续 FlashAttention 仍按上游指定提交获取；该步骤若有新错误，需依据新日志继续处理。

FlashMLA 架构分支已使用真实 CMake 脚本、模拟下载与扩展构建回调测试覆盖。后续服务器日志已确认全部受检 CUDA 扩展编译和导入成功。

### CUTLASS 归档下载没有输出：查看文件大小或离线传输

最新服务器日志已经使用 `ec97042`，停在 `Performing download step` 与 `Using src='https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.0.0'`。这是归档下载阶段，尚未进入 CUDA 内核编译；没有错误返回时，单凭等待十分钟仍无法区分慢速传输和连接停滞。

在第二个终端、MARS 根目录查看同一个目标文件，隔 15 秒比较字节数：

```bash
cutlass_archive='vllm-continuum/.deps/cutlass-subbuild/cutlass-populate-prefix/src/cutlass-v4.0.0.tar.gz'
stat -c '%s bytes | %y' "$cutlass_archive"
sleep 15
stat -c '%s bytes | %y' "$cutlass_archive"
```

完整文件应为 32,943,574 字节。数值增加表示在接收数据；缺失、零字节或长时间不变表示没有观察到写入进展，应检查下载连接。即使大小一致，仍须通过 SHA-256 后才能使用。

本机已验证的归档保存在 `D:\Codex_workspace\Agent_Scheduling\MARS\outputs\vendor\cutlass-v4.0.0.tar.gz`，未提交 Git。若服务器直连下载仍无进展，可停止原任务并等待退出，再通过已有 SSH/SFTP 连接将此文件上传到服务器 MARS 根目录下的 `outputs/vendor/`。目录不存在时先创建；保留原 Conda 环境、代码和构建缓存。

上传后，在服务器 MARS 根目录执行以下命令。校验、解压与构建使用 `&&` 相连，前一步失败就不会继续：

```bash
conda activate mars-a100
printf '%s\n' '44a121c5878827875856c175ebe82e955062e37cd61fcdf31ebe2e8874f2fc5c  outputs/vendor/cutlass-v4.0.0.tar.gz' | sha256sum -c - &&
mkdir -p outputs/vendor/cutlass-v4.0.0 &&
tar -xzf outputs/vendor/cutlass-v4.0.0.tar.gz \
  -C outputs/vendor/cutlass-v4.0.0 --strip-components=1 &&
VLLM_CUTLASS_SRC_DIR="$PWD/outputs/vendor/cutlass-v4.0.0" \
  bash experiments/scripts/build_a100_vllm.sh --build-only
```

成功校验会输出 `outputs/vendor/cutlass-v4.0.0.tar.gz: OK`；配置时会显示 `The VLLM_CUTLASS_SRC_DIR is set, using ...`，使用已上传的 CUTLASS 内容。当前 `ec97042` 及更早的上游逻辑已经支持这一覆盖，无需为该操作再次同步代码。此方案仅绕过 CUTLASS 下载，后续 FlashMLA/FlashAttention 等源码获取仍需按新日志检查；尚未在服务器验证整套源码构建。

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

本机 Windows 上已通过 23 项模拟/CMake 测试，涵盖构建停止条件、导入报告、FlashMLA 架构判断和 NVML 异常后的 CUDA 发现。未在本机安装推理依赖或执行 CUDA 编译；服务器已确认编译安装与扩展导入成功，新的平台适配和模型运行仍待服务器验证。

参考：[vLLM 对已有 PyTorch 的源码构建说明](https://docs.vllm.ai/en/v0.10.1/getting_started/installation/gpu.html#use-an-existing-pytorch-installation)、[Pip install 选项](https://pip.pypa.io/en/stable/cli/pip_install/)、[Git HTTP 协议选择](https://git-scm.com/docs/git-config#Documentation/git-config.txt-httpversion)。此处依赖版本以本仓库文件为准。
