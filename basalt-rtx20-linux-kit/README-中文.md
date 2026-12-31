<p align="right"><strong>简体中文</strong> | <a href="../README.en.md">English</a></p>

# Basalt RTX 20 系（sm_75）单卡实验版 — Linux 编译与首跑包

这个包是为你的 **单张 20 系显卡独立当主卡（NVIDIA Turing `sm_75`）+ Linux（Ubuntu 24.04）** 需求准备的源码与一键编译/测试脚本。

---

## 1. 先说清楚现状（诚实说明，不夸大）

- **官方原版 Basalt**：主卡只允许 Blackwell（RTX 50 系 `sm_120`、DGX/RTX Spark `sm_121`）。官方至今没有给 20 系单卡主卡支持。
- **30 / 40 系当主卡确实已经可以用了**（社区 fork，非官方原版）：
  - 40 系（Ada `sm_89`）：[`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada)（`v0.12.0-ada.1` 有 Win/Linux 预编译包），或 [`FahadAlAlawi/Basalt-RTX40`](https://github.com/FahadAlAlawi/Basalt-RTX40)。
  - 30 系（Ampere `sm_86`）：[`Nevern1y/Basalt-Ampere-Next`](https://github.com/Nevern1y/Basalt-Ampere-Next)（有 Win/Linux 预编译包）、[`Artiik373/amperite`](https://github.com/Artiik373/amperite)。
- **20 系单卡主卡（本包做的）**：
  - 底子是 [`kfkhyustargazee/basalt-tesla-t4`](https://github.com/kfkhyustargazee/basalt-tesla-t4)（提交 `29b03e9`，基于 Basalt v0.11.0 移植到 `sm_75`）。Tesla T4 与 RTX 2060/2070/2080/2080 Ti 同为计算能力 `7.5`（`sm_75`）。该上游分支已实现大量 `sm_75` 内核（IQ 专家的 `SM75=true` MMQ/M8N8K16 内核、IQ DP4A MMVQ、BF16/NVFP4 的 Turing window_gemm、FP8 转 FP16 Tensor Core 的 `m16n8k8` GEMM、GDN prompt 非 TMA 回退等），原项目自称 696 个 Ninja 目标可编过，但**没有在真实显卡上跑过推理**。
  - **我们在它的基础上又审查了 host 端启动分发代码**，找到并修好了单卡 Qwen4 MoE 跑起来会踩到的几个“非编译问题、而是启动即拒/运行即 trap”的路由缺口（见下节）。
  - **验证状态**：本补丁经过了逐文件源码级静态核查；**尚未在真实 20 系显卡上编译和推理验证**（本机为无 N 卡的 Mac）。第一轮需要在你的 Linux 机器上编译并实跑反馈日志。

---

## 2. 本次补丁改了什么（4 处小改动，不碰 Blackwell 原路径逻辑）

补丁针对 `qwen4exp`（**Qwen4-35B-A3B** 和 **Qwen3.8-Flash-Next**）在 `sm_75` 上的运行路径：

1. **`include/basalt/kernels/gdn_window.hpp`**（核心阻断修复）
   - 原代码 `dec_gdnf_mode()` 写死返回 `3`，会让验证窗口 GDN 调用只支持 `sm_90+` cluster 的内核（源码里在 `< sm_90` 直接报错 `exit(1)`）。
   - 改为 `BASALT_CUDA_CC < 90` 时返回 `0`，自动走仓库自带的纯 CUDA 通用 GDN 路径（`verify_kernels.cu` 的 `gdn_conv_l2_*` / `gdn_ab_multi` / `gdn_step_norm_*`，已核实零 trap、零 cluster 依赖）。
2. **`src/models/qwen4exp/decode/verify/expert_resources.cpp`**
   - `tile_format()` 在 `< sm_90` 直接返回 `0`，防止专家张量 Tile 内核（`sm_90+` 限定）在 `sm_75` 被选中。普通 IQ/Q4_K 包本来就走 `native_expert_grouped`（DP4A 分组专家内核，已在 `sm_75` 有实现）。
3. **`src/models/qwen4exp/prefill/layout.cpp`**
   - 在 prefill 计划阶段**提前拒绝 NVFP4 和纯 MXFP8 专家包**并打印明确提示，而不是运行中触发 Blackwell 专属的 FP4/FP8 Tensor Core 陷阱。
   - **这意味着 20 系本包不能用官方 NVFP4 模型包！** 请用脚本自带的 **IQ3_XXS** 包。
4. **`src/kernels/cuda/native_mmvq.cu`**
   - 原代码 `native_bf16_mmvq` 内部在 `< sm_80` 是 `__trap()`。补了一个纯 FP32 FMA 的 `BF16 × Q8_1` 可移植 MMVQ 内核（每个 warp 负责一行一列的 32 值块点积，数学等价，不依赖 Tensor Core）。
   - 若调用到 MXFP8 MMVQ（`type=46`）且设备 `< sm_80`，改为直接抛出清晰错误而非 GPU trap。

---

## 3. 你的硬件准备要求

| 项目 | 要求与建议 |
|---|---|
| **显卡** | 任意 RTX 20 系（2060/2060S/2070/2070S/2080/2080S/2080 Ti）或 Tesla T4。`compute_cap` 必须 = **7.5**。 |
| **显存** | **8 GB** 可尝试（热点专家驻留 + 其余走内存/缓存）；**11 GB（2080 Ti）/ 12 GB / 16 GB / 22 G 改卡** 更宽松。 |
| **系统内存 (RAM)** | **强烈建议 ≥ 32 GB**（跑 Qwen4-35B-A3B IQ3_XXS，模型包 27.93 GiB，装不下的专家放内存里算）。若只有 **16 GB RAM**，首跑保持 `8192` 上下文、`SPEC=0`，且关闭其他大内存软件；专家可能会部分落 SSD，速度会慢。 |
| **CPU** | x86-64 支持 **AVX2** 即可（编译要求 **GCC 13+**，Ubuntu 24.04 默认 gcc-13 正好符合）。 |
| **磁盘** | 模型包约 **28 GiB**，编译目录 + 中间文件约 **8~15 GB**。请预留至少 **50 GB** 可用空间。 |
| **软件环境** | Ubuntu 24.04 x64、**NVIDIA 驱动 R580+（支持 CUDA 13）**、**CUDA 13.0+ Toolkit（含 nvcc 与 cuBLAS）**、CMake ≥ 3.24、Ninja、Python 3.12。 |

> **驱动与 CUDA 13 注意**：20 系显卡完全支持 CUDA 13 运行时（CUDA 13 仍支持 `sm_75`），只是必须装 R580 或更新的驱动 + CUDA 13 Toolkit。如果机器上已有 CUDA 12.x 驱动，升级驱动前先确认你的系统内核/Secure Boot 配置。

---

## 4. 三步跑起来（在 Ubuntu 24.04 机器上执行）

把本仓库克隆（或下载 ZIP）到你的 Linux 机器上，进入 `basalt-rtx20-linux-kit` 目录。

```bash
git clone https://github.com/LANSW3315222/basalt-rtx20.git
cd basalt-rtx20/basalt-rtx20-linux-kit
chmod +x 01-build-linux.sh 02-download-model.sh 03-run-bringup.sh

# 第 0 步：确保系统依赖已装（若未装）
sudo apt update
sudo apt install -y build-essential gcc-13 g++-13 cmake ninja-build python3 python3-venv python3-pip curl

# 第 1 步：编译（自动解压源码包，生成 bin/basalt 和 .venv）
# 国内 PyPI 慢的话可以指定清华源：
# PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple ./01-build-linux.sh
./01-build-linux.sh
```
- 只编译核心 `basalt` 二进制 + 只编 `qwen4exp`（Qwen4/Flash-Next），跳过测试和其余 10 个模型架构，大幅减少编译时间（一般 15~40 分钟，视 CPU 核心数）。
- 内存只有 16 GB 担心编译 OOM 的话，手动限制并发：`JOBS=4 ./01-build-linux.sh`。
- 如果机器有多张 N 卡（比如还有 30/40 系卡），编译预检指定 20 系卡：`GPU_INDEX=1 ./01-build-linux.sh`。

```bash
# 第 2 步：下载模型（默认走国内可直连的 hf-mirror.com，支持断点续传 + SHA256 校验）
./02-download-model.sh
# 如果你网络能直连 Hugging Face：HF_ENDPOINT=https://huggingface.co ./02-download-model.sh
```
默认下载：[`DjsantiX/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Basalt`](https://huggingface.co/DjsantiX/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Basalt)（27.93 GiB，`IQ3_XXS` + MTP 草稿器，作者原本就是为 16 GB 显存 + 小内存机器做的包）。

```bash
# 第 3 步：首跑冒烟测试（最安全参数：spec=0 关草稿器、kv=int8、上下文 8192）
./03-run-bringup.sh
```
- 脚本会先跑 `basalt config check` 检查参数，再启动服务、等待模型加载完成（`/health` 返回 `"loaded": true`），自动发一条中文测试对话并把回复打印出来。
- **成功标志**：能看到模型回复“2 / 1+1 等于 2”之类的正常中文，且服务保持运行可访问 `http://127.0.0.1:8080`。

---

## 5. 基础模型跑通后怎么加速 / 调参

确认第 3 步输出正常后再试这些（按顺序一个个试，出问题容易定位）：

```bash
# 1) 开启 MTP 投机解码（提速明显，若草稿器内核在 sm_75 未适配可退回 SPEC=0）
SPEC=4 ./03-run-bringup.sh

# 2) 加大上下文（看显存占用决定，11G/22G 卡余量更多）
CTX=32768 ./03-run-bringup.sh
SPEC=4 CTX=32768 ./03-run-bringup.sh
```

API 地址：`http://127.0.0.1:8080/v1/chat/completions`（兼容 OpenAI），也兼容 Anthropic 接口，模型名 `qwen4-sm75`。可以直接接进你的 `ModelAggregator` 或任何 OpenAI 客户端。

---

## 6. 如果出问题，把什么发给我？

这个版本是**首次在真实 20 系硬件上点亮（bring-up）**，如果加载或首轮推理报错/退出/输出乱码，不要反复盲试，把以下信息打包发我即可继续精修：

```bash
cd basalt-rtx20-linux-kit
# 1) 硬件和驱动信息
nvidia-smi > hw-info.txt
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader >> hw-info.txt
free -h >> hw-info.txt

# 2) 启动与运行日志（关键！）
tail -n 200 server.log > last-server-log.txt

# 3) 如果是编译报错，把 01-build-linux.sh 最后 100 行输出复制保存
```
把 `hw-info.txt`、`last-server-log.txt` 和配置文件 `run-config.json` 发给我，我就能定位是显存规划（KV floor）、某个具体算子（看报错的 kernel 名 / CUDA 错误码），还是精度问题，并给你出下一版补丁。

### 常见问题速查
- **报 `nvcc is CUDA 12.x, and Basalt needs CUDA 13`**：默认 PATH 指向了旧 CUDA。先运行 `export PATH=/usr/local/cuda-13.0/bin:$PATH`（按实际安装目录改）再重跑 `01-build-linux.sh`。
- **报 `g++-13 not found`**：执行 `sudo apt install -y gcc-13 g++-13`。
- **报 `python3-venv` / `ensurepip` 缺失**：执行 `sudo apt install -y python3-venv`。
- **doctor 提示 Python 包版本不符**：不要手动升级 `.venv` 里的 numpy/jinja 等包，重跑 `01-build-linux.sh` 会按 `uv.lock` 恢复精确版本。
- **想换回干净上游重新应用补丁**：解压 `basalt-sm75-src.tar.gz` 的目录已经打好补丁；若你自己有干净仓库，可用 `git am < patches/0001-*.patch` 依次应用 `patches/` 里的两个补丁文件。
