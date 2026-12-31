<p align="right"><strong>简体中文</strong> | <a href="./README.en.md">English</a></p>

# Basalt RTX 20 系（sm_75）单卡实验版 — Linux 编译与首跑包

<p align="center">
  <a href="https://github.com/LANSW3315222/basalt-rtx20/releases"><img src="https://img.shields.io/github/v/release/LANSW3315222/basalt-rtx20?include_prereleases&label=release" alt="Release"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20(Ubuntu%2024.04)-orange" alt="Platform">
  <img src="https://img.shields.io/badge/CUDA-13.0%2B%20%7C%20sm__75%20%28Turing%29-lightgrey" alt="CUDA / Arch">
</p>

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
  - **验证状态**：本 kit 自带补丁最初经过逐文件源码级静态核查；**2026-12-30 已在真实 RTX 2080 Super 8GB（`sm_75`）上完成编译、点亮与完整基准测试**（Qwen4-35B-A3B IQ3_XXS，解码最高 80.76 t/s 均值 / 87.93 t/s 单轮，预填长文档约 1200 t/s）。
  - **重要前提**：真机跑通除了在 kit 补丁外，还必须叠加 **3 处额外的 `sm_75` 源码修复**（见第 2 节末尾与第 6 节实测结果）。这 3 处修复目前**尚未打包进本仓库的 `patches/` 与 `basalt-sm75-src.tar.gz`**，直接用现仓库源码编译会在运行期报错（详见第 2 节末尾说明）。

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

### ⚠️ 真机实测追加的 3 处必要修复（尚未合入本仓库 `patches/`）

在 RTX 2080 Super 8GB 上仅打上面 4 处补丁会在加载/运行阶段崩溃，实测定位并修复了以下 3 个根因：

1. **QSA 注意力共享内存超 64 KiB 上限（加载后 `shared-memory opt-in failed` 崩溃）**
   - 文件：`src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc`、`qsa_dec_attn_body.inc`
   - 原因：`sm_75` 单块 opt-in 动态共享内存上限仅 **64 KiB（65,536 B）**，而 `verify_attn` 的 `VSmem<4>`（84,992 B）与草稿宽窗 `DSmem`（约 80 KB）均超限。
   - 修法：运行时查询 `cudaDevAttrMaxSharedMemoryPerBlockOptin`，放不下时回退到 `verify_attn<1, VNW_ONE, 2, SEG>`（`STG=2`，`VSmem<2>` = 51,200 B）；草稿宽窗分支也加显存查询判断，超限则落入已有的 `attn_chunk_v2` 路径。
2. **Prefill Q8_0 TMA GEMM 在 `sm_75` 无支持（预填立即退出）**
   - 文件：`src/models/qwen4exp/prefill/gemm.cu`、`projection.cpp`
   - 原因：`all_q8` 与 `kQ8_0` 特判硬编码走 TMA INT8 GEMM（仅 `sm_90+` 支持）。
   - 修法：`BASALT_CUDA_CC < 90` 时关闭这两处 TMA 特判，回退到仓库自带的 `dequant_f16` → FP16 暂存 → cuBLAS FP16（FP32 累加），实测预填约 1200 t/s。
3. **HC down/up 的 8-bit 副本缺少非 cluster 回退（第 29 层 Xid 13 MMU Fault + 前 28 层数值错读）**
   - 文件：`src/models/qwen4exp/kernels/fused_gr_body.inc`、`fused_gr.cu`、`include/basalt/models/qwen4exp/kernels/fused_gr.hpp`、`src/models/qwen4exp/kernels/gr.cu`
   - 原因：单卡 `hc8_only()` 下 `layer_plan` 不驻留 `hc_*_down/up` 的 BF16 矩阵（仅留 2.25 MiB 的 INT8 副本），而 `hc8_gr_read_multi` 在 `< sm_90` 直接 `return false`，代码里并无注释所说的非 cluster 回退，结果跌进按 BF16 读取的 `fused_gr` 内核——前 28 层静默把 INT8 当 BF16 误读，第 29 层越界跨 slab 触发 MMU Fault。
   - 修法：新增非 cluster 的 `gr_down_hc8_kernel` / `gr_up_hc8_kernel`（直接读 INT8 codes + f16 scales，FP32 累加，每 token 动态共享内存仅 4 KiB，零额外 `cudaMalloc`、CUDA Graph 捕获安全），在三个 `gr_read*` 入口统一接入回退。

> **补丁文件位置说明**：这 3 处修复合并导出的补丁在测试机上为 `basalt-sm75-2080S-fixes.patch`（应用方式：在 `basalt-sm75/` 目录 `patch -p1 < basalt-sm75-2080S-fixes.patch` 后重编 `basalt` 目标）。如你需要开箱即用的合入版仓库，把该 `.patch` 文件发给我即可补进 `patches/` 和源码包。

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

**方式一：下载 Releases 发行包（推荐）**
前往 [Releases 页面](https://github.com/LANSW3315222/basalt-rtx20/releases) 下载最新 `basalt-rtx20-linux-kit-*.tar.gz`，解压后直接使用（含源码包、脚本、补丁与说明），可先用 `SHA256SUMS.txt` 校验完整性：

```bash
tar -xzf basalt-rtx20-linux-kit-*.tar.gz
cd basalt-rtx20-linux-kit
```

**方式二：直接克隆仓库**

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

> **真机实测结论（2080S 8GB）**：`kv=int8` + `spec=4` 本身就是稳定且最快的组合，可直接使用，不必长期停在 `SPEC=0`。

```bash
# 1) 开启 MTP 投机解码（2080S 实测 SPEC=4 最优，约 79 t/s vs SPEC=0 约 60 t/s；若草稿器异常可退回 SPEC=0）
SPEC=4 ./03-run-bringup.sh

# 2) 加大上下文（看显存占用决定，11G/22G 卡余量更多）
CTX=32768 ./03-run-bringup.sh
SPEC=4 CTX=32768 ./03-run-bringup.sh
```

API 地址：`http://127.0.0.1:8080/v1/chat/completions`（兼容 OpenAI），也兼容 Anthropic 接口，模型名 `qwen4-sm75`。可以直接接进你的 `ModelAggregator` 或任何 OpenAI 客户端。

---

## 6. 真实硬件实测结果（RTX 2080 Super 8GB，2026-12-30）

完整逐项数据见仓库内的 [**《RTX 2080 Super 8GB 实测报告》**](./BENCHMARK-2080S.md)。核心结论如下：

### 6.1 测试平台与一句话结论

- **显卡**：RTX 2080 Super 8GB（`sm_75`，48 SMs，opt-in 共享内存上限 64 KiB）；独占测试（`gpu` 按 nvidia-smi 物理编号选择）。
- **CPU / 内存 / 软件**：Xeon E5-2673 v3（24 线程 AVX2，无 AVX-512）/ 110 GiB RAM；驱动 615.71.09、CUDA 13.0、cuBLAS 13.0.2。
- **模型**：`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`（27.93 GiB）。
- **一句话结论**：**能跑，而且很快。** 8K~32K 上下文解码稳定 **76~81 t/s**（单轮最高 **87.93 t/s**），64K 仍有 **74.81 t/s**，长文档预填 **1190~1205 t/s**，峰值显存仅 **6.94~7.10 GiB**，`1+1`、Python `is_prime` 和长文档暗号找回全部通过。

### 6.2 最佳参数与关键基准

- **最佳参数**：`kv = int8`、`spec = 4`、`max-context = 16384 ~ 32768`、`vram-reserve-mib` 保持默认（不要降到 768 或以下，否则会压缩专家缓存降低命中率）。

| 配置 | 解码均值 t/s | 预填表现 | Needle 暗号找回 | 峰值显存 |
| --- | --- | --- | --- | --- |
| 8K · int8 · spec=0 | 59.51 ~ 61.46 | 803 ~ 811 t/s | 通过 | 6.94 ~ 7.00 GiB |
| **8K · int8 · spec=4** | **80.76**（单轮最高 87.93） | 805 t/s（长文档 ~1154 t/s） | 通过 | 6.99 GiB |
| **16K · int8 · spec=4**（确认轮 256 tok） | **76.08**（双轮 74.75 / 77.40） | 797 t/s（10,826 tok 时 1201 t/s） | 通过 | 6.99 GiB |
| **32K · int8 · spec=4**（Stage 2 / 确认轮） | **78.89 / 78.19** | 796 t/s（20,264 tok 时 1190 t/s） | 通过 | 6.98 GiB |
| **64K · int8 · spec=4** | **74.81** | 790 t/s（8K 长提示 1193 t/s） | 通过 | 6.99 GiB |

**与同机 2080S 其他引擎对比**（模型量化包不完全相同，属各自最优引擎包的实用对比）：

| 引擎与模型包 | 上下文 | 解码 t/s | 预填 t/s | 对比 |
| --- | --- | --- | --- | --- |
| **Basalt sm_75 + IQ3_XXS（本次）** | 32K, int8, spec=4 | **78.89** | 长文档 **1190~1200** | 基准 |
| Strata + UD-IQ4_XS | 32K, int8, mtp=off | 67.57（最高 71.04） | 925.8 | Basalt 快约 **16% ~ 20%** |
| Strata + UD-IQ3_XXS | 32K, int8, mtp=off | 60.13 | 1006.5 | Basalt 快约 **26% ~ 34%** |
| llama.cpp Vulkan + UD-IQ3_XXS | 16K, q4_0 KV | 30.65 | 399.1 | Basalt 约为其 **2.5 倍** |

为什么 8GB 卡能这么快：约 4.8 GiB 显存用于专家缓存（启动预填 4371 个槽位），decode 专家缓存命中率 **93~94.4%**，其余约 4~6% 走 PCIe / 内存专家池（AVX2 17 线程）；KV 使用弹性显存池，长上下文按需向专家缓存借槽。

### 6.3 参数调优规律（实测踩坑结论）

- **`spec=4` 是甜点**：`spec=0/2/4/6/8` 解码约为 `60 / 73 / 79~81 / 77 / 73` t/s；窗口再宽，8GB 卡的 verify 成本会抵消草稿收益。
- **KV 格式只推荐 `int8`**：
  - `fp16` KV **在 `sm_75` 加载失败**（`ChunkSmem` 约 71.7 KB 超 64 KiB 上限，报 `shared-memory opt-in failed`）；
  - `nvfp4` KV 虽能跑但只有 **71.15 t/s**（Turing 无硬件 FP4 加速，比 int8 慢约 10%）；`k8v4` 为 **73.64 t/s**。
- **保持默认弹性分配**：不要手动压低 `vram-reserve-mib` 或硬设 `prefill` 块大小（`pf1024` 短提示预填仅快 1.9%，解码反而降到 72.03 t/s）。
- **8GB 卡不要开 `residentExperts: true`**：放不下全部专家，保持默认专家池。

### 6.4 超长上下文（128K / 256K，无需 RoPE 外推）

模型原生支持 **1M 上下文**（`context_length = 1,048,576`，rope base 10,000,000；仅 1/4 层为 QSA 全注意力，其余为固定状态 GDN 线性注意力），`max-context` 直接设 `131072` / `262144` 即可，无需 yarn。测试在上下文 **12% / 50% / 85% 深度各埋 1 个随机暗号**：

| 配置 | 实际输入 tokens | 首字 TTFT / 预填 | 3 暗号找回 | 首次解码 | 同会话追问 TTFT / 解码 |
| --- | --- | --- | --- | --- | --- |
| 128K（`max-context=131072`） | 117,843 | 119.8 s / 983.8 t/s | **3/3 全中且顺序正确** | **63.72 t/s** | **0.58 s / 57.33 t/s**（缓存命中 117,839 tok） |
| 256K（`max-context=262144`） | 234,696 | 292.8 s / 801.6 t/s | **3/3 全中且顺序正确** | 55.17 t/s | 0.71 s / 52.79 t/s |
| **256K + `kv-resident: 32768`** | 234,696 | 286.2 s / 820.1 t/s | **3/3 全中且顺序正确** | **65.15 t/s（+18%）** | **0.68 s / 59.26 t/s（+12%）** |

- **超长上下文强烈建议加 `"kv-resident": 32768`**：每 QSA 层只在显存留 32K cells，其余 KV 放锁页内存流式读取，省出的约 2.3 GiB 显存还给专家缓存——首轮专家命中率从 56.5% 升到 **74.2%**，追问命中率从 77.1% 升到 **89.2%**，加载也更快（12 s vs 18 s）。
- **多轮前缀缓存极高效**：12 万 / 23.5 万 token 会话追加提问命中 **99.9%** 前缀缓存，首字延迟不到 **0.7 秒**。
- 8GB 卡实用甜点区间：**16K~128K 用纯显存 KV；到 256K 开启 `kv-resident`**。

### 6.5 多模态（图像理解）：零额外补丁一次点亮

配置中模型条目加 `"vision": "dynamic"`（无需 `basalt-vision` sidecar，兼容 OpenAI `image_url` 的 base64 格式）：

- **加载与显存**：含 2048×2048 图片预热，**24.0 秒加载**，峰值显存 **7.00 GiB**（与纯文本一致）。视觉权重常驻内存，编码时临时借用专家缓存槽位、编完归还。
- **编码耗时**：单图约 530~680 个合并视觉 token，编码 **610~740 ms**；同图二次请求命中缓存仅 **0.2 ms**。
- **6 项实测全部答对**（解码 **64~85 t/s**）：OCR+颜色识别（64.59 t/s）、图形精确计数 3/2/4（80.96 t/s）、柱状图数值与差值（85.17 t/s）、红绿灯状态与行为推理（69.57 t/s）、双图交叉问答（81.03 t/s，命中图片缓存）、2.4 万字长文+插图混合暗号找回（72.21 t/s，同时答对红灯与文中暗号）。

### 6.6 已知非致命回退（日志有 warning，不影响正确性）

- `hc_fused` 单块融合超连接读（需 98 KiB 共享内存）与 `mid_chain`（需 101,376 B）在 64 KiB 卡上自动走非融合内核；配合上述 HC8 修复结果正确。
- CPU 不支持 AVX-512 VNNI/VBMI 时自动使用 AVX2 专家内核；部分 dense 投影回退到 `native_mmvq`。

---

## 7. 如果出问题，把什么发给我？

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

---

## 许可证与致谢 / License & Credits

- 本仓库采用 [MIT License](./LICENSE)（遵循上游 Basalt 许可证，附带第三方依赖许可见源码包内 `THIRD_PARTY_LICENSES`）。
- 上游项目：[Basalt](https://github.com/)（MIT，Copyright © Jesús Gulfo）及社区分支 [`kfkhyustargazee/basalt-tesla-t4`](https://github.com/kfkhyustargazee/basalt-tesla-t4)。
- 本仓库包含移植补丁、Linux 一键脚本与 RTX 20 系真机测试报告；非官方原版项目。
- 更新记录见 [CHANGELOG.md](./CHANGELOG.md)。
