# Basalt RTX 20 系（sm_75）在 RTX 2080 Super 8GB 上的实测报告

> 测试对象：`<kit>/basalt-sm75/`（Basalt `sm_75` 社区分支源码）  
> 目标显卡：**GPU 1 `NVIDIA GeForce RTX 2080 Super` 8GB（`sm_75` / computeCap 7.5，48 SMs，单块最大可 opt-in 动态共享内存 65,536 B）**  
> 测试日期：2026-12-30  
> 状态：**已完成源码修复、真机点亮、正确性验证、Stage 1/2/3 共 18 组基准测试，以及 UDMAX 原样命令的真实启动验证。**

> 本文档已隐去与推理无关的本机环境信息，并将本机绝对路径替换为占位符（`<kit>`、`<model-dir>`、`<bench-dir>` 等）。
---

## 一、一句话结论

**能跑，而且很快。** 经 3 处 `sm_75` 兼容性源码修复后，Basalt 在 **RTX 2080 Super 8GB** 上稳定运行 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`：

- **最佳一键参数**：`kv = int8`、`spec = 4`、`max-context = 16384 ~ 32768`、`vram-reserve-mib` 留默认（不要降到 768 或以下）。
- **解码速度**：8K~32K 上下文稳定在 **76~81 t/s**（多次双轮均值 78.89 / 80.76 t/s，单轮最高 **87.93 t/s**）；**64K 上下文也能跑**，仍有 **74.81 t/s**。
- **预填速度**：800 token 提示词约 **805 t/s**（首字延迟约 1.06 s）；3K~20K token 长文档稳定在 **1190~1205 t/s**。
- **正确性**：`1+1`、Python `is_prime` 代码题全部答对，从 3K 到 2 万 token 长文档里埋藏的随机暗号（`紫电-XXXX`）**每次全部精确找回**。
- **对比 2080S 现有基线**：
  - 比 **Strata `UD-IQ4_XS`（67.57 t/s）** 快约 **16% ~ 20%**；
  - 比 **Strata `UD-IQ3_XXS`（60.13 t/s）** 快约 **26% ~ 34%**（即便 Basalt 关闭 MTP 的 `spec=0` 也有 59.5~61.5 t/s，基本持平）；
  - 是 **llama.cpp Vulkan（30.65 t/s）** 的约 **2.5 倍**。
  - 预填在 8K 长文档下（~1190 t/s）也领先 Strata 基线（926~1007 t/s）和 llama.cpp Vulkan（399 t/s）。
- **峰值显存**：稳定在 **6.94 ~ 7.10 GiB**（约 7100~7270 MiB），不会 OOM 冲击桌面。

---

## 二、测试环境与对比口径（诚实说明差异）

| 项目 | 配置 |
| --- | --- |
| 被测显卡 | GPU 1 RTX 2080 Super 8GB（`sm_75`），通过 `CUDA_VISIBLE_DEVICES=1` 或 Basalt 内部 `gpu` 选择独占测试 |
| 对照显卡 | GPU 0 RTX 3080 Ti Laptop 16GB（本次测试未使用，仅作环境对照） |
| CPU / 内存 | Xeon E5-2673 v3（24 线程，支持 AVX2，**不支持** AVX-512 VNNI/VBMI）/ 110 GiB RAM |
| 驱动 / CUDA | NVIDIA `615.71.09`；本地解压版 CUDA `13.0` 工具链编译，cuBLAS `13.0.2.14` |
| Basalt 模型 | `<model-dir>/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`（**27.93 GiB**，SHA256 `bf3734c5...d5254d` 已校验），GSQ-RCO `IQ3_XXS` 量化 |
| 模型结构要点 | 48 层（36 层 GDN 线性注意力 + 12 层 QSA 全注意力，每 4 层 1 个 QSA），`hc=4`，`hc_lr=256`，隐藏宽 2048 |

**对比口径说明（重要）**：
1. **模型文件不完全相同**：Strata 基线用的是 Unsloth GGUF `UD-IQ4_XS`（29.8 GiB）与 `UD-IQ3_XXS`（26.8 GiB）；Basalt 用的是 `.basalt` 包的 GSQ-RCO `IQ3_XXS`（27.93 GiB）。二者架构同为 Qwen4-35B-A3B，但量化配方不同，基线对比属于“同机同卡、各自最优引擎包”的实用对比，而非严格逐位同权重量化对比。
2. **架构路线不同**：Strata/llama.cpp 基线主要靠 CPU/GPU 专家卸载或显存缓存；Basalt 把专家缓存放进约 4.8 GiB 显存（启动时按路由频率画像预填 4371 个槽位），实测 **decode 专家缓存命中率高达 93~94.4%**，其余约 4~6% 通过 PCIe/RAM 专家池（约 9.3 GiB RAM、AVX2 17 线程）补齐；同时 KV 是**弹性显存池**（长上下文按需向专家缓存借显存，不浪费预留空间）。这就是 Basalt 能在 8GB 卡上同时做到低延迟和高吞吐的根本原因。
3. **速度测量口径**：Basalt 由 OpenAI `/v1/chat/completions` SSE 流式接口实测，解码速度 = `(completion_tokens - 1) / (末token时间 - 首token时间)`，每次用全新随机 nonce 前缀避免前缀缓存（约 860 token 提示词，预填 ~1.06s 无缓存复用）；长提示词预填速度 = `prompt_tokens / TTFT`。下文同时列出 Stage 1（生成长度 128）、Stage 2（生成长度 192）、Stage 3 确认轮（生成长度 256）数据。

---

## 三、源码补丁清单（已写入本机源码，调试代码已全部清理）

导出的标准补丁文件（已验证对原始未修改源码 `patch -p1 --dry-run` 100% 干净通过）：

- **补丁文件**：`basalt-sm75-2080S-fixes.patch`（副本在 `<bench-dir>/basalt-sm75-2080S-fixes.patch`）
- 重新应用方法：在 `basalt-sm75/` 目录执行 `patch -p1 < basalt-sm75-2080S-fixes.patch` 后重新 `cmake --build build-sm75 --target basalt`。

### 补丁 1：修复 QSA 注意力在 `sm_75` 64 KiB 共享内存上限下的 `opt-in failed` 崩溃
- **涉及文件**：
  - `src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc`
  - `src/models/qwen4exp/kernels/qsa_dec_attn_body.inc`
- **原始症状**：模型加载完成、分配 KV 后 `std::abort()`，报 `qsa_dec_attn: shared-memory opt-in failed: invalid argument`。
- **根因**：`sm_90` 卡通常有 227 KB opt-in 共享内存，而 `sm_75` 只有 **64 KiB（65,536 B）**。`n_rows==1` 的 `verify_attn` 使用 `VSmem<4>`（84,992 B），草稿宽窗注意力 `DSmem`（约 80 KB）也都超过 64 KiB，调用 `cudaFuncSetAttribute` 必失败。
- **修法**：新增运行时 `max_optin_smem()` 缓存查询设备真实 `cudaDevAttrMaxSharedMemoryPerBlockOptin`：
  - 若容纳不下 `VSmem<VSTG_ONE>`，回退到 **`verify_attn<1, VNW_ONE, 2, SEG>`（`STG=2`，`VSmem<2>` = 51,200 B，双缓冲流水完整保留）**；
  - 草稿宽窗分支增加 `max_optin_smem() >= sizeof(DSmem)` 判断，放不下时落入已有的普通 `attn_chunk_v2` 路径。

### 补丁 2：Prefill 的 Q8_0 TMA GEMM 在 `sm_75` 无支持，回退到反量化 + cuBLAS FP16
- **涉及文件**：
  - `src/models/qwen4exp/prefill/gemm.cu`
  - `src/models/qwen4exp/prefill/projection.cpp`
- **原始症状**：模型能装入显存，但预填阶段立即退出：`prefill q8: TMA GEMM unsupported on sm_75 (requires Hopper/Blackwell sm_90+)`。
- **根因**：`all_q8`（全 Q8_0 输出）与 `Gemm::native`/`native_bf16` 里的 `kQ8_0` 特判硬编码走 `q8_multi`（TMA INT8 GEMM），TMA 在 `sm_90` 以下不存在。
- **修法**：用 `#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 90` 关闭这两处 Q8_0 TMA 特判，使其自然落入仓库自带的 **`dequant_f16`（支持 Q8_0 块反量化）→ FP16 权重暂存 → cuBLAS FP16（FP32 累加）** 通用路径。实测长提示词预填可达 **1200 t/s**，完全不慢。

### 补丁 3（最关键）：修复 HC down/up 只剩 8-bit 副本时无回退导致的第 29 层越界崩溃（Xid 13 MMU Fault）
- **涉及文件**：
  - `src/models/qwen4exp/kernels/fused_gr_body.inc`（新增非 cluster HC8 内核与回退入口）
  - `src/models/qwen4exp/kernels/fused_gr.cu`（头文件、`cuda_fp16.h`、按 shape 分发 `fused_gr_read_hc8`）
  - `include/basalt/models/qwen4exp/kernels/fused_gr.hpp`（声明）
  - `src/models/qwen4exp/kernels/gr.cu`（`gr_read` 的 HC8 回退分支）
- **原始症状**：预填短提示词成功，进入 decode 后第 29 层门铃永远不响：`verify: layer 29 never rang (an illegal memory access was encountered)`，`dmesg` 报 `Xid 13 Graphics SM Warp Exception: MMU Fault`（跨多个 SM 同时出错）。非 serve 最小命令（`--spec 4`）约 10 秒 100% 复现。
- **根因链（这是个上游隐藏的正确性地雷，不只是显存越界）**：
  1. `load/layer_plan.cpp:98-106`：在单卡且 `hc8_only()` 为真时，**故意不把 `hc_*_down/up` 的 BF16 矩阵放进显存 arena**，只保留它们的 INT8 8-bit 副本（代码 2 MiB + f16 scale 128 KiB = **2.25 MiB（`0x220000`）每个矩阵**，指针间距实测正是 `0x220000`）。而 `hc_*_inject` 不在跳过列表中，仍是真 BF16（64 KiB）。
  2. `WeightRef` 留给读者的 `w_down`/`w_up` 指针实际指向这些 **INT8 副本的首地址**（即 `hc8_view` 注册表的 key）。
  3. `hc8_gr.cu:321-337` 的 `hc8_gr_read_multi` 在 `< sm_90` 直接 `return false`——注释写着“fall back to the non-cluster GPU kernel”，**但代码里根本没有这个非 cluster 回退**！于是直接跌进把 `w_down`/`w_up` 当 `const uint16_t*`（BF16）读取的 `fused_gr` 普通内核。
  4. 这些 BF16 内核会按 4 MiB 去读只有 2.25 MiB 的 INT8 张量：**前 28 层其实一直在把 INT8 字节当 BF16 误读、并多读后面 1.75 MiB 的邻居数据**——只是恰好落在显存池已映射页内，没崩但**数值早已是错的**；到第 29 层 `w_up` 越界跨越内存池 slab 边界，读到未映射虚拟页，触发 MMU Fault。`gr_up_multi_kernel` 正是读 `w_up` 的内核（映射内存探针证实第 29 层 stamp `0, 27, 28` 完成、stamp `1` 未完成）。
- **修法**：在 `fused_gr_body.inc` 内实现真正的**非 cluster HC8 读取回退**（复用各 shape 的 `N/HC/D/LR` 常量）：
  - 复用原 `gr_norm_multi_kernel` 计算归一化与 `xn`；
  - 新增 `gr_down_hc8_kernel`：直接读取 INT8 codes（`uint2` 每次 8 个值）与对应 f16 scale（每 32 值一个 scale），在寄存器展开为 FP32 点积；`inject` 行仍按原逻辑读 BF16 `w_inject`；动态共享内存每 token 仅 4 KiB（最大 32 KiB），远低于 48 KiB 默认上限；
  - 新增 `gr_up_hc8_kernel`：同样直接读 `w_up` 的 INT8 codes + f16 scales 点积，保留 pending write（`apply`）与 `R_out` 回写；
  - 三个公开入口 `fused_gr_read_multi`、`fused_gr_read`、`gr_read` 在 `hc8_gr_read_multi` 返回 false 且 `hc8_view(w_down)` 命中时统一走该回退。
  - **优点**：零额外 `cudaMalloc`（8GB 卡显存已满且 CUDA Graph 捕获中禁止 `cudaMalloc`）、完全捕获安全、权重读取带宽比 BF16 还省一半。修复后 1/2/3-token verify 窗口图一次捕获成功，生成的文本经正确性测试与补丁前预期完全吻合。

### 已做的非源码环境处理（让二进制自包含）
- 把 CUDA 13.0 的 `libcublas.so.13`（52 MiB）与 `libcublasLt.so.13`（515 MiB）复制到了 `basalt-sm75/bin/` 下（权限 0644，属主为当前用户）。
- 这样运行时只需 `LD_LIBRARY_PATH=.../basalt-sm75/bin` 即可（引擎对 cuBLAS 是运行时 `dlopen`），**不再依赖 `/tmp` 下的 CUDA 解压目录**，也恰好满足 UDMAX 的 `binDir/libcublas.so.13` 检测。
- 所有临时诊断补丁（锁页映射内存 stamp 探针、WDBG 指针打印、16 GB GPU core dump 文件）均已删除/还原，生产基准用的就是干净二进制。

---

## 四、已知未修复的边界与引擎侧非致命回退（供 kit 作者参考）

1. **`kv = fp16` 在 sm_75 上仍无法加载（已知限制，建议直接用 `int8`）**
   - 实测错误：`qwen4-sm75 did not load: qsa_dec_attn: shared-memory opt-in failed: invalid argument; SIGABRT in idle`（`bench.py` 干净捕获并记录，不影响后续用例）。
   - 原因：FP16 KV 的分块注意力内核（`ChunkSmem`，FP16 瓦片 `ROW` 尺寸较大）动态共享内存超过 64 KiB（约 71.7 KB），与 INT8 KV 不同分支。
   - 为什么可以不修：`int8` KV 在 sm_75 上不仅显存减半，而且实测速度最快（78.89 vs nvfp4 71.15 / k8v4 73.64），没有任何理由选 `fp16` KV。
2. **`sm_75` 上默认关闭的融合路径（日志有 warning，但都是设计内回退，不影响正确性）**：
   - `hc_fused` 单块融合超连接读：要求 98 KiB 共享内存，2080S 上 64 KiB 装不下 -> 走 `fused_gr`（现已接我们的 HC8 非 cluster 内核）。
   - `mid_chain`（GDN 中间链融合持久内核）：要求 101,376 B 共享内存 -> 日志提示 `the unfused kernels run`。
   - CPU 专家：Xeon E5-2673 v3 无 AVX-512 VNNI/VBMI -> 默认用 AVX2 专家内核（`pool=17`）。
   - 部分 dense 投影：`dense_tc` 在若干量化类型组合（types 1/12、4/14 等）回退到 `native_mmvq`；device-planned MoE tail 因专家格式未覆盖而关闭。
   - 即便有这些回退，凭借专家缓存命中率（93~94%）+ MTP（接受率约 65~75%）+ 弹性 KV，整体速度依然大幅领先 Strata。

---

## 五、实测数据总表

### 5.1 Stage 1（`kv=int8` 基本点亮 + `spec=0` vs `spec=4` + 暗号找回）
结果文件：`<bench-dir>/stage1-v5-results.json`（`genTokens=128`）

| 用例 | 加载耗时 | 解码均值 t/s | 双轮解码 t/s | 预填均值 t/s | Needle 暗号 | Needle 实测 token / 预填 | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8K · int8 · spec 0 | 21.0 s | 59.51 | 57.70 / 61.31 | 811.3 | **通过** | 3,071 tok / 1160 t/s | 6.94 GiB |
| 16K · int8 · spec 0 | 27.0 s | 61.46 | 59.83 / 63.09 | 803.6 | **通过** | 7,460 tok / 1204 t/s | 7.00 GiB |
| 8K · int8 · spec 4 | 18.0 s | **80.76** | 73.59 / **87.93** | 805.2 | **通过** | 3,071 tok / 1154 t/s | 6.99 GiB |
| 16K · int8 · spec 4 | 18.0 s | **75.46** | 72.09 / 78.83 | 802.6 | **通过** | 6,800 tok / 1189 t/s | 6.99 GiB |

- 16K `spec=4` 长提示词附加测试：`4,060` token 预填 `1176.5 t/s`（TTFT 3.45s），解码 **81.12 t/s**。
- 4 个用例的回答正文均正确：`1+1等于2`；`is_prime` 输出正确的 Python 素数判断代码；暗号输出精确包含 `紫电-2302 / 0756 / 0937 / 8087`（随机 4 位数字，无法猜测）。

### 5.2 Stage 2（参数与 KV 格式调优矩阵）
结果文件：`<bench-dir>/stage2-v1-results.json`（`genTokens=192`）

| 用例 | KV / 参数变化 | 解码均值 t/s | 预填均值 t/s | Needle | 长提示词附加表现 | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- |
| 8K · spec 2 | spec 2 | 73.06 | 810.9 | 通过 | — | 6.96 GiB |
| **8K · spec 4** | 基准 | **78.90** | 807.8 | — | — | 6.99 GiB |
| 8K · spec 6 | spec 6 | 76.91 | 807.6 | 通过 | — | 7.09 GiB |
| 8K · spec 8 | spec 8 | 72.78 | 802.0 | 通过 | — | 7.10 GiB |
| **32K · int8 · spec 4** | 上下文 32K | **78.89** | 796.2 | **通过**（16,205 tok，预填 1191.9 t/s） | 8,062 tok 预填 **1200.1** t/s、解码 **76.44** t/s | 6.98 GiB |
| **64K · int8 · spec 4** | 上下文 64K | **74.81** | 789.8 | **通过**（20,264 tok，预填 1185.9 t/s） | 8,061 tok 预填 **1193.0** t/s、解码 **73.41** t/s | 6.99 GiB |
| 8K · fp16 · spec 4 | KV fp16 | **加载失败** | — | — | 原因：`shared-memory opt-in failed`（超 64 KiB） | — |
| 32K · k8v4 · spec 4 | KV k8v4 | 73.64 | 765.5 | 通过（16,205 tok） | — | 7.09 GiB |
| 8K · nvfp4 · spec 4 | KV nvfp4 | 71.15 | 795.2 | — | — | 6.99 GiB |
| 8K · spec 4 · vr768 | `vram-reserve-mib: 768` | 75.25 | 804.6 | — | 显存峰值降到 6.76 GiB，但专家缓存变小拖慢解码 | 6.76 GiB |
| 8K · spec 4 · pf1024 | `prefill: 1024` | 72.03 | 822.5 | — | 短提示词预填仅 +1.9%，默认弹性分块（自动借缓存到 4096）已足够好 | 6.98 GiB |

**调优规律**：
- **MTP `spec=4` 是甜点**：`spec=0` 约 60 t/s，`spec=2` 73 t/s，`spec=4` 79~81 t/s，`spec=6` 77 t/s，`spec=8` 73 t/s。窗口再宽，8GB 卡上 verify 验证成本上升抵消了草稿收益。
- **KV 选 `int8`**：最快且全上下文稳定；`nvfp4` 在 Turing 上虽能跑（71 t/s），但缺少硬件 FP4 加速反而比 INT8 慢约 10%。
- **不要手动压低 `vram-reserve-mib` 或硬设 `prefill` 块大小**：默认配置已自动按弹性缓存分配预填分块与专家槽位，手动调小预留显存反而降低命中率。

### 5.3 Stage 3 最佳配置确认轮（生成长度 256 tokens，消除短生成统计噪声）
结果文件：`<bench-dir>/stage3-confirm-results.json`

| 用例（均为 `kv=int8, spec=4`） | 解码均值 t/s | 双轮解码 t/s | 短提示词预填均值 | Needle（实测 token 数） | 长提示词压测（pt / pre / dec） | 峰值显存 |
| --- | --- | --- | --- | --- | --- | --- |
| 8K | 76.16 | 73.24 / 79.09 | 806.4 t/s | 通过（3,071 tok） | — | 6.99 GiB |
| 16K | **76.08** | 74.75 / 77.40 | 797.0 t/s | 通过（10,826 tok，预填 1201 t/s） | 6,076 tok / 1191 t/s / **76.83 t/s** | 6.99 GiB |
| 32K | **78.19** | **80.33** / 76.05 | 792.6 t/s | 通过（20,264 tok，预填 1190 t/s） | 8,063 tok / 1192 t/s / **75.0 t/s** | 6.98 GiB |

### 5.4 与 2080S 上其他引擎基线横向对比

| 引擎与模型 | 上下文 / 关键参数 | 解码 t/s | 预填 t/s | 峰值显存 | 来源 |
| --- | --- | --- | --- | --- | --- |
| **Basalt sm_75 + IQ3_XXS（本次修复）** | **32K, kv=int8, spec=4** | **78.89（确认轮 78.19）** | 796（长文档 **1190~1200**） | **6.98 GiB** | 本次 Stage 2/3 |
| **Basalt sm_75 + IQ3_XXS（8K 最高均值）** | 8K, kv=int8, spec=4 | **80.76**（单轮最高 87.93） | 805 | 6.99 GiB | 本次 Stage 1 |
| Basalt sm_75 · 关投机（`spec=0`） | 16K, kv=int8, spec=0 | 61.46 | 804（长文档 1204） | 7.00 GiB | 本次 Stage 1 |
| Strata + UD-IQ4_XS | 32K, kv=int8, r768, mtp=off | 67.57（多次最高 71.04） | 925.8 | 6.82 GiB | 本机 2080S 历史测速基线 |
| Strata + UD-IQ3_XXS | 32K, kv=int8, r1024, mtp=off | 60.13 | 1006.5 | 6.58 GiB | 同上 |
| llama.cpp Vulkan + UD-IQ3_XXS | 16K, q4_0 KV, `--n-cpu-moe 32 --moe-cache-mib 1024` | 30.65 | 399.1 | 6.60 GiB | 同上 |

---

## 六、UDMAX 接入兼容性结论（本次只读核对，未修改生产 UDMAX 代码）

核对了 `<UDMAX-dir>/UDMAX-2.5.3/src/backend/engines/basaltAdapter.js`、`src/backend/hardwareRecommend.js` 与 `src/backend/launchDoctor.js`，并做了 **Node `buildCommand` 干跑**和**完全按 UDMAX 生成配置真机启动**的双重验证。

### 6.1 好消息：手动导入本地二进制 + 手动填参数，现在就能在 UDMAX 里跑！

用 UDMAX `basaltAdapter.buildCommand` 生成的以下参数做测试：
- `exePath`：`<kit>/basalt-sm75/bin/basalt`
- `launch`：`{ gpuIds: '1', kv: 'int8', maxContext: 32768, spec: '4', maxRunning: 1, vision: 'off', port: 18260 }`

验证结果：
- `buildCommand` 返回 **`warnings: []`（0 警告）**；
  - `cwd` 正确找到含 `pyproject.toml` 和 `.venv/bin/python` 的 `basalt-sm75` 根目录（`findBundleRoot` 正常）；
  - `LD_LIBRARY_PATH` 包含 `bin` 目录（我们已把 `libcublas.so.13`、`libcublasLt.so.13` 放进去），不再需要外部 `/tmp` CUDA 路径；
  - `modelEntry.gpu` 写入 `1`：**Basalt 源码 `gpu_select.cpp` 的 `gpu` 参数语义是 nvidia-smi 物理编号 token，内部自己映射成 `CUDA_VISIBLE_DEVICES`**（`apply_gpus` 会调 `set_env("CUDA_VISIBLE_DEVICES", ...)`），所以不设 `CUDA_VISIBLE_DEVICES` 也能精确选中 GPU1（2080S）；
  - `spec` 写成字符串 `"4"`（`basaltAdapter.js:206`）实测 Basalt 正常解析（日志 `requested-spec=4`）。
- UDMAX `doctorArgs` 使用的 `basalt --gpu-plan` 实测 **`rc=0`**，输出正确 JSON（`"smi":1, "name":"RTX 2080 Super"`）。
- **真机 E2E**：不设 `CUDA_VISIBLE_DEVICES`、`LD_LIBRARY_PATH` 只给 `bin` 目录，原样用上述配置文件启动 `serve --config ... --vision off`：**18.1 秒加载成功**，发“1+1等于几”返回 **`1+1 等于 2。`**，停止后显存干净释放。

### 6.2 仍然存在的 4 个 UDMAX 代码阻断点（如果不改代码，用户不能点“一键推荐/自动修复/自动匹配变体”）

1. **变体架构判定不认 sm_75（`basaltAdapter.js`）**
   - `VARIANT_REPOS`（第 8~13 行）只有 `win-x64`（Blackwell）、`win-x64-ada`、`win-x64-ampere`、`win-x64-3060`，没有 Turing/sm_75 仓库。
   - `recommendedVariantForHw`（第 36~44 行）对 cc<8 一律返回 `'win-x64-ampere'`。
   - `compatibility`（第 101~134 行）要求 ampere 变体 `cc >= 8.0 && cc < 9.0`，因此在 2080S 上恒返回 `{level:'bad', ok:false}`（已用 Node 实测确认）。
   - `tagline`（第 67 行）写死“支持 RTX 30 / 40 / 50 系”；`selectAssets`（第 149~154 行）只下载 `linux-x64.tar.gz` 官方包（Linux 上没有 Turing 预编译包，必须像本次一样本地源码编译后导入）。
   - **建议改法**：新增本地编译变体（如 `'linux-x64-sm75'`，或 `variant = 'local-sm75'`），不走 GitHub 下载资产，而允许用户导入本地编译目录/二进制；当二进制所在构建的算力与目标卡匹配（或用 `--gpu-plan` 实测能选该卡）时，`compatibility` 返回 `ok: true`。

2. **一键推荐与一键修复会强行改选别的显卡（`hardwareRecommend.js` 与 `launchDoctor.js`）**
   - `hardwareRecommend.js:43` 写死“Basalt 社区分支最低要求 Ampere (sm_80)，RTX 20 系及以下请用 llama.cpp / Strata”，`ok: false`。
   - `hardwareRecommend.js:406-411`：`supported = gpus.filter(g => gpuCc(g) >= 8.0 ...)` —— 即使用户显式指定了 GPU1（2080S），只要同机有支持 sm_80+ 的卡（本机 GPU0 3080Ti），就会触发 `已自动改选兼容显卡` 把 `targets` 改成 GPU0！
   - `launchDoctor.js:738-747`：生成 `id: 'gpu-arch-mismatch', severity: 'error', autoFixable: true`，一键自动修复（`autoRepair`）同样会把显卡切到另一张卡。
   - 注：`diagnose` 在 `core.js` 中是独立自检入口（`launchDoctor.diagnose` / `autoRepair`），直接手动填参数点启动本身不会被 `buildCommand` 拦截；但点了“一键检查 → 自动修复”就会被改错显卡。
   - **建议改法**：当选中的变体为本地 sm_75 编译变体时，`gpuCompatForEngine` 放行 `cc >= 7.5`（本分支编译产物确为 `sm_75`），`hardwareRecommend` 与 `launchDoctor` 均不要再把显式选择的 7.5 卡改走。

3. **一键推荐参数对 8GB sm_75 不适用（`hardwareRecommend.js:545-555`）**
   - 当前写死的 Basalt 推荐（源自 16 GiB Muse-Glimmer STQ 模型实测）：
     - `kv: 'nvfp4'`：在 2080S 上虽然能跑，但只有 71.15 t/s，比 `int8`（78.89 t/s）慢约 10%；
     - `vramReserveMib: 1200`：偏高，8GB 卡会挤占专家缓存槽位（默认约 1024 MiB 已足够）；
     - `spec`：只有 `totalGiB >= 14 && maxContext <= 16384` 才给 `'4'`，导致 8GB 卡被默认推荐成 `spec=''`（`spec=0` 只有 ~60 t/s，白白丢掉 30% 速度）；
     - `maxContext`：8GB 给 8192，实测 `int8` 下 32K 上下文都有 78.9 t/s 且显存峰值不变（弹性 KV 自动借专家缓存槽位）。
   - **建议改法**：为 8GB `sm_75` 本地变体单独给推荐 patch：
     `kv: 'int8'`、`maxContext: 16384`（或 `32768`）、`spec: '4'`、`maxRunning: 1`、`vision: 'off'`、`vramReserveMib` 留默认（不填或 1024）、`residentExperts: false`、`gpuIds: '1'`（用户所选卡）。

4. **不要给 8GB 卡推 `residentExperts: true`**
   - 8GB 显存放不下全部专家；`residentExperts: false`（或缺省自动池）是正确选择。我们的实测峰值显存约 7.0 GiB，余量安全。


---

## 七、给用户的简明使用建议与后续可选操作

### 方式 A：现在立刻在命令行 / UDMAX 手动使用（零额外改动）
- 二进制：`<kit>/basalt-sm75/bin/basalt`
- 模型：`<model-dir>/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt`
- 推荐配置文件示例（`gpu: 1` 就是 2080S）：
  ```json
  {
    "version": 2,
    "models": [
      {
        "model": "<model-dir>/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt",
        "alias": "qwen4-sm75",
        "gpu": 1,
        "kv": "int8",
        "max-context": 32768,
        "max-running": 1,
        "spec": "4"
      }
    ],
    "server": { "host": "127.0.0.1", "port": 18260 }
  }
  ```
  启动：
  ```bash
  cd <kit>/basalt-sm75
  LD_LIBRARY_PATH="$PWD/bin" ./bin/basalt serve --config 上述.json --python "$PWD/.venv/bin/python" --vision off
  ```

### 方式 B：向 UDMAX 正式集成（本次未擅自改生产代码）
如果你希望 UDMAX 里勾选 GPU1（2080S）点 Basalt「一键推荐」就能得到上面这套最优参数、且不再报 `gpu-arch-mismatch` 或自动改选到 3080Ti，我可以按上面第 6.2 节的位置做一个**最小范围的补丁**（新增一个 `local-sm75` 本地变体选项 + 针对该变体的 `compatibility` 放行与专属推荐参数分支），不碰其他引擎与 Blackwell/Ampere 逻辑。

### 给 kit 作者的反馈摘要（可直接转发）
1. `hc8_gr_read_multi` 在 `< sm_90` 直接 `return false`，但单卡 `layer_plan` 默认 `hc8_only()` 已把 BF16 down/up 从 arena 移除——fall-through 到 BF16 `fused_gr` 会**把 INT8 当 BF16 静默读错并在内存池边界 MMU Fault**。建议在上游也补一个非 cluster 的 HC8 down/up 内核（本补丁文件 `basalt-sm75-2080S-fixes.patch` 已提供可直接工作的实现）。
2. `qsa_dec_attn` 的 `verify_attn` 固定 `STG=4`（85 KB）与 draft `DSmem`（~80 KB）在 64 KiB opt-in 的 Turing 卡上触发 `opt-in failed` abort；建议按运行时 `cudaDevAttrMaxSharedMemoryPerBlockOptin` 回退 `STG=2` 并跳过超限 draft 分支。
3. Prefill `all_q8` / `kQ8_0` 硬编码 `q8_multi` TMA 路径；建议对 `< sm_90` 直接走已有的 `dequant_f16` + cuBLAS FP16。
4. `kv=fp16` 的 `ChunkSmem` 在 64 KiB 卡上仍超限（`fp16` KV opt-in 失败），建议在 smem 不足的设备上自动降 `ROW` 或提示改用 `int8` KV。

---

## 八、测试结束后的机器状态核验（全部恢复正常）

- **无残留测试进程**：无任何 `basalt` 测试进程残留，测试占用的显存已完全释放。
- **无残留 systemd 任务/定时器**：所有测试均通过 `systemd-run --collect` 运行并已退出，临时定时器此前已全部清理；`systemctl` 中无任何 `basalt-*` unit/timer 残留。
- **磁盘空间安全**：排查过程中 CUDA core dump 曾短暂产生 16 GB 文件导致根分区占满，已**立即删除该文件**并清理下载的 `.deb` 安装包缓存；根分区恢复 **20 GB 可用**（与测试前一致），<data-disk> 保持 **50 GB 可用**。
- **保留的测试产物**（均小文件，便于复现与追溯）：
  - 实测报告与补丁：`<desktop>/Basalt-sm75-2080S实测报告.md`、`basalt-sm75-2080S-fixes.patch`
  - 基准脚本与 JSON/日志：`<bench-dir>/`（`stage1-v5-*`、`stage2-v1-*`、`stage3-confirm-*`、`bench.py`、`run_stage.sh`）
  - 编译工具链与运行库：源码内 `build-sm75/` 与 `bin/basalt`（含旁边自带的 cuBLAS 13 `.so`），`/tmp/cuda130-root/` 保留供增量重编使用（约占用几百 MB，如不需要重编可删）。


---

## 九、128K / 256K 超长上下文与多模态补测（2026-12-30 16:15–16:29 实测）

### 9.1 前提：模型原生支持 1M 上下文，128K / 256K 无需外推
从 `.basalt` 内嵌 `meta` 段读取的模型元数据：
- `qwen4exp.context_length = 1,048,576`（**原生训练上下文 1M**），`rope.freq_base = 10,000,000`；
- 40 层中仅 10 层为 QSA 全注意力（`layer % 4 == 3`，`full_attention_interval=4`），其余 30 层为 GDN 线性注意力（状态大小固定、不随上下文增长）。
因此 `max-context` 直接开到 `131072` / `262144` 均在原生训练范围内，**无需 `--rope-scaling yarn/linear`**；且 KV 总量（int8）很小，配合弹性借槽机制，8GB 显存即可承载。

### 9.2 128K / 256K 实测结果（GPU1，`kv=int8`、`spec=4`）
测试方法：在三份长日志的 **12% / 50% / 85% 深度**分别埋入 3 个不同的随机暗号（格式 `紫电-XXXX`），一次提问要求按顺序全部列出；随后在同一会话内追问生成 320 token，测量超长上下文下的真实解码速度与前缀缓存复用。

| 用例（配置） | 加载耗时 | 峰值显存 | 实际输入 tokens | 首字 TTFT / 预填速度 | 3 暗号找回（12/50/85%） | 首次解码 | 同会话追问 TTFT / 解码 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **128K**（`max-context=131072`） | 18.0s | **6.99 GiB** | **117,843** | **119.8s / 983.8 t/s**（全程 1257→988 t/s） | ✅ **3/3 全中且顺序正确** | **63.72 t/s** | **0.58s / 57.33 t/s**（缓存 117,839 tokens） |
| **256K**（`max-context=262144`） | 18.0s | **6.99 GiB** | **234,696** | **292.8s / 801.6 t/s** | ✅ **3/3 全中且顺序正确** | **55.17 t/s** | **0.71s / 52.79 t/s**（缓存 234,692 tokens） |
| **256K + KV 流式**（`kv-resident=32768`） | **12.0s** | 7.02 GiB | **234,696** | **286.2s / 820.1 t/s** | ✅ **3/3 全中且顺序正确** | **65.15 t/s（+18%）** | **0.68s / 59.26 t/s（+12%）** |

- **256K 纯显存弹性 KV**：KV 容量上限 3.2 GiB（`kv 0.2/3.2GiB cuda1 elastic`），按需向专家缓存借槽；首轮生成时专家缓存命中率 **56.5%**（PCIe 专家流量占 36.1%），追问时随 KV 增长趋稳回升至 **77.1%**。
- **强烈推荐：超长上下文搭配 `kv-resident`**：设置 `"kv-resident": 32768` 后，每 QSA 层只留 32K cells 在显存（日志 `kv 0.5/0.9GiB`），其余 KV 放在锁页内存中流式读取，省出的约 2.3 GiB 显存留给专家缓存——首轮专家命中率从 **56.5% 提升到 74.2%**、追问命中率从 **77.1% 提升到 89.2%**，首轮解码从 55.17 提升到 **65.15 t/s**、追问解码从 52.79 提升到 **59.26 t/s**，加载也更快（12s vs 18s）。
- **多轮前缀缓存极其高效**：12 万 / 23.5 万 token 的会话追加提问，前缀缓存分别命中 **117,839 / 234,692 tokens**（99.9%），只需增量预填一百多个新 token，**首字延迟不到 0.7 秒**。
- **极限参考**：本次测到上下文容量的 90%（11.8 万 / 23.5 万 token）以留出充足生成空间；模型原生上限 1M，但 8GB 卡继续向 512K~1M 扩展时 KV 借槽会进一步压缩专家缓存、PCIe 换入换出开销会上升，**2080S 8GB 实用甜点区间为 16K~128K（纯显存 KV），超长到 256K 建议开 `kv-resident`**。

### 9.3 多模态（图像理解）实测：零额外补丁一次点亮
配置：模型条目 `"vision": "dynamic"`（引擎进程内编码，读取模型文件内自带 `vision/mmproj`，902,821,632 B ≈ 861 MiB，`qwen3vl_merger` 投影器），`kv=int8`、`spec=4`、`max-context=32768`。

- **加载与显存**：含 2048×2048 灰度图预热编码在内，**24.0 秒加载完成**，峰值显存 **7.00 GiB**（与纯文本一致）。视觉编码权重常驻 pinned/pageable 内存，每张图编码时**临时借用专家缓存槽位**（arena 按需分配）、编完即归还；`src/vision/` 已内置 `__CUDA_ARCH__ >= 750` 的 Turing 内核路径，未触发任何 sm_90+ 指令错误。
- **视觉编码耗时**（server 日志 `media_ms`）：单图约 530~680 个合并后视觉 token，编码仅 **610~740 ms**；同一图片再次请求命中缓存时 **`media_ms` 仅 0.2 ms**。多模态开启方式完全兼容 OpenAI `image_url` 的 `data:image/png;base64,...` 格式。

| 多模态用例 | 图片/输入规模 | TTFT | 图片编码耗时 | 解码速度 | 结果 |
| --- | --- | --- | --- | --- | --- |
| OCR + 颜色识别（深蓝底白字 `BASALT-2080S` + 红圆 + 黄星） | 1 图，700 prompt tokens | 2.06s | 708.8 ms（640 视觉 tokens） | 64.59 t/s | ✅ 字符串、红圆、黄星全对 |
| 图形精确计数（3 红圆、2 蓝方、4 绿三角） | 1 图，732 prompt tokens | 1.95s | 740.3 ms（682 视觉 tokens） | 80.96 t/s | ✅ **3 / 2 / 4 全部数对** |
| 柱状图理解（A=35, B=85, C=50, D=70） | 1 图，617 prompt tokens | 1.85s | 625.8 ms（560 视觉 tokens） | 85.17 t/s | ✅ 答对 B 最高=85、D 比 C 高 20 |
| 红绿灯状态与行为推理 | 1 图，575 prompt tokens | 1.71s | 610.1 ms（532 视觉 tokens） | 69.57 t/s | ✅ 答对“红灯亮、停车等待” |
| 双图交叉问答（图1 文字 + 图2 灯色） | 2 图，1,226 prompt tokens | 2.06s | 两图均命中缓存（0.2 ms） | 81.03 t/s | ✅ 分别准确对应两图内容 |
| **长文 + 插图混合暗号**（约 2.4 万字日志，正中间插红绿灯图，暗号藏文中） | 1 图 + 24,598 prompt tokens | 20.85s（预填 1179.9 t/s） | 即时 | 72.21 t/s | ✅ 同时答对“红灯”与文中暗号 `紫电-0132` |

- 注：计数用例中模型还主动指出了“第三个红色圆形与第一个蓝色正方形有部分重叠，但各自计数”的细节，视觉定位细致度较好。
- **UDMAX 中开启方式**：`launch.vision` 设为 `'dynamic'` 时，`basaltAdapter.js:219` 会透传 `--vision dynamic` 给 `serve`（Python server 的 `VISION_MODES` 含 `dynamic`），或在配置 JSON 的模型条目写 `"vision": "dynamic"`。无需 `basalt-vision` sidecar 可执行文件。

### 9.4 补测产物与机器状态（16:29 完成）
- 扩展测试脚本与结果：`<bench-dir>/long_vision_bench.py`、`stage4-extended-jobs.json`、`stage4-extended-results.json`、`stage4-extended.log`、`server-{vis32k-dynamic-spec4,c128k-int8-spec4,c256k-int8-spec4,c256k-int8-kvres32k-spec4}.log`，测试用图片保存在 `<bench-dir>/test-images/`。
- 机器状态已全部恢复：无任何残留 `basalt` 进程、systemd unit 或临时定时器；根分区保持 20 GB 可用、办公盘保持 50 GB 可用。
