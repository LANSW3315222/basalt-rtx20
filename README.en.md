<p align="right"><a href="./README.md">简体中文</a> | <strong>English</strong></p>

# Basalt RTX 20 Series (sm_75) Single-Card Experimental Build — Linux Build & First-Run Kit

<p align="center">
  <a href="https://github.com/LANSW3315222/basalt-rtx20/releases"><img src="https://img.shields.io/github/v/release/LANSW3315222/basalt-rtx20?include_prereleases&label=release" alt="Release"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
  <img src="https://img.shields.io/badge/platform-Linux%20(Ubuntu%2024.04)-orange" alt="Platform">
  <img src="https://img.shields.io/badge/CUDA-13.0%2B%20%7C%20sm__75%20%28Turing%29-lightgrey" alt="CUDA / Arch">
</p>

This kit provides patched source code and one-click build/test scripts for running **Basalt on a single NVIDIA RTX 20-series GPU acting as the sole/main card (NVIDIA Turing `sm_75`) on Linux (Ubuntu 24.04)**.

---

## 1. Current Status (Honest Disclaimer — No Overclaiming)

- **Upstream Basalt (official)**: the main card is restricted to Blackwell GPUs only (RTX 50 series `sm_120`, DGX/RTX Spark `sm_121`). Official single-card support for RTX 20 series does not exist to date.
- **RTX 30 / 40 series single-card operation already works** via community forks (not official upstream):
  - 40 series (Ada `sm_89`): [`KurrynDev13/Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada) (prebuilt Win/Linux binaries in `v0.12.0-ada.1`), or [`FahadAlAlawi/Basalt-RTX40`](https://github.com/FahadAlAlawi/Basalt-RTX40).
  - 30 series (Ampere `sm_86`): [`Nevern1y/Basalt-Ampere-Next`](https://github.com/Nevern1y/Basalt-Ampere-Next) (prebuilt Win/Linux binaries), [`Artiik373/amperite`](https://github.com/Artiik373/amperite).
- **RTX 20 series single-card operation (what this kit does)**:
  - Based on [`kfkhyustargazee/basalt-tesla-t4`](https://github.com/kfkhyustargazee/basalt-tesla-t4) (commit `29b03e9`, a port of Basalt v0.11.0 to `sm_75`). Tesla T4 shares compute capability `7.5` (`sm_75`) with RTX 2060/2070/2080/2080 Ti. That upstream branch already implements many `sm_75` kernels (`SM75=true` MMQ/M8N8K16 kernels for IQ experts, IQ DP4A MMVQ, Turing `window_gemm` for BF16/NVFP4, FP8-to-FP16 Tensor Core `m16n8k8` GEMM, non-TMA fallback for GDN prompt, etc.), and its author claims all 696 Ninja targets compile — **but has not run inference on real hardware**.
  - **On top of that, we audited the host-side launch dispatch code** and fixed several "launch-rejection / runtime trap" routing gaps that single-card Qwen4 MoE hits (details in the next section — not compile errors, but startup blockers).
  - **Verification status**: the kit's bundled patches originally passed static source review; on **2026-12-30 this was compiled, brought up, and fully benchmarked on a real RTX 2080 Super 8GB (`sm_75`)** (Qwen4-35B-A3B IQ3_XXS, up to 80.76 t/s mean / 87.93 t/s peak single-run decode, ~1200 t/s long-context prefill).
  - **Important prerequisite**: beyond the kit patches, getting it to actually run on hardware requires **3 additional `sm_75` source fixes** (see the end of Section 2 and Section 6). These 3 fixes are **not yet bundled into `patches/` or `basalt-sm75-src.tar.gz` in this repo**; compiling the current repo source as-is will fail at load or runtime (details at the end of Section 2).

---

## 2. What This Patch Changes (4 small changes, leaving Blackwell paths untouched)

The patches target the `qwen4exp` model architecture (**Qwen4-35B-A3B** and **Qwen3.8-Flash-Next**) execution paths on `sm_75`:

1. **`include/basalt/kernels/gdn_window.hpp`** (core blocker fix)
   - Original code: `dec_gdnf_mode()` hardcoded to return `3`, forcing verification-window GDN calls onto kernels that require `sm_90+` clusters (which immediately error out with `exit(1)` below `sm_90`).
   - Changed to return `0` when `BASALT_CUDA_CC < 90`, automatically routing to the repo's built-in portable pure-CUDA GDN path (`gdn_conv_l2_*` / `gdn_ab_multi` / `gdn_step_norm_*` in `verify_kernels.cu`, verified to have zero traps and zero cluster dependencies).
2. **`src/models/qwen4exp/decode/verify/expert_resources.cpp`**
   - `tile_format()` returns `0` for `< sm_90`, preventing expert tensor Tile kernels (`sm_90+` only) from being selected on `sm_75`. Plain IQ/Q4_K packs already use `native_expert_grouped` (DP4A grouped expert kernels, already implemented for `sm_75`).
3. **`src/models/qwen4exp/prefill/layout.cpp`**
   - Rejects NVFP4 and pure MXFP8 expert packs early during the prefill planning stage with a clear message, instead of hitting Blackwell-only FP4/FP8 Tensor Core traps mid-run.
   - **This means you CANNOT use official NVFP4 model packs with this RTX 20 kit!** Use the **IQ3_XXS** pack from section 4.
4. **`src/kernels/cuda/native_mmvq.cu`**
   - Original `native_bf16_mmvq` internally calls `__trap()` on `< sm_80`. Added a pure FP32 FMA `BF16 × Q8_1` portable MMVQ kernel (each warp handles one row × column 32-value block dot product; mathematically equivalent, no Tensor Core dependency).
   - If MXFP8 MMVQ (`type=46`) is invoked on a device `< sm_80`, it now throws a clear error instead of trapping the GPU.

### ⚠️ 3 Additional Fixes Required on Real Hardware (Not Yet Merged into This Repo’s `patches/`)

On an RTX 2080 Super 8GB, applying only the 4 kit patches above still crashes at load or runtime. Hardware testing identified and fixed 3 root causes:

1. **QSA attention shared memory exceeds the 64 KiB limit (`shared-memory opt-in failed` abort after loading)**
   - Files: `src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc`, `qsa_dec_attn_body.inc`
   - Cause: `sm_75` allows at most **64 KiB (65,536 B)** opt-in dynamic shared memory per block, whereas `verify_attn` uses `VSmem<4>` (84,992 B) and draft wide-window `DSmem` (~80 KB).
   - Fix: query `cudaDevAttrMaxSharedMemoryPerBlockOptin` at runtime; when `VSmem<VSTG_ONE>` doesn't fit, fall back to `verify_attn<1, VNW_ONE, 2, SEG>` (`STG=2`, `VSmem<2>` = 51,200 B). Guard the draft wide-window branch with the same check so it falls back to the existing `attn_chunk_v2` path.
2. **Prefill Q8_0 TMA GEMM unsupported on `sm_75` (immediate prefill exit)**
   - Files: `src/models/qwen4exp/prefill/gemm.cu`, `projection.cpp`
   - Cause: `all_q8` and the `kQ8_0` special case hardcode `q8_multi` (TMA INT8 GEMM), which only exists on `sm_90+`.
   - Fix: under `BASALT_CUDA_CC < 90`, disable both TMA special cases so they fall back to the built-in `dequant_f16` → FP16 staging → cuBLAS FP16 (FP32 accumulation) path (~1200 t/s measured prefill).
3. **Missing non-cluster fallback for HC down/up 8-bit copies (layer 29 Xid 13 MMU Fault + silent wrong values on layers 1–28)**
   - Files: `src/models/qwen4exp/kernels/fused_gr_body.inc`, `fused_gr.cu`, `include/basalt/models/qwen4exp/kernels/fused_gr.hpp`, `src/models/qwen4exp/kernels/gr.cu`
   - Cause: in single-GPU `hc8_only()` mode, `layer_plan` keeps only 2.25 MiB INT8 copies of `hc_*_down/up` in the arena (no BF16 matrices), while `hc8_gr_read_multi` returns `false` for `< sm_90` and no non-cluster fallback exists. Execution falls into BF16 `fused_gr` kernels reading 4 MiB from 2.25 MiB INT8 buffers — layers 1–28 silently misread data, and layer 29 crosses the slab boundary into unmapped pages (MMU Fault).
   - Fix: implemented non-cluster `gr_down_hc8_kernel` / `gr_up_hc8_kernel` (read INT8 codes + f16 scales directly, FP32 accumulation, 4 KiB dynamic smem per token, zero extra `cudaMalloc`, CUDA Graph capture-safe), wired into all three `gr_read*` entry points whenever `hc8_view(w_down)` matches.

> **Patch file note**: the exported combined patch for these 3 fixes is `basalt-sm75-2080S-fixes.patch` on the test machine (apply inside `basalt-sm75/` via `patch -p1 < basalt-sm75-2080S-fixes.patch`, then rebuild the `basalt` target). It is not in this repository yet; the 3 fixes are summarized here so the failure modes are transparent.

---

## 3. Hardware Requirements

| Item | Requirement & Notes |
|---|---|
| **GPU** | Any RTX 20 series card (2060/2060S/2070/2070S/2080/2080S/2080 Ti) or Tesla T4. `compute_cap` must equal **7.5**. |
| **VRAM** | **8 GB** can be tried (hot experts resident in VRAM, rest offloaded to RAM/cache); **11 GB (2080 Ti) / 12 GB / 16 GB / 22 GB modded cards** are much more comfortable. |
| **System RAM** | **≥ 32 GB strongly recommended** (for Qwen4-35B-A3B IQ3_XXS, the model pack is 27.93 GiB; experts that don't fit in VRAM are computed from system RAM). If you only have **16 GB RAM**, keep `8192` context and `SPEC=0` on the first run and close other memory-heavy apps; experts may partially spill to SSD and speed will drop. |
| **CPU** | x86-64 with **AVX2** (build requires **GCC 13+**; Ubuntu 24.04's default gcc-13 works out of the box). |
| **Disk** | Model pack is ~**28 GiB**; build directory + intermediate files are ~**8–15 GB**. Reserve at least **50 GB** free. |
| **Software** | Ubuntu 24.04 x64, **NVIDIA driver R580+ (CUDA 13 capable)**, **CUDA 13.0+ Toolkit (nvcc + cuBLAS)**, CMake ≥ 3.24, Ninja, Python 3.12. |

> **Driver & CUDA 13 note**: RTX 20 series fully supports the CUDA 13 runtime (CUDA 13 still supports `sm_75`), but you must install the R580 (or newer) driver plus the CUDA 13 Toolkit. If your machine currently runs a CUDA 12.x driver, check your kernel / Secure Boot configuration before upgrading.

---

## 4. Up and Running in 3 Steps (run on an Ubuntu 24.04 machine)

**Option A: Download a Release package (recommended)**

Go to the [Releases page](https://github.com/LANSW3315222/basalt-rtx20/releases) and download `basalt-rtx20-linux-kit-*.tar.gz`. Verify against `SHA256SUMS.txt` and extract:

```bash
tar -xzf basalt-rtx20-linux-kit-*.tar.gz
cd basalt-rtx20-linux-kit
```

**Option B: Clone the repository directly**

```bash
git clone https://github.com/LANSW3315222/basalt-rtx20.git
cd basalt-rtx20/basalt-rtx20-linux-kit
chmod +x 01-build-linux.sh 02-download-model.sh 03-run-bringup.sh

# Step 0: Make sure build dependencies are installed (skip if already installed)
sudo apt update
sudo apt install -y build-essential gcc-13 g++-13 cmake ninja-build python3 python3-venv python3-pip curl

# Step 1: Build (auto-extracts source, produces bin/basalt and .venv)
# For slow PyPI connections in China, prepend:
# PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
./01-build-linux.sh
```

- Compiles only the core `basalt` binary and only the `qwen4exp` model (Qwen4/Flash-Next), skipping tests and the other 10 model architectures — this greatly cuts compile time (typically 15–40 minutes depending on CPU core count).
- If you only have 16 GB RAM and worry about OOM during build, limit parallelism manually: `JOBS=4 ./01-build-linux.sh`.
- If the machine has multiple NVIDIA GPUs (e.g. a 30/40-series card alongside), specify the RTX 20 card for preflight check: `GPU_INDEX=1 ./01-build-linux.sh`.

```bash
# Step 2: Download model (defaults to hf-mirror.com, supports resume + SHA256 verification)
./02-download-model.sh
# If you can connect to Hugging Face directly: HF_ENDPOINT=https://huggingface.co ./02-download-model.sh
```

Default download: [`DjsantiX/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Basalt`](https://huggingface.co/DjsantiX/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Basalt) (27.93 GiB, `IQ3_XXS` + MTP draft model — the author built this pack for 16 GB VRAM + modest RAM machines).

```bash
# Step 3: First-run smoke test (safest flags: spec=0 disables draft model, kv=int8, context 8192)
./03-run-bringup.sh
```

- The script first runs `basalt config check`, then starts the server, waits for model loading (`/health` returns `"loaded": true`), automatically sends a Chinese test prompt and prints the reply.
- **Success criteria**: you see a normal Chinese reply like "2 / 1+1 等于 2", and the server stays running and reachable at `http://127.0.0.1:8080`.

---

## 5. Speeding Up / Tuning After the Base Model Works

Only try these after Step 3 produces normal output — change one thing at a time so problems are easy to isolate:

> **Measured on 2080S 8GB**: `kv=int8` + `spec=4` is stable and fastest out of the box; you do not need to stay on `SPEC=0`.

```bash
# 1) Enable MTP speculative decoding (SPEC=4 measured best on 2080S: ~79 t/s vs ~60 t/s at SPEC=0; fall back to SPEC=0 if unstable)
SPEC=4 ./03-run-bringup.sh

# 2) Increase context size (depends on free VRAM; 11 GB / 22 GB cards have more headroom)
CTX=32768 ./03-run-bringup.sh
SPEC=4 CTX=32768 ./03-run-bringup.sh
```

API endpoint: `http://127.0.0.1:8080/v1/chat/completions` (OpenAI-compatible), also compatible with the Anthropic API, model name `qwen4-sm75`. You can plug it directly into `ModelAggregator` or any OpenAI-compatible client.

---

## 6. Measured Results on Real Hardware (RTX 2080 Super 8GB, 2026-12-30)

Full per-run tables are in **[`BENCHMARK-2080S.md` (Chinese full report)](./BENCHMARK-2080S.md)**. Summary of key results:

### 6.1 Test Platform & Verdict

- **GPU**: RTX 2080 Super 8GB (`sm_75`, 48 SMs, 64 KiB opt-in shared memory limit), tested exclusively (`gpu` selects by nvidia-smi physical index).
- **CPU / RAM / Software**: Xeon E5-2673 v3 (24 threads, AVX2, no AVX-512) / 110 GiB RAM; driver 615.71.09, CUDA 13.0, cuBLAS 13.0.2.
- **Model**: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt` (27.93 GiB).
- **Verdict**: **It works, and it is fast.** Decode is consistently **76–81 t/s** from 8K to 32K context (peak single run **87.93 t/s**), **74.81 t/s** even at 64K, long-document prefill **1190–1205 t/s**, peak VRAM only **6.94–7.10 GiB**. `1+1`, Python `is_prime`, and needle-in-haystack retrieval all passed.

### 6.2 Optimal Settings & Key Benchmarks

- **Best settings**: `kv = int8`, `spec = 4`, `max-context = 16384 ~ 32768`, keep `vram-reserve-mib` at default (do NOT lower it to 768 or below — it shrinks the expert cache and hurts decode).

| Config | Decode mean t/s | Prefill | Needle retrieval | Peak VRAM |
| --- | --- | --- | --- | --- |
| 8K · int8 · spec=0 | 59.51 – 61.46 | 803 – 811 t/s | Pass | 6.94 – 7.00 GiB |
| **8K · int8 · spec=4** | **80.76** (peak run 87.93) | 805 t/s (~1154 t/s on long prompt) | Pass | 6.99 GiB |
| **16K · int8 · spec=4** (confirmation, 256 tok) | **76.08** (runs 74.75 / 77.40) | 797 t/s (1201 t/s at 10,826 tok) | Pass | 6.99 GiB |
| **32K · int8 · spec=4** (Stage 2 / confirmation) | **78.89 / 78.19** | 796 t/s (1190 t/s at 20,264 tok) | Pass | 6.98 GiB |
| **64K · int8 · spec=4** | **74.81** | 790 t/s (1193 t/s at 8K prompt) | Pass | 6.99 GiB |

**Compared with other engines on the same 2080S** (quant packs differ, so this is a practical best-of-engine comparison, not bit-identical weights):

| Engine & quant pack | Context | Decode t/s | Prefill t/s | Comparison |
| --- | --- | --- | --- | --- |
| **Basalt sm_75 + IQ3_XXS (this kit)** | 32K, int8, spec=4 | **78.89** | long doc **1190–1200** | baseline |
| Strata + UD-IQ4_XS | 32K, int8, mtp=off | 67.57 (peak 71.04) | 925.8 | Basalt **~16–20% faster** |
| Strata + UD-IQ3_XXS | 32K, int8, mtp=off | 60.13 | 1006.5 | Basalt **~26–34% faster** |
| llama.cpp Vulkan + UD-IQ3_XXS | 16K, q4_0 KV | 30.65 | 399.1 | Basalt **~2.5× faster** |

Why an 8 GB card achieves this: ~4.8 GiB VRAM holds the expert cache (4371 slots pre-filled by routing profile at startup), achieving a **93–94.4% decode expert cache hit rate**, with the remaining 4–6% served over PCIe from RAM experts (17 AVX2 threads); KV uses an elastic VRAM pool that borrows expert-cache slots on demand.

### 6.3 Tuning Rules (Measured)

- **`spec=4` is the sweet spot**: `spec=0/2/4/6/8` decode ≈ `60 / 73 / 79–81 / 77 / 73` t/s. Beyond spec=4, verify cost on an 8 GB card outweighs draft gains.
- **Use `kv=int8` only**:
  - **`fp16` KV fails to load on `sm_75`** (`ChunkSmem` ~71.7 KB exceeds 64 KiB: `shared-memory opt-in failed`).
  - `nvfp4` KV loads but only reaches **71.15 t/s** (~10% slower than int8 — no hardware FP4 on Turing); `k8v4` reaches **73.64 t/s**.
- **Keep default elastic sizing**: don't lower `vram-reserve-mib` or force `prefill` chunk size (`prefill: 1024` gave only +1.9% short prefill and dropped decode to 72.03 t/s).
- **Do NOT enable `residentExperts: true` on 8 GB cards**: all experts don't fit in VRAM; keep the default expert pool.

### 6.4 Long Context (128K / 256K, No RoPE Scaling Needed)

The model natively supports **1M context** (`context_length = 1,048,576`, rope base 10,000,000; only 1/4 of layers are full QSA attention, the rest are fixed-state GDN linear attention). Setting `max-context` to `131072` / `262144` requires **no YaRN/linear scaling**. Three random needles were hidden at **12% / 50% / 85% depth**:

| Config | Input tokens | First-token TTFT / prefill | 3 needles found | First decode | Follow-up TTFT / decode |
| --- | --- | --- | --- | --- | --- |
| 128K (`max-context=131072`) | 117,843 | 119.8 s / 983.8 t/s | **3/3 in correct order** | **63.72 t/s** | **0.58 s / 57.33 t/s** (117,839 tok cached) |
| 256K (`max-context=262144`) | 234,696 | 292.8 s / 801.6 t/s | **3/3 in correct order** | 55.17 t/s | 0.71 s / 52.79 t/s |
| **256K + `kv-resident: 32768`** | 234,696 | 286.2 s / 820.1 t/s | **3/3 in correct order** | **65.15 t/s (+18%)** | **0.68 s / 59.26 t/s (+12%)** |

- **Strongly recommend `"kv-resident": 32768` for very long context**: keeps 32K cells per QSA layer in VRAM and streams the rest from pinned RAM, freeing ~2.3 GiB VRAM back to the expert cache — first-round expert hit rate rises from 56.5% to **74.2%**, follow-up hit rate from 77.1% to **89.2%**, and load time drops from 18 s to **12 s**.
- **Prefix caching is extremely efficient**: follow-up turns on 120K / 235K token sessions reuse **99.9%** of prefix tokens, with **< 0.7 s** first-token latency.
- Practical sweet spot on 8 GB: **16K–128K with pure VRAM KV; enable `kv-resident` at 256K**.

### 6.5 Multimodal (Vision): Works Out of the Box with Zero Extra Patches

Add `"vision": "dynamic"` to the model entry in the config JSON (no `basalt-vision` sidecar needed; compatible with OpenAI `image_url` base64 data URLs):

- **Load & VRAM**: **24.0 s load** including a 2048×2048 warmup image; peak VRAM **7.00 GiB** (same as text-only). Vision weights stay in RAM and temporarily borrow expert-cache arena slots only during image encoding.
- **Encoding speed**: ~530–680 merged vision tokens per image, encoded in **610–740 ms**; cached re-requests take **0.2 ms**.
- **All 6 vision tests passed** (decode **64–85 t/s**): OCR + color recognition (64.59 t/s), exact shape counting 3/2/4 (80.96 t/s), bar chart values/differences (85.17 t/s), traffic-light state & action reasoning (69.57 t/s), two-image cross-referencing (81.03 t/s with image cache hits), and a ~24K-character document with an embedded image needle test (72.21 t/s — got both the traffic light and hidden code right).

### 6.6 Known Non-Fatal Fallbacks (Warnings in Log, Correct Output)

- `hc_fused` (needs 98 KiB smem) and `mid_chain` (needs 101,376 B smem) automatically fall back to unfused kernels on 64 KiB cards; with the HC8 fix above, outputs remain correct.
- CPUs without AVX-512 VNNI/VBMI use AVX2 expert kernels; some dense projections fall back to `native_mmvq`.

---

## 7. If Something Goes Wrong — What to Send Me

This release is a **first-time bring-up on real RTX 20 hardware**. If model loading or first inference errors out, exits, or outputs garbled text, **don't blindly retry over and over**. Pack and send me the following so I can produce a precise next revision:

```bash
cd basalt-rtx20-linux-kit
# 1) Hardware and driver info
nvidia-smi > hw-info.txt
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader >> hw-info.txt
free -h >> hw-info.txt

# 2) Launch and runtime logs (critical!)
tail -n 200 server.log > last-server-log.txt

# 3) For build failures, also save the last 100 lines of 01-build-linux.sh output
```

Send me `hw-info.txt`, `last-server-log.txt`, and the generated config file `run-config.json`. From those I can pinpoint whether the issue is VRAM planning (KV floor), a specific operator (kernel name / CUDA error code in the log), or a numerical precision problem, and give you the next patch revision.

### Quick Troubleshooting

- **Error `nvcc is CUDA 12.x, and Basalt needs CUDA 13`**: your default PATH points to an older CUDA. Run `export PATH=/usr/local/cuda-13.0/bin:$PATH` (adjust to your actual install path) before re-running `01-build-linux.sh`.
- **Error `g++-13 not found`**: run `sudo apt install -y gcc-13 g++-13`.
- **Missing `python3-venv` / `ensurepip`**: run `sudo apt install -y python3-venv`.
- **Doctor reports Python package version mismatch**: do not manually upgrade numpy/jinja inside `.venv`; re-running `01-build-linux.sh` restores exact pinned versions from `uv.lock`.
- **Want to re-apply patches onto a clean upstream tree**: `basalt-sm75-src.tar.gz` already contains the patches applied. If you have a clean repo of your own, apply `git am < patches/0001-*.patch` followed by the remaining patch files in `patches/`.

---

## License & Credits

- Licensed under the [MIT License](./LICENSE), matching upstream Basalt (see `THIRD_PARTY_LICENSES` in the source bundle for bundled dependencies).
- Based on Basalt (MIT, Copyright © Jesús Gulfo) and the community branch [`kfkhyustargazee/basalt-tesla-t4`](https://github.com/kfkhyustargazee/basalt-tesla-t4). Unofficial community port — not affiliated with official Basalt.
- Release history: [CHANGELOG.md](./CHANGELOG.md).
