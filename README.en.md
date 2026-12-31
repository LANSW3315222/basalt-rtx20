<p align="right"><a href="./README.md">简体中文</a> | <strong>English</strong></p>

# Basalt RTX 20 Series (sm_75) Single-Card Experimental Build — Linux Build & First-Run Kit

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
  - **Verification status**: these patches passed file-by-file static source review; **they have not yet been compiled and inference-tested on a real RTX 20 series GPU** (the dev machine is a Mac without an NVIDIA GPU). The first round requires compiling on your Linux machine and sharing the runtime logs.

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

Clone this repository (or download it as a ZIP) and copy it to your Linux machine.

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

```bash
# 1) Enable MTP speculative decoding (noticeable speedup; if draft kernels aren't adapted for sm_75, fall back to SPEC=0)
SPEC=4 ./03-run-bringup.sh

# 2) Increase context size (depends on free VRAM; 11 GB / 22 GB cards have more headroom)
CTX=32768 ./03-run-bringup.sh
SPEC=4 CTX=32768 ./03-run-bringup.sh
```

API endpoint: `http://127.0.0.1:8080/v1/chat/completions` (OpenAI-compatible), also compatible with the Anthropic API, model name `qwen4-sm75`. You can plug it directly into `ModelAggregator` or any OpenAI-compatible client.

---

## 6. If Something Goes Wrong — What to Send Me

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
