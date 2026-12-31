# Changelog

All notable changes to this project are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Known Work Remaining for v0.1.0
- Merge the 3 hardware-verified sm_75 source fixes (QSA 64 KiB shared-memory fallback, prefill Q8_0 TMA fallback to cuBLAS FP16, non-cluster HC8 down/up kernels) into `patches/` and `basalt-sm75-src.tar.gz`.

## [0.1.0-rc.1] - 2026-12-31

### Added
- One-click Linux build script (`01-build-linux.sh`) targeting `qwen4exp` on `sm_75` with CUDA 13 / GCC 13.
- Model download script (`02-download-model.sh`) with resume and SHA256 verification via `hf-mirror.com`.
- Smoke-test launch script (`03-run-bringup.sh`) with health check and OpenAI-compatible chat verification.
- Four initial `sm_75` host routing / kernel patches (`patches/0001`, `patches/0002`, and combined patch): portable GDN verify path for `< sm_90`, disabling `sm_90+` expert tile formats, early rejection of NVFP4 / MXFP8 packs in prefill, and portable FP32 FMA BF16×Q8_1 MMVQ fallback.

### Verified on Hardware
- Brought up on **RTX 2080 Super 8GB** (Ubuntu 24.04, driver 615.71.09, CUDA 13.0) with `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`:
  - Decode: 76–81 t/s mean at 8K–32K (80.76 t/s at 8K, up to 87.93 t/s single run), 74.81 t/s at 64K.
  - Prefill: 1190–1205 t/s on long documents; peak VRAM 6.94–7.10 GiB.
  - Long context: 128K / 256K native context with 3/3 needle retrieval; `kv-resident: 32768` boosts 256K decode to 65.15 t/s.
  - Vision: `vision: dynamic` works without extra patches (all 6 image tests passed, peak VRAM 7.00 GiB).
- Full benchmark report included (`BENCHMARK-2080S.md`).

### Known Limitations
- Requires 3 additional source fixes on real hardware (see README Section 2 and `BENCHMARK-2080S.md`); they are not yet bundled into `basalt-sm75-src.tar.gz` in this release candidate.
- `kv=fp16` is unsupported on `sm_75` (exceeds 64 KiB shared memory); use `kv=int8`.
- Official NVFP4 model packs are not supported on RTX 20 series.
