---
name: Bug report / 问题反馈
about: Report build, load, or inference issues on RTX 20 series (sm_75)
title: "[sm_75] "
labels: bug
---

## Environment / 环境
- GPU model & VRAM / 显卡型号与显存（如 RTX 2060 6G / 2080 Ti 11G / 2080S 8G）:
- Compute capability (must be 7.5):
- Ubuntu version & kernel (`uname -r`):
- Driver version & `nvcc --version` (must be CUDA 13.0+):
- CPU & RAM / 内存大小:

## What happened / 问题现象
<!-- Build error, load abort, MMU fault, garbled output... -->

## Logs / 关键日志
Please run inside `basalt-rtx20-linux-kit` and paste the output (or attach files):

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader
tail -n 200 server.log
```

Also attach `run-config.json` and the exact command / env vars used (`SPEC`, `CTX`, `GPU_INDEX`, etc.).
