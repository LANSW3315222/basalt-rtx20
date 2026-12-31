#!/usr/bin/env bash
# Basalt sm_75 (RTX 20 系单卡) Linux 一键编译脚本
# 适用系统: Ubuntu 24.04 x86-64 (也兼容其他带 GCC 13 + CUDA 13 的 Linux)
# 用法:
#   ./01-build-linux.sh                 # 自动解压同目录的 basalt-sm75-src.tar.gz 并编译
#   ./01-build-linux.sh /path/to/src    # 指定已解压的源码目录
# 可选环境变量:
#   JOBS=8              编译并行数 (默认按内存大小自动限制, 防止 nvcc 并发导致 OOM)
#   GPU_INDEX=0         如果机器有多张卡, 指定要跑检查的 20 系卡序号
#   BUILD_TARGET=basalt 默认只编核心二进制 basalt (最快); 需要视觉可加 "basalt basalt-vision"
#   PIP_INDEX_URL=...   Python 包源, 国内可设为 https://pypi.tuna.tsinghua.edu.cn/simple
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${1:-}"

if [ -z "$SRC_DIR" ]; then
  SRC_DIR="$KIT_DIR/basalt-sm75"
  if [ ! -f "$SRC_DIR/CMakeLists.txt" ]; then
    TARBALL="$KIT_DIR/basalt-sm75-src.tar.gz"
    [ -f "$TARBALL" ] || { echo "错误: 找不到源码包 $TARBALL"; exit 1; }
    echo "==> 解压源码到 $SRC_DIR ..."
    tar -xzf "$TARBALL" -C "$KIT_DIR"
  fi
fi

[ -f "$SRC_DIR/CMakeLists.txt" ] || { echo "错误: $SRC_DIR 不是 Basalt 源码目录"; exit 1; }
SRC_DIR="$(cd "$SRC_DIR" && pwd)"

echo "============================================================"
echo " Basalt RTX 20 系 (sm_75) 单卡版 - 源码编译"
echo " 源码目录: $SRC_DIR"
echo "============================================================"

missing=()
command -v cmake   >/dev/null 2>&1 || missing+=(cmake)
command -v ninja   >/dev/null 2>&1 || missing+=(ninja-build)
command -v gcc-13  >/dev/null 2>&1 || missing+=(gcc-13)
command -v g++-13  >/dev/null 2>&1 || missing+=(g++-13)
command -v python3 >/dev/null 2>&1 || missing+=(python3)
command -v curl    >/dev/null 2>&1 || missing+=(curl)

# nvcc 查找
NVCC_BIN="$(command -v nvcc || true)"
if [ -z "$NVCC_BIN" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
[ -n "$NVCC_BIN" ] || missing+=(cuda-toolkit-13)

if [ "${#missing[@]}" -gt 0 ]; then
  echo "缺少构建工具: ${missing[*]}"
  echo "Ubuntu 24.04 安装基础依赖请执行:"
  echo "  sudo apt update && sudo apt install -y build-essential gcc-13 g++-13 cmake ninja-build python3 python3-venv python3-pip curl git"
  if [[ " ${missing[*]} " == *"cuda-toolkit-13"* ]]; then
    echo "还需要安装 CUDA 13 Toolkit (需 >= 13.0): https://developer.nvidia.com/cuda-downloads"
    echo "装好后确认 /usr/local/cuda/bin/nvcc 存在, 或重新打开终端后重试。"
  fi
  exit 1
fi

# 版本检查
CMAKE_VER="$(cmake --version | head -n1 | awk '{print $3}')"
echo "CMake: $CMAKE_VER (手动 cmake -S/-B 配置, 要求 >= 3.24)"
NVCC_OUT="$("$NVCC_BIN" --version | grep release || true)"
echo "nvcc: $NVCC_OUT"
NVCC_MAJOR="$(echo "$NVCC_OUT" | sed -nE 's/.*release ([0-9]+)\..*/\1/p')"
if [ -z "$NVCC_MAJOR" ] || [ "$NVCC_MAJOR" -lt 13 ]; then
  echo "错误: Basalt 要求 nvcc >= 13.0, 当前 nvcc 不满足。请安装 CUDA 13+ 并放到 PATH 最前。"
  exit 1
fi

# Python 版本检查 (需 3.12 ~ 3.14)
PYTHON_BIN="${PYTHON_BIN:-python3}"
PY_OK="$("$PYTHON_BIN" -c 'import sys; print(1 if (3,12) <= sys.version_info[:2] < (3,15) else 0)')"
if [ "$PY_OK" != "1" ]; then
  echo "错误: 需要 Python 3.12 ~ 3.14, 当前: $("$PYTHON_BIN" --version)"
  echo "Ubuntu 24.04 自带 python3 即为 3.12, 若改过默认 python3 可执行: PYTHON_BIN=python3.12 重试"
  exit 1
fi
export PATH="/usr/local/cuda/bin:$PATH"

# GPU 与驱动提示
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "==> 当前可见显卡:"
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader || true
  echo "    (本包编译架构为 sm_75, 主卡须 compute_cap = 7.5 的 RTX 20 系或 Tesla T4)"
fi

# 根据可用内存保守计算并行数, 避免 nvcc 大文件并发吃爆内存
RAM_MB="$(free -m | awk '/^Mem:/ {print $2}')"
NPROC="$(nproc)"
AUTO_JOBS=$(( NPROC < (RAM_MB / 2800) ? NPROC : (RAM_MB / 2800) ))
[ "$AUTO_JOBS" -lt 1 ] && AUTO_JOBS=1
JOBS="${JOBS:-$AUTO_JOBS}"
BUILD_TARGET="${BUILD_TARGET:-basalt}"
MODELS="${BASALT_MODELS:-qwen4exp}"

echo "==> 编译并行数: $JOBS (内存 ${RAM_MB} MB, CPU $NPROC 核); 模型架构: $MODELS; 目标: $BUILD_TARGET"

cmake -S "$SRC_DIR" -B "$SRC_DIR/build-sm75" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_C_COMPILER=gcc-13 \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DBASALT_MODELS="$MODELS" \
  -DBASALT_PYTHON_ENV=OFF \
  -DBUILD_TESTING=OFF

echo "==> 开始编译 (首次编译约 15~40 分钟, 取决于 CPU) ..."
cmake --build "$SRC_DIR/build-sm75" --target $BUILD_TARGET --parallel "$JOBS"

BIN="$SRC_DIR/bin/basalt"
[ -x "$BIN" ] || { echo "错误: 未找到编译产物 $BIN"; exit 1; }
echo "==> 编译产物: $BIN"
"$BIN" --version || true

# 建立与 uv.lock 严格一致的 .venv (Basalt doctor 会逐包核对 uv.lock 版本)
echo "==> 创建 .venv 并安装与 uv.lock 锁定版本一致的 Python 依赖 ..."
if [ ! -x "$SRC_DIR/.venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$SRC_DIR/.venv" || {
    echo "venv 创建失败, 请先运行: sudo apt install -y python3-venv"; exit 1;
  }
fi
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
DEPS_FILE="$(mktemp)"
"$PYTHON_BIN" - "$SRC_DIR" "$DEPS_FILE" <<'PYEOF'
import sys, tomllib
src, out = sys.argv[1], sys.argv[2]
with open(f"{src}/pyproject.toml", "rb") as f: py = tomllib.load(f)
with open(f"{src}/uv.lock", "rb") as f: lock = tomllib.load(f)
vers = {p["name"]: p.get("version", "") for p in lock.get("package", [])}
lines = []
for dep in py["project"]["dependencies"]:
    name = dep.split("==")[0].strip()
    v = vers.get(name, "")
    lines.append(f"{name}=={v}" if v else dep)
open(out, "w").write("\n".join(lines) + "\n")
print("锁定依赖:", ", ".join(lines))
PYEOF

"$SRC_DIR/.venv/bin/python" -m pip install --index-url "$PIP_INDEX_URL" --upgrade pip
"$SRC_DIR/.venv/bin/python" -m pip install --index-url "$PIP_INDEX_URL" -r "$DEPS_FILE"
rm -f "$DEPS_FILE"

echo "==> 运行静态 PTX/架构检查 (如有) ..."
if [ -f "$SRC_DIR/tools/t4_compat_check.py" ]; then
  "$PYTHON_BIN" "$SRC_DIR/tools/t4_compat_check.py" --summary || echo "(静态检查有提示, 不影响二进制已生成)"
fi

echo "==> 运行 basalt doctor 预检 ..."
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU_INDEX:-0}}" "$BIN" doctor || echo "doctor 提示上述问题; 请留意驱动/CUDA/cuBLAS 项"

echo "============================================================"
echo " 编译完成! 二进制: $BIN"
echo " 下一步:"
echo "   1) ./02-download-model.sh      # 下载 IQ3_XXS 模型包 (约 28 GiB, 带断点续传)"
echo "   2) ./03-run-bringup.sh         # 首跑测试 (spec=0, 不加载草稿器)"
echo "============================================================"
