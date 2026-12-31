#!/usr/bin/env bash
# 下载适配 20 系 (非 NVFP4) 的 Qwen4-35B-A3B IQ3_XXS 模型包, 带断点续传和 SHA256 校验
# 默认走 hf-mirror.com (国内直连更稳); 若你的网络可直连 Hugging Face, 可加:
#   HF_ENDPOINT=https://huggingface.co ./02-download-model.sh
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-$KIT_DIR/models}"
mkdir -p "$MODEL_DIR"

REPO="${PACK_REPO:-DjsantiX/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Basalt}"
FILE="${PACK_FILE:-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
EXPECTED_SHA="${PACK_SHA256:-bf3734c58c52f59c22b47ecc68c194da4b032bbb8a02b3751545bcc869d5254d}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

URL="$HF_ENDPOINT/$REPO/resolve/main/$FILE"
DEST="$MODEL_DIR/$FILE"

echo "============================================================"
echo " 下载模型: $FILE"
echo " 来源:     $URL"
echo " 保存到:   $DEST"
echo " 大小:     约 27.93 GiB (支持断点续传, 中断后可重复运行本脚本)"
echo "============================================================"
echo "提示: 该包总文件 27.93 GiB, 部分专家放显存、其余放系统内存/RAM。"
echo "      建议系统内存 >= 32 GB; 若只有 16 GB 内存, 首跑保持默认 8192 上下文。"

# 磁盘剩余空间检查 (建议 > 35 GB)
AVAIL_GB="$(df -k --output=avail "$MODEL_DIR" | tail -n1 | awk '{printf "%d", $1/1048576}')"
if [ "$AVAIL_GB" -lt 35 ]; then
  echo "警告: 当前磁盘可用空间约 ${AVAIL_GB} GB, 下载可能需要约 28 GB, 请确保磁盘充足。"
fi

curl -fL -C - --retry 5 --retry-delay 5 -o "$DEST" "$URL"

if [ -n "$EXPECTED_SHA" ] && [ "${SKIP_SHA256:-0}" != "1" ]; then
  echo "==> 校验 SHA256 ..."
  echo "$EXPECTED_SHA  $DEST" | sha256sum -c -
fi

echo "下载完成: $DEST"
echo "下一步: ./03-run-bringup.sh"
