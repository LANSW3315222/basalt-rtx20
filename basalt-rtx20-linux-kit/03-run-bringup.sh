#!/usr/bin/env bash
# 首跑冒烟测试: 20 系单卡 (sm_75) 启动 OpenAI/Anthropic 兼容服务并发送一条测试对话
# 默认配置最安全: spec=0 (关闭投机草稿器), kv=int8, max-context=8192, 纯文本 (不开视觉副卡)
# 常用覆盖方式:
#   SPEC=4 ./03-run-bringup.sh          # 基础模型验证通过后, 开启包内 MTP 投机解码测速
#   CTX=16384 ./03-run-bringup.sh       # 调整上下文长度 (显存够再加大)
#   GPU_INDEX=0 ./03-run-bringup.sh     # 机器有多张 N 卡时, 指定哪张物理卡给 20 系引擎用
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SRC_DIR:-$KIT_DIR/basalt-sm75}"
if [ ! -x "$SRC_DIR/bin/basalt" ] && [ -x "$KIT_DIR/basalt-sm75/bin/basalt" ]; then
  SRC_DIR="$KIT_DIR/basalt-sm75"
fi

BIN="$SRC_DIR/bin/basalt"
MODEL="${MODEL:-$KIT_DIR/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
SPEC="${SPEC:-0}"
GPU_INDEX="${GPU_INDEX:-0}"

[ -x "$BIN" ] || { echo "错误: 找不到 $BIN, 请先运行 ./01-build-linux.sh"; exit 1; }
[ -f "$MODEL" ] || { echo "错误: 找不到模型 $MODEL, 请先运行 ./02-download-model.sh 或用 MODEL=路径 指定"; exit 1; }
MODEL="$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")"

CFG="$KIT_DIR/run-config.json"
# 引擎只通过 CUDA_VISIBLE_DEVICES 看到被选中的物理卡, 因此配置内的 gpu 固定为 0
python3 - "$MODEL" "$CTX" "$SPEC" "$PORT" "$CFG" <<'PYEOF'
import json, sys
model, ctx, spec, port, out = sys.argv[1:6]
cfg = {
    "version": 2,
    "models": [{
        "model": model,
        "alias": "qwen4-sm75",
        "gpu": 0,
        "kv": "int8",
        "max-context": int(ctx),
        "spec": int(spec)
    }],
    "server": { "port": int(port) }
}
json.dump(cfg, open(out, "w"), indent=2, ensure_ascii=False)
print("生成配置:", out)
print(json.dumps(cfg, indent=2, ensure_ascii=False))
PYEOF

echo "==> 校验配置文件 (config check) ..."
"$BIN" config check "$CFG"

LOG="$KIT_DIR/server.log"
: > "$LOG"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# CUDA_VISIBLE_DEVICES 仅暴露选中的那张物理卡给引擎 (引擎内 gpu=0 即它)
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
fi

echo "==> 启动服务 (日志同时写入 $LOG) ..."
echo "    CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, 首次加载模型和专家分层需要几分钟, 请耐心等待。"

"$BIN" serve --config "$CFG" --python "$SRC_DIR/.venv/bin/python" > >(tee -a "$LOG") 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "==> 停止服务 (PID $SERVER_PID) ..."
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    sleep 2
    kill -KILL "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

echo "==> 等待模型加载完成 (最多等待 15 分钟) ..."
LOADED=0
for i in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "错误: 服务进程提前退出! 最后 60 行日志如下:"
    tail -n 60 "$LOG" || true
    exit 1
  fi
  H="$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" || true)"
  if echo "$H" | grep -q '"loaded"[[:space:]]*:[[:space:]]*true'; then
    LOADED=1
    break
  fi
  if [ $((i % 10)) -eq 0 ]; then
    echo "  已等待 $((i*5)) 秒... /health: $(echo "$H" | head -c 200)"
  fi
  sleep 5
done

if [ "$LOADED" != "1" ]; then
  echo "错误: 15 分钟内模型未加载完成, 请查看 $LOG"
  exit 1
fi

echo "==> 模型已加载! 发送测试请求 ..."
RESP="$(curl -sS --max-time 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-sm75","messages":[{"role":"user","content":"用中文一句话回答：1+1等于几？"}],"max_tokens":64,"temperature":0}' || true)"

echo "============================================================"
echo " 测试响应:"
echo "$RESP"
echo "============================================================"

python3 - "$RESP" <<'PYEOF' || true
import json, sys
try:
    d = json.loads(sys.argv[1])
    c = d["choices"][0]["message"].get("content") or ""
    print("提取的助手回复:", c if c.strip() else "(content 为空, 若 thinking 开启请看 reasoning_content: %s)" % (d["choices"][0]["message"].get("reasoning_content") or "")[:300])
except Exception as e:
    print("响应解析提示:", e)
PYEOF

echo "服务继续在后台运行: http://127.0.0.1:$PORT (OpenAI/Anthropic 兼容 API)"
echo "按 Ctrl+C 停止服务并退出本脚本。"
wait "$SERVER_PID"
