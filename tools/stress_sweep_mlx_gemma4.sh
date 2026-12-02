#!/bin/bash
# MLX Gemma-4-26B-A4B 资源抢占评测（同题配对）
#
# 与 tools/stress_sweep_15min.sh 保持相同的固定 15 题清单、13 档竞争矩阵和串行流程；
# 仅将 Splash/Qwen3.8-27B 替换为 MLX/Gemma-4-26B-A4B。
#
# 前置条件：
#   1. MLX 服务已在 127.0.0.1:18091 就绪；
#   2. 用户已手动启动 powermetrics，并写入 $MD/powermetrics_gemma4.txt；
#   3. ~/AA/results/stress_shards_fixed15/shard_01.jsonl 已就位，且固定为 15 题；
#   4. 本脚本不启动、不停止 MLX 服务，只做 stressor + monitor + bench。
#   5. MLX 服务必须带 --prompt-cache-size 0，禁用跨请求 prompt cache。
#
# 每档流程：stressor（tier>0）→ monitor → bench 并发 1 → 停 monitor/stressor → 下一档。
# 注意：Gemma 默认输出 reasoning；bench --max-output-tokens 10000 用于保留最终 answer。
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

MODEL_DIR="/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit"
TARGET_MODEL="Gemma-4-26B-A4B"
API_MODEL="$MODEL_DIR"
HOST="127.0.0.1"
PORT="18091"
MD="$HOME/AA/Gemma-4-26B-A4B"
PY="$HOME/AA/.venv-314/bin/python"
SHARD_DIR="$HOME/AA/results/stress_shards_fixed15"
SHARD_FILE="$SHARD_DIR/shard_01.jsonl"
POWERMETRICS_FILE="$MD/powermetrics_gemma4.txt"
fail() {
  echo "[sweep] ERROR: $*" >&2
  exit 1
}

# ---------- 前置检查 ----------
[ -x "$PY" ] || fail "Python 不存在或不可执行: $PY"
[ -d "$MODEL_DIR" ] || fail "模型权重目录不存在: $MODEL_DIR"
[ -d "$SHARD_DIR" ] || fail "分片目录不存在: $SHARD_DIR"
[ -f "$POWERMETRICS_FILE" ] || fail "powermetrics 输出不存在: $POWERMETRICS_FILE（请由用户手动启动后重试）"
[ -f tools/resource_stressor.py ] || fail "缺少 tools/resource_stressor.py"
[ -f tools/monitor_machine.py ] || fail "缺少 tools/monitor_machine.py"
[ -f tools/bench_accuracy_concurrency.py ] || fail "缺少 tools/bench_accuracy_concurrency.py"
[ -f results/bandwidth_calibration_clean.json ] || fail "缺少 results/bandwidth_calibration_clean.json"

[ -f "$SHARD_FILE" ] || fail "固定题目清单不存在: $SHARD_FILE"
shard_total=$(wc -l < "$SHARD_FILE" | tr -d ' ')
[ "$shard_total" = "15" ] || fail "固定题目清单应为 15 题，实际: $shard_total"

service_url="http://$HOST:$PORT/v1/models"
service_json=$(curl -fsS --max-time 5 "$service_url" 2>/dev/null) || fail "MLX 服务未就绪: $service_url"
printf '%s' "$service_json" | grep -Fq "$API_MODEL" || fail "MLX 服务响应不包含期望模型 ID: $API_MODEL"

# 正式 sweep 必须关闭 MLX 跨请求 prompt cache，防止同题/同前缀在不同档位命中。
service_pid=$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -n 1)
[ -n "$service_pid" ] || fail "无法定位监听 $PORT 的 MLX 服务进程"
service_cmd=$(ps -ww -o command= -p "$service_pid")
service_cmd_display=$(printf '%s' "$service_cmd" | sed -E 's/(--api-key[[:space:]=]+)[^[:space:]]+/\1<redacted>/g')
printf '%s' "$service_cmd" | grep -Eq -- '--prompt-cache-size[[:space:]=]+0' \
  || fail "MLX 服务必须使用 --prompt-cache-size 0；当前命令: $service_cmd_display"

# ---------- 输出目录 ----------
OUT="$MD/results/stress_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "[sweep] out=$OUT start=$(date +%H:%M:%S) engine=mlxvlm-gemma model=$TARGET_MODEL mode=同题配对" | tee "$OUT/run.log"

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    mkdir -p "$unit"
    echo "[unit] ${dim} ${tier} shard=01_fixed start $(date +%H:%M:%S)" | tee -a "$OUT/run.log"

    # 1) stressor（tier>0）
    local stressor_pid=""
    if [ "$tier" != "0" ]; then
      case "$dim" in
        cpu)
          "$PY" tools/resource_stressor.py --kind cpu --target "$tier" --reserve-cores 2 \
            --duration 0 --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
        gpu)
          "$PY" tools/resource_stressor.py --kind gpu --target "$tier" \
            --duration 0 --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
        bandwidth)
          "$PY" tools/resource_stressor.py --kind bandwidth --target "$tier" \
            --theoretical-bandwidth-gb-s 273 --calibration-file results/bandwidth_calibration_clean.json \
            --duration 0 --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
        memory)
          "$PY" tools/resource_stressor.py --kind memory --target 0 --extra-gib "$tier" \
            --max-memory-percent 95 --duration 0 \
            --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
      esac
      echo "$stressor_pid" > "$unit/stressor.pid"
      echo "  stressor_pid=$stressor_pid" | tee -a "$OUT/run.log"
    fi

    sleep 5  # 让 stressor 起压

    # 2) monitor（后台，覆盖该档）
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration 7200 \
      --follow-powermetrics --powermetrics-file "$POWERMETRICS_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定清单后自动退出；单并发流式）
    "$PY" tools/bench_accuracy_concurrency.py \
      --engine mlxvlm-gemma \
      --host "$HOST" \
      --port "$PORT" \
      --api-model "$API_MODEL" \
      --target-model "$TARGET_MODEL" \
      --weight-format mlx \
      --quantization 4bit \
      --query-source manifest \
      --manifest "$SHARD_FILE" \
      --concurrency 1 \
      --mode stream \
      --max-output-tokens 10000 \
      --temperature 0.0 \
      --top-p 1.0 \
      --seed 42 \
      --warmup 0 \
      --timeout 3600 \
      --out "$unit/bench" \
      --live-counters-file "$unit/workload.jsonl" \
      > "$unit/bench.log" 2>&1
    local bench_rc=$?

    # 4) 停 monitor + stressor（均为本档脚本启动的子进程）
    kill "$monitor_pid" 2>/dev/null
    [ -n "$stressor_pid" ] && kill "$stressor_pid" 2>/dev/null
    sleep 2
    local n=$(wc -l < "$unit/workload.jsonl" 2>/dev/null || echo 0)
    echo "[unit] ${dim} ${tier} end $(date +%H:%M:%S) workload=$n bench_rc=$bench_rc" | tee -a "$OUT/run.log"
  done
}

run_dim baseline 0          # 无资源竞争的正常表现（对照基线）
run_dim cpu 20 40 60 80
run_dim gpu 20 40 60 80
run_dim bandwidth 20 40 60 80

echo "[done] $OUT $(date +%H:%M:%S)" | tee -a "$OUT/run.log"
