#!/bin/bash
# 资源抢占评测（题目配对）：单维度 × 档位，每档使用同一份固定题目，跑完自动切下一档。
#
# 目的：用同一批 15 题配对比较各资源档位，同时构造外部资源抢占，观察对各指标的影响。
# 题目：所有档位固定使用 shard_01.jsonl 的 15 题；
#       该清单覆盖 6 个数据集（gpqa/mmlupro/math500/arcc/gsm8k/mmlu）。
#       Splash 使用请求级唯一 cache_salt，MLX 使用 --prompt-cache-size 0，避免同题跨档缓存命中。
# 每档：起单维度 stressor → 起 monitor + bench(并发1，跑分片) → bench 跑完退出 → 停 stressor/monitor。
#
# 档位口径（共 13 档）：
#   baseline（tier 0，固定 15 题）：不启动任何 stressor，记录无资源竞争时的正常表现，作为对照基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用「混合内核（带宽+算力）duty%」档：20 40 60 80
#   memory 用「额外分配 GiB」固定单档：5（模型已占 ~87%，固定挤压到 ~95%）
set -u

MD="$HOME/AA/Qwen3.8-27B"
OUT="$MD/results/stress_sweep_$(date +%Y%m%d_%H%M%S)"
RUN_ID="$(basename "$OUT")-$$"
mkdir -p "$OUT"
PY="$HOME/AA/.venv-314/bin/python"
SHARD_DIR="$HOME/AA/results/stress_shards_fixed15"
SHARD_FILE="$SHARD_DIR/shard_01.jsonl"
[ -f "$SHARD_FILE" ] || { echo "[sweep] ERROR: 固定题目清单不存在: $SHARD_FILE" >&2; exit 1; }
shard_total=$(wc -l < "$SHARD_FILE" | tr -d ' ')
[ "$shard_total" = "15" ] || { echo "[sweep] ERROR: 固定题目清单应为 15 题，实际: $shard_total" >&2; exit 1; }

echo "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动" | tee "$OUT/run.log"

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
      --follow-powermetrics --powermetrics-file "$MD/powermetrics_qwen38.txt" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定清单后自动退出）
    #    cache_salt 由 bench 按请求追加唯一后缀，避免同题跨档命中 Splash prefix cache。
    "$PY" tools/bench_accuracy_concurrency.py \
      --engine splash-qwen38 \
      --query-source manifest \
      --manifest "$SHARD_FILE" \
      --concurrency 1 \
      --mode stream \
      --max-output-tokens 10000 \
      --temperature 0.0 \
      --top-p 1.0 \
      --seed 42 \
      --cache-salt-prefix "$RUN_ID" \
      --warmup 0 \
      --timeout 3600 \
      --out "$unit/bench" \
      --live-counters-file "$unit/workload.jsonl" \
      > "$unit/bench.log" 2>&1
    local bench_rc=$?

    # 4) 停 monitor + stressor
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
