#!/bin/bash
# 资源抢占评测（题数驱动）—— Qwen3.8-Flash-Next 专用版
#
# 基线脚本：tools/stress_sweep_35b_a3b.sh（Qwen3.6-35B-A3B）。本脚本仅改模型相关路径与引擎参数，
# 评测口径（13 档共用同一份 15 题 / 并发 1 / 输出上限 10K）与 stressor 参数保持一致，三轮结果可直接对比。
#
# 模型：Qwen3.8-Flash-Next（qwen4exp 实验架构：125B 核心/6B 激活，51B n-gram 表，4B MTP）
#   主模型目录 $HOME/Models/qwen38-flash-next-gsq-rco（ISTA-DASLab GSQ-RCO Q2_0 分片 GGUF，sha256 已校验）
#   草稿模型   $HOME/Models/qwen38-flash-next-gsq-rco/draft（DFlash2，sha256 已校验，投机解码）
#
# 前置条件（与 SOP 各阶段对应）：
#   1) splash Flash-Next 已在本机 18082 就绪（SSD offload 参数见 SOP）：
#        nohup /opt/homebrew/bin/splash serve \
#          --model "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0" \
#          --model-dir $HOME/Models/qwen38-flash-next-gsq-rco \
#          --draft-model $HOME/Models/qwen38-flash-next-gsq-rco/draft \
#          --language-only --offline --host 127.0.0.1 --port 18082 \
#          --max-context 32K --max-memory 48G \
#          --ple-memory 2G --expert-memory 16G --sparse-kv-memory 1200M \
#          --kv-format int8 --state-format bf16 --verify-rows auto \
#          --queue-size 1 --request-timeout 30m --idle-release 10m \
#          > <MD>/results/splash_serve_<TS>.log 2>&1 & echo $! > <MD>/results/splash_serve.pid
#      注意 --model 服务端注册名必须与下方 API_MODEL 一致（bench 用 --api-model 显式传入）。
#   2) powermetrics 已由用户手动启动并 -o 指向 $PM_FILE（AI 不代启）。
#   3) 固定题目清单（~/AA/results/stress_shards_fixed15/shard_01.jsonl，15 题）与带宽校准曲线已就位（机器级共享资产）。
#
# 题目口径：13 档均使用 shard_01 的固定 15 题，按档位构造资源竞争并做同题配对比较。
# 每档：起单维度 stressor → 起 monitor + bench(并发1，跑分片) → bench 跑完退出 → 停 stressor/monitor。
#
# 档位口径（共 13 档）：
#   baseline（tier 0，固定 15 题）：不启动任何 stressor，记录无资源竞争时的正常表现，作为对照基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用「混合内核（带宽+算力）duty%」档：20 40 60 80
#   memory 用「额外分配 GiB」固定单档（本脚本默认不跑，需要时在末尾追加 run_dim memory 5）
set -u

MODEL_NAME="Qwen3.8-Flash-Next"
MD="$HOME/AA/$MODEL_NAME"
OUT="$MD/results/stress_sweep_$(date +%Y%m%d_%H%M%S)"
RUN_ID="$(basename "$OUT")-$$"
mkdir -p "$OUT"
PY="$HOME/AA/.venv-314/bin/python"
SHARD_DIR="$HOME/AA/results/stress_shards_fixed15"
SHARD_FILE="$SHARD_DIR/shard_01.jsonl"
[ -f "$SHARD_FILE" ] || { echo "[sweep] ERROR: 固定题目清单不存在: $SHARD_FILE" >&2; exit 1; }
shard_total=$(wc -l < "$SHARD_FILE" | tr -d ' ')
[ "$shard_total" = "15" ] || { echo "[sweep] ERROR: 固定题目清单应为 15 题，实际: $shard_total" >&2; exit 1; }
PM_FILE="$MD/powermetrics_qwen38_flashnext.txt"

# 引擎无 18082 预设，用 custom：api_model / target_model / port 显式给出。
# api_model 必须与 splash --model 注册名完全一致，否则服务端按模型名路由 404。
ENGINE="custom"
API_MODEL="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0"
TARGET_MODEL="Qwen3.8-Flash-Next"
PORT=18082

echo "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动 model=$MODEL_NAME engine=$ENGINE port=$PORT quant=Q2_0" | tee "$OUT/run.log"

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    mkdir -p "$unit"
    echo "[unit] ${dim} ${tier} shard=01_fixed start $(date +%H:%M:%S)" | tee -a "$OUT/run.log"

    # 1) stressor（tier>0；参数为机器级口径，与 27B/35B 轮一致以保可比性）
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

    # 2) monitor（后台，覆盖该档；powermetrics 跟随 Flash-Next 专属文件）
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration 7200 \
      --follow-powermetrics --powermetrics-file "$PM_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定清单后自动退出）
    #    qwen4exp 默认 reasoning effort=xhigh，completion_tokens 含大量 reasoning tokens；
    #    finish_reason 若大量为 length，需在正式口径评估是否提高输出上限，不在这 13 档内私自改。
    "$PY" tools/bench_accuracy_concurrency.py \
      --engine "$ENGINE" \
      --api-model "$API_MODEL" \
      --target-model "$TARGET_MODEL" \
      --port "$PORT" \
      --weight-format gguf \
      --draft-model DFlash2 \
      --kv-format int8 \
      --state-format bf16 \
      --quantization Q2_0 \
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

# warmup：丢弃的预热档，仅用于把 SSD offload 的权重文件页缓存热起来；
# write_sweep_report.py 会忽略 warmup_0 目录，正式窗口从 baseline_0 开始。
run_dim warmup 0
run_dim baseline 0          # 无资源竞争的正常表现（对照基线）
run_dim cpu 20 40 60 80
run_dim gpu 20 40 60 80
run_dim bandwidth 20 40 60 80

echo "[done] $OUT $(date +%H:%M:%S)" | tee -a "$OUT/run.log"
