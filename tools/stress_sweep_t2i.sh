#!/bin/bash
# 资源抢占评测（题数驱动）—— Qwen-Image 20B 生图专用版（mflux / MLX）
#
# 基线脚本：tools/stress_sweep_35b_a3b.sh（文本 35B）。本脚本把「Splash 服务 + API bench」替换为
# mflux 生图 harness，评测口径（13 档同题配对 / 单并发 batch=1 / 固定 10 题）与 stressor 参数保持一致。
#
# 模型：Qwen-Image 20B（mflux，8bit 质量基线）
#   权重：~/Models/Qwen-Image-8bit/（mflux 社区转换版，记录 repo + revision + 量化）
#
# 前置条件：
#   1) ~/mflux-bench-venv 就绪（mflux 独立环境，不污染文本 ~/mlx-bench-venv）
#   2) 固定生图 10 题清单 <REPO>/results/t2i_fixed10/manifest.jsonl（seed 内联，同题配对）
#   3) 带宽校准曲线 ${CALIBRATION_FILE}（机器级共享只读资产；新仓库可能没有，用绝对路径引用，勿复制覆盖）
#   4) powermetrics 由用户手动启动并 -o 指向 ${PM_FILE}（AI 不代启）
#
# 路径可用环境变量覆盖：REPO / PY / MANIFEST / CALIBRATION_FILE / ARTIFACT_ROOT / PM_FILE
#
# 题目口径：13 档均使用固定 10 题；每档 10 张（1024×1024、30 步、8bit、batch=1）。
# 每档：起单维度 stressor → 起 monitor + bench(harness 单并发跑 10 题) → bench 跑完退出 → 停 stressor/monitor。
#
# 档位口径（共 13 档）：
#   baseline（tier 0）：无压力，生图基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用「混合内核（带宽+算力）duty%」档：20 40 60 80
#   bandwidth 显式 --bandwidth-mode mixed（CPU+GPU 并发抢统一内存带宽）
#
# 关键档先行（推荐先冒烟，约 2h）：把末尾全量三行注释掉，改跑：
#   run_dim baseline 0
#   run_dim cpu 60
#   run_dim gpu 60
#   run_dim bandwidth 60
set -u

# 仓库根：默认取本脚本所在仓库（tools/ 的上一级）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO" || { echo "[sweep] ERROR: 无法进入仓库根: $REPO" >&2; exit 1; }

MODEL_NAME="${MODEL_NAME:-Qwen-Image}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$REPO/results/$MODEL_NAME}"
MD="$ARTIFACT_ROOT"
OUT="$MD/stress_sweep_t2i_$(date +%Y%m%d_%H%M%S)"
RUN_ID="$(basename "$OUT")-$$"
mkdir -p "$OUT" || { echo "[sweep] ERROR: 无法创建产物目录: $OUT" >&2; exit 1; }
PY="${PY:-$HOME/mflux-bench-venv/bin/python}"
case "$PY" in
  */*) : ;;
  *) _py_resolved="$(command -v "$PY" 2>/dev/null || true)"; [ -n "$_py_resolved" ] && PY="$_py_resolved" ;;
esac
MANIFEST="${MANIFEST:-$REPO/results/t2i_fixed10/manifest.jsonl}"
CALIBRATION_FILE="${CALIBRATION_FILE:-$REPO/results/bandwidth_calibration_clean.json}"
PM_FILE="${PM_FILE:-$MD/powermetrics_qwen_image.txt}"
[ -f "$MANIFEST" ] || { echo "[sweep] ERROR: 生图清单不存在: $MANIFEST" >&2; exit 1; }
[ -x "$PY" ] || { echo "[sweep] ERROR: python 不存在或不可执行: ${PY}（可用 PY=... 覆盖）" >&2; exit 1; }
if [ ! -f "$CALIBRATION_FILE" ]; then
  echo "[sweep] ERROR: 带宽校准曲线不存在: $CALIBRATION_FILE" >&2
  echo "[sweep] HINT: 机器级共享资产可能只在旧仓库，例如 CALIBRATION_FILE=\"$HOME/AA/results/bandwidth_calibration_clean.json\"（只读引用，勿复制覆盖）" >&2
  exit 1
fi

# 生图口径（8bit 质量基线）
QUANT="8bit"
RESOLUTION="1024x1024"
STEPS=30
BATCH=1

echo "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动 model=$MODEL_NAME runtime=mflux" | tee "$OUT/run.log"

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    mkdir -p "$unit"
    echo "[unit] ${dim} ${tier} manifest=t2i_fixed10 start $(date +%H:%M:%S)" | tee -a "$OUT/run.log"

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
            --bandwidth-mode mixed \
            --theoretical-bandwidth-gb-s 273 --calibration-file "$CALIBRATION_FILE" \
            --duration 0 --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
      esac
      echo "$stressor_pid" > "$unit/stressor.pid"
      echo "  stressor_pid=$stressor_pid" | tee -a "$OUT/run.log"
    fi

    sleep 5  # 让 stressor 起压

    # 2) monitor（后台，覆盖该档；powermetrics 跟随生图专属文件）
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration 7200 \
      --follow-powermetrics --powermetrics-file "$PM_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定 10 题自动退出；mflux 单并发 batch=1）
    "$PY" tools/bench_t2i.py \
      --manifest "$MANIFEST" \
      --quant "$QUANT" \
      --resolution "$RESOLUTION" \
      --steps "$STEPS" \
      --batch-size "$BATCH" \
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
