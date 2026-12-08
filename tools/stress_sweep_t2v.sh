#!/bin/bash
# 资源抢占评测（题数驱动）—— Wan2.2 T2V-A14B 生视频专用版（ComfyUI-GGUF）
#
# 基线脚本：tools/stress_sweep_35b_a3b.sh（文本 35B）。本脚本把「Splash 服务 + API bench」替换为
# ComfyUI 生视频 harness，评测口径（13 档同题配对 / 单并发 batch=1 / 固定 1 题）与 stressor 参数保持一致。
#
# 模型：Wan2.2 T2V-A14B（双专家 MoE，ComfyUI + ComfyUI-GGUF，torch MPS）
#   权重：~/Models/Wan2.2-T2V-A14B-GGUF/（Q4_K_M 为主，Q8_0 视冒烟内存定）+ T5 + VAE
#
# 前置条件：
#   1) ComfyUI 已就绪并监听 127.0.0.1:$PORT（独立 ~/comfyui-bench 目录 + venv，加载 Wan2.2 workflow）
#   2) 固定生视频 1 题清单 ~/AA/results/t2v_fixed1/manifest.jsonl（seed 内联，同题配对）
#   3) powermetrics 由用户手动启动并 -o 指向 $PM_FILE（AI 不代启）
#
# 题目口径：13 档均使用固定 1 题；每档 1 条（480p×81 帧×16fps×40 步、Q4_K_M、batch=1）。
# 每档：起单维度 stressor → 起 monitor + bench(harness 经 HTTP/ws 提交 ComfyUI workflow) → bench 跑完退出 → 停 stressor/monitor。
#
# 档位口径（共 13 档）：
#   baseline（tier 0）：无压力，生视频基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用「混合内核（带宽+算力）duty%」档：20 40 60 80
#   bandwidth 显式 --bandwidth-mode mixed（CPU+GPU 并发抢统一内存带宽）
#
# 关键档先行（强烈建议先冒烟，约 2h）：视频单条 20–60 分钟 + 内存高（40–55GB），叠 stressor 易 OOM/swap，
# 先跑 4 档确认内存/swap/耗时再决定是否全量。把末尾全量三行注释掉，改跑：
#   run_dim baseline 0
#   run_dim cpu 60
#   run_dim gpu 60
#   run_dim bandwidth 60
set -u

MODEL_NAME="Wan2.2-T2V-A14B"
MD="$HOME/AA/$MODEL_NAME"
OUT="$MD/results/stress_sweep_t2v_$(date +%Y%m%d_%H%M%S)"
RUN_ID="$(basename "$OUT")-$$"
mkdir -p "$OUT"
# stressor/monitor/bench 用项目 venv（需 numpy+MLX；bench_t2v.py 需 HTTP/ws 客户端）
PY="$HOME/AA/.venv-314/bin/python"
MANIFEST="$HOME/AA/results/t2v_fixed1/manifest.jsonl"
[ -f "$MANIFEST" ] || { echo "[sweep] ERROR: 生视频清单不存在: $MANIFEST" >&2; exit 1; }
PM_FILE="$MD/powermetrics_wan22_t2v.txt"

# 生视频口径（T2V-A14B，Q4_K_M 质量基线）
QUANT="Q4_K_M"
RESOLUTION="480p"
FRAMES=81
FPS=16
STEPS=40
BATCH=1
# ComfyUI 服务地址（AI 不代启，见前置条件 1）
PORT=8188
COMFYUI_URL="http://127.0.0.1:${PORT}"

echo "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动 model=$MODEL_NAME runtime=comfyui-gguf" | tee "$OUT/run.log"

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    mkdir -p "$unit"
    echo "[unit] ${dim} ${tier} manifest=t2v_fixed1 start $(date +%H:%M:%S)" | tee -a "$OUT/run.log"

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
            --theoretical-bandwidth-gb-s 273 --calibration-file results/bandwidth_calibration_clean.json \
            --duration 0 --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
      esac
      echo "$stressor_pid" > "$unit/stressor.pid"
      echo "  stressor_pid=$stressor_pid" | tee -a "$OUT/run.log"
    fi

    sleep 5  # 让 stressor 起压

    # 2) monitor（后台，覆盖该档；powermetrics 跟随生视频专属文件）
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration 7200 \
      --follow-powermetrics --powermetrics-file "$PM_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定 1 题自动退出；单并发 batch=1，经 HTTP/ws 提交 ComfyUI workflow）
    "$PY" tools/bench_t2v.py \
      --manifest "$MANIFEST" \
      --task t2v \
      --quant "$QUANT" \
      --resolution "$RESOLUTION" \
      --frames "$FRAMES" \
      --fps "$FPS" \
      --steps "$STEPS" \
      --batch-size "$BATCH" \
      --comfyui-url "$COMFYUI_URL" \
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
