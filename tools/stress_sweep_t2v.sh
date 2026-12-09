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
#   1) ComfyUI 已就绪并监听 127.0.0.1:$PORT（独立 ~/comfyui-bench 目录 + venv）
#   2) workflow 模板（API 格式）就位：$WORKFLOW，默认 tools/workflows/wan22_t2v_a14b_gguf_api.json
#   3) 固定生视频 1 题清单 ~/AA/results/t2v_fixed1/manifest.jsonl（seed 内联，同题配对）
#   4) powermetrics 由用户手动启动并 -o 指向 $PM_FILE（AI 不代启）
#
# 题目口径：13 档均使用固定 1 题；每档 1 条（480p×81 帧×16fps×40 步、Q4_K_M、batch=1）。
# 每档：前置检查 → 起单维度 stressor → 起 monitor + bench → bench 跑完退出 → 停 stressor/monitor
#       → 记录 sysmem 快照 → 冷却 → 判定该档成功/失败。
# 每档 bench 内部先跑 $WARMUP 条同参数预热（不进 workload），正式记录为热态耗时。
#
# 档位口径（共 13 档）：
#   baseline（tier 0）：无压力，生视频基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用「混合内核（带宽+算力）duty%」档：20 40 60 80
#   bandwidth 显式 --bandwidth-mode mixed（CPU+GPU 并发抢统一内存带宽）
#
# 运行模式：
#   SWEEP_MODE=smoke（默认 full）→ 只跑 baseline/cpu60/gpu60/bandwidth60 四档 + 末尾 baseline 复测
#   SWEEP_MODE=full             → 13 档全量
#   其余可调项见下方「可调参数」，均可用环境变量覆盖。
set -uo pipefail

MODEL_NAME="Wan2.2-T2V-A14B"
MD="$HOME/AA/$MODEL_NAME"
cd "$HOME/AA" || { echo "[sweep] ERROR: 无法进入 ~/AA" >&2; exit 1; }
OUT="$MD/results/stress_sweep_t2v_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
# stressor/monitor/bench 用项目 venv（需 numpy+MLX；bench_t2v.py 只需标准库 HTTP）
PY="$HOME/AA/.venv-314/bin/python"
MANIFEST="$HOME/AA/results/t2v_fixed1/manifest.jsonl"
PM_FILE="$MD/powermetrics_wan22_t2v.txt"

# ---------------- 可调参数（环境变量覆盖）----------------
WORKFLOW="${WORKFLOW:-$HOME/AA/tools/workflows/wan22_t2v_a14b_gguf_api.json}"
SWEEP_MODE="${SWEEP_MODE:-full}"
QUANT="${QUANT:-Q4_K_M}"
RESOLUTION="${RESOLUTION:-480p}"
FRAMES="${FRAMES:-81}"
FPS="${FPS:-16}"
STEPS="${STEPS:-40}"
BATCH="${BATCH:-1}"
CFG_HIGH="${CFG_HIGH:-4.0}"          # 高噪专家 guidance（⚠ 待与官方口径核对）
CFG_LOW="${CFG_LOW:-3.0}"            # 低噪专家 guidance（⚠ 待与官方口径核对）
SHIFT="${SHIFT:-12.0}"
BOUNDARY="${BOUNDARY:-0.875}"        # 专家切换边界占 steps 比例（⚠ 待与官方口径核对）
SAMPLER="${SAMPLER:-uni_pc}"
SCHEDULER="${SCHEDULER:-simple}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-}"   # ⚠ 建议显式导出官方负向提示词；为空会告警但照跑
LORA="${LORA:-}"
WARMUP="${WARMUP:-1}"
RETRIES="${RETRIES:-0}"
EXPECT_N="${EXPECT_N:-1}"            # 清单题数（预热不计入）
MONITOR_DURATION="${MONITOR_DURATION:-14400}"   # 单档监控时长上限（秒）；需 ≥ 预热+正式两条耗时
COOLDOWN_S="${COOLDOWN_S:-60}"       # 档间冷却，利于温度/内存回落
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"    # 1 = 某档失败即中止整轮
CLEAR_QUEUE="${CLEAR_QUEUE:-0}"      # 1 = 允许 bench 清空 ComfyUI 队列（仅限本次评测自己启动的实例）
FREE_AFTER="${FREE_AFTER:-0}"        # 1 = 每档跑完 POST /free
HASH_WEIGHTS="${HASH_WEIGHTS:-0}"    # 1 = env.json 里对权重算 sha256（慢）
MODELS_ROOT="${MODELS_ROOT:-$HOME/Models/Wan2.2-T2V-A14B-GGUF}"
PORT="${PORT:-8188}"
COMFYUI_URL="${COMFYUI_URL:-http://127.0.0.1:${PORT}}"

log() { echo "$*" | tee -a "$OUT/run.log"; }

log "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动 sweep_mode=$SWEEP_MODE model=$MODEL_NAME runtime=comfyui-gguf"

# ---------------- 前置检查（不通过就不开跑）----------------
preflight() {
  local fail=0
  [ -x "$PY" ] || { echo "[preflight] ERROR: 项目 venv python 不存在: $PY" >&2; fail=1; }
  [ -f "$MANIFEST" ] || { echo "[preflight] ERROR: 清单不存在: $MANIFEST" >&2; fail=1; }
  [ -f "$WORKFLOW" ] || { echo "[preflight] ERROR: workflow 模板不存在: $WORKFLOW" >&2; fail=1; }
  [ -f "tools/bench_t2v.py" ] || { echo "[preflight] ERROR: tools/bench_t2v.py 缺失" >&2; fail=1; }
  [ -f "results/bandwidth_calibration_clean.json" ] || \
    echo "[preflight] WARN: 带宽校准曲线缺失，bandwidth 档无法反推目标" >&2

  if [ -f "$MANIFEST" ]; then
    local n; n=$(wc -l < "$MANIFEST" | tr -d ' ')
    [ "$n" = "$EXPECT_N" ] || { echo "[preflight] ERROR: 清单行数 $n != 期望 $EXPECT_N" >&2; fail=1; }
  fi

  curl -fsS -m 5 "$COMFYUI_URL/system_stats" >/dev/null 2>&1 || \
    { echo "[preflight] ERROR: ComfyUI 不可达: $COMFYUI_URL" >&2; fail=1; }

  local resid; resid=$(pgrep -f "resource_stressor|monitor_machine|bench_t2v" 2>/dev/null | grep -v "^$$\$" | tr '\n' ' ')
  [ -z "$resid" ] || { echo "[preflight] ERROR: 存在残留评测进程 PID: $resid" >&2; fail=1; }

  local avail_kb; avail_kb=$(df -k / | awk 'NR==2{print $4}')
  if [ -n "${avail_kb:-}" ] && [ "$avail_kb" -lt 20000000 ]; then
    echo "[preflight] WARN: 根分区可用空间 < 20GB（$((avail_kb/1024/1024))GB）" >&2
  fi
  local swap_used; swap_used=$(sysctl -n vm.swapusage 2>/dev/null | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
  echo "[preflight] swap_used_M=${swap_used:-unknown} disk_avail_GB=$(( ${avail_kb:-0} / 1024 / 1024 ))"
  if [ -n "${swap_used:-}" ] && awk "BEGIN{exit !($swap_used > 2048)}"; then
    echo "[preflight] WARN: swap 已用 ${swap_used}M > 2048M，叠 stressor 易 OOM" >&2
  fi
  [ -z "$NEGATIVE_PROMPT" ] && echo "[preflight] WARN: NEGATIVE_PROMPT 为空（口径需与官方 workflow 一致）" >&2

  if [ -f "$WORKFLOW" ] && [ -x "$PY" ] && [ -f "$MANIFEST" ]; then
    "$PY" tools/bench_t2v.py --manifest "$MANIFEST" --out "$OUT/_preflight" \
      --workflow "$WORKFLOW" --comfyui-url "$COMFYUI_URL" --quant "$QUANT" \
      --steps "$STEPS" --frames "$FRAMES" --fps "$FPS" --resolution "$RESOLUTION" \
      --batch-size "$BATCH" --cfg-high "$CFG_HIGH" --cfg-low "$CFG_LOW" --shift "$SHIFT" \
      --boundary "$BOUNDARY" --sampler "$SAMPLER" --scheduler "$SCHEDULER" \
      --negative-prompt "$NEGATIVE_PROMPT" --lora "$LORA" --validate-workflow \
      || { echo "[preflight] ERROR: workflow 校验未通过（见上）" >&2; fail=1; }
  fi
  return $fail
}

if ! preflight; then
  log "[sweep] ABORT 前置检查未通过 $(date +%H:%M:%S)"
  exit 1
fi

# ---------------- 环境/口径快照 ----------------
PARAMS_JSON=$(printf '{"quant":"%s","resolution":"%s","frames":%s,"fps":%s,"steps":%s,"batch":%s,"cfg_high":%s,"cfg_low":%s,"shift":%s,"boundary":%s,"sampler":"%s","scheduler":"%s","negative_prompt_len":%s,"lora":"%s","warmup":%s,"retries":%s,"sweep_mode":"%s","cooldown_s":%s}' \
  "$QUANT" "$RESOLUTION" "$FRAMES" "$FPS" "$STEPS" "$BATCH" "$CFG_HIGH" "$CFG_LOW" "$SHIFT" "$BOUNDARY" \
  "$SAMPLER" "$SCHEDULER" "${#NEGATIVE_PROMPT}" "$LORA" "$WARMUP" "$RETRIES" "$SWEEP_MODE" "$COOLDOWN_S")
HASH_FLAG=""; [ "$HASH_WEIGHTS" = "1" ] && HASH_FLAG="--hash-weights"
"$PY" tools/snapshot_t2v_env.py --out "$OUT/env.json" --repo "$HOME/AA" \
  --workflow "$WORKFLOW" --manifest "$MANIFEST" --comfyui-url "$COMFYUI_URL" \
  --models-root "$MODELS_ROOT" --powermetrics-file "$PM_FILE" \
  $HASH_FLAG --params-json "$PARAMS_JSON" || echo "[sweep] WARN: env.json 快照失败（不阻断）" >&2

UNITS_OK=0
UNITS_FAIL=0

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    mkdir -p "$unit"
    log "[unit] ${dim} ${tier} manifest=t2v_fixed1 start $(date +%H:%M:%S)"

    # 档前系统内存快照（只读）
    { echo "# $(date +%FT%T%z)"; vm_stat; echo; sysctl vm.swapusage; } > "$unit/sysmem_before.txt" 2>&1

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
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration "$MONITOR_DURATION" \
      --follow-powermetrics --powermetrics-file "$PM_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定清单自动退出；单并发 batch=1，经 HTTP 提交 ComfyUI workflow）
    # 注意：macOS /bin/bash 是 3.2，set -u 下展开空数组会报 unbound variable，故用字符串拼标志
    local extra=""
    [ "$CLEAR_QUEUE" = "1" ] && extra="$extra --clear-queue"
    [ "$FREE_AFTER" = "1" ] && extra="$extra --free-after"
    "$PY" tools/bench_t2v.py \
      --manifest "$MANIFEST" \
      --task t2v \
      --quant "$QUANT" \
      --resolution "$RESOLUTION" \
      --frames "$FRAMES" \
      --fps "$FPS" \
      --steps "$STEPS" \
      --batch-size "$BATCH" \
      --cfg-high "$CFG_HIGH" \
      --cfg-low "$CFG_LOW" \
      --shift "$SHIFT" \
      --boundary "$BOUNDARY" \
      --sampler "$SAMPLER" \
      --scheduler "$SCHEDULER" \
      --negative-prompt "$NEGATIVE_PROMPT" \
      --lora "$LORA" \
      --warmup "$WARMUP" \
      --retries "$RETRIES" \
      --workflow "$WORKFLOW" \
      --comfyui-url "$COMFYUI_URL" \
      --out "$unit/bench" \
      --live-counters-file "$unit/workload.jsonl" \
      $extra \
      > "$unit/bench.log" 2>&1
    local bench_rc=$?

    # 4) 停 monitor + stressor
    kill "$monitor_pid" 2>/dev/null
    [ -n "$stressor_pid" ] && kill "$stressor_pid" 2>/dev/null
    sleep 2

    { echo "# $(date +%FT%T%z)"; vm_stat; echo; sysctl vm.swapusage; } > "$unit/sysmem_after.txt" 2>&1

    local n; n=$(wc -l < "$unit/workload.jsonl" 2>/dev/null | tr -d ' ')
    n=${n:-0}
    local status="ok"
    if [ "$bench_rc" != "0" ] || [ "$n" -lt "$EXPECT_N" ]; then status="FAILED"; fi
    if [ "$status" = "ok" ]; then UNITS_OK=$((UNITS_OK+1)); else UNITS_FAIL=$((UNITS_FAIL+1)); fi
    log "[unit] ${dim} ${tier} manifest=t2v_fixed1 end $(date +%H:%M:%S) workload=$n bench_rc=$bench_rc status=$status"

    if [ "$status" != "ok" ] && [ "$STOP_ON_FAIL" = "1" ]; then
      log "[sweep] STOP_ON_FAIL=1，${dim} ${tier} 失败，中止整轮"
      log "[done] $OUT $(date +%H:%M:%S) units_ok=$UNITS_OK units_fail=$UNITS_FAIL"
      exit 1
    fi

    if [ "$COOLDOWN_S" != "0" ]; then sleep "$COOLDOWN_S"; fi
  done
}

if [ "$SWEEP_MODE" = "smoke" ]; then
  # 关键档先行：视频单条 20–60 分钟 + 内存高（40–55GB），叠 stressor 易 OOM/swap
  run_dim baseline 0
  run_dim cpu 60
  run_dim gpu 60
  run_dim bandwidth 60
  # 注：末尾再跑一次 baseline 量漂移/热降频属 P1（需报告脚本支持 unit 后缀，
  #     否则两次会写进同一个 baseline_0 目录），本轮不默认开启。
else
  run_dim baseline 0          # 无资源竞争的正常表现（对照基线）
  run_dim cpu 20 40 60 80
  run_dim gpu 20 40 60 80
  run_dim bandwidth 20 40 60 80
fi

log "[done] $OUT $(date +%H:%M:%S) units_ok=$UNITS_OK units_fail=$UNITS_FAIL"
