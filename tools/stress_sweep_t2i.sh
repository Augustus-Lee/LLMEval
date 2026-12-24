#!/bin/bash
# 资源抢占评测（题数驱动）—— Qwen-Image 20B 生图专用版（mflux / MLX，进程内、无服务端口）
#
# 基线脚本：tools/stress_sweep_t2v.sh（生视频）。本脚本把「ComfyUI 服务 + HTTP bench」替换为
# mflux 进程内 harness，评测口径（13 档同题配对 / 单并发 batch=1 / 固定 6 题 / 20 步）与 stressor 参数保持一致。
#
# 模型：Qwen-Image 20B 原版（Qwen/Qwen-Image，2025-08）
#   权重：${MODEL_PATH}（默认 ~/Models/Qwen-Image-8bit，mflux-save 预量化产物）
#   必须显式传 --model-path：mflux 的 qwen-image 别名默认指向 Qwen/Qwen-Image-2512
#
# 前置条件：
#   1) ~/mflux-bench-venv 就绪（mflux 0.24.0 + mlx；stressor/monitor 也用它）
#   2) 固定生图 6 题清单 <REPO>/results/t2i_fixed6_v2.jsonl（官方 v2 分层抽样：GenEval 2 + DPG 2 + CVTG 2，
#      seed 内联，同题配对）；10 题版 results/t2i_fixed10_v2.jsonl 保留，可用 MANIFEST=... 覆盖
#   3) 带宽校准曲线 ${CALIBRATION_FILE}（机器级共享只读资产；用绝对路径引用，勿复制覆盖）
#   4) powermetrics 由用户手动启动并 -o 指向 ${PM_FILE}（AI 不代启）
#
# 路径全部可用环境变量覆盖（REPO / PY / MANIFEST / CALIBRATION_FILE / ARTIFACT_ROOT / PM_FILE /
# MODEL_PATH / MODEL_REPO / MODEL_REVISION）。
#
# 口径（2026-12-21 定）：1024×1024 / **20 步** / guidance 4.0 / linear / negative " " / DiT 8bit / batch=1；
#   固定 **6 题**（每评测集 2 条）。性能测试不评画质，20 步 + 6 题把 13 档从 ≈15.7 h 压到 ≈7.2 h；
#   与 30 步 / 10 题的旧数据**不可混比**（旧数据见 ~/t2i_smoke/out，标为口径 A）。
# 冷热口径（与生视频不同）：mflux 是进程内模型，**每档新起进程 → 每档必然冷启动**，
# 所以没有 sweep 级预热条；每档由 bench 自己出 WARMUP 张预热图（不计入统计），再跑 10 张计分图。
# 档级是否真的进入稳态由 bench 的 run_summary.json（first_image_ratio / tier_is_warm）判定。
# 本轮不做末尾 baseline 复测。
#
# 内存观测（2026-12-21 决定：**只记录、不拦截**）：
#   档前采样（available / wired 是否达门槛）→ 档内观测（available 是否持续低于阈值）→
#   档后指标（Δswapins / excess 均值与最大值）→ 全部写进 run.log 与 <unit>/mem_metrics.json。
#   **不跳档、不杀 bench、不保留 contaminated_ 现场、不重跑**；报告阶段据此标注，但不跳过任何档位。
#   口径：available = free + inactive + purgeable（与 tools/monitor_machine.py 一致）。
#   阈值仅用于「标注」，均可用环境变量覆盖；实测（1024²/30 步）mlx_peak ≈ 47.96 GiB、
#   excess 档均值 ≈ 22.9 s，原「单张 >30 s / 档均值 >10 s 判污染」的拦截口径已取消。
#
# 档位口径（共 13 档）：
#   baseline（tier 0）：无压力，生图基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用「混合内核（带宽+算力）duty%」档：20 40 60 80
#   bandwidth 显式 --bandwidth-mode mixed（CPU+GPU 并发抢统一内存带宽）
#
# 运行模式：
#   SWEEP_MODE=smoke → 只跑 baseline/cpu60/gpu60/bandwidth60 四档
#   SWEEP_MODE=full（默认）→ 13 档全量
#   SWEEP_MODE=units → 只跑 UNITS 指定的档位，如 UNITS="bandwidth 60"
set -uo pipefail

# ---------------- 路径解析（全部可用环境变量覆盖）----------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO" || { echo "[sweep] ERROR: 无法进入仓库根: $REPO" >&2; exit 1; }

MODEL_NAME="${MODEL_NAME:-Qwen-Image}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$REPO/results/$MODEL_NAME}"
MD="$ARTIFACT_ROOT"
OUT="${OUT:-$MD/stress_sweep_t2i_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT" || { echo "[sweep] ERROR: 无法创建产物目录: $OUT" >&2; exit 1; }

# mflux 专用 venv（bench / stressor / monitor 都用它）
PY="${PY:-$HOME/mflux-bench-venv/bin/python}"
case "$PY" in
  */*) : ;;
  *) _py_resolved="$(command -v "$PY" 2>/dev/null || true)"; [ -n "$_py_resolved" ] && PY="$_py_resolved" ;;
esac

MANIFEST="${MANIFEST:-$REPO/results/t2i_fixed6_v2.jsonl}"
CALIBRATION_FILE="${CALIBRATION_FILE:-$REPO/results/bandwidth_calibration_clean.json}"
PM_FILE="${PM_FILE:-$MD/powermetrics_qwen_image.txt}"
MODEL_PATH="${MODEL_PATH:-$HOME/Models/Qwen-Image-8bit}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen-Image}"
MODEL_REVISION="${MODEL_REVISION:-}"

# ---------------- 生图口径（13 档必须完全一致）----------------
QUANT="${QUANT:-8bit}"
RESOLUTION="${RESOLUTION:-1024x1024}"
STEPS="${STEPS:-20}"
GUIDANCE="${GUIDANCE:-4.0}"
SCHEDULER="${SCHEDULER:-linear}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:- }"     # 官方口径：单个空格
BATCH="${BATCH:-1}"
WARMUP="${WARMUP:-1}"                      # 每档进程内预热图张数（不计入统计）
# 多张预热图各自的 prompt（逗号分隔，逐张轮换）。WARMUP>1 时必须互不相同：
# mflux prompt_cache 键 = f"{prompt}|NEG|{negative}"（seed 不参与），重复 prompt 会让
# 第 2 张起直接命中缓存、text_encode_s 变 0.00。留空则由 bench 用内置备用池补。
WARMUP_PROMPTS="${WARMUP_PROMPTS:-}"
WARM_FIRST_STEP_RATIO="${WARM_FIRST_STEP_RATIO:-1.5}"
WARM_FIRST_IMAGE_RATIO="${WARM_FIRST_IMAGE_RATIO:-1.5}"
EXPECT_N="${EXPECT_N:-6}"                  # 清单题数（预热图不计入）
MONITOR_DURATION="${MONITOR_DURATION:-14400}"
COOLDOWN_S="${COOLDOWN_S:-60}"             # 档间冷却，利于温度/内存回落
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"          # 1 = 某档失败即中止整轮
STRESSOR_SETTLE_S="${STRESSOR_SETTLE_S:-5}"   # stressor 起压后等待
STOP_SETTLE_S="${STOP_SETTLE_S:-2}"           # 停 monitor/stressor 后等待
HASH_WEIGHTS="${HASH_WEIGHTS:-0}"          # 1 = env.json 里对权重算 sha256（慢）
SWEEP_MODE="${SWEEP_MODE:-full}"

# ---------------- 内存观测阈值（仅用于标注，不触发任何动作）----------------
GATE_MIN_AVAIL_GIB="${GATE_MIN_AVAIL_GIB:-24}"           # 档前 available 参考下限（GiB）
GATE_MAX_WIRED_GIB="${GATE_MAX_WIRED_GIB:-16}"           # 档前 wired 参考上限（GiB）
WATCHDOG_AVAIL_GIB="${WATCHDOG_AVAIL_GIB:-4}"            # 档内 available 低于该值开始计时（GiB）
WATCHDOG_HOLD_S="${WATCHDOG_HOLD_S:-120}"                # 持续低于阈值多久记一次观测（秒）
WATCHDOG_POLL_S="${WATCHDOG_POLL_S:-5}"                  # 观测轮询间隔（秒）
MAX_SWAPIN_PAGES="${MAX_SWAPIN_PAGES:-50000}"            # 档后 Δswapins 标注阈值（页）
MAX_EXCESS_S="${MAX_EXCESS_S:-30}"                       # 档后单张 excess 标注阈值（秒）
MAX_EXCESS_MEAN_S="${MAX_EXCESS_MEAN_S:-10}"             # 档后档均值 excess 标注阈值（秒）

if [ -n "${MEM_GUARD:-}" ]; then
  echo "[sweep] WARN: MEM_GUARD=${MEM_GUARD} 已废弃（当前口径 = 只记录、不拦截），该变量被忽略" | tee -a "$OUT/run.log" >&2
fi

log() { echo "$*" | tee -a "$OUT/run.log"; }
# 输出会被 $(...) 捕获的函数用这个：日志只进 run.log 与 stderr，不污染捕获值
logerr() { echo "$*" | tee -a "$OUT/run.log" >&2; }

# ---------------- 内存读取（口径与 tools/monitor_machine.py 对齐）----------------
mem_avail_gib() {
  local ps; ps=$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)
  vm_stat 2>/dev/null | awk -v ps="$ps" '
    /Pages free:/      { v=$NF; gsub("\\.", "", v); pf=v }
    /Pages inactive:/  { v=$NF; gsub("\\.", "", v); pi=v }
    /Pages purgeable:/ { v=$NF; gsub("\\.", "", v); pp=v }
    END { if (pf=="" || pi=="" || pp=="") print "NA"; else printf "%.2f\n", (pf+pi+pp)*ps/1073741824 }'
}

mem_wired_gib() {
  local ps; ps=$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)
  vm_stat 2>/dev/null | awk -v ps="$ps" '
    /Pages wired down:/ { v=$NF; gsub("\\.", "", v); pw=v }
    END { if (pw=="") print "NA"; else printf "%.2f\n", pw*ps/1073741824 }'
}

# 档前内存采样：输出 "<avail> <wired> <met>"（met = true/false），**只记录，不等待、不跳过**
mem_gate_record() {
  local label="$1" avail wired met="false"
  avail=$(mem_avail_gib); wired=$(mem_wired_gib)
  if [ "$avail" != "NA" ] && [ "$wired" != "NA" ] && \
     awk -v a="$avail" -v w="$wired" -v amin="$GATE_MIN_AVAIL_GIB" -v wmax="$GATE_MAX_WIRED_GIB" \
       'BEGIN{exit !(a>=amin && w<=wmax)}'; then
    met="true"
  fi
  logerr "[gate] ${label} 记录：avail=${avail}GiB wired=${wired}GiB 参考门槛(avail>=${GATE_MIN_AVAIL_GIB} / wired<=${GATE_MAX_WIRED_GIB}) met=${met}（只记录，不拦截）"
  echo "$avail $wired $met"
}

# 档内观测：available 持续低于阈值 → 只写日志与标记文件，**绝不终止 bench**
mem_watchdog_observe() {
  local unit="$1" low_since=0 avail now
  while :; do
    sleep "$WATCHDOG_POLL_S"
    [ -f "$unit/bench.done" ] && return 0
    avail=$(mem_avail_gib)
    case "$avail" in NA) low_since=0; continue ;; esac
    if awk -v a="$avail" -v thr="$WATCHDOG_AVAIL_GIB" 'BEGIN{exit !(a<thr)}'; then
      now=$(date +%s)
      if [ "$low_since" = "0" ]; then low_since=$now; fi
      if [ $((now - low_since)) -ge "$WATCHDOG_HOLD_S" ]; then
        echo "[watchdog] $(date +%H:%M:%S) available=${avail}GiB < ${WATCHDOG_AVAIL_GIB}GiB 持续 ${WATCHDOG_HOLD_S}s（只记录，不终止 bench）" \
          | tee -a "$OUT/run.log" "$unit/watchdog.log" >&2
        : > "$unit/watchdog.low_mem_observed"
        low_since=0
      fi
    else
      low_since=0
    fi
  done
}

# 档后指标：输出 "<Δswapins 页> <excess 均值 秒> <excess 最大 秒>"；取不到为 NA
tier_mem_metrics() {
  local unit="$1" d_swapins excess
  d_swapins=$(awk '
    FNR==NR { if ($0 ~ /Swapins:/) { v=$NF; gsub("\\.", "", v); b=v } next }
    { if ($0 ~ /Swapins:/) { v=$NF; gsub("\\.", "", v); a=v } }
    END { if (b=="" || a=="") print "NA"; else print a-b }' "$unit/sysmem_before.txt" "$unit/sysmem_after.txt" 2>/dev/null || echo NA)
  excess=$("$PY" -c 'import json, sys
rows = []
try:
    with open(sys.argv[1], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("error") is not None:
                continue
            v = r.get("excess_s")
            if isinstance(v, (int, float)):
                rows.append(float(v))
except Exception:
    pass
if not rows:
    print("NA NA")
else:
    print("%.1f %.1f" % (sum(rows) / len(rows), max(rows)))' "$unit/workload.jsonl" 2>/dev/null || echo "NA NA")
  echo "$d_swapins $excess"
}

log "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动 sweep_mode=$SWEEP_MODE model=$MODEL_NAME runtime=mflux"
log "[sweep] repo=$REPO"
log "[sweep] py=$PY"
log "[sweep] manifest=$MANIFEST"
log "[sweep] warmup=$WARMUP warmup_prompts=${WARMUP_PROMPTS:-<内置备用池>}"
log "[sweep] model_path=$MODEL_PATH repo=$MODEL_REPO revision=${MODEL_REVISION:-<未指定>}"
log "[sweep] calibration=$CALIBRATION_FILE"
log "[sweep] artifact_root=$MD"
log "[sweep] powermetrics=$PM_FILE"
log "[sweep] mem_observe=record_only gate_ref(avail>=${GATE_MIN_AVAIL_GIB}GiB,wired<=${GATE_MAX_WIRED_GIB}GiB) watch_ref(avail<${WATCHDOG_AVAIL_GIB}GiB,hold=${WATCHDOG_HOLD_S}s) swapin_ref=${MAX_SWAPIN_PAGES} excess_ref(单张>${MAX_EXCESS_S}s,均值>${MAX_EXCESS_MEAN_S}s)"

# ---------------- 前置检查（不通过就不开跑）----------------
preflight() {
  local fail=0
  [ -x "$PY" ] || { echo "[preflight] ERROR: python 不存在或不可执行: ${PY}（可用 PY=... 覆盖）" >&2; fail=1; }
  if [ -x "$PY" ]; then
    "$PY" -c "import numpy, mlx.core" 2>/dev/null || \
      { echo "[preflight] ERROR: ${PY} 缺 numpy/mlx（stressor/monitor 需要）" >&2; fail=1; }
  fi
  [ -f "$MANIFEST" ] || { echo "[preflight] ERROR: 清单不存在: $MANIFEST" >&2; fail=1; }
  if [ ! -d "$MODEL_PATH" ]; then
    echo "[preflight] ERROR: 权重目录不存在: ${MODEL_PATH}（mflux-save 8bit 产物；可用 MODEL_PATH=... 覆盖）" >&2
    fail=1
  fi
  for f in tools/bench_t2i.py tools/monitor_machine.py tools/resource_stressor.py tools/snapshot_t2i_env.py; do
    [ -f "$REPO/$f" ] || { echo "[preflight] ERROR: 仓库缺 ${f}（REPO=${REPO}）" >&2; fail=1; }
  done
  if [ ! -f "$CALIBRATION_FILE" ]; then
    echo "[preflight] ERROR: 带宽校准曲线不存在: $CALIBRATION_FILE" >&2
    echo "[preflight] HINT: 机器级共享资产可能只在旧仓库，例如 CALIBRATION_FILE=\"$HOME/AA/results/bandwidth_calibration_clean.json\"（只读引用，勿复制覆盖）" >&2
    fail=1
  fi
  [ -w "$MD" ] || { echo "[preflight] ERROR: 产物目录不可写: $MD" >&2; fail=1; }
  if [ ! -f "$PM_FILE" ]; then
    echo "[preflight] WARN: powermetrics 输出不存在: ${PM_FILE}（需用户手动 sudo powermetrics -o 该路径）" >&2
  else
    local pm_mtime; pm_mtime=$(stat -f %m "$PM_FILE" 2>/dev/null || echo 0)
    local pm_age=$(( $(date +%s) - pm_mtime ))
    [ "$pm_age" -gt 120 ] && echo "[preflight] WARN: powermetrics 文件已 ${pm_age}s 未更新，可能停了" >&2
  fi

  if [ -f "$MANIFEST" ]; then
    # 注意：清单末尾可能没有换行，wc -l 会少算一行 → 用 awk 统计非空行
    local n; n=$(awk 'NF{c++} END{print c+0}' "$MANIFEST")
    [ "$n" = "$EXPECT_N" ] || { echo "[preflight] ERROR: 清单非空行数 ${n} != 期望 ${EXPECT_N}" >&2; fail=1; }
  fi

  local resid; resid=$(pgrep -f "resource_stressor|monitor_machine|bench_t2i" 2>/dev/null | grep -v "^$$\$" | tr '\n' ' ')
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

  # bench dry-run（不加载权重）：校验清单可读 + 口径参数能被 bench 接受
  if [ -x "$PY" ] && [ -f "$MANIFEST" ]; then
    "$PY" tools/bench_t2i.py --manifest "$MANIFEST" --model-path "$MODEL_PATH" \
      --quant "$QUANT" --resolution "$RESOLUTION" --steps "$STEPS" --guidance "$GUIDANCE" \
      --scheduler "$SCHEDULER" --negative-prompt "$NEGATIVE_PROMPT" --batch-size "$BATCH" \
      --warmup "$WARMUP" ${WARMUP_PROMPTS:+--warmup-prompts "$WARMUP_PROMPTS"} \
      --out "$OUT/_preflight" --dry-run \
      || { echo "[preflight] ERROR: bench dry-run 未通过（见上）" >&2; fail=1; }
  fi
  return $fail
}

if ! preflight; then
  log "[sweep] ABORT 前置检查未通过 $(date +%H:%M:%S)"
  exit 1
fi

# ---------------- 环境/口径快照 ----------------
PARAMS_JSON=$(printf '{"quant":"%s","resolution":"%s","steps":%s,"guidance":%s,"scheduler":"%s","negative_prompt_len":%s,"batch":%s,"warmup":%s,"warm_first_step_ratio":%s,"warm_first_image_ratio":%s,"sweep_mode":"%s","cooldown_s":%s,"model_repo":"%s","model_revision":"%s"}' \
  "$QUANT" "$RESOLUTION" "$STEPS" "$GUIDANCE" "$SCHEDULER" "${#NEGATIVE_PROMPT}" "$BATCH" "$WARMUP" \
  "$WARM_FIRST_STEP_RATIO" "$WARM_FIRST_IMAGE_RATIO" "$SWEEP_MODE" "$COOLDOWN_S" \
  "$MODEL_REPO" "$MODEL_REVISION")
HASH_FLAG=""; [ "$HASH_WEIGHTS" = "1" ] && HASH_FLAG="--hash-weights"
if [ ! -f "$OUT/env.json" ]; then
  "$PY" tools/snapshot_t2i_env.py --out "$OUT/env.json" --repo "$REPO" \
    --calibration-file "$CALIBRATION_FILE" --manifest "$MANIFEST" \
    --model-path "$MODEL_PATH" --model-repo "$MODEL_REPO" --model-revision "$MODEL_REVISION" \
    --powermetrics-file "$PM_FILE" $HASH_FLAG --params-json "$PARAMS_JSON" \
    || echo "[sweep] WARN: env.json 快照失败（不阻断）" >&2
else
  log "[sweep] resume：${OUT}/env.json 已存在，保留首跑快照"
fi

# ---------------- bench 调用（每档唯一入口，保证 13 档参数完全一致）----------------
run_bench() {
  # 用法：run_bench <bench 输出目录> <live counters 文件> <日志文件>
  local out_dir="$1" counters="$2" log_file="$3"
  local extra=""
  [ -n "$MODEL_REVISION" ] && extra="$extra --model-revision $MODEL_REVISION"
  # WARMUP_PROMPTS 含空格，必须整体引号传递；留空则不传（bench 用内置池）
  local warmup_prompts_arg=""
  [ -n "$WARMUP_PROMPTS" ] && warmup_prompts_arg="--warmup-prompts $WARMUP_PROMPTS"
  "$PY" tools/bench_t2i.py \
    --manifest "$MANIFEST" \
    --model-path "$MODEL_PATH" \
    --model-repo "$MODEL_REPO" \
    $extra \
    --quant "$QUANT" \
    --resolution "$RESOLUTION" \
    --steps "$STEPS" \
    --guidance "$GUIDANCE" \
    --scheduler "$SCHEDULER" \
    --negative-prompt "$NEGATIVE_PROMPT" \
    --batch-size "$BATCH" \
    --warmup "$WARMUP" \
    $warmup_prompts_arg \
    --warm-first-step-ratio "$WARM_FIRST_STEP_RATIO" \
    --warm-first-image-ratio "$WARM_FIRST_IMAGE_RATIO" \
    --out "$out_dir" \
    --live-counters-file "$counters" \
    > "$log_file" 2>&1
}

UNITS_OK=0
UNITS_FAIL=0

add_flag() {
  # 往当前档的 FLAGS_JSON（调用方 local）里追加一个标注；只用于记录，不触发动作
  if [ -n "$FLAGS_JSON" ]; then FLAGS_JSON="${FLAGS_JSON}, "; fi
  FLAGS_JSON="${FLAGS_JSON}\"$1\""
}

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    if [ -f "$unit/bench.done" ] && [ -f "$unit/mem_metrics.json" ]; then
      log "[unit] ${dim} ${tier} skip（已完成 ${unit}，resume 不重跑）"
      continue
    fi
    mkdir -p "$unit"
    log "[unit] ${dim} ${tier} manifest=t2i_fixed6 start $(date +%H:%M:%S)"

    # 0) 档前内存采样：**只记录**，不等待、不跳过该档
    local gate_info gate_avail gate_wired gate_met
    gate_info=$(mem_gate_record "${dim}_${tier}")
    gate_avail=$(echo "$gate_info" | awk '{print $1}')
    gate_wired=$(echo "$gate_info" | awk '{print $2}')
    gate_met=$(echo "$gate_info" | awk '{print $3}')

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
            --theoretical-bandwidth-gb-s 307 --calibration-file "$CALIBRATION_FILE" \
            --duration 0 --status-file "$unit/stressor_status.jsonl" > "$unit/stressor.log" 2>&1 &
          stressor_pid=$! ;;
      esac
      echo "$stressor_pid" > "$unit/stressor.pid"
      echo "  stressor_pid=$stressor_pid" | tee -a "$OUT/run.log"
    fi

    if [ "$STRESSOR_SETTLE_S" != "0" ]; then sleep "$STRESSOR_SETTLE_S"; fi

    # 2) monitor（后台，覆盖该档；powermetrics 跟随生图专属文件）
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration "$MONITOR_DURATION" \
      --follow-powermetrics --powermetrics-file "$PM_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（后台起 + wait；每档新进程 → 冷启动 → 档内预热图）
    #    档内观测只记录 available 低水位，**不终止 bench**
    run_bench "$unit/bench" "$unit/workload.jsonl" "$unit/bench.log" &
    local bench_pid=$!
    echo "$bench_pid" > "$unit/bench.pid"
    mem_watchdog_observe "$unit" &
    local watchdog_pid=$!
    wait "$bench_pid"
    local bench_rc=$?
    : > "$unit/bench.done"
    kill "$watchdog_pid" 2>/dev/null

    # 4) 停 monitor + stressor（都是本次任务自己起的进程，按精确 PID）
    kill "$monitor_pid" 2>/dev/null
    [ -n "$stressor_pid" ] && kill "$stressor_pid" 2>/dev/null
    if [ "$STOP_SETTLE_S" != "0" ]; then sleep "$STOP_SETTLE_S"; fi

    { echo "# $(date +%FT%T%z)"; vm_stat; echo; sysctl vm.swapusage; } > "$unit/sysmem_after.txt" 2>&1

    local n; n=$(awk 'NF{c++} END{print c+0}' "$unit/workload.jsonl" 2>/dev/null)
    n=${n:-0}
    local status="ok"
    if [ "$bench_rc" != "0" ] || [ "$n" -lt "$EXPECT_N" ]; then status="FAILED"; fi

    # 5) 档后指标：只记录 + 标注（不保留 contaminated_ 现场、不重跑）
    local metrics d_swapins excess_mean excess_max wd_seen="false" FLAGS_JSON=""
    metrics=$(tier_mem_metrics "$unit")
    d_swapins=$(echo "$metrics" | awk '{print $1}')
    excess_mean=$(echo "$metrics" | awk '{print $2}')
    excess_max=$(echo "$metrics" | awk '{print $3}')
    if [ -f "$unit/watchdog.low_mem_observed" ]; then wd_seen="true"; fi
    if [ "$gate_met" != "true" ]; then add_flag "gate_unmet"; fi
    if [ "$wd_seen" = "true" ]; then add_flag "watchdog_low_mem"; fi
    if [ "$d_swapins" != "NA" ] && awk -v v="$d_swapins" -v thr="$MAX_SWAPIN_PAGES" 'BEGIN{exit !(v+0>thr+0)}'; then
      add_flag "swapin_over"
    fi
    if [ "$excess_max" != "NA" ] && awk -v e="$excess_max" -v thr="$MAX_EXCESS_S" 'BEGIN{exit !(e+0>thr+0)}'; then
      add_flag "excess_over"
    fi
    if [ "$excess_mean" != "NA" ] && awk -v e="$excess_mean" -v thr="$MAX_EXCESS_MEAN_S" 'BEGIN{exit !(e+0>thr+0)}'; then
      add_flag "excess_mean_over"
    fi

    {
      printf '{\n'
      printf '  "mode": "record_only",\n'
      printf '  "gate": {"avail_gib": "%s", "wired_gib": "%s", "min_avail_gib": %s, "max_wired_gib": %s, "met": %s},\n' \
        "$gate_avail" "$gate_wired" "$GATE_MIN_AVAIL_GIB" "$GATE_MAX_WIRED_GIB" "$gate_met"
      printf '  "swapin_pages": "%s",\n' "$d_swapins"
      printf '  "excess_mean_s": "%s",\n' "$excess_mean"
      printf '  "excess_max_s": "%s",\n' "$excess_max"
      printf '  "watchdog_low_mem_observed": %s,\n' "$wd_seen"
      printf '  "thresholds": {"max_swapin_pages": %s, "max_excess_s": %s, "max_excess_mean_s": %s, "watchdog_avail_gib": %s, "watchdog_hold_s": %s},\n' \
        "$MAX_SWAPIN_PAGES" "$MAX_EXCESS_S" "$MAX_EXCESS_MEAN_S" "$WATCHDOG_AVAIL_GIB" "$WATCHDOG_HOLD_S"
      printf '  "flags": [%s]\n' "$FLAGS_JSON"
      printf '}\n'
    } > "$unit/mem_metrics.json"

    log "[unit] ${dim} ${tier} manifest=t2i_fixed6 end $(date +%H:%M:%S) workload=$n bench_rc=$bench_rc status=$status mem_flags=[${FLAGS_JSON}] gate_met=$gate_met swapin_pages=$d_swapins excess_mean_s=$excess_mean excess_max_s=$excess_max"

    if [ "$status" = "ok" ]; then UNITS_OK=$((UNITS_OK+1)); else UNITS_FAIL=$((UNITS_FAIL+1)); fi

    if [ "$status" != "ok" ] && [ "$STOP_ON_FAIL" = "1" ]; then
      log "[sweep] STOP_ON_FAIL=1，${dim} ${tier} 失败，中止整轮"
      log "[done] $OUT $(date +%H:%M:%S) units_ok=$UNITS_OK units_fail=$UNITS_FAIL"
      exit 1
    fi

    if [ "$COOLDOWN_S" != "0" ]; then sleep "$COOLDOWN_S"; fi
  done
}

if [ "$SWEEP_MODE" = "smoke" ]; then
  # 关键档先行：单张 3–5 分钟 + 内存 40–45GB，先校准单张耗时 / 峰值内存 / 分段字段
  run_dim baseline 0
  run_dim cpu 60
  run_dim gpu 60
  run_dim bandwidth 60
elif [ "$SWEEP_MODE" = "units" ]; then
  # 只跑指定档位（定向验证 / 污染档重跑）：UNITS="<dim> <tier> [<dim> <tier> ...]"
  if [ -z "${UNITS:-}" ]; then
    log "[sweep] ERROR: SWEEP_MODE=units 需要 UNITS=\"<dim> <tier> ...\""
    exit 1
  fi
  set -- $UNITS
  while [ "$#" -ge 2 ]; do
    run_dim "$1" "$2"
    shift 2
  done
else
  run_dim baseline 0          # 无资源竞争的正常表现（对照基线）
  run_dim cpu 20 40 60 80
  run_dim gpu 20 40 60 80
  run_dim bandwidth 20 40 60 80
fi

log "[done] $OUT $(date +%H:%M:%S) units_ok=$UNITS_OK units_fail=$UNITS_FAIL"
