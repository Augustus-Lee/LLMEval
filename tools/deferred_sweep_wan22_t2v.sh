#!/bin/bash
# 定时启动 Wan2.2-T2V-A14B 生视频资源竞争 sweep（ComfyUI-GGUF 版）
#
# 参考：tools/deferred_sweep_qwen38_flash_next.sh（文本线 splash 定时版）
# 差异：推理服务从 splash 18082 改为 ComfyUI(8188)，sweep 脚本改为 tools/stress_sweep_t2v.sh。
#
# 目标机器（默认 jiuwen / macmini-m5-jiuwen）：
#   仓库:      $HOME/LLMEval
#   ComfyUI:   $HOME/comfyui-bench（独立目录 + venv）
#   权重:      $HOME/Models/Wan2.2-T2V-A14B-GGUF
#   校准曲线:  $HOME/AA/results/bandwidth_calibration_clean.json（机器级共享只读资产）
#   powermetrics: 需用户手动 sudo powermetrics -o <PM_FILE>；本脚本永不触碰 powermetrics。
#
# 用法：
#   bash tools/deferred_sweep_wan22_t2v.sh ["YYYY-MM-DD HH:MM:SS"]
#   不传参数时使用下方 TARGET_DATETIME；环境变量可覆盖路径与 sweep 参数。
#
# 流程：等点 → 清场（ComfyUI 精确 PID + 残留 stressor/monitor/bench + 其它占内存常驻进程；
#       powermetrics 不动）→ preflight → 启动 ComfyUI(8188) → 等 /system_stats ready(≤300s)
#       → 后台启动 stress_sweep_t2v.sh → 记录 PID 后 watcher 退出。
#
# 清场里的「其它占内存常驻进程」（Splash 文本线服务、pair-bench 的 nvpair-*、llama-server、
# mlx_lm.server 等）由 KILL_EXTRA 控制：
#   1（默认）按名单停；0 = 不动；dry = 只打印将要停的进程（预览）。
#   只按「进程短名精确/前缀」或「python 进程 + 命令行关键字」匹配，不做整条命令行模糊匹配；
#   本脚本自身及其祖先进程链（ssh 会话等）一律跳过，sshd / launchd / powermetrics 永不碰。
set -uo pipefail

# ---------------- 基础配置（全部可用环境变量覆盖）----------------
TARGET_DATETIME="${1:-2026-12-15 00:00:00}"

REPO="${REPO:-$HOME/LLMEval}"
COMFY_DIR="${COMFY_DIR:-$HOME/comfyui-bench}"
COMFY_PY="${COMFY_PY:-$COMFY_DIR/venv/bin/python}"
COMFY_PID_FILE="${COMFY_PID_FILE:-$COMFY_DIR/comfy.pid}"
PORT="${PORT:-8188}"
COMFY_URL="${COMFY_URL:-http://127.0.0.1:${PORT}}"
COMFYUI_URL="${COMFYUI_URL:-$COMFY_URL}"
COMFY_ARGS="${COMFY_ARGS:---fast-disk --cache-none}"

# 清场时额外要停的常驻进程（占内存、与本次生视频评测无关）
KILL_EXTRA="${KILL_EXTRA:-1}"                       # 1 = 按名单停；0 = 不动；dry = 只预览
KILL_COMM="${KILL_COMM:-splash nvpair-* llama-server}"  # 进程短名（ucomm），支持 nvpair-* 前缀通配
KILL_PYEXE="${KILL_PYEXE:-mlx_lm.server}"           # python 进程 args 含这些可执行名任一即命中（空格分隔）
KILL_ARGS="${KILL_ARGS:--m server.server}"          # python 进程的命令行需包含（用 -m 形式降低误命中）
KILL_ARGS_ALL="${KILL_ARGS_ALL:-splash}"            # ……并且同时包含这些关键字
# 默认不动的（容易断会话 / 丢界面状态，需要时显式加进 KILL_COMM 或 KILL_ARGS）：
#   UURemote（远程桌面）、DeepSeek Harness、qwen_image_mcp.py

# 内存大户兜底清理：名单之外，凡逻辑内存 >= KILL_MEM_MB 的进程一律停掉。
# 判定口径必须用 top 的 MEM 列——Apple Silicon 上 ps 的 rss 只算 CPU 驻留页，
# 模型权重在统一内存/GPU 里，实测 llama-server 的 ps rss 仅 2.6MB 而 top MEM 为 33G。
KILL_BY_MEM="${KILL_BY_MEM:-1}"                    # 1=按内存阈值兜底停；0=关闭；dry=只预览
KILL_MEM_MB="${KILL_MEM_MB:-2048}"                 # >= 该 MB 视为内存大户
# 保护名单（支持 * 前缀通配）：会话/桌面/采样类，kill 会断远控或掉登录，默认不动
KILL_MEM_SKIP_COMM="${KILL_MEM_SKIP_COMM:-sshd* launchd kernel_task powermetrics WindowServer loginwindow Finder Terminal Screen* UURemote* DeepSeek* mds* distnoted*}"

# 起 ComfyUI 前的内存/swap 门禁。macOS 无法主动释放 swap（没有 swapoff，删 swapfile 会崩），
# 不达标只能等或重启，所以默认「阻断」而不是硬启动，避免再次出现脏起点换页污染。
MEM_GATE="${MEM_GATE:-1}"                          # 1=不达标即终止；0=仅告警继续；dry=只检查不阻断
# 门禁口径：常驻内存（wired）、swap used、available 三项同时达标才启动。
# - wired < RESIDENT_MAX_GIB：机器上没有被锁死的大块内存，评测模型（约 41G）加载后不会换页；
# - swap used <= MAX_SWAP_USED_MB：残留换出页少，评测期间不会被换回抢占带宽；
# - available > MIN_AVAIL_GIB：真正可用的内存（free+inactive+purgeable）留足模型加载空间。
RESIDENT_MAX_GIB="${RESIDENT_MAX_GIB:-10}"         # 常驻内存（wired）上限
MAX_SWAP_USED_MB="${MAX_SWAP_USED_MB:-16384}"      # swap 已用上限（16G）
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-30}"               # available 下限（30G）
MEM_GATE_WAIT_S="${MEM_GATE_WAIT_S:-1800}"         # 不达标时最多等待秒数（kill 后等内核回收）
MEM_GATE_POLL_S="${MEM_GATE_POLL_S:-30}"           # 轮询间隔秒

kill_extra_procs() {
  case "$KILL_EXTRA" in
    1|yes|on|dry) : ;;
    *) log "清场(其它进程): KILL_EXTRA=${KILL_EXTRA}，跳过"; return 0 ;;
  esac
  # 本脚本自身 + 祖先进程链（ssh 会话 / nohup 等）一律跳过
  local skip=" $$ " pid ppid
  pid=$$
  while [ -n "$pid" ] && [ "$pid" != "0" ] && [ "$pid" != "1" ]; do
    ppid=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$ppid" ] || break
    skip="$skip$ppid "
    pid="$ppid"
  done
  local victims pids="" vpid vcomm vargs
  victims=$(ps -Ao pid=,ucomm=,args= 2>/dev/null | awk -v cp="$KILL_COMM" -v pe="$KILL_PYEXE" -v ak="$KILL_ARGS" -v aa="$KILL_ARGS_ALL" '
    BEGIN { nc = split(cp, C, " "); npe = split(pe, P, " "); na = split(aa, A, " ") }
    {
      pid = $1; comm = $2
      args = ""
      for (i = 3; i <= NF; i++) args = args (i > 3 ? " " : "") $i
      hit = 0
      for (i = 1; i <= nc; i++) {
        p = C[i]
        if (p ~ /\*$/) { pre = substr(p, 1, length(p) - 1); if (index(comm, pre) == 1) hit = 1 }
        else if (comm == p) hit = 1
      }
      if (!hit && pe != "" && tolower(comm) ~ /^python/) {
        for (i = 1; i <= npe && !hit; i++) if (P[i] != "" && index(args, P[i]) > 0) hit = 1
      }
      if (!hit && ak != "" && tolower(comm) ~ /^python/) {
        hit = (index(args, ak) > 0)
        for (i = 1; i <= na && hit; i++) if (index(args, A[i]) == 0) hit = 0
      }
      if (hit) print pid "\t" comm "\t" args
    }')
  if [ -z "$victims" ]; then
    log "清场(其它进程): 无匹配进程"
    return 0
  fi
  while IFS="$(printf '\t')" read -r vpid vcomm vargs; do
    [ -n "$vpid" ] || continue
    case "$skip" in *" $vpid "*) continue ;; esac
    case "$vcomm" in sshd*|launchd|kernel_task|powermetrics) continue ;; esac
    pids="$pids$vpid "
    log "清场(其它进程): PID=$vpid COMM=$vcomm CMD=$(printf '%s' "$vargs" | cut -c1-120)"
  done <<EOF
$victims
EOF
  if [ -z "$pids" ]; then
    log "清场(其它进程): 过滤后无可停进程"
    return 0
  fi
  if [ "$KILL_EXTRA" = "dry" ]; then
    log "清场(其它进程): dry 模式，未发送信号（将停:${pids}）"
    return 0
  fi
  for pid in $pids; do kill "$pid" 2>/dev/null; done
  log "已发送 SIGTERM 到:${pids}，等待 10s"
  local waited=0 alive
  while :; do
    alive=0
    for pid in $pids; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = "0" ] && break
    if [ "$waited" -ge 10 ]; then
      for pid in $pids; do
        if kill -0 "$pid" 2>/dev/null; then
          log "清场(其它进程): PID=$pid TERM 未退出，升级 SIGKILL"
          kill -9 "$pid" 2>/dev/null
        fi
      done
      break
    fi
    sleep 1
    waited=$((waited + 1))
  done
  log "清场(其它进程)完成"
}

_comm_in_list() {
  # $1=comm  $2=空格分隔列表（支持 * 结尾的前缀通配）
  local c="$1" item p
  for item in $2; do
    case "$item" in
      *\*) p="${item%\*}"; case "$c" in "$p"*) return 0 ;; esac ;;
      *) [ "$c" = "$item" ] && return 0 ;;
    esac
  done
  return 1
}

_mem_to_mb() {
  # top MEM 列（33G / 3997M / 512K / 纯数字）-> MB
  local v="$1" u n
  u=$(printf '%s' "$v" | sed 's/[0-9.]//g')
  n=$(printf '%s' "$v" | sed 's/[^0-9.]//g')
  case "$u" in
    G|g) awk "BEGIN{printf \"%d\", $n*1024}" ;;
    K|k) awk "BEGIN{printf \"%d\", $n/1024}" ;;
    *)   awk "BEGIN{printf \"%d\", $n}" ;;
  esac
}

read_swap_used_mb() {
  sysctl -n vm.swapusage 2>/dev/null | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p' | head -1
}

read_resident_gib() {
  # 常驻内存 = wired（不可换出页）。vm_stat 的 Pages wired down。
  vm_stat 2>/dev/null | awk '
    /page size of/ {for(i=1;i<=NF;i++) if($i ~ /^[0-9]+$/) {ps=$i; break}}
    /^Pages wired down/ {v=$NF; gsub(/[^0-9]/,"",v); wired=v}
    END {if (ps>0) printf "%.2f", wired*ps/1073741824; else printf ""}'
}

read_avail_gib() {
  # 与 monitor_machine.py 的 available_gib_approx 同口径：free + inactive + purgeable
  vm_stat 2>/dev/null | awk '
    /page size of/ {for(i=1;i<=NF;i++) if($i ~ /^[0-9]+$/) {ps=$i; break}}
    /^Pages free/ {v=$NF; gsub(/[^0-9]/,"",v); free=v}
    /^Pages inactive/ {v=$NF; gsub(/[^0-9]/,"",v); inact=v}
    /^Pages purgeable/ {v=$NF; gsub(/[^0-9]/,"",v); purg=v}
    END {if (ps>0) printf "%.2f", (free+inact+purg)*ps/1073741824; else printf ""}'
}

kill_by_mem_procs() {
  case "$KILL_BY_MEM" in
    1|yes|on|dry) : ;;
    *) log "清场(内存大户): KILL_BY_MEM=${KILL_BY_MEM}，跳过"; return 0 ;;
  esac
  case "$KILL_MEM_MB" in
    ""|0) log "清场(内存大户): KILL_MEM_MB=${KILL_MEM_MB}，跳过"; return 0 ;;
  esac
  # 本脚本自身 + 祖先进程链（ssh 会话 / nohup 等）一律跳过
  local skip=" $$ " pid ppid
  pid=$$
  while [ -n "$pid" ] && [ "$pid" != "0" ] && [ "$pid" != "1" ]; do
    ppid=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$ppid" ] || break
    skip="$skip$ppid "
    pid="$ppid"
  done
  local rows pids="" vpid vmem vmb vcomm vargs
  rows=$(top -l 1 -o mem -n 40 -stats pid,mem 2>/dev/null \
    | awk '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9.]+[KMGkmg]?$/ {print $1"\t"$2}')
  [ -n "$rows" ] || { log "清场(内存大户): top 未取到进程列表，跳过"; return 0; }
  while IFS="$(printf '\t')" read -r vpid vmem; do
    [ -n "$vpid" ] || continue
    case "$skip" in *" $vpid "*) continue ;; esac
    vmb=$(_mem_to_mb "$vmem")
    [ -n "$vmb" ] || continue
    [ "$vmb" -ge "$KILL_MEM_MB" ] 2>/dev/null || continue
    vcomm=$(ps -o ucomm= -p "$vpid" 2>/dev/null | tr -d ' ')
    [ -n "$vcomm" ] || continue
    vargs=$(ps -o command= -p "$vpid" 2>/dev/null | cut -c1-120)
    if _comm_in_list "$vcomm" "$KILL_MEM_SKIP_COMM"; then
      log "清场(内存大户): 保护 PID=$vpid COMM=$vcomm MEM=${vmb}MB（会话/桌面/采样，不动）"
      continue
    fi
    pids="$pids$vpid "
    log "清场(内存大户): PID=$vpid COMM=$vcomm MEM=${vmb}MB CMD=$vargs"
  done <<EOF
$rows
EOF
  if [ -z "$pids" ]; then
    log "清场(内存大户): 无可停进程"
    return 0
  fi
  if [ "$KILL_BY_MEM" = "dry" ]; then
    log "清场(内存大户): dry 模式，未发送信号（将停:${pids}）"
    return 0
  fi
  for pid in $pids; do kill "$pid" 2>/dev/null; done
  log "清场(内存大户): 已发送 SIGTERM 到:${pids}，等待 15s"
  local waited=0 alive
  while :; do
    alive=0
    for pid in $pids; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = "0" ] && break
    if [ "$waited" -ge 15 ]; then
      for pid in $pids; do
        if kill -0 "$pid" 2>/dev/null; then
          log "清场(内存大户): PID=$pid TERM 未退出，升级 SIGKILL"
          kill -9 "$pid" 2>/dev/null
        fi
      done
      break
    fi
    sleep 1
    waited=$((waited + 1))
  done
  log "清场(内存大户)完成"
}

mem_swap_gate() {
  local waited=0 swap resident avail
  while :; do
    swap=$(read_swap_used_mb)
    resident=$(read_resident_gib)
    avail=$(read_avail_gib)
    if [ -n "$swap" ] && [ -n "$resident" ] && [ -n "$avail" ] \
       && awk "BEGIN{exit !($resident < $RESIDENT_MAX_GIB && $swap <= $MAX_SWAP_USED_MB && $avail > $MIN_AVAIL_GIB)}"; then
      log "内存门禁通过: 常驻(wired)=${resident}GiB(<${RESIDENT_MAX_GIB}) swap_used=${swap}MB(<=${MAX_SWAP_USED_MB}) available=${avail}GiB(>${MIN_AVAIL_GIB})"
      return 0
    fi
    log "内存门禁未达标: 常驻(wired)=${resident}GiB(需<${RESIDENT_MAX_GIB}) swap_used=${swap}MB(需<=${MAX_SWAP_USED_MB}) available=${avail}GiB(需>${MIN_AVAIL_GIB})，已等 ${waited}s"
    # dry / 0：只检查一次，不等待、不再清理，立即返回（避免 dry 模式误触发 kill）
    if [ "$MEM_GATE" = "dry" ]; then
      log "内存门禁: dry 模式，只检查不阻断"
      return 0
    fi
    if [ "$MEM_GATE" = "0" ]; then
      log "WARN: 内存/swap 未达标但 MEM_GATE=0，继续启动（可能发生换页污染）"
      return 0
    fi
    [ "$waited" -ge "$MEM_GATE_WAIT_S" ] && break
    sleep "$MEM_GATE_POLL_S"
    waited=$((waited + MEM_GATE_POLL_S))
    # 等待期间再清一次：可能有进程没死透、或等待期间又起了新的内存大户
    kill_by_mem_procs
  done
  log "ERROR: 内存/swap 门禁超时未达标，终止（不启动 ComfyUI/sweep）"
  log "  当前 常驻(wired)=${resident}GiB / swap_used=${swap}MB / available=${avail}GiB，已等待 ${waited}s 仍未达标。"
  log "  处置建议（按顺序）："
  log "   1) 手动停掉剩余大内存服务后重跑本任务——脚本会 kill 大户并轮询等待，无需重启；"
  log "   2) 仍不达标再考虑重启机器（macOS 无法主动释放 swap，swap 文件只有重启才回收）。"
  return 1
}

MODEL_NAME="${MODEL_NAME:-Wan2.2-T2V-A14B}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$REPO/results/$MODEL_NAME}"
MANIFEST="${MANIFEST:-$REPO/results/t2v_fixed1_v2.jsonl}"
WORKFLOW="${WORKFLOW:-$REPO/tools/workflows/wan22_t2v_a14b_gguf_api.json}"
CALIBRATION_FILE="${CALIBRATION_FILE:-$HOME/AA/results/bandwidth_calibration_clean.json}"
PM_FILE="${PM_FILE:-$ARTIFACT_ROOT/powermetrics_wan22_t2v.txt}"
MODELS_ROOT="${MODELS_ROOT:-$HOME/Models/Wan2.2-T2V-A14B-GGUF}"

# sweep 参数透传（13 档全量默认；可环境变量覆盖）
SWEEP_MODE="${SWEEP_MODE:-full}"
QUANT="${QUANT:-Q4_K_M}"
RESOLUTION="${RESOLUTION:-480p}"
FRAMES="${FRAMES:-33}"
FPS="${FPS:-16}"
STEPS="${STEPS:-20}"
BATCH="${BATCH:-1}"
CFG_HIGH="${CFG_HIGH:-4.0}"
CFG_LOW="${CFG_LOW:-3.0}"
SHIFT="${SHIFT:-12.0}"
BOUNDARY="${BOUNDARY:-0.875}"
SAMPLER="${SAMPLER:-uni_pc}"
SCHEDULER="${SCHEDULER:-simple}"
WARMUP="${WARMUP:-0}"
PREWARM="${PREWARM:-1}"
RETRIES="${RETRIES:-0}"
EXPECT_N="${EXPECT_N:-1}"
MONITOR_DURATION="${MONITOR_DURATION:-14400}"
COOLDOWN_S="${COOLDOWN_S:-60}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"
CLEAR_QUEUE="${CLEAR_QUEUE:-0}"
FREE_AFTER="${FREE_AFTER:-0}"
HASH_WEIGHTS="${HASH_WEIGHTS:-0}"

mkdir -p "$ARTIFACT_ROOT"
LOG="$ARTIFACT_ROOT/deferred_run_$(date +%Y%m%d_%H%M%S).log"

TARGET_EPOCH=$(date -j -f "%Y-%m-%d %H:%M:%S" "$TARGET_DATETIME" +%s 2>/dev/null || {
  echo "[deferred] ERROR: 无法解析目标时间: ${TARGET_DATETIME}（格式 YYYY-MM-DD HH:MM:SS）" >&2
  exit 1
})

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "=== watcher 启动 PID=$$ 目标时间 $TARGET_DATETIME ==="
log "[deferred] repo=$REPO comfy_dir=$COMFY_DIR comfy_py=$COMFY_PY port=$PORT sweep_mode=$SWEEP_MODE"

# ---------------- 1) 等到点 ----------------
while [ "$(date +%s)" -lt "$TARGET_EPOCH" ]; do sleep 30; done
log "到点，开始执行"

# ---------------- 2) 清场 ----------------
# 2.1 残留评测进程：resource_stressor / monitor_machine / bench_t2v
EVAL_PIDS=""
for pat in 'resource_stressor' 'monitor_machine' 'bench_t2v'; do
  for pid in $(pgrep -f "$pat" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    case " $EVAL_PIDS " in *" $pid "*) continue ;; esac
    EVAL_PIDS="$EVAL_PIDS $pid"
    log "清场(评测进程): PID=$pid CMD=$(ps -o command= -p "$pid" 2>/dev/null | cut -c1-140)"
  done
done

# 2.2 ComfyUI：优先用 comfy.pid 精确停；无 pid 文件时才按“本机 8188 main.py”兜底
COMFY_PIDS=""
if [ -s "$COMFY_PID_FILE" ]; then
  _cpid=$(tr -d '[:space:]' < "$COMFY_PID_FILE")
  if [ -n "$_cpid" ] && kill -0 "$_cpid" 2>/dev/null; then
    COMFY_PIDS=" $_cpid"
    log "清场(ComfyUI, comfy.pid): PID=$_cpid CMD=$(ps -o command= -p "$_cpid" 2>/dev/null | cut -c1-140)"
  fi
else
  for pid in $(pgrep -f "main.py --listen 127.0.0.1 --port ${PORT}" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    case " $COMFY_PIDS " in *" $pid "*) continue ;; esac
    COMFY_PIDS="$COMFY_PIDS $pid"
    log "清场(ComfyUI, 兜底匹配): PID=$pid CMD=$(ps -o command= -p "$pid" 2>/dev/null | cut -c1-140)"
  done
fi

ALL_PIDS="$EVAL_PIDS$COMFY_PIDS"
if [ -z "$ALL_PIDS" ]; then
  log "清场: 无匹配进程，跳过"
else
  for pid in $ALL_PIDS; do kill "$pid" 2>/dev/null; done
  log "已发送 SIGTERM 到:${ALL_PIDS}，等待 15s"
  sleep 15
  for pid in $ALL_PIDS; do
    if kill -0 "$pid" 2>/dev/null; then
      log "清场: PID=$pid TERM 未退出，升级 SIGKILL"
      kill -9 "$pid" 2>/dev/null
    fi
  done
  sleep 5
  log "清场完成，复查残留:"
  pgrep -afil "resource_stressor|monitor_machine|bench_t2v|main.py --listen 127.0.0.1 --port ${PORT}" 2>/dev/null | grep -v powermetrics | tee -a "$LOG" || log "  无残留"
fi

# 2.3 其它占内存的常驻进程（Splash / pair-bench 等），在起 ComfyUI 之前停掉
kill_extra_procs
# 2.4 内存大户兜底：名单之外仍占大内存的进程一律停（会话/桌面/采样类受保护）
kill_by_mem_procs
log "清场后内存: $(top -l 1 -n 0 | grep '^PhysMem' | sed 's/  */ /g')"
log "清场后 swap: $(sysctl -n vm.swapusage 2>/dev/null)"

# ---------------- 3) preflight ----------------
ok=1
[ -d "$REPO" ] || { log "ERROR: 仓库不存在: $REPO"; ok=0; }
[ -x "$COMFY_PY" ] || { log "ERROR: ComfyUI venv python 不存在或不可执行: $COMFY_PY"; ok=0; }
[ -f "$MANIFEST" ] || { log "ERROR: 固定清单缺失: $MANIFEST"; ok=0; }
[ -f "$WORKFLOW" ] || { log "ERROR: workflow 模板缺失: $WORKFLOW"; ok=0; }
[ -s "$CALIBRATION_FILE" ] || { log "ERROR: 带宽校准曲线缺失: $CALIBRATION_FILE"; ok=0; }
[ -d "$MODELS_ROOT" ] || { log "ERROR: 模型权重目录缺失: $MODELS_ROOT"; ok=0; }
[ -f "$REPO/tools/stress_sweep_t2v.sh" ] || { log "ERROR: sweep 脚本缺失: $REPO/tools/stress_sweep_t2v.sh"; ok=0; }
for f in bench_t2v.py monitor_machine.py resource_stressor.py snapshot_t2v_env.py; do
  [ -f "$REPO/tools/$f" ] || { log "ERROR: 仓库缺 tools/$f"; ok=0; }
done

if [ -f "$MANIFEST" ]; then
  n=$(awk 'NF{c++} END{print c+0}' "$MANIFEST")
  [ "$n" = "$EXPECT_N" ] || { log "ERROR: 清单非空行数 $n != 期望 $EXPECT_N"; ok=0; }
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  log "ERROR: 端口 $PORT 仍被占用（清场失败或另有服务）"
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN | tee -a "$LOG"
  ok=0
fi

if [ ! -f "$PM_FILE" ]; then
  log "WARN: powermetrics 输出不存在($PM_FILE)——你尚未按 SOP 路径重启 powermetrics 的话，GPU 指标将缺失（不阻断）"
else
  pm_age=$(( $(date +%s) - $(stat -f %m "$PM_FILE" 2>/dev/null || echo 0) ))
  [ "$pm_age" -gt 120 ] && log "WARN: powermetrics 文件已 ${pm_age}s 未更新，可能已停"
fi

if [ "$ok" != "1" ]; then
  log "preflight 未通过，终止（不启动 ComfyUI/sweep）"
  exit 1
fi
log "preflight 通过"

# ---------------- 3.5) 内存/swap 门禁 ----------------
# 不达标就终止，避免带脏 swap 启动导致换页污染（历史多次因此污染 baseline/bandwidth 档）
if ! mem_swap_gate; then
  log "因内存/swap 门禁未通过而终止，现场保留待查"
  exit 1
fi

# ---------------- 4) 启动 ComfyUI ----------------
TS=$(date +%Y%m%d_%H%M%S)
COMFY_LOG="$COMFY_DIR/comfy_deferred_$TS.log"
cd "$COMFY_DIR" || { log "ERROR: 无法进入 $COMFY_DIR"; exit 1; }
# shellcheck disable=SC2086
nohup "$COMFY_PY" main.py --listen 127.0.0.1 --port "$PORT" $COMFY_ARGS \
  > "$COMFY_LOG" 2>&1 < /dev/null &
COMFY_PID=$!
echo "$COMFY_PID" > "$COMFY_PID_FILE"
log "ComfyUI 已启动 PID=${COMFY_PID}，轮询 /system_stats（最长 300s）"

ready=0
for i in $(seq 1 60); do
  if curl -fsS -m 3 "$COMFY_URL/system_stats" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$COMFY_PID" 2>/dev/null; then
    log "ERROR: ComfyUI 进程已死亡，终止"
    tail -n 40 "$COMFY_LOG" | tee -a "$LOG"
    exit 1
  fi
  sleep 5
done
if [ "$ready" != "1" ]; then
  log "ERROR: ComfyUI 300s 未就绪，终止（现场保留待查）"
  tail -n 40 "$COMFY_LOG" | tee -a "$LOG"
  exit 1
fi
log "ComfyUI READY（约 $((i*5))s）"

# ---------------- 5) 启动 sweep（后台，自管理各档） ----------------
cd "$REPO" || exit 1
SWEEP_LOG="$ARTIFACT_ROOT/stress_sweep_run_$TS.log"
export REPO PORT COMFYUI_URL ARTIFACT_ROOT MODEL_NAME MANIFEST WORKFLOW CALIBRATION_FILE PM_FILE MODELS_ROOT
export SWEEP_MODE QUANT RESOLUTION FRAMES FPS STEPS BATCH CFG_HIGH CFG_LOW SHIFT BOUNDARY SAMPLER SCHEDULER
export WARMUP PREWARM RETRIES EXPECT_N MONITOR_DURATION COOLDOWN_S STOP_ON_FAIL CLEAR_QUEUE FREE_AFTER HASH_WEIGHTS
nohup bash tools/stress_sweep_t2v.sh > "$SWEEP_LOG" 2>&1 < /dev/null &
SWEEP_PID=$!
echo "$SWEEP_PID" > "$ARTIFACT_ROOT/stress_sweep.pid"
sleep 10
if kill -0 "$SWEEP_PID" 2>/dev/null; then
  log "sweep 已启动 PID=${SWEEP_PID}（启动日志: ${SWEEP_LOG}）"
else
  log "ERROR: sweep 启动后 10s 内退出，请检查 $SWEEP_LOG"
  tail -n 40 "$SWEEP_LOG" | tee -a "$LOG"
fi
log "=== watcher 结束（sweep 后台自行运行，预计数小时）==="
