#!/bin/bash
# 定时启动 Qwen-Image 20B 生图资源竞争 sweep（mflux / MLX 进程内版）
#
# 参考：tools/deferred_sweep_qwen38_flash_next.sh（文本线 splash 定时版）
#        tools/deferred_sweep_wan22_t2v.sh（生视频 ComfyUI 定时版，含清场 + 内存门禁）
# 差异：生图走 mflux **进程内**调用 → **无推理服务、无监听端口、无 ready 轮询**；
#       流程 = 等点 → 清场 → preflight → 内存/swap 门禁 → 后台启动 sweep → 记 PID 后 watcher 退出。
#
# 目标机器（默认 jiuwen / macmini-m5-jiuwen）：
#   仓库:      $HOME/LLMEval
#   venv:      $HOME/mflux-bench-venv（mflux 0.24.0 + mlx；bench/stressor/monitor 共用）
#   权重:      $HOME/Models/Qwen-Image-8bit（mflux-save 8bit 预量化，34G）
#   清单:      $REPO/results/t2i_fixed6_v2.jsonl（官方 v2 分层抽样 6 题）
#   校准曲线:  $HOME/AA/results/bandwidth_calibration_clean.json（机器级共享只读资产，勿复制覆盖）
#   powermetrics: 需用户手动 sudo powermetrics -o <PM_FILE>；本脚本**永不触碰** powermetrics。
#
# 用法：
#   bash tools/deferred_sweep_qwen_image.sh ["YYYY-MM-DD HH:MM:SS"]
#   不传参数时使用下方 TARGET_DATETIME；路径与口径参数均可用环境变量覆盖。
#
# ⚠ 清场须用户授权（AGENTS.md §6.3 / §6.6）：
#   清场会停掉**他人 / 其它任务**的常驻服务（Splash 文本线服务、pair-bench 的 nvpair-*、
#   llama-server、mlx_lm.server 等），属 §6.3「需先问用户」的操作；§6.6 要求
#   「有人在使用」或「资源不满足」时**不得启动评测进程**。
#   因此 KILL_EVAL / KILL_EXTRA / KILL_BY_MEM **默认 dry（只预览、不发任何信号）**：
#   到点后只做资源体检 + 预览 + 门禁判定，不达标即终止，不会误杀、不会误启动。
#   确认预览结果、获得授权后，显式启用真实清场再挂定时：
#     KILL_EVAL=1 KILL_EXTRA=1 KILL_BY_MEM=1 \
#       nohup bash tools/deferred_sweep_qwen_image.sh "2026-12-23 02:00:00" > /dev/null 2>&1 &
set -uo pipefail

# ---------------- 基础配置（全部可用环境变量覆盖）----------------
TARGET_DATETIME="${1:-2026-12-23 02:00:00}"

REPO="${REPO:-$HOME/LLMEval}"
PY="${PY:-$HOME/mflux-bench-venv/bin/python}"
MODEL_NAME="${MODEL_NAME:-Qwen-Image}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$REPO/results/$MODEL_NAME}"
MANIFEST="${MANIFEST:-$REPO/results/t2i_fixed6_v2.jsonl}"
MODEL_PATH="${MODEL_PATH:-$HOME/Models/Qwen-Image-8bit}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen-Image}"
MODEL_REVISION="${MODEL_REVISION:-}"
CALIBRATION_FILE="${CALIBRATION_FILE:-$HOME/AA/results/bandwidth_calibration_clean.json}"
PM_FILE="${PM_FILE:-$ARTIFACT_ROOT/powermetrics_qwen_image.txt}"

# ---------------- 清场开关（默认 dry = 只预览，须显式授权才发信号）----------------
# KILL_EVAL：残留评测进程（resource_stressor / monitor_machine / bench_t2i）
KILL_EVAL="${KILL_EVAL:-dry}"                     # 1 = 停；0 = 不动；dry = 只预览
# KILL_EXTRA：名单内的占内存常驻进程（与本次生图评测无关）
KILL_EXTRA="${KILL_EXTRA:-dry}"                   # 1 = 按名单停；0 = 不动；dry = 只预览
KILL_COMM="${KILL_COMM:-splash nvpair-* llama-server}"  # 进程短名（ucomm），支持 nvpair-* 前缀通配
KILL_PYEXE="${KILL_PYEXE:-mlx_lm.server}"         # python 进程 args 含这些可执行名任一即命中（空格分隔）
KILL_ARGS="${KILL_ARGS:--m server.server}"        # python 进程的命令行需包含（用 -m 形式降低误命中）
KILL_ARGS_ALL="${KILL_ARGS_ALL:-splash}"          # ……并且同时包含这些关键字
KILL_ARGS_ANY="${KILL_ARGS_ANY:-long_pair.sh}"    # 任意进程（不限 python）args 含任一关键字即命中
# 默认不动的（容易断会话 / 丢界面状态，需要时显式加进 KILL_COMM 或 KILL_ARGS）：
#   UURemote（远程桌面）、DeepSeek Harness、qwen_image_mcp.py

# 内存大户兜底：名单之外，凡逻辑内存 >= KILL_MEM_MB 的进程一律停掉。
# 判定口径必须用 top 的 MEM 列——Apple Silicon 上 ps 的 rss 只算 CPU 驻留页，
# 模型权重在统一内存 / GPU 里，实测 splash 的 ps rss 仅 ~117MB 而 top MEM 为 33G。
KILL_BY_MEM="${KILL_BY_MEM:-dry}"                 # 1 = 按内存阈值兜底停；0 = 关闭；dry = 只预览
KILL_MEM_MB="${KILL_MEM_MB:-2048}"                # >= 该 MB 视为内存大户
# 保护名单（支持 * 前缀通配）：会话 / 桌面 / 采样类，kill 会断远控或掉登录，默认不动
KILL_MEM_SKIP_COMM="${KILL_MEM_SKIP_COMM:-sshd* launchd kernel_task powermetrics WindowServer loginwindow Finder Terminal Screen* UURemote* DeepSeek* mds* distnoted*}"

# ---------------- 内存 / swap 门禁（**只记录，不限制**）----------------
# 口径（2026-12-22 用户决定）：门禁阈值**只记录、不限制** —— 到点后采样一次 swap / available，
# 结果写进日志与门禁记录文件，**不阻断启动、不等待、不因不达标而额外清场**。
# 与 sweep 一致：stress_sweep_t2i.sh 自身的内存机制已是「只记录、不拦截」（2026-12-21 决定），
# 本 launcher 保持同一口径，避免「launcher 拦 / sweep 不拦」两套标准打架。
#
# 阈值仅作**报告标注**（依据 docs/Qwen-Image-20B_生图评测方案.md §3.4 / 附 D，2026-12-21 实测）：
#   - mlx_peak 47.96–47.97 GiB + 系统 wired ≈15 GiB ≈ 63 / 64 GiB → 首步换页风险真实存在；
#   - 2026-12-21 冒烟：停掉 mlx_lm.server 后 available 26.7→41.5 GiB、swap 6.1→2.5 GB，1024²×30 步跑通；
#   - 故参考线取 available > 40 GiB / swap <= 4 GB（比生视频 30 GiB / 16 GB 更严），但**不拦截**。
# wired 参考线已取消：机器 wired 基线约 11 GiB 恒超原上限，属系统 / 驱动固定占用，非评测进程锁死。
#
# 仍保留开关（默认 record，不再默认阻断）：
#   record = 只记录、不限制（默认）  1 = 不达标即终止（等 MEM_GATE_WAIT_S 后仍不达标才终止）
#   0 = 仅告警继续                   dry = 只检查不阻断（不写记录文件）
MEM_GATE="${MEM_GATE:-record}"                    # record = 只记录不拦截；1 = 不达标即终止；0 = 仅告警；dry = 只检查
MAX_SWAP_USED_MB="${MAX_SWAP_USED_MB:-4096}"      # swap 已用上限（4 GB）
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-40}"              # available 下限（40 GiB）
MEM_GATE_WAIT_S="${MEM_GATE_WAIT_S:-1800}"        # 不达标时最多等待秒数（清场后等内核回收）
MEM_GATE_POLL_S="${MEM_GATE_POLL_S:-30}"          # 轮询间隔秒

# ---------------- sweep 口径透传（13 档全量默认；与 stress_sweep_t2i.sh 一致）----------------
SWEEP_MODE="${SWEEP_MODE:-full}"
QUANT="${QUANT:-8bit}"
RESOLUTION="${RESOLUTION:-1024x1024}"
STEPS="${STEPS:-20}"                              # v1.2 正式口径：20 步
GUIDANCE="${GUIDANCE:-4.0}"
SCHEDULER="${SCHEDULER:-linear}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:- }"           # 官方口径：单个空格
BATCH="${BATCH:-1}"
WARMUP="${WARMUP:-1}"                             # 每档进程内预热图张数（不计分）
WARM_FIRST_STEP_RATIO="${WARM_FIRST_STEP_RATIO:-1.5}"
WARM_FIRST_IMAGE_RATIO="${WARM_FIRST_IMAGE_RATIO:-1.5}"
EXPECT_N="${EXPECT_N:-6}"                         # 清单题数（预热图不计入）
MONITOR_DURATION="${MONITOR_DURATION:-14400}"
COOLDOWN_S="${COOLDOWN_S:-60}"
STOP_ON_FAIL="${STOP_ON_FAIL:-0}"
STRESSOR_SETTLE_S="${STRESSOR_SETTLE_S:-5}"
STOP_SETTLE_S="${STOP_SETTLE_S:-2}"
HASH_WEIGHTS="${HASH_WEIGHTS:-0}"

# sweep 侧内存观测阈值（**只记录、不拦截**；sweep 自己不改这些行为，仅透传）
GATE_MIN_AVAIL_GIB="${GATE_MIN_AVAIL_GIB:-24}"
GATE_MAX_WIRED_GIB="${GATE_MAX_WIRED_GIB:-16}"
WATCHDOG_AVAIL_GIB="${WATCHDOG_AVAIL_GIB:-4}"
WATCHDOG_HOLD_S="${WATCHDOG_HOLD_S:-120}"
WATCHDOG_POLL_S="${WATCHDOG_POLL_S:-5}"
MAX_SWAPIN_PAGES="${MAX_SWAPIN_PAGES:-50000}"
MAX_EXCESS_S="${MAX_EXCESS_S:-30}"
MAX_EXCESS_MEAN_S="${MAX_EXCESS_MEAN_S:-10}"

mkdir -p "$ARTIFACT_ROOT" || { echo "[deferred] ERROR: 无法创建产物目录: $ARTIFACT_ROOT" >&2; exit 1; }
LOG="$ARTIFACT_ROOT/deferred_run_$(date +%Y%m%d_%H%M%S).log"

TARGET_EPOCH=$(date -j -f "%Y-%m-%d %H:%M:%S" "$TARGET_DATETIME" +%s 2>/dev/null || {
  echo "[deferred] ERROR: 无法解析目标时间: ${TARGET_DATETIME}（格式 YYYY-MM-DD HH:MM:SS）" >&2
  exit 1
})

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# ---------------- 公共工具 ----------------
# 本脚本自身 + 祖先进程链（ssh 会话 / nohup 等）的 PID 集合，输出为 " pid " 形式
_self_and_ancestors() {
  local skip=" $$ " pid ppid
  pid=$$
  while [ -n "$pid" ] && [ "$pid" != "0" ] && [ "$pid" != "1" ]; do
    ppid=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$ppid" ] || break
    skip="$skip$ppid "
    pid="$ppid"
  done
  printf '%s' "$skip"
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

read_avail_gib() {
  # 与 monitor_machine.py / stress_sweep_t2i.sh 的 available 口径一致：free + inactive + purgeable
  vm_stat 2>/dev/null | awk '
    /page size of/ {for(i=1;i<=NF;i++) if($i ~ /^[0-9]+$/) {ps=$i; break}}
    /^Pages free/ {v=$NF; gsub(/[^0-9]/,"",v); free=v}
    /^Pages inactive/ {v=$NF; gsub(/[^0-9]/,"",v); inact=v}
    /^Pages purgeable/ {v=$NF; gsub(/[^0-9]/,"",v); purg=v}
    END {if (ps>0) printf "%.2f", (free+inact+purg)*ps/1073741824; else printf ""}'
}

# 对给定 PID 列表发 TERM，等待后未退出的升级 KILL；$1=等待秒数
_signal_and_reap() {
  local wait_s="$1" pids="$2" waited=0 alive pid
  [ -n "$pids" ] || return 0
  for pid in $pids; do kill "$pid" 2>/dev/null; done
  log "已发送 SIGTERM 到:${pids}，等待 ${wait_s}s"
  while :; do
    alive=0
    for pid in $pids; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = "0" ] && break
    if [ "$waited" -ge "$wait_s" ]; then
      for pid in $pids; do
        if kill -0 "$pid" 2>/dev/null; then
          log "清场: PID=$pid TERM 未退出，升级 SIGKILL"
          kill -9 "$pid" 2>/dev/null
        fi
      done
      break
    fi
    sleep 1
    waited=$((waited + 1))
  done
}

# ---------------- 清场 1：残留评测进程 ----------------
kill_eval_procs() {
  case "$KILL_EVAL" in
    1|yes|on|dry) : ;;
    *) log "清场(评测进程): KILL_EVAL=${KILL_EVAL}，跳过"; return 0 ;;
  esac
  local skip pids="" pid
  skip=$(_self_and_ancestors)
  for pat in 'resource_stressor' 'monitor_machine' 'bench_t2i'; do
    for pid in $(pgrep -f "$pat" 2>/dev/null); do
      [ -n "$pid" ] || continue
      case "$skip" in *" $pid "*) continue ;; esac
      case " $pids " in *" $pid "*) continue ;; esac
      pids="$pids$pid "
      log "清场(评测进程): PID=$pid CMD=$(ps -o command= -p "$pid" 2>/dev/null | cut -c1-140)"
    done
  done
  if [ -z "$pids" ]; then
    log "清场(评测进程): 无残留"
    return 0
  fi
  if [ "$KILL_EVAL" = "dry" ]; then
    log "清场(评测进程): dry 模式，未发送信号（将停:${pids}）"
    return 0
  fi
  _signal_and_reap 15 "$pids"
  log "清场(评测进程)完成"
}

# ---------------- 清场 2：名单内的其它占内存常驻进程 ----------------
kill_extra_procs() {
  case "$KILL_EXTRA" in
    1|yes|on|dry) : ;;
    *) log "清场(其它进程): KILL_EXTRA=${KILL_EXTRA}，跳过"; return 0 ;;
  esac
  local skip pids="" vpid vcomm vargs
  skip=$(_self_and_ancestors)
  local victims
  victims=$(ps -Ao pid=,ucomm=,args= 2>/dev/null | awk -v cp="$KILL_COMM" -v pe="$KILL_PYEXE" -v ak="$KILL_ARGS" -v aa="$KILL_ARGS_ALL" -v ka="$KILL_ARGS_ANY" '
    BEGIN { nc = split(cp, C, " "); npe = split(pe, P, " "); na = split(aa, A, " "); nka = split(ka, KA, " ") }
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
      if (!hit && ka != "") {
        for (i = 1; i <= nka && !hit; i++) if (KA[i] != "" && index(args, KA[i]) > 0) hit = 1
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
  _signal_and_reap 10 "$pids"
  log "清场(其它进程)完成"
}

# ---------------- 清场 3：内存大户兜底 ----------------
kill_by_mem_procs() {
  case "$KILL_BY_MEM" in
    1|yes|on|dry) : ;;
    *) log "清场(内存大户): KILL_BY_MEM=${KILL_BY_MEM}，跳过"; return 0 ;;
  esac
  case "$KILL_MEM_MB" in
    ""|0) log "清场(内存大户): KILL_MEM_MB=${KILL_MEM_MB}，跳过"; return 0 ;;
  esac
  local skip pids="" vpid vmem vmb vcomm vargs rows
  skip=$(_self_and_ancestors)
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
  _signal_and_reap 15 "$pids"
  log "清场(内存大户)完成"
}

# ---------------- 内存 / swap 门禁 ----------------
# 门禁采样留档：无论 MET / UNMET、无论哪种模式，都写一份 JSON 供报告阶段标注
_gate_record() {
  local swap="$1" avail="$2" met="$3" f
  f="$ARTIFACT_ROOT/mem_gate_$(date +%Y%m%d_%H%M%S).json"
  {
    printf '{\n'
    printf '  "mode": "%s",\n' "$MEM_GATE"
    printf '  "recorded_at": "%s",\n' "$(date '+%FT%T%z')"
    printf '  "enforced": %s,\n' "$( [ "$MEM_GATE" = "1" ] && echo true || echo false )"
    printf '  "swap_used_mb": "%s",\n' "${swap:-NA}"
    printf '  "available_gib": "%s",\n' "${avail:-NA}"
    printf '  "ref_max_swap_used_mb": %s,\n' "$MAX_SWAP_USED_MB"
    printf '  "ref_min_avail_gib": %s,\n' "$MIN_AVAIL_GIB"
    printf '  "met": %s\n' "$( [ "$met" = "MET" ] && echo true || echo false )"
    printf '}\n'
  } > "$f" 2>/dev/null || log "WARN: 门禁记录写入失败: $f"
  log "门禁记录已写入: $f"
}

mem_swap_gate() {
  local waited=0 swap avail met
  while :; do
    swap=$(read_swap_used_mb)
    avail=$(read_avail_gib)
    met="UNMET"
    if [ -n "$swap" ] && [ -n "$avail" ] \
       && awk "BEGIN{exit !($swap <= $MAX_SWAP_USED_MB && $avail > $MIN_AVAIL_GIB)}"; then
      met="MET"
    fi
    [ "$MEM_GATE" = "dry" ] || _gate_record "$swap" "$avail" "$met"

    if [ "$met" = "MET" ]; then
      log "内存门禁达标: swap_used=${swap}MB(参考<=${MAX_SWAP_USED_MB}) available=${avail}GiB(参考>${MIN_AVAIL_GIB})"
      return 0
    fi

    log "内存门禁未达标: swap_used=${swap:-NA}MB(参考<=${MAX_SWAP_USED_MB}) available=${avail:-NA}GiB(参考>${MIN_AVAIL_GIB})，已等 ${waited}s"
    case "$MEM_GATE" in
      record)
        log "内存门禁: MEM_GATE=record → 只记录、不限制，继续启动（阈值仅作报告标注）"
        return 0 ;;
      dry)
        log "内存门禁: dry 模式，只检查不阻断"
        return 0 ;;
      0)
        log "WARN: 内存/swap 未达标但 MEM_GATE=0，继续启动（可能发生换页污染）"
        return 0 ;;
    esac

    # 仅 MEM_GATE=1 走到这里：阻断模式，轮询等待 + 期间再清一次内存大户
    [ "$waited" -ge "$MEM_GATE_WAIT_S" ] && break
    sleep "$MEM_GATE_POLL_S"
    waited=$((waited + MEM_GATE_POLL_S))
    # 等待期间再清一次：可能有进程没死透、或等待期间又起了新的内存大户
    kill_by_mem_procs
  done
  log "ERROR: 内存/swap 门禁超时未达标，终止（不启动 sweep）"
  log "  当前 swap_used=${swap:-NA}MB / available=${avail:-NA}GiB，已等待 ${waited}s 仍未达标。"
  log "  处置建议（按顺序）："
  log "   1) 确认清场已获授权并生效（KILL_EXTRA=1 KILL_BY_MEM=1）后重跑本任务——脚本会清大户并轮询等待，无需重启；"
  log "   2) 仍不达标再考虑重启机器（macOS 无法主动释放 swap，swap 文件只有重启才回收）。"
  return 1
}

# ====================== 主流程 ======================
log "=== watcher 启动 PID=$$ 目标时间 $TARGET_DATETIME ==="
log "[deferred] repo=$REPO py=$PY model_path=$MODEL_PATH manifest=$MANIFEST"
log "[deferred] artifact_root=$ARTIFACT_ROOT pm_file=$PM_FILE calibration=$CALIBRATION_FILE"
log "[deferred] sweep_mode=$SWEEP_MODE steps=$STEPS expect_n=$EXPECT_N quant=$QUANT res=$RESOLUTION guidance=$GUIDANCE"
log "[deferred] 清场开关: KILL_EVAL=$KILL_EVAL KILL_EXTRA=$KILL_EXTRA KILL_BY_MEM=${KILL_BY_MEM}（dry = 只预览，不发信号）"
log "[deferred] 门禁: MEM_GATE=${MEM_GATE}（record = 只记录不限制）参考线 max_swap_used=${MAX_SWAP_USED_MB}MB min_avail=${MIN_AVAIL_GIB}GiB"

# ---------------- 1) 等到点 ----------------
if [ "$(date +%s)" -ge "$TARGET_EPOCH" ]; then
  log "WARN: 目标时间 $TARGET_DATETIME 已过，立即执行"
else
  while [ "$(date +%s)" -lt "$TARGET_EPOCH" ]; do sleep 30; done
fi
log "到点，开始执行"
log "在线会话: $(who 2>/dev/null | awk '{print $1"@"$2}' | tr '\n' ' ' || echo '无')"
log "到点内存: $(top -l 1 -n 0 2>/dev/null | grep '^PhysMem' | sed 's/  */ /g')"
log "到点 swap: $(sysctl -n vm.swapusage 2>/dev/null)"

# ---------------- 2) 清场 ----------------
kill_eval_procs
kill_extra_procs
kill_by_mem_procs
log "清场后内存: $(top -l 1 -n 0 2>/dev/null | grep '^PhysMem' | sed 's/  */ /g')"
log "清场后 swap: $(sysctl -n vm.swapusage 2>/dev/null)"

# ---------------- 3) preflight ----------------
ok=1
[ -d "$REPO" ] || { log "ERROR: 仓库不存在: $REPO"; ok=0; }
[ -x "$PY" ] || { log "ERROR: mflux venv python 不存在或不可执行: $PY"; ok=0; }
[ -f "$MANIFEST" ] || { log "ERROR: 固定清单缺失: $MANIFEST"; ok=0; }
[ -d "$MODEL_PATH" ] || { log "ERROR: 权重目录缺失: ${MODEL_PATH}（mflux-save 8bit 产物）"; ok=0; }
[ -s "$CALIBRATION_FILE" ] || { log "ERROR: 带宽校准曲线缺失: $CALIBRATION_FILE"; ok=0; }
[ -f "$REPO/tools/stress_sweep_t2i.sh" ] || { log "ERROR: sweep 脚本缺失: $REPO/tools/stress_sweep_t2i.sh"; ok=0; }
for f in bench_t2i.py monitor_machine.py resource_stressor.py snapshot_t2i_env.py; do
  [ -f "$REPO/tools/$f" ] || { log "ERROR: 仓库缺 tools/$f"; ok=0; }
done

if [ -x "$PY" ]; then
  "$PY" -c "import numpy, mlx.core" 2>/dev/null \
    || { log "ERROR: $PY 缺 numpy/mlx（stressor/monitor/bench 都需要）"; ok=0; }
fi

if [ -f "$MANIFEST" ]; then
  # 清单末尾可能没有换行，wc -l 会少算一行 → 用 awk 统计非空行（与 sweep 一致）
  n=$(awk 'NF{c++} END{print c+0}' "$MANIFEST")
  [ "$n" = "$EXPECT_N" ] || { log "ERROR: 清单非空行数 $n != 期望 $EXPECT_N"; ok=0; }
fi

# 残留评测进程复查（sweep 的 preflight 也会查，这里提前拦，避免留下空产物目录）
resid=$(pgrep -f "resource_stressor|monitor_machine|bench_t2i" 2>/dev/null | tr '\n' ' ')
if [ -n "${resid// /}" ]; then
  log "ERROR: 仍存在残留评测进程 PID: ${resid}（清场未生效或未授权）"
  ok=0
fi

avail_kb=$(df -k / 2>/dev/null | awk 'NR==2{print $4}')
if [ -n "${avail_kb:-}" ] && [ "$avail_kb" -lt 20000000 ] 2>/dev/null; then
  log "WARN: 根分区可用空间 < 20GB（$((avail_kb/1024/1024))GB）"
fi

if [ ! -f "$PM_FILE" ]; then
  log "WARN: powermetrics 输出不存在($PM_FILE)——你尚未按 SOP 路径启动 powermetrics 的话，GPU 指标将缺失（不阻断）"
else
  pm_age=$(( $(date +%s) - $(stat -f %m "$PM_FILE" 2>/dev/null || echo 0) ))
  [ "$pm_age" -gt 120 ] && log "WARN: powermetrics 文件已 ${pm_age}s 未更新，可能已停"
fi

if [ "$ok" != "1" ]; then
  log "preflight 未通过，终止（不启动 sweep）"
  exit 1
fi
log "preflight 通过"

# ---------------- 4) 内存 / swap 门禁（默认只记录，不限制）----------------
# 默认 MEM_GATE=record：采样留档后继续启动，阈值仅作报告标注。
# 需要硬拦截时显式传 MEM_GATE=1（不达标则轮询等待 MEM_GATE_WAIT_S，仍不达标才终止）。
if ! mem_swap_gate; then
  log "因内存/swap 门禁未通过而终止，现场保留待查"
  exit 1
fi

# ---------------- 5) 启动 sweep（后台，自管理 13 档）----------------
# 生图是 mflux 进程内调用 → 无服务可起、无端口可探、无 ready 轮询，直接进 sweep。
TS=$(date +%Y%m%d_%H%M%S)
cd "$REPO" || { log "ERROR: 无法进入 $REPO"; exit 1; }
SWEEP_LOG="$ARTIFACT_ROOT/stress_sweep_run_$TS.log"
export REPO PY MODEL_NAME ARTIFACT_ROOT MANIFEST CALIBRATION_FILE PM_FILE MODEL_PATH MODEL_REPO MODEL_REVISION
export SWEEP_MODE QUANT RESOLUTION STEPS GUIDANCE SCHEDULER NEGATIVE_PROMPT BATCH WARMUP
export WARM_FIRST_STEP_RATIO WARM_FIRST_IMAGE_RATIO EXPECT_N MONITOR_DURATION COOLDOWN_S STOP_ON_FAIL
export STRESSOR_SETTLE_S STOP_SETTLE_S HASH_WEIGHTS
export GATE_MIN_AVAIL_GIB GATE_MAX_WIRED_GIB WATCHDOG_AVAIL_GIB WATCHDOG_HOLD_S WATCHDOG_POLL_S
export MAX_SWAPIN_PAGES MAX_EXCESS_S MAX_EXCESS_MEAN_S
# 注意：不 export MEM_GUARD —— sweep 侧该变量已废弃（只记录、不拦截），传了只会触发 WARN
[ -n "${UNITS:-}" ] && export UNITS
nohup bash tools/stress_sweep_t2i.sh > "$SWEEP_LOG" 2>&1 < /dev/null &
SWEEP_PID=$!
echo "$SWEEP_PID" > "$ARTIFACT_ROOT/stress_sweep.pid"
sleep 10
if kill -0 "$SWEEP_PID" 2>/dev/null; then
  log "sweep 已启动 PID=${SWEEP_PID}（启动日志: ${SWEEP_LOG}）"
  log "  口径: ${RESOLUTION} / ${STEPS} 步 / guidance ${GUIDANCE} / ${SCHEDULER} / quant ${QUANT} / ${EXPECT_N} 题 + ${WARMUP} 预热图 / mode=${SWEEP_MODE}"
else
  log "ERROR: sweep 启动后 10s 内退出，请检查 $SWEEP_LOG"
  tail -n 40 "$SWEEP_LOG" | tee -a "$LOG"
fi
log "=== watcher 结束（sweep 后台自行运行，13 档 ≈7.2 h）==="
