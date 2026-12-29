#!/bin/bash
# Qwen4-35B-A3B 正式 13 档 sweep 定时启动器（jiuwen 本机运行）
#
# 到点后先做前置体检（权重 sha256 / powermetrics 新鲜度 / AGENTS §6.6 资源门禁），
# 全部通过才启动 splash（若未就绪）并执行 tools/stress_sweep_qwen4.sh；任一不通过则留档退出，不硬跑。
# sweep 结束后，仅停止本启动器自己拉起的 splash（按记录的精确 PID）。
#
# 用法（远端 ~/LLMEval 下）：
#   TARGET=$(date -j -f "%Y-%m-%d %H:%M:%S" "2026-12-28 22:00:00" +%s)
#   nohup bash tools/run_qwen4_sweep_scheduled.sh "$TARGET" \
#     > results/Qwen4-35B-A3B/scheduled_launcher.log 2>&1 & echo $!
set -u

TARGET_EPOCH="${1:?usage: $0 <target_epoch>}"
ROOT="$HOME/LLMEval"
MD="$ROOT/results/Qwen4-35B-A3B"
PY="$HOME/AA/.venv-314/bin/python"
MODEL_DIR="$HOME/Models/splash/Qwen4-35B-A3B-4bit"
DRAFT_DIR="$HOME/Models/splash/Qwen4-35B-A3B-DFlash2"
PM_FILE="$MD/powermetrics_qwen4.txt"
PORT=18083
mkdir -p "$MD/results"
TS="$(date +%Y%m%d_%H%M%S)"
PF="$MD/results/preflight_$TS.log"
STARTED_SPLASH=0

log() { echo "[$(date '+%F %T')] $*" | tee -a "$PF"; }

# ---------- 1) 等待定时 ----------
log "launcher armed, target=$(date -r "$TARGET_EPOCH" '+%F %T'), pid=$$"
while [ "$(date +%s)" -lt "$TARGET_EPOCH" ]; do sleep 60; done
log "=== 到点，开始前置体检 ==="

FAIL=0

# ---------- 2) 权重完整性 ----------
for d in "$MODEL_DIR:20" "$DRAFT_DIR:6"; do
  dir="${d%%:*}"; want="${d##*:}"
  # grep -c 无匹配时输出 0 但退出码 1，不能接 `|| echo 0`（会追加第二个 0 污染比较）
  ok=$(grep -c 'OK$' "$dir/sha256_results.tsv" 2>/dev/null || true)
  bad=$(grep -c 'FAIL$' "$dir/sha256_results.tsv" 2>/dev/null || true)
  parts=$(ls "$dir"/*.part 2>/dev/null | wc -l | tr -d ' ')
  log "weights $(basename "$dir"): ok=$ok/$want fail=$bad parts=$parts"
  { [ "$ok" = "$want" ] && [ "$bad" = "0" ] && [ "$parts" = "0" ]; } || FAIL=1
done

# ---------- 3) powermetrics 新鲜度（120s 内有写入） ----------
if [ -f "$PM_FILE" ]; then
  age=$(( $(date +%s) - $(stat -f%m "$PM_FILE") ))
  log "powermetrics: $PM_FILE age=${age}s"
  [ "$age" -le 120 ] || FAIL=1
else
  log "powermetrics: 文件不存在 $PM_FILE"
  FAIL=1
fi

# ---------- 4) 资源门禁（AGENTS §6.6） ----------
IDLE=$(top -l 1 -n 0 | awk '/CPU usage/{print $(NF-1)}' | tr -d '%')
LOAD=$(sysctl -n vm.loadavg | awk '{print $2}')
CORES=$(sysctl -n hw.ncpu)
AVAIL_GB=$(vm_stat | awk -v ps=16384 '/Pages free/{f=$3} /Pages inactive/{i=$3} /Pages speculative/{s=$3} /Pages purgeable/{p=$3} END{gsub(/\./,"",f);gsub(/\./,"",i);gsub(/\./,"",s);gsub(/\./,"",p); printf "%.1f", (f+i+s+p)*ps/1073741824}')
SWAP1=$(sysctl -n vm.swapusage | awk '{print $6}')
DISK_GB=$(df -g /System/Volumes/Data | awk 'NR==2{print $4}')
log "gate: cpu_idle=${IDLE}% load=$LOAD cores=$CORES avail=${AVAIL_GB}GB swap_used=$SWAP1 disk_free=${DISK_GB}GB"

awk -v v="$IDLE" 'BEGIN{exit !(v>=70)}' || { log "gate FAIL: cpu idle < 70%"; FAIL=1; }
awk -v v="$LOAD" -v c="$CORES" 'BEGIN{exit !(v < c*0.5)}' || { log "gate FAIL: load >= cores*0.5"; FAIL=1; }
awk -v v="$AVAIL_GB" 'BEGIN{exit !(v>=32)}' || { log "gate FAIL: available < 32GB (服务常驻需求下限, 2026-12-29 用户批准由 36 下调)"; FAIL=1; }
awk -v v="$DISK_GB" 'BEGIN{exit !(v>=50)}' || { log "gate FAIL: disk < 50GB"; FAIL=1; }

sleep 30
SWAP2=$(sysctl -n vm.swapusage | awk '{print $6}')
log "gate: swap_used 30s 后=${SWAP2} (前=${SWAP1})"
awk -v a="${SWAP1%M}" -v b="${SWAP2%M}" 'BEGIN{exit !(b-a<=512)}' || { log "gate FAIL: swap 30s 增长 > 512MB"; FAIL=1; }

BUSY=$(pgrep -afil "resource_stressor|bench_accuracy_concurrency|stress_sweep|monitor_machine" | grep -v pgrep | grep -v run_qwen4_sweep_scheduled || true)
if [ -n "$BUSY" ]; then log "gate FAIL: 已有评测进程:\n$BUSY"; FAIL=1; fi

# 端口：空闲，或本模型的 splash 已就绪（复用）
SPLASH_READY=0
if curl -fsS -m 3 "http://127.0.0.1:$PORT/ready" 2>/dev/null | grep -q ready; then
  SPLASH_READY=1
  log "gate: splash 已在 $PORT 就绪，复用"
elif lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  log "gate FAIL: 端口 $PORT 被占用且 /ready 不通"
  FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
  log "=== 门禁未通过，不启动评测 (留档 ${PF}) ==="
  exit 1
fi
log "=== 门禁通过 ==="

# ---------- 5) 启动 splash（若未就绪） ----------
if [ "$SPLASH_READY" -ne 1 ]; then
  SERVE_LOG="$MD/results/splash_serve_$TS.log"
  nohup /opt/homebrew/bin/splash serve \
    --model "Qwen/Qwen4-35B-A3B" \
    --model-dir "$MODEL_DIR" \
    --draft-model "$DRAFT_DIR" \
    --language-only --offline --host 127.0.0.1 --port "$PORT" \
    --max-context 32K --max-memory 40G --ple-memory off \
    --kv-format int8 --state-format bf16 \
    --thinking-token-budget 16384 \
    --verify-rows all --queue-size 4 --request-timeout 30m --idle-release 10m \
    > "$SERVE_LOG" 2>&1 < /dev/null &
  echo $! > "$MD/results/splash_serve.pid"
  STARTED_SPLASH=1
  log "splash 启动 pid=$(cat "$MD/results/splash_serve.pid") log=$SERVE_LOG"
  for i in $(seq 1 120); do
    if curl -fsS -m 3 "http://127.0.0.1:$PORT/ready" 2>/dev/null | grep -q ready; then
      log "splash READY after ~$((i*10))s"
      break
    fi
    if ! kill -0 "$(cat "$MD/results/splash_serve.pid")" 2>/dev/null; then
      log "splash 进程死亡，尾部日志："
      tail -30 "$SERVE_LOG" | tee -a "$PF"
      exit 1
    fi
    sleep 10
  done
  if ! curl -fsS -m 3 "http://127.0.0.1:$PORT/ready" 2>/dev/null | grep -q ready; then
    log "splash 20 分钟内未就绪，放弃（保留进程与日志供排查）"
    exit 1
  fi
fi

# ---------- 6) 正式 sweep ----------
log "=== 启动正式 sweep ==="
cd "$ROOT" || exit 1
bash tools/stress_sweep_qwen4.sh >> "$MD/results/scheduled_sweep_$TS.log" 2>&1
RC=$?
log "sweep 退出码=${RC} (日志 $MD/results/scheduled_sweep_${TS}.log)"

# ---------- 7) 收尾：只停本启动器拉起的 splash ----------
if [ "$STARTED_SPLASH" -eq 1 ] && [ -f "$MD/results/splash_serve.pid" ]; then
  SPID=$(cat "$MD/results/splash_serve.pid")
  kill "$SPID" 2>/dev/null && log "已停本任务 splash pid=$SPID"
fi
log "=== launcher 结束 ==="
exit "$RC"