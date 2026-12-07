#!/bin/bash
# 定时启动 Qwen3.8-Flash-Next 资源竞争 sweep —— jiuwen 专用（清场版，须用户授权）
#
# 参考：synco /Users/synco/AA/Qwen3.6-35B-A3B/deferred_sweep_20261203_0000.sh（35B 版）
# 仅改：机器路径（jiuwen）、模型/端口（18082）、Flash-Next 的 SSD-offload 启动参数。
#
# 用法：
#   bash tools/deferred_sweep_qwen38_flash_next.sh ["YYYY-MM-DD HH:MM:SS"]
#   不传参数时使用下方 TARGET_DATETIME。
#
# 流程：等点 → 清场（仅大模型/推理服务；powermetrics 永不触碰）→ preflight
#       → 启动 splash 18082 → 等 ready(≤900s) → 启动 sweep → 记录 PID 后退出。
set -u

# 目标启动时间（改这里，或运行时传第 1 个参数覆盖）
TARGET_DATETIME="${1:-2026-12-05 00:00:00}"

MD="$HOME/AA/Qwen3.8-Flash-Next"
mkdir -p "$MD/results"
LOG="$MD/results/deferred_run_$(date +%Y%m%d_%H%M%S).log"
TARGET_EPOCH=$(date -j -f "%Y-%m-%d %H:%M:%S" "$TARGET_DATETIME" +%s 2>/dev/null || {
  echo "[deferred] ERROR: 无法解析目标时间: $TARGET_DATETIME（格式 YYYY-MM-DD HH:MM:SS）" >&2
  exit 1
})

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "=== watcher 启动 PID=$$ 目标时间 $TARGET_DATETIME ==="

# 1) 等到点
while [ "$(date +%s)" -lt "$TARGET_EPOCH" ]; do sleep 30; done
log "到点，开始执行"

# 2) 清场：先收集目标 PID（跳过自身与 powermetrics），TERM → 等待 → KILL 兜底
#    仅针对大模型/推理服务类进程；系统进程与其他非推理进程不动。
#    jiuwen 上若还有 LM Studio(llmster)/NVIDIA PAIR/Colima 等，建议提前自行关闭；
#    如需脚本一并清，可在 patterns 中追加 'llmster'（须用户确认后改动）。
PIDS_ALL=""
for pat in '/exo/.venv/bin/python' 'ollama' 'llama-server' 'splash serve'; do
  for pid in $(pgrep -f "$pat" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    ps -o command= -p "$pid" 2>/dev/null | grep -q "powermetrics" && continue
    case " $PIDS_ALL " in *" $pid "*) continue ;; esac
    PIDS_ALL="$PIDS_ALL $pid"
    log "清场目标: PID=$pid USER=$(ps -o user= -p "$pid" 2>/dev/null) CMD=$(ps -o command= -p "$pid" 2>/dev/null | cut -c1-140)"
  done
done
if [ -z "$PIDS_ALL" ]; then
  log "清场: 无匹配进程，跳过"
else
  for pid in $PIDS_ALL; do kill "$pid" 2>/dev/null; done
  log "已发送 SIGTERM 到:${PIDS_ALL}，等待 15s"
  sleep 15
  for pid in $PIDS_ALL; do
    if kill -0 "$pid" 2>/dev/null; then
      log "清场: PID=$pid TERM 未退出，升级 SIGKILL"
      kill -9 "$pid" 2>/dev/null
    fi
  done
  sleep 5
  log "清场完成，复查残留:"
  pgrep -afil "exo/.venv/bin/python|ollama|llama-server|splash serve" 2>/dev/null | grep -v powermetrics | tee -a "$LOG" || log "  无残留"
fi

# 3) preflight（Flash-Next 资产已在 jiuwen 就位并 sha256 校验）
SHARD="$HOME/AA/results/stress_shards_fixed15/shard_01.jsonl"
G1="$HOME/Models/qwen38-flash-next-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
G2="$HOME/Models/qwen38-flash-next-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"
DRAFT="$HOME/Models/qwen38-flash-next-gsq-rco/draft/model.safetensors"
CAL="$HOME/AA/results/bandwidth_calibration_clean.json"
PY="$HOME/AA/.venv-314/bin/python"
ok=1
lines=$(wc -l < "$SHARD" 2>/dev/null | tr -d ' ')
[ "$lines" = "15" ] || { log "ERROR: 固定清单异常: $SHARD ($lines 行)"; ok=0; }
[ -s "$G1" ] || { log "ERROR: 主模型 shard1 缺失: $G1"; ok=0; }
[ -s "$G2" ] || { log "ERROR: 主模型 shard2 缺失: $G2"; ok=0; }
[ -s "$DRAFT" ] || { log "ERROR: 草稿模型缺失: $DRAFT"; ok=0; }
[ -s "$CAL" ] || { log "ERROR: 校准曲线缺失: $CAL"; ok=0; }
[ -x "$PY" ] || { log "ERROR: venv python 缺失: $PY"; ok=0; }
if lsof -nP -iTCP:18082 -sTCP:LISTEN >/dev/null 2>&1; then
  log "ERROR: 端口 18082 已被占用"; ok=0
fi
PMF="$MD/powermetrics_qwen38_flashnext.txt"
[ -e "$PMF" ] || log "WARN: PM 目标文件不存在($PMF)——你尚未按 SOP 路径重启 powermetrics 的话，GPU 指标将缺失（不阻断）"
if [ "$ok" != "1" ]; then
  log "preflight 未通过，终止（不启动 splash/sweep）"
  exit 1
fi
log "preflight 通过"

# 4) 启动 splash 18082（Flash-Next：SSD-offload 三件套必带）
TS=$(date +%Y%m%d_%H%M%S)
cd "$HOME/AA" || exit 1
nohup /opt/homebrew/bin/splash serve \
  --model "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0" \
  --model-dir "$HOME/Models/qwen38-flash-next-gsq-rco" \
  --draft-model "$HOME/Models/qwen38-flash-next-gsq-rco/draft" \
  --language-only --offline --host 127.0.0.1 --port 18082 \
  --max-context 32K --max-memory 48G \
  --ple-memory 2G --expert-memory 16G --sparse-kv-memory 1200M \
  --kv-format int8 --state-format bf16 --verify-rows auto \
  --queue-size 1 --request-timeout 30m --idle-release 10m \
  > "$MD/results/splash_serve_$TS.log" 2>&1 < /dev/null &
SPLASH_PID=$!
echo "$SPLASH_PID" > "$MD/results/splash_serve.pid"
log "splash 已启动 PID=${SPLASH_PID}，轮询 /ready（最长 900s）"

ready=0
for i in $(seq 1 90); do
  if curl -fsS -m 3 http://127.0.0.1:18082/ready >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$SPLASH_PID" 2>/dev/null; then
    log "ERROR: splash 进程已死亡，终止"
    tail -n 30 "$MD/results/splash_serve_$TS.log" | tee -a "$LOG"
    exit 1
  fi
  sleep 10
done
if [ "$ready" != "1" ]; then
  log "ERROR: splash 900s 未就绪，终止（不启动 sweep，splash 现场保留待查）"
  exit 1
fi
log "splash READY（约 $((i*10))s）: $(curl -fsS http://127.0.0.1:18082/ready 2>/dev/null)"

# 5) 启动 sweep（后台，自管理 13 档）
nohup bash tools/stress_sweep_qwen38_flash_next.sh > "$MD/results/stress_sweep_run_$TS.log" 2>&1 < /dev/null &
SWEEP_PID=$!
echo "$SWEEP_PID" > "$MD/results/stress_sweep.pid"
sleep 10
if kill -0 "$SWEEP_PID" 2>/dev/null; then
  log "sweep 已启动 PID=${SWEEP_PID}（启动日志: stress_sweep_run_$TS.log）"
else
  log "ERROR: sweep 启动后 10s 内退出，请检查 stress_sweep_run_$TS.log"
fi
log "=== watcher 结束（sweep 后台自行运行，预计数小时）==="
