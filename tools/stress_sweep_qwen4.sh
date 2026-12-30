#!/bin/bash
# 资源抢占评测（题数驱动）—— Qwen4-35B-A3B 专用版
#
# 基线脚本：tools/stress_sweep_35b_a3b.sh（Qwen3.6-35B-A3B）。本脚本仅改模型相关路径与引擎参数，
# 评测口径（13 档共用同一份 15 题 / 并发 1 / 输出上限 10K）与 stressor 参数保持一致，两轮结果可直接对比。
#
# 模型：Qwen4-35B-A3B（MoE，3B 激活；20B n-gram PLE 表 + 2B MTP；混合注意力仅 10/40 层有增长型 KV）
#   主模型   $HOME/Models/splash/Qwen4-35B-A3B-4bit/（MLX 4bit，29.97 GiB，sha256 已校验）
#   草稿模型 $HOME/Models/splash/Qwen4-35B-A3B-DFlash2/（0.74 GiB，sha256 已校验，投机解码）
#   方案文档 docs/大模型资源占用竞争评测_方案_Qwen4-35B-A3B.md
#
# 前置条件（与方案各阶段对应）：
#   1) splash ≥1.9.0 已在本机 18083 就绪（PLE 表驻留口径，--ple-memory off）：
#        nohup /opt/homebrew/bin/splash serve \
#          --model "Qwen/Qwen4-35B-A3B" \
#          --model-dir $HOME/Models/splash/Qwen4-35B-A3B-4bit \
#          --draft-model $HOME/Models/splash/Qwen4-35B-A3B-DFlash2 \
#          --language-only --offline --host 127.0.0.1 --port 18083 \
#          --max-context 32K --max-memory 40G --ple-memory off \
#          --kv-format int8 --state-format bf16 \
#          --verify-rows all --queue-size 4 --request-timeout 30m --idle-release 10m \
#          > <MD>/results/splash_serve_<TS>.log 2>&1 & echo $! > <MD>/results/splash_serve.pid
#      注意 --model 服务端注册名必须与下方 API_MODEL 一致（bench 用 --api-model 覆盖预设）。
#      PLE 驻留（off）与流式（auto/2G）是两种口径，数据不可混比。
#   2) powermetrics 已由用户手动启动并 -o 指向 $PM_FILE（AI 不代启）。
#   3) 固定题目清单（~/LLMEval/results/stress_shards_fixed15/shard_01.jsonl，15 题）已就位；
#      带宽校准曲线只读引用 ~/AA/results/bandwidth_calibration_clean.json（机器级共享资产，不复制）。
#      本脚本须在 ~/LLMEval 下运行（tools/ 相对路径）；产物目录 ~/LLMEval/results/Qwen4-35B-A3B/。
#   4) AGENTS §6.6 资源门禁通过并留档（服务常驻 ~32–36GB，启动前 available ≥ 40GB）。
#
# 题目口径：13 档均使用 shard_01 的固定 15 题，按档位构造资源竞争并做同题配对比较。
# 每档：起单维度 stressor → 起 monitor + bench(并发1，跑分片) → bench 跑完退出 → 停 stressor/monitor。
#
# 档位口径（共 13 档）：
#   baseline（tier 0，固定 15 题）：不启动任何 stressor，记录无资源竞争时的正常表现，作为对照基线。
#   cpu/bandwidth 用「整机百分比」档；gpu 用 duty% 档：20 40 60 80
#   注意：2026-12-24（2166ebe）起 --gpu-mode 默认 compute（纯算力 FFN），本轮即此口径；
#   旧轮文本模型为 mixed（访存+算力），跨轮对比 gpu 档须显式 --gpu-mode mixed 补跑。
#   memory 用「额外分配 GiB」固定单档（本脚本默认不跑，需要时在末尾追加 run_dim memory 5）
set -u

MODEL_NAME="Qwen4-35B-A3B"
# 评测工作目录统一在 ~/LLMEval（2026-12-28 起）；产物目录在 results/ 下；venv 与带宽校准曲线仍在 ~/AA，只读引用
MD="$HOME/LLMEval/results/$MODEL_NAME"
OUT="$MD/results/stress_sweep_$(date +%Y%m%d_%H%M%S)"
RUN_ID="$(basename "$OUT")-$$"
mkdir -p "$OUT"
PY="$HOME/AA/.venv-314/bin/python"
SHARD_DIR="$HOME/LLMEval/results/stress_shards_fixed15"
SHARD_FILE="$SHARD_DIR/shard_01.jsonl"
[ -f "$SHARD_FILE" ] || { echo "[sweep] ERROR: 固定题目清单不存在: $SHARD_FILE" >&2; exit 1; }
shard_total=$(wc -l < "$SHARD_FILE" | tr -d ' ')
[ "$shard_total" = "15" ] || { echo "[sweep] ERROR: 固定题目清单应为 15 题，实际: $shard_total" >&2; exit 1; }
PM_FILE="$MD/powermetrics_qwen4.txt"

# 引擎与端口：splash-qwen4 预设端口即 18083；api_model 必须与 splash --model 注册名一致，
# 否则服务端按模型名路由会 404。
ENGINE="splash-qwen4"
API_MODEL="Qwen/Qwen4-35B-A3B"
PORT=18083

echo "[sweep] out=$OUT start=$(date +%H:%M:%S) mode=题数驱动 model=$MODEL_NAME engine=$ENGINE port=$PORT" | tee "$OUT/run.log"

run_dim() {
  local dim="$1"; shift
  for tier in "$@"; do
    local unit="$OUT/${dim}_${tier}"
    mkdir -p "$unit"
    echo "[unit] ${dim} ${tier} shard=01_fixed start $(date +%H:%M:%S)" | tee -a "$OUT/run.log"

    # 1) stressor（tier>0；参数为机器级口径，与 27B/35B 轮次一致以保可比性）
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
            --theoretical-bandwidth-gb-s 307 --calibration-file "$HOME/AA/results/bandwidth_calibration_clean.json" \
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

    # 2) monitor（后台，覆盖该档；powermetrics 跟随 Qwen4 专属文件）
    "$PY" tools/monitor_machine.py --out "$unit/monitor" --interval 2 --duration 7200 \
      --follow-powermetrics --powermetrics-file "$PM_FILE" \
      > "$unit/monitor.log" 2>&1 &
    local monitor_pid=$!
    echo "$monitor_pid" > "$unit/monitor.pid"

    # 3) bench（前台，跑完固定清单后自动退出）
    #    MoE A3B 解码快，10K 输出上限下的长答案题可能仍是耗时大头；口径与 27B/35B 完全一致。
    #    cache_salt 由 bench 按请求追加唯一后缀，避免同题跨档命中 Splash prefix cache。
    "$PY" tools/bench_accuracy_concurrency.py \
      --engine "$ENGINE" \
      --api-model "$API_MODEL" \
      --port "$PORT" \
      --weight-format mlx \
      --draft-model DFlash2 \
      --kv-format int8 \
      --state-format bf16 \
      --quantization 4bit \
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
# run_dim memory 5          # 如需内存挤压档，取消注释（PLE 驻留后常驻 ~32–36GB，追加前重核门禁）

echo "[done] $OUT $(date +%H:%M:%S)" | tee -a "$OUT/run.log"