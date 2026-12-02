# MLX Gemma-4-26B-A4B 资源占用竞争评测 · 操作 SOP

> 目的：在 `macmini-m5-jiuwen` 上用 **MLX 框架**评测 `gemma-4-26b-a4b-it-4bit` 的资源占用竞争表现。流程与《大模型资源占用竞争评测_操作SOP.md》保持一致，但推理服务由 Splash 替换为 `mlx_lm.server`。
> 最后整理：2026-12-02（13 档共用固定 15 题，做同题配对资源竞争 sweep）。
> 重要差异：本模型默认会输出 reasoning/thinking；`max_tokens` 太小时可能出现 HTTP 200 但 `content=null`。正式评测必须给足输出上限，并检查最终答案字段。

## 0. 硬性前提（每次先核对）

| 项 | 值 |
|---|---|
| 远端别名 | `macmini-m5-jiuwen`（不要裸写 IP） |
| 工作目录 | `~/AA`（脚本、venv、共享输入资产所在） |
| 模型产物目录 | `~/AA/Gemma-4-26B-A4B`（本模型所有结果、日志、powermetrics 统一写这里） |
| 模型权重目录 | `/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit`（MLX 4-bit，约 14 GB） |
| 推理服务 | `/opt/homebrew/bin/mlx_lm.server` |
| 服务端口 | `18091`，仅监听 `127.0.0.1` |
| API model ID | `/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit` |
| target model 名 | `Gemma-4-26B-A4B` |
| Python | `~/AA/.venv-314/bin/python` |
| 关键脚本 | `tools/stress_sweep_mlx_gemma4.sh`、`tools/resource_stressor.py`、`tools/bench_accuracy_concurrency.py`、`tools/monitor_machine.py` |
| 固定题目清单（远端） | `~/AA/results/stress_shards_fixed15/shard_01.jsonl`（15 题，共享只读输入） |
| 校准曲线 | `~/AA/results/bandwidth_calibration_clean.json`（机器级共享资产） |
| powermetrics 输出 | `~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt`（用户手动启动时指定） |
| 健康检查 | `GET http://127.0.0.1:18091/v1/models`；MLX 没有 Splash 的 `/ready` |

不要把本模型结果写入 `~/AA/Qwen3.8-27B/`。历史 Qwen 结果只读引用。

## 0.1 与 Splash/Qwen SOP 的关键差异

| 维度 | Qwen/Splash | Gemma/MLX |
|---|---|---|
| 服务 | `splash serve` | `mlx_lm.server` |
| 端口 | `18080` | `18091` |
| 就绪接口 | `/ready` | `/v1/models` |
| 模型 ID | `Qwen/Qwen3.8-27B` | `/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit` |
| 权重 | GGUF Q4_K_M | MLX 4-bit safetensors |
| 服务参数 | `--max-context/--kv-format/--state-format` 等 | 不使用 Splash 专有参数 |
| 输出行为 | 直接输出 answer/content | 默认先进入 reasoning；短上限可能 `content=null` |
| bench engine | `splash-qwen38` | `mlxvlm-gemma`，并显式覆盖 API model |

## 0.5 题目口径（13 档共用固定 15 题）

所有档位固定使用 `shard_01.jsonl` 的 15 题，做同题配对比较。该清单覆盖 6 个数据集：

| dataset_id | 题数 |
|---|---:|
| gpqa | 3 |
| mmlupro | 3 |
| math500 | 3 |
| arcc | 2 |
| gsm8k | 2 |
| mmlu | 2 |
| **合计** | **15** |

固定清单来自 195 题抽样生成的 `shard_01`，单独同步到新目录；旧的 `stress_shards/` 保持只读，不覆盖。

## 0.6 档位口径（共 13 档）

| 顺序 | dim | tier | shard | 语义 |
|---|---|---|---|---|
| 1 | baseline | 0 | shard_01_fixed | 无任何 stressor，正常表现对照 |
| 2~5 | cpu | 20/40/60/80 | shard_01_fixed | 整机 CPU used%，闭环 PID |
| 6~9 | gpu | 20/40/60/80 | shard_01_fixed | GPU duty%（带宽+算力混合内核），不是利用率 |
| 10~13 | bandwidth | 20/40/60/80 | shard_01_fixed | 理论 273 GB/s 的百分比，用校准曲线反推 worker |

## 0.7 产物目录约定

| 内容 | 路径（jiuwen） |
|---|---|
| sweep 结果 | `~/AA/Gemma-4-26B-A4B/results/stress_sweep_<TS>/` |
| 每档子目录 | `stress_sweep_<TS>/${dim}_${tier}/` |
| sweep 日志/PID | `~/AA/Gemma-4-26B-A4B/results/stress_sweep_run_<TS>.log`、`stress_sweep.pid` |
| MLX 日志/PID（AI 启动时） | `~/AA/Gemma-4-26B-A4B/results/mlx_serve_<TS>.log`、`mlx_serve.pid` |
| powermetrics | `~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt` |
| GPU 采样 TSV | `~/AA/Gemma-4-26B-A4B/gpu_stat_<TS>.tsv` |

## 0.8 脚本版本要求

现有 `tools/stress_sweep_15min.sh` 是 Qwen/Splash 专用，硬编码：

```text
MD="$HOME/AA/Qwen3.8-27B"
--engine splash-qwen38
--powermetrics-file "$MD/powermetrics_qwen38.txt"
```

不要修改原脚本。应使用或新建 `tools/stress_sweep_mlx_gemma4.sh`，只改以下语义：

```text
MD="$HOME/AA/Gemma-4-26B-A4B"
bench 参数:
  --engine mlxvlm-gemma
  --api-model /Users/jiuwen/models/gemma-4-26b-a4b-it-4bit
  --target-model Gemma-4-26B-A4B
  --weight-format mlx
  --quantization 4bit
monitor 参数:
  --powermetrics-file "$MD/powermetrics_gemma4.txt"
```

远端版本检查：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && git fetch --quiet; git log --oneline HEAD..@{u}; git status --short --branch | head -5'
ssh macmini-m5-jiuwen 'grep -nE "Gemma-4-26B-A4B|mlxvlm-gemma|powermetrics_gemma4" ~/AA/tools/stress_sweep_mlx_gemma4.sh | head -20'
```

无上述输出说明远端脚本缺失或旧版；先经用户批准再同步新版，不覆盖已有文件。

## 1. 阶段 0：前置检查（只读，R0）

```bash
# 1. 主机确认
ssh macmini-m5-jiuwen 'hostname; whoami; pwd; date "+%Y-%m-%d %H:%M:%S %Z"'

# 2. 相关进程全景
ssh macmini-m5-jiuwen 'pgrep -afil "mlx_lm.server|powermetrics|resource_stressor|monitor_machine|bench_accuracy_concurrency|stress_sweep" || true'

# 3. 端口检查，18091 必须空闲
ssh macmini-m5-jiuwen 'lsof -nP -iTCP:18091 -sTCP:LISTEN || true'

# 4. 脚本、固定题目清单、校准资产
ssh macmini-m5-jiuwen 'ls -la ~/AA/tools/stress_sweep_mlx_gemma4.sh ~/AA/tools/resource_stressor.py ~/AA/tools/bench_accuracy_concurrency.py ~/AA/tools/monitor_machine.py ~/AA/results/bandwidth_calibration_clean.json ~/AA/results/stress_shards_fixed15/shard_01.jsonl'

# 5. 模型权重与 MLX 版本
ssh macmini-m5-jiuwen 'ls -lh /Users/jiuwen/models/gemma-4-26b-a4b-it-4bit; du -sh /Users/jiuwen/models/gemma-4-26b-a4b-it-4bit; /opt/homebrew/bin/mlx_lm.server --help | head -5'

# 6. 内存/Swap/CPU 基线
ssh macmini-m5-jiuwen 'vm_stat | grep -E "Pages free|Pages active|Pages inactive|Pages wired|Pages occupied by compressor"; sysctl vm.swapusage; top -l 1 -n 0 | grep -E "CPU usage|PhysMem"'
```

判据：

- 3 个 `model-*.safetensors` 均存在，目录约 14 GB；
- `18091` 未被其他服务占用；
- Swap 增量不大，磁盘剩余充足；
- 无残留的 sweep/stressor/monitor/bench 进程。

## 2. 阶段 1：同步固定 15 题清单（R1/R2）

固定清单是共享输入资产。若远端已有 15 行 `shard_01.jsonl` 且 sha256 一致，跳过本阶段。

```bash
# 本地核对
cd /Users/augustus/Desktop/LLMBenchmark
wc -l results/stress_shards_fixed15/shard_01.jsonl
shasum -a 256 results/stress_shards_fixed15/shard_01.jsonl
                                                  # 期望 a07cbad3950ce4adc8d6573176b2553e61bb83ca3a9c11c3231c6700e5925c10

# 远端先确认目标文件不存在；如已存在则核对 sha256，不得覆盖
ssh macmini-m5-jiuwen 'mkdir -p ~/AA/results/stress_shards_fixed15; ls -l ~/AA/results/stress_shards_fixed15/shard_01.jsonl 2>/dev/null || true'

# 目标文件不存在时同步（noclobber 防覆盖）
ssh macmini-m5-jiuwen 'set -o noclobber; cat > ~/AA/results/stress_shards_fixed15/shard_01.jsonl' \
  < results/stress_shards_fixed15/shard_01.jsonl

# 远端验证
ssh macmini-m5-jiuwen 'wc -l ~/AA/results/stress_shards_fixed15/shard_01.jsonl; shasum -a 256 ~/AA/results/stress_shards_fixed15/shard_01.jsonl'
```

## 3. 阶段 2：启动 MLX 服务（R2，须批准；用户手动启动则跳过本段）

启动前确认 `18091` 空闲。不要复用临时冒烟端口 `18081` 作为正式评测端口。

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Gemma-4-26B-A4B && TS=$(date +%Y%m%d_%H%M%S) && \
nohup /opt/homebrew/bin/mlx_lm.server \
  --model /Users/jiuwen/models/gemma-4-26b-a4b-it-4bit \
  --host 127.0.0.1 \
  --port 18091 \
  --max-tokens 10000 \
  --temp 0 \
  --prompt-cache-size 0 \
  --log-level INFO \
  > "$MD/results/mlx_serve_$TS.log" 2>&1 < /dev/null & echo $! > "$MD/results/mlx_serve.pid"; \
echo "mlx PID=$(cat "$MD/results/mlx_serve.pid")"'
```

等就绪，最长 600 秒：

```bash
ssh macmini-m5-jiuwen 'MD=$HOME/AA/Gemma-4-26B-A4B; PID=$(cat "$MD/results/mlx_serve.pid"); for i in $(seq 1 60); do if curl -fsS -m 3 http://127.0.0.1:18091/v1/models >/dev/null 2>&1; then echo "READY after ~${i}0s"; curl -fsS http://127.0.0.1:18091/v1/models; break; fi; if ! kill -0 "$PID" 2>/dev/null; then echo "MLX PROCESS DIED"; tail -80 "$MD"/results/mlx_serve_*.log; exit 1; fi; sleep 10; done'
```

冷/热加载时间可能不同；权重热缓存时通常很快，冷加载可能更久。就绪后必须先跑冒烟。

### 3.1 冒烟测试（必须做）

```bash
ssh macmini-m5-jiuwen 'curl -sS --max-time 180 http://127.0.0.1:18091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit\",\"messages\":[{\"role\":\"user\",\"content\":\"请直接回答：1+1等于几？只回答数字。\"}],\"temperature\":0,\"max_tokens\":512}"'
```

通过判据：

| 检查项 | 判据 |
|---|---|
| HTTP | 200 |
| `finish_reason` | `stop` |
| `message.content` | 非空 |
| `usage.completion_tokens` | 大于 0 |
| `message.reasoning` | 可为非空；不算最终答案 |

如 `content=null` 且 `finish_reason=length`，说明输出上限被 reasoning 消耗；不要把 reasoning 当答案，增大 `max_tokens` 后重试。`chat_template_args.enable_thinking=false` 在当前 MLX 版本实测不可靠，不要依赖。

### 3.2 冒烟后资源快照

```bash
ssh macmini-m5-jiuwen 'PID=$(cat ~/AA/Gemma-4-26B-A4B/results/mlx_serve.pid); ps -o pid,rss,vsz,%cpu,%mem,etime,command -p "$PID"; sysctl vm.swapusage; memory_pressure | tail -5'
```

参考实测：MLX 服务 RSS 约 **14.36 GiB**，GPU 系统分配约 **17 GB**；推理时 GPU Device Utilization 可到 80% 以上。

## 4. 阶段 3：启动 powermetrics（用户手动，AI 不代劳）

powermetrics 是提权命令，必须由用户手动启动；AI 任何时候不启动、不停它：

```bash
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power \
  -o ~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt
```

后续 monitor 使用 `--follow-powermetrics --powermetrics-file ~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt`。

## 5. 阶段 4：启动资源竞争 sweep（R2，须批准）

前提：

1. MLX 服务已在 `18091` 就绪；
2. `stress_sweep_mlx_gemma4.sh` 已同步到远端；
3. powermetrics 已由用户启动；
4. 冒烟测试已通过。

启动：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Gemma-4-26B-A4B && TS=$(date +%Y%m%d_%H%M%S) && \
nohup bash tools/stress_sweep_mlx_gemma4.sh > "$MD/results/stress_sweep_run_$TS.log" 2>&1 & echo $! > "$MD/results/stress_sweep.pid"; \
echo "sweep PID=$(cat "$MD/results/stress_sweep.pid")"'
```

约 10 秒后验证：

```bash
ssh macmini-m5-jiuwen 'kill -0 $(cat ~/AA/Gemma-4-26B-A4B/results/stress_sweep.pid) && echo alive; OUT=$(ls -dt ~/AA/Gemma-4-26B-A4B/results/stress_sweep_* | head -1); echo "$OUT"; tail -5 "$OUT/run.log"'
```

判据：最新 `stress_sweep_<TS>/run.log` 出现 `[unit] baseline 0 ... start`，并生成 `baseline_0/`。

## 6. 阶段 5：验证与进度监控（R0）

```bash
# 进度
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Gemma-4-26B-A4B/results/stress_sweep_* | head -1); echo "$OUT"; ls "$OUT"; tail -5 "$OUT/run.log"'

# 每档 workload 行数
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Gemma-4-26B-A4B/results/stress_sweep_* | head -1); wc -l "$OUT"/*/workload.jsonl 2>/dev/null'

# MLX 服务与资源
ssh macmini-m5-jiuwen 'PID=$(cat ~/AA/Gemma-4-26B-A4B/results/mlx_serve.pid); ps -o pid,rss,%cpu,%mem,etime -p "$PID"; sysctl vm.swapusage'
```

判据：每档 `[unit] ${dim} ${tier} end ... benchmark_rc=0 workload=15`。若 Gemma 因 reasoning 超长导致大量空答案或超时，必须停止排查，不得直接把失败当正常样本。

## 7. 阶段 6：停止与清理（R2，须确认）

**只用记录的 PID 逐个停，禁止按名称批量 kill。** 停止顺序：先 sweep，再检查孤儿子进程，最后才停 AI 启动的 MLX 服务；powermetrics 任何时候都不动。

```bash
# 1. 停 sweep 父进程
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Gemma-4-26B-A4B/results/stress_sweep.pid) 2>/dev/null'

# 2. 复查残留子进程，按精确 PID 逐个补停
ssh macmini-m5-jiuwen 'pgrep -afil "resource_stressor|monitor_machine|bench_accuracy_concurrency|stress_sweep" || true'

# 3. 仅停 AI 启动的 MLX 服务
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Gemma-4-26B-A4B/results/mlx_serve.pid) 2>/dev/null'

# 4. 复查
ssh macmini-m5-jiuwen 'pgrep -afil "mlx_lm.server|resource_stressor|monitor_machine|bench_accuracy_concurrency|stress_sweep" || true'
```

不要删除任何结果目录、模型权重、日志或未完成文件。

## 8. 阶段 7：报告生成与 GPU 辅助监控（R0/R1）

### 8.1 生成评测报告

```bash
cd /Users/augustus/Desktop/LLMBenchmark
python3 tools/write_sweep_report.py \
  --root results/<run_id>/stress_sweep_<TS> \
  --out-html docs/gemma-4-26b-a4b-<TS>-stress-sweep_评测总结报告.html \
  --out-metrics docs/gemma-4-26b-a4b-<TS>-stress-sweep_评测汇总.json \
  [--baseline-monitor results/<run_id>/monitor/metrics.jsonl]
```

### 8.2 GPU 负载图

评测期间另开会话采样：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && ./tools/gpu_stat_sampler.sh -i 1 -d <秒> -o ~/AA/Gemma-4-26B-A4B/gpu_stat_<TS>.tsv'
```

本地绘图：

```bash
python3 tools/plot_gpu_stat_tsv.py \
  --tsv ~/AA/Gemma-4-26B-A4B/gpu_stat_<TS>.tsv \
  --run-log results/<run_id>/stress_sweep_<TS>/run.log \
  --out-png docs/gpu_stat_<TS>_gemma4_load.png \
  --run-label "Gemma-4-26B-A4B MLX stress_sweep"
```

### 8.3 截断 powermetrics 日志（需 sudo）

powermetrics 仍在写且日志持续增长时，由用户执行；先 dry-run：

```bash
sudo python3 tools/truncate_powermetrics.py \
  --path ~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt \
  --cutoff "<评测结束时间>" --dry-run

# 确认无误后才实跑
sudo python3 tools/truncate_powermetrics.py \
  --path ~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt \
  --cutoff "<评测结束时间>"
```

## 9. 关键注意点

1. **reasoning 消耗 token**：Gemma 默认进入 reasoning；`content=null` 不是可用样本。正式 sweep 使用 `--max-output-tokens 10000`，冒烟至少 `512`。
2. **不要依赖 thinking 开关**：`chat_template_args={"enable_thinking": false}` 在 MLX 0.32.0 + 当前 Gemma 模板下未生效，仍输出 reasoning。
3. **判分看 `content`**：报告和人工检查都必须基于 `message.content`；`message.reasoning` 只作分析参考。
4. **端口一致性**：正式评测使用 `18091`，与 `mlxvlm-gemma` 预设一致；`18081` 只能作为临时冒烟端口，不要混入结果目录。
5. **服务 PID 必须记录**：AI 启动的 MLX 服务使用 `mlx_serve.pid`；用户手动启动的服务不得停止。
6. **模型目录大小写**：实际目录为 `/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit`。macOS 文件系统可能不区分大小写，但 API model ID 必须与服务返回的 ID 完全一致。
7. **CPU/GPU/bandwidth 语义不变**：CPU 是整机目标百分比，GPU duty 是时间片门控近似，bandwidth 依赖校准曲线。
8. **prefill 口径不变**：`prefill_tokens = prompt_tokens - cache_hit_tokens`；`prefill_tps = prefill_tokens / prefill_s`。缺字段时保持空，不要补 0。
9. **共享资产只读**：固定 15 题清单、校准曲线、旧分片和历史 Qwen 结果都不迁移、不覆盖、不清理。
10. **MLX 服务限制**：`mlx_lm.server` 0.32.0 官方提示仅实现基本安全检查；只绑定 `127.0.0.1`，不要暴露局域网。
11. **禁用跨请求 prompt cache**：正式 MLX 服务必须带 `--prompt-cache-size 0`；sweep 脚本会检查服务命令行，缺该参数直接失败。

## 10. 结果落点

| 数据 | 路径（jiuwen） |
|---|---|
| sweep 结果 | `~/AA/Gemma-4-26B-A4B/results/stress_sweep_<TS>/` |
| 每档子目录 | `stress_sweep_<TS>/${dim}_${tier}/` |
| sweep 日志/PID | `~/AA/Gemma-4-26B-A4B/results/stress_sweep_run_<TS>.log`、`stress_sweep.pid` |
| MLX 日志/PID（AI 启动） | `~/AA/Gemma-4-26B-A4B/results/mlx_serve_<TS>.log`、`mlx_serve.pid` |
| powermetrics | `~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt` |
| GPU 采样 | `~/AA/Gemma-4-26B-A4B/gpu_stat_<TS>.tsv` |
| 固定题目清单（只读） | `~/AA/results/stress_shards_fixed15/shard_01.jsonl` |
| 校准曲线（只读） | `~/AA/results/bandwidth_calibration_clean.json` |

本地报告产物：

- `docs/gemma-4-26b-a4b-<TS>-stress-sweep_评测总结报告.html`
- `docs/gemma-4-26b-a4b-<TS>-stress-sweep_评测汇总.json`
- `docs/gpu_stat_<TS>_gemma4_load.png`

## 11. 当前运行实例

以阶段 0 的 `pgrep` 和端口检查结果为准；不要假设本表仍然有效。

| 组件 | PID | 端口 | 说明 |
|---|---:|---:|---|
| 2026-12-01 冒烟实例 | `21847` | `18081` | 临时 MLX 冒烟服务；正式 sweep 前先核对是否仍存活，是否停止需用户确认 |
| 正式 MLX 服务 | 待阶段 0 核对 | `18091` | 以 `~/AA/Gemma-4-26B-A4B/results/mlx_serve.pid` 为准 |
