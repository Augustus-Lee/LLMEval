# 资源占用竞争评测 · 操作 SOP（Qwen3.6-35B-A3B）

> 目的：让后续会话直接照本操作，不用重新推导命令和口径。
> 本文件由《大模型资源占用竞争评测_操作SOP.md》（Qwen3.8-27B 版）派生，仅切换模型为 **Qwen3.6-35B-A3B（MoE，3B 激活）**；
> 评测口径（13 档共用同一份 15 题 / 并发 1 / 输出上限 10K）与 stressor 参数与 27B 轮完全一致，两轮结果可直接对比。
> 背景/结论详见《资源占用竞争评测_最终方案与结论.md》。
> 最后整理：2026-12-02（13 档共用固定 15 题，做同题配对资源竞争 sweep；去掉多并发 ladder）。

## 0. 硬性前提（每次先核对）

| 项 | 值 |
|---|---|
| 远端别名 | `macmini-m5-jiuwen`（务必用别名，别裸 IP） |
| 工作目录 | `~/AA`（脚本、venv、校准曲线所在） |
| **模型产物目录** | `~/AA/Qwen3.6-35B-A3B`（**本模型所有结果、日志、powermetrics 统一写这里**） |
| Python | `~/AA/.venv-314/bin/python`（含 openai/loguru/datasets/mlx/numpy） |
| 关键脚本 | `tools/stress_sweep_35b_a3b.sh`（35B 专用版）、`tools/resource_stressor.py`、`tools/bench_accuracy_concurrency.py`、`tools/monitor_machine.py` |
| 固定题目清单（远端） | `~/AA/results/stress_shards_fixed15/shard_01.jsonl`（15 题，共享输入资产，只读） |
| 校准曲线 | `~/AA/results/bandwidth_calibration_clean.json`（机器级共享资产，不随模型目录走） |
| powermetrics 输出 | `~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt`（用户手动启动时 `-o` 指定该路径） |
| splash | `/opt/homebrew/bin/splash`，端口 **18081**（27B 占 18080，两服务可并存），模型 GGUF 见 0.1 |

### 0.1 模型资产（35B 专属，已校验就位）

| 项 | 值 |
|---|---|
| 服务注册名 | `Qwen/Qwen3.6-35B-A3B`（splash `--model` 与 bench `--api-model` 必须一致，否则按模型名路由 404） |
| 主模型 GGUF | `/Users/jiuwen/Models/splash/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`（22.13 GB，sha256 已校验） |
| 草稿模型 | `/Users/jiuwen/Models/splash/Qwen3.6-35B-A3B-DFlash2/`（1.0 GB，md5 已校验，投机解码） |
| bench 引擎预设 | `splash-qwen36`（预设端口即 18081）；预设里 api_model 是旧 MLX 路径，靠 `--api-model` 覆盖为注册名 |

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

`stress_sweep_35b_a3b.sh` 每档使用同一份固定清单、逐档自管理：

| 顺序 | dim | tier | shard | 语义 |
|---|---|---|---|---|
| 1 | baseline | 0 | shard_01_fixed | 无任何 stressor，正常表现对照基线 |
| 2~5 | cpu | 20/40/60/80 | shard_01_fixed | 整机 CPU used%（闭环 PID） |
| 6~9 | gpu | 20/40/60/80 | shard_01_fixed | GPU duty%（带宽+算力双内核混合，**不是利用率**） |
| 10~13 | bandwidth | 20/40/60/80 | shard_01_fixed | 理论 273 GB/s 的百分比（校准曲线反推 worker） |

## 0.7 产物目录约定

Qwen3.6-35B-A3B 相关产物统一归档到 `~/AA/Qwen3.6-35B-A3B/`：

| 内容 | 路径（jiuwen） |
|---|---|
| sweep 结果 | `~/AA/Qwen3.6-35B-A3B/results/stress_sweep_<TS>/` |
| 每档子目录 | `stress_sweep_<TS>/${dim}_${tier}/`（内含 `monitor/`、`bench/`、`stressor_status.jsonl` 等） |
| sweep 启动器日志/PID | `~/AA/Qwen3.6-35B-A3B/results/stress_sweep_run_<TS>.log`、`stress_sweep.pid` |
| splash 日志/PID（AI 启动时） | `~/AA/Qwen3.6-35B-A3B/results/splash_serve_<TS>.log`、`splash_serve.pid` |
| powermetrics 输出 | `~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt` |

- 27B 历史结果仍在 `~/AA/Qwen3.8-27B/`（及其更早的 `~/AA/results/contention_*`），只读引用，不迁移、不清理、不混写。
- 再换其他模型评测时，同样建同级新目录，不要混写进别人的模型目录。

## 0.8 代码与脚本版本检查

```bash
# 远端代码是否落后 origin/main（fetch 只读；确认落后才 pull，工作区有改动时先看 status）
ssh macmini-m5-jiuwen 'cd ~/AA && git fetch --quiet; git log --oneline HEAD..@{u}; git status --short --branch | head -5'

# 竞争矩阵脚本必须指向固定 15 题清单
ssh macmini-m5-jiuwen 'grep -nE "Qwen3.6-35B-A3B|stress_shards_fixed15|SHARD_FILE|run_dim baseline" ~/AA/tools/stress_sweep_35b_a3b.sh | head -20'
```

version grep 无 `stress_shards`/`run_dim baseline` 输出 = 远端缺 35B 专用脚本（或为旧版），需经用户批准后用本地 `tools/stress_sweep_35b_a3b.sh` 同步（覆盖远端已有文件须逐次批准，不可静默替换；远端不存在该文件则属 R1 新建）。

## 1. 阶段 0：前置检查（只读，R0）

```bash
# 1. 进程全景：splash(18080/18081) / powermetrics / stressor / monitor / 旧 bench / sweep
ssh macmini-m5-jiuwen 'pgrep -afil "serve-native|splash|powermetrics|resource_stressor|monitor_machine|bench_accuracy_concurrency|stress_sweep"'

# 2. 脚本、固定题目清单、校准就位（35B 专用 sweep 脚本必须在）
ssh macmini-m5-jiuwen 'ls -la ~/AA/tools/stress_sweep_35b_a3b.sh ~/AA/tools/resource_stressor.py ~/AA/tools/bench_accuracy_concurrency.py ~/AA/results/bandwidth_calibration_clean.json ~/AA/results/stress_shards_fixed15/shard_01.jsonl'

# 3. 模型产物目录就位（不存在则新建，属 R1）
ssh macmini-m5-jiuwen 'mkdir -p ~/AA/Qwen3.6-35B-A3B/results ~/AA/Qwen3.6-35B-A3B/monitor && ls -ld ~/AA/Qwen3.6-35B-A3B'

# 4. 内存水位（判断磁盘/内存余量；本轮无常驻内存档，仅确认健康）
ssh macmini-m5-jiuwen 'vm_stat | head -5; sysctl vm.swapusage; top -l 1 -s 0 -n 0 2>/dev/null | grep -i "CPU usage"'
```

判据：
- `~/AA/results/stress_shards_fixed15/shard_01.jsonl` 存在且为 15 行；缺清单先走阶段 1。
- `~/AA/tools/stress_sweep_35b_a3b.sh` 存在且 grep 出 35B 标识；缺则按 0.8 同步。
- 22.13 GB 主模型 + 1.0 GB 草稿模型路径存在（`ls -la` 上述 0.1 两个路径）。

## 2. 阶段 1：固定清单验证/同步（R1/R2）

固定清单是输入资产。**先验证，缺了才同步**：

```bash
# 验证远端固定清单（期望 15 行）
ssh macmini-m5-jiuwen 'wc -l ~/AA/results/stress_shards_fixed15/shard_01.jsonl'
```

仅当远端缺清单时，本地同步到新目录（noclobber，不覆盖已有文件）：

```bash
cd /Users/augustus/Desktop/LLMBenchmark
wc -l results/stress_shards_fixed15/shard_01.jsonl  # 期望 15
shasum -a 256 results/stress_shards_fixed15/shard_01.jsonl

ssh macmini-m5-jiuwen 'mkdir -p ~/AA/results/stress_shards_fixed15; ls -l ~/AA/results/stress_shards_fixed15/shard_01.jsonl 2>/dev/null || true'
ssh macmini-m5-jiuwen 'set -o noclobber; cat > ~/AA/results/stress_shards_fixed15/shard_01.jsonl' \
  < results/stress_shards_fixed15/shard_01.jsonl
```

## 3. 阶段 2：启动 splash（R2，须批准；用户手动启动则跳过本段）

端口 **18081**（27B 若仍在 18080 服务，两者互不冲突；只绑 127.0.0.1）：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Qwen3.6-35B-A3B && TS=$(date +%Y%m%d_%H%M%S) && nohup /opt/homebrew/bin/splash serve \
  --model "Qwen/Qwen3.6-35B-A3B" \
  --model-dir /Users/jiuwen/Models/splash/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --draft-model /Users/jiuwen/Models/splash/Qwen3.6-35B-A3B-DFlash2 \
  --language-only \
  --offline \
  --host 127.0.0.1 \
  --port 18081 \
  --max-context 32K \
  --max-memory 40G \
  --kv-format int8 \
  --state-format bf16 \
  --verify-rows all \
  --queue-size 4 \
  --request-timeout 30m \
  --idle-release 10m \
  > $MD/results/splash_serve_$TS.log 2>&1 < /dev/null & echo $! > $MD/results/splash_serve.pid; echo "splash PID=$(cat $MD/results/splash_serve.pid)"'
```

- 本轮 sweep 固定并发 1，`--queue-size` 只需 ≥1；保留 4 兼容其他用途。
- `--model` 注册名必须与 sweep 脚本内 `API_MODEL="Qwen/Qwen3.6-35B-A3B"` 一致（脚本已写好，别改）。
- 等就绪（轮询 /ready，最长 600s，同时盯进程是否死亡）：

```bash
ssh macmini-m5-jiuwen 'MD=$HOME/AA/Qwen3.6-35B-A3B; for i in $(seq 1 60); do if curl -fsS -m 3 http://127.0.0.1:18081/ready >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; curl -fsS http://127.0.0.1:18081/ready; break; fi; if ! kill -0 $(cat $MD/results/splash_serve.pid) 2>/dev/null; then echo "SPLASH PROCESS DIED"; tail -30 $MD/results/splash_serve_*.log; exit 1; fi; sleep 10; done'
```

判据：`{"status":"ready"}`。22.13 GB GGUF 冷加载可能数分钟；权重热缓存时更快。

## 4. 阶段 3：启动 powermetrics（用户手动，AI 不代劳）

powermetrics 属提权命令，由**用户**手动启动并指定输出路径；AI 任何时候不启动、不停它：

```text
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power -o ~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt
```

脚本里 monitor 已按 `--follow-powermetrics --powermetrics-file ~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt` 写好，别改回 27B 的 `powermetrics_qwen38.txt`。

## 5. 阶段 4：启动资源竞争 sweep（R2，须批准）

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Qwen3.6-35B-A3B && TS=$(date +%Y%m%d_%H%M%S) && \
nohup bash tools/stress_sweep_35b_a3b.sh > $MD/results/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/results/stress_sweep.pid; echo "sweep PID=$(cat $MD/results/stress_sweep.pid)"'
```

- 脚本自管理：每档起 stressor → 起该档 monitor → 前台 bench 跑固定 15 题 → 停 stressor/monitor → 切下一档，全程串行。
- Splash 使用请求级唯一 `cache_salt`：脚本传入 `--cache-salt-prefix <run_id>`，bench 为每个请求生成唯一后缀，避免同题跨档命中 prefix cache。
- bench 参数已固化在脚本内：`--engine splash-qwen36 --api-model "Qwen/Qwen3.6-35B-A3B" --port 18081 --weight-format gguf --draft-model DFlash2 --kv-format int8 --state-format bf16 --quantization Q4_K_M --concurrency 1 --mode stream --max-output-tokens 10000`。
- 13 档全跑完约需数小时（MoE A3B 解码快，但 10K 输出上限下长答案题仍是耗时大头），后台运行即可。

验证（~10s 后）：

```bash
ssh macmini-m5-jiuwen 'kill -0 $(cat ~/AA/Qwen3.6-35B-A3B/results/stress_sweep.pid) && echo alive; ls -dt ~/AA/Qwen3.6-35B-A3B/results/stress_sweep_* | head -1 | xargs -I{} sh -c "echo {}; tail -3 {}/run.log"'
```

判据：最新 `stress_sweep_<TS>/run.log` 出现 `[unit] baseline 0 ... start`，随后按 `[unit] cpu 20 / 40 / ...` 顺序推进；`baseline_0/` 子目录先生成（无 stressor，正常表现）。

## 6. 阶段 5：验证与进度监控（R0）

```bash
# 进度：run.log 最新几行 + 已生成档位目录
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Qwen3.6-35B-A3B/results/stress_sweep_* | head -1); echo $OUT; ls "$OUT"; tail -5 "$OUT/run.log"'

# 每档 workload 行数（bench 逐请求计数，应 ≈ 固定清单题数）
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Qwen3.6-35B-A3B/results/stress_sweep_* | head -1); wc -l "$OUT"/*/workload.jsonl 2>/dev/null'
```

判据：`[unit] ${dim} ${tier} end ... benchmark_rc=0 workload=<固定清单题数>`，每档（含 baseline）workload≈15。

## 7. 阶段 6：停止与清理（R2，须确认）

**只用记录的 PID 逐个停，禁止按名称批量 kill。** stop 顺序：先停 sweep，再停 AI 启动的 splash（只停 18081 那个 35B 实例）；**powermetrics 任何时候都不动**；27B 的 splash（18080）若在跑也不动。

```bash
# 1. 停 sweep（父 bash 进程；随后复查其子进程 stressor/monitor/bench）
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Qwen3.6-35B-A3B/results/stress_sweep.pid) 2>/dev/null'

# 2. 复查并补停孤儿子进程（如仍在跑，按显示的精确 PID 逐个 kill）
ssh macmini-m5-jiuwen 'pgrep -afil "stress_sweep|resource_stressor|monitor_machine|bench_accuracy_concurrency"'

# 3. 停 AI 启动的 splash（仅 35B 目录下 splash_serve.pid 存在时；用户手动启动的不动）
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Qwen3.6-35B-A3B/results/splash_serve.pid) 2>/dev/null'
```

注意：sweep 是进程树（bash → 每档 stressor/monitor/bench），kill 父 bash 后需按第 2 条复查残留，仍存活则按精确 PID 逐个补 kill，不得按名称批量杀。

## 8. 阶段 7：报告生成与 GPU 辅助监控（R0/R1）

sweep 跑完后生成报告与 GPU 负载图；可在本地执行（结果先拉回本地，或用远端 venv）。

### 7.1 生成评测报告（write_sweep_report.py）

```bash
cd /Users/augustus/Desktop/LLMBenchmark
python3 tools/write_sweep_report.py \
  --root results/<run_id>/stress_sweep_<TS> \
  --out-html docs/qwen36-35b-a3b-<TS>-stress-sweep_评测总结报告.html \
  --out-metrics docs/qwen36-35b-a3b-<TS>-stress-sweep_评测汇总.json \
  [--baseline-monitor results/<run_id>/monitor/metrics.jsonl]
```

- `--root`：sweep 根目录（含 `baseline_0/`、`cpu_20/` … 各档子目录与 `run.log`），先从远端拉回。
- `--baseline-monitor`：未启动大模型时的全局监控 metrics.jsonl（内存基线参考线）；缺省时脚本改用监控首条采样作「评测开始参考线」。
- 报告自动识别 baseline 档（无压测对照）、按 prefill 口径修正 prefill_tps，并绘制 decode 有效带宽利用率。

### 7.2 GPU 负载图（gpu_stat_sampler.sh + plot_gpu_stat_tsv.py）

评测期间另起会话持续采样 GPU 利用率（`gpu_stat_sampler.sh` 优先 `x gpu stat`，未装 x-cmd 时回退 ioreg 同源；不覆盖已存在输出）：

```bash
# 远端采样
ssh macmini-m5-jiuwen 'cd ~/AA && ./tools/gpu_stat_sampler.sh -i 1 -d <秒> -o gpu_stat_<TS>.tsv'

# 本地绘图（时间线 + 按档位箱线图）
python3 tools/plot_gpu_stat_tsv.py \
  --tsv gpu_stat_<TS>.tsv \
  --run-log results/<run_id>/stress_sweep_<TS>/run.log \
  --out-png docs/gpu_stat_<TS>_load.png \
  --run-label "Qwen3.6-35B-A3B stress_sweep"
```

### 7.3 截断 powermetrics 日志（truncate_powermetrics.py，需 sudo）

评测结束后 powermetrics 仍在写、日志持续增长时，截断到评测窗口结束时刻：

```bash
sudo python3 tools/truncate_powermetrics.py --path ~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt --cutoff "2026-12-02 20:45:00 +0800" --dry-run
sudo python3 tools/truncate_powermetrics.py --path ~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt --cutoff "..."   # 确认后实跑
```

- 保护：powermetrics 进程仍在运行则拒绝执行；只做头部截断，不移动/重命名/删除文件。

## 9. 关键注意点（实测踩过的坑）

1. **端口与注册名**：35B splash 固定 **18081**；bench `--api-model` 必须与 splash `--model` 注册名 `Qwen/Qwen3.6-35B-A3B` 一致（引擎预设 `splash-qwen36` 里 api_model 是旧 MLX 路径，靠 `--api-model` 覆盖），否则服务端按模型名路由 404。脚本已写好，别改。
2. **CPU 语义**：CPU stressor 是「整机 total 闭环到 20%」。模型一跑自身 >20%，会退 worker（`converged=false` 属预期）。要「在模型基础上额外 +20%」需改 `resource_stressor.py` CPU closed-loop 为「增量」模式（当前不支持）。
3. **GPU 档是 duty 不是利用率**：`effective_utilization/residency/power` 在 Apple Silicon 上不可当档位轴，只作旁证。
4. **GPU duty 是时间片门控近似**：`burst_s=50ms` + `idle` 交替，模拟的是「平均占用」，非真实多任务空间共享。**平均吞吐/TTFT 均值的单调趋势可信**；但 p99 尾延迟、瞬时抖动这类时序指标会失真，解读时必须标注「时间片门控近似」。
5. **powermetrics 路径**：统一写 `~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt`；用户手动启动时 `-o` 指向该路径；脚本 `--powermetrics-file` 已按此写好，别改回 27B 的 `powermetrics_qwen38.txt`。
6. **baseline 档语义**：`run_dim baseline 0` 无任何 stressor，是「正常表现」对照；其余 12 档才有 stressor。别把 baseline 和别的档混账。
7. **历史结果不迁移**：`~/AA/Qwen3.8-27B/` 与 `~/AA/results/contention_*` 只读引用，作纯净对照基线；35B 产物绝不混写进 27B 目录。
8. **固定清单只读**：`~/AA/results/stress_shards_fixed15/shard_01.jsonl` 是共享输入资产，切勿覆盖；旧的 `~/AA/results/stress_shards/` 也保持只读。重新抽样需先核对 `sample_195.py` 的 seed 与 quota。
9. **GPU duty 双内核混合**：gpu 档 stressor 默认 mixed 内核，同时跑「访存 2048×2048 matmul（抢带宽）+ 算力 256 连乘（抬频率/功耗）」，两内核由同一 duty 门控，覆盖 decode（带宽）与 prefill（算力）两类压力。
10. **prefill 口径已修正**：prefill_tokens = prompt_tokens − cache_hit_tokens（缓存命中扣减），prefill_tps = prefill_tokens / prefill_s。报告与逐请求字段均按此口径，不要把 prefill_tps 当 prompt_tokens / prefill_s。
11. **GPU 逐频点 residency 指标**：monitor 额外输出 gpu_freq_utilization_percent（频率利用率）与 gpu_effective_utilization_percent（频率加权有效占用率，由 powermetrics 逐频点 residency 计算）；功耗/算力双维指数 gpu_compute_intensity_index 需显式传 `--gpu-tdp-w` 与 `--power-weight-alpha` 才产出。
12. **输出上限统一 10K**：本轮与 27B 当前脚本一致用 `--max-output-tokens 10000`（27B 旧 SOP 文中「4096」是过时口径），两轮对比才同口径。
13. **MoE 稀疏激活**：35B-A3B 每 token 仅激活 ~3B 参数，decode 吞吐显著高于 27B 稠密模型；与 27B 对比时把「参数量 vs 激活量」差异写入结论，不要只归因于资源竞争。
14. **两模型服务可并存但 sweep 不并行**：18080（27B）与 18081（35B）端口、powermetrics 文件、产物目录各自独立；但同一时间只跑一个模型的 sweep，否则资源竞争互相污染。

## 10. 结果落点

| 数据 | 路径（jiuwen） |
|---|---|
| sweep 结果 | `~/AA/Qwen3.6-35B-A3B/results/stress_sweep_<TS>/` |
| 每档子目录（monitor/bench/stressor 状态） | `stress_sweep_<TS>/${dim}_${tier}/` |
| sweep 启动器日志/PID | `~/AA/Qwen3.6-35B-A3B/results/stress_sweep_run_<TS>.log`、`stress_sweep.pid` |
| splash 日志/PID（AI 启动） | `~/AA/Qwen3.6-35B-A3B/results/splash_serve_<TS>.log`、`splash_serve.pid` |
| powermetrics | `~/AA/Qwen3.6-35B-A3B/powermetrics_qwen36_35b.txt` |
| 固定题目清单（只读输入） | `~/AA/results/stress_shards_fixed15/shard_01.jsonl` |
| 校准曲线（只读） | `~/AA/results/bandwidth_calibration_clean.json` |
| 27B 历史结果（只读对照） | `~/AA/Qwen3.8-27B/`、`~/AA/results/contention_*` |

本地已拉回的 27B 历史目录：`/Users/augustus/Desktop/LLMBenchmark/results/contention_qwen38_20261127_105102/`。

本地报告产物（`docs/`，由阶段 7 生成）：
- 评测报告：`docs/qwen36-35b-a3b-<TS>-stress-sweep_评测总结报告.html`、`docs/qwen36-35b-a3b-<TS>-stress-sweep_评测汇总.json`
- GPU 负载图：`docs/gpu_stat_<TS>_load.png`

## 11. 当前运行实例

以阶段 0 第一条的 `pgrep` 实际结果为准；无运行实例时本节留空。上轮会话启动的进程（若仍存活按阶段 6 停止）：

| 组件 | PID | 产物 |
|---|---|---|
| （待阶段 0 核对） | — | — |

powermetrics 由用户启动，写 `powermetrics_qwen36_35b.txt`，评测结束后不杀。
