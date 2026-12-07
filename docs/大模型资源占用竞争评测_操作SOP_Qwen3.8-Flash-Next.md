# 资源占用竞争评测 · 操作 SOP（Qwen3.8-Flash-Next）

> 目的：让后续会话直接照本操作，不用重新推导命令和口径。
> 本文件由《大模型资源占用竞争评测_操作SOP_Qwen3.6-35B-A3B.md》派生，仅切换模型为 **Qwen3.8-Flash-Next（qwen4exp：125B 核心/6B 激活 + 51B n-gram 表 + 4B MTP）**；
> 评测口径（13 档共用同一份 15 题 / 并发 1 / 输出上限 10K）与 stressor 参数与 27B/35B 轮完全一致，三轮结果可直接对比。
> 引擎仍用 **Splash 1.5.0**，但走 Flash-Next 专属的 **SSD offload** 参数（PLE / expert / sparse-KV 按需读盘）。
> 最后整理：2026-12-04（本文件为 Qwen3.8-Flash-Next 派生版；模型资产已于 2026-12-04 下载并 sha256 校验）。

## 0. 硬性前提（每次先核对）

| 项 | 值 |
|---|---|
| 远端别名 | `macmini-m5-jiuwen`（务必用别名，别裸 IP） |
| 工作目录 | `~/AA`（脚本、venv、校准曲线所在） |
| **模型产物目录** | `~/AA/Qwen3.8-Flash-Next`（**本模型所有结果、日志、powermetrics 统一写这里**） |
| Python | `~/AA/.venv-314/bin/python`（含 openai/loguru/datasets/mlx/numpy） |
| 关键脚本 | `tools/stress_sweep_qwen38_flash_next.sh`（Flash-Next 专用版）、`tools/resource_stressor.py`、`tools/bench_accuracy_concurrency.py`、`tools/monitor_machine.py` |
| 固定题目清单（远端） | `~/AA/results/stress_shards_fixed15/shard_01.jsonl`（15 题，共享输入资产，只读） |
| 校准曲线 | `~/AA/results/bandwidth_calibration_clean.json`（机器级共享资产，不随模型目录走） |
| powermetrics 输出 | `~/AA/Qwen3.8-Flash-Next/powermetrics_qwen38_flashnext.txt`（用户手动启动时 `-o` 指定该路径） |
| splash | `/opt/homebrew/bin/splash`，版本 1.5.0，端口 **18082**（27B=18080，35B=18081，互不冲突） |

### 0.1 模型资产（Flash-Next 专属，已下载并校验）

| 项 | 值 |
|---|---|
| 服务注册名 | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`（splash `--model` 与 bench `--api-model` 必须一致，否则按模型名路由 404） |
| 主模型目录 | `/Users/jiuwen/Models/qwen38-flash-next-gsq-rco`（GSQ-RCO `Q2_0` 分片 GGUF） |
| ┣ Shard 1（常驻 transformer 权重） | `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf`，37,623,740,192 B，sha256 `69820c02…b720` |
| ┣ Shard 2（51B n-gram 表，留在 SSD） | `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf`，28,800,138,432 B，sha256 `316b46f3…e113` |
| 草稿模型（DFlash2 投机解码） | `/Users/jiuwen/Models/qwen38-flash-next-gsq-rco/draft`（`config.json` + `model.safetensors` 1,206,140,008 B，sha256 `d6723f2a…86f`） |
| mmproj | 未下完/不参与：文本评测 `--language-only` 不需要视觉投影 |
| bench 引擎 | 无 18082 预设，用 `--engine custom` + 显式 `--api-model / --target-model / --port`（脚本已写好） |

> 2026-12-04 冒烟实测基线（供预期参考，非承诺值）：冷加载约 2 分 57 秒；`wired ≈ 26 GiB`；6 题×2 mode 冒烟 acc 83.3%（10/12）、decode ≈ 72 tok/s、TTFT ≈ 0.43s、swap 稳定 866 MB。

### 0.5 题目口径（13 档共用固定 15 题）

所有档位固定使用 `shard_01.jsonl` 的 15 题，做同题配对比较。该清单覆盖 6 个数据集（与 27B/35B 轮一致）：

| dataset_id | 题数 |
|---|---:|
| gpqa | 3 |
| mmlupro | 3 |
| math500 | 3 |
| arcc | 2 |
| gsm8k | 2 |
| mmlu | 2 |
| **合计** | **15** |

固定清单是机器级共享输入，只读；旧的 `stress_shards/` 同样只读，不覆盖。

### 0.6 档位口径（共 13 档）

`stress_sweep_qwen38_flash_next.sh` 每档使用同一份固定清单、逐档自管理：

| 顺序 | dim | tier | shard | 语义 |
|---|---|---|---|---|
| 1 | baseline | 0 | shard_01_fixed | 无任何 stressor，正常表现对照基线 |
| 2~5 | cpu | 20/40/60/80 | shard_01_fixed | 整机 CPU used%（闭环 PID） |
| 6~9 | gpu | 20/40/60/80 | shard_01_fixed | GPU duty%（带宽+算力双内核混合，**不是利用率**） |
| 10~13 | bandwidth | 20/40/60/80 | shard_01_fixed | 理论 273 GB/s 的百分比（校准曲线反推 worker） |

### 0.7 产物目录约定

Qwen3.8-Flash-Next 相关产物统一归档到 `~/AA/Qwen3.8-Flash-Next/`：

| 内容 | 路径（jiuwen） |
|---|---|
| sweep 结果 | `~/AA/Qwen3.8-Flash-Next/results/stress_sweep_<TS>/` |
| 每档子目录 | `stress_sweep_<TS>/${dim}_${tier}/`（内含 `monitor/`、`bench/`、`stressor_status.jsonl` 等） |
| sweep 启动器日志/PID | `~/AA/Qwen3.8-Flash-Next/results/stress_sweep_run_<TS>.log`、`stress_sweep.pid` |
| splash 日志/PID（AI 启动时） | `~/AA/Qwen3.8-Flash-Next/results/splash_serve_<TS>.log`、`splash_serve.pid` |
| powermetrics 输出 | `~/AA/Qwen3.8-Flash-Next/powermetrics_qwen38_flashnext.txt` |

- 27B 与 35B 历史结果仍分别在 `~/AA/Qwen3.8-27B/`、`~/AA/Qwen3.6-35B-A3B/`，只读引用，不迁移、不清理、不混写。
- 再换其他模型评测时，同样建同级新目录，不混写进别的模型目录。

### 0.8 代码与脚本版本检查

```bash
# 远端代码是否落后 origin/main（fetch 只读；确认落后才 pull，工作区有改动时先看 status）
ssh macmini-m5-jiuwen 'cd ~/AA && git fetch --quiet; git log --oneline HEAD..@{u}; git status --short --branch | head -5'

# Flash-Next 专用 sweep 脚本必须在远端（grep 出标识）
ssh macmini-m5-jiuwen 'grep -nE "Qwen3.8-Flash-Next|ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0|stress_shards_fixed15|run_dim baseline" ~/AA/tools/stress_sweep_qwen38_flash_next.sh | head -20'
```

grep 无 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0` / `run_dim baseline` 输出 = 远端缺 Flash-Next 专用脚本，需经用户批准后用本地 `tools/stress_sweep_qwen38_flash_next.sh` 同步（覆盖远端已有文件须逐次批准；远端不存在则属 R1 新建）。

## 1. 阶段 0：前置检查（只读，R0）

```bash
# 1. 进程全景：splash(18080/18081/18082) / powermetrics / stressor / monitor / 旧 bench / sweep
ssh macmini-m5-jiuwen 'pgrep -afil "serve-native|splash|powermetrics|resource_stressor|monitor_machine|bench_accuracy_concurrency|stress_sweep"'

# 2. 脚本、固定题目清单、校准就位
ssh macmini-m5-jiuwen 'ls -la ~/AA/tools/stress_sweep_qwen38_flash_next.sh ~/AA/tools/resource_stressor.py ~/AA/tools/bench_accuracy_concurrency.py ~/AA/results/bandwidth_calibration_clean.json ~/AA/results/stress_shards_fixed15/shard_01.jsonl'

# 3. 模型资产与产物目录就位（不存在则新建，R1）
ssh macmini-m5-jiuwen 'mkdir -p ~/AA/Qwen3.8-Flash-Next/results; ls -ld ~/AA/Qwen3.8-Flash-Next; ls -l ~/Models/qwen38-flash-next-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-*-of-00002.gguf ~/Models/qwen38-flash-next-gsq-rco/draft/model.safetensors'

# 4. 内存水位（SSD offload 后模型常驻约 22-26 GiB；确认 free/swap 健康）
ssh macmini-m5-jiuwen 'vm_stat | head -5; sysctl vm.swapusage; top -l 1 -s 0 -n 0 2>/dev/null | grep -i "CPU usage"'
```

判据：
- 固定清单存在且 15 行；缺清单先走阶段 1。
- Flash-Next 专用脚本存在且 grep 出标识；缺则按 0.8 同步。
- 两个主模型分片 + 草稿 `model.safetensors` 存在且大小与 0.1 一致。
- 18082 端口空闲（阶段 0 第 1 条无 18082 splash 进程）。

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

端口 **18082**；只绑 127.0.0.1。**Flash-Next 必须带 SSD offload 三件套**（`--ple-memory` / `--expert-memory` / `--sparse-kv-memory`），否则 28.8GB n-gram 表 + 大量专家会全部进内存，64GB 无法稳定承载：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Qwen3.8-Flash-Next && TS=$(date +%Y%m%d_%H%M%S) && nohup /opt/homebrew/bin/splash serve \
  --model "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0" \
  --model-dir /Users/jiuwen/Models/qwen38-flash-next-gsq-rco \
  --draft-model /Users/jiuwen/Models/qwen38-flash-next-gsq-rco/draft \
  --language-only \
  --offline \
  --host 127.0.0.1 \
  --port 18082 \
  --max-context 32K \
  --max-memory 48G \
  --ple-memory 2G \
  --expert-memory 16G \
  --sparse-kv-memory 1200M \
  --kv-format int8 \
  --state-format bf16 \
  --verify-rows auto \
  --queue-size 1 \
  --request-timeout 30m \
  --idle-release 10m \
  > $MD/results/splash_serve_$TS.log 2>&1 < /dev/null & echo $! > $MD/results/splash_serve.pid; echo "splash PID=$(cat $MD/results/splash_serve.pid)"'
```

- `--model` 注册名必须与 sweep 脚本内 `API_MODEL="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0"` 一致。
- `--verify-rows auto`：MoE 目标由 Splash 按 verify budget 选择行；**不要改 `all`**（贪心/带 seed 输出可能逐次不同）。
- `--queue-size 1`：本轮 sweep 固定并发 1；64GB 内存偏紧，不放大队列。
- 冷加载预期：权重元数据秒级、Metal 内核/KV 准备约 2-5 分钟；留意日志出现 `per_layer_token_embd.weight streams from its file`（n-gram 表留在 SSD）与 `Routed experts stream`（专家按需读 SSD）。

等就绪（轮询 /ready，最长 600s，同时盯进程是否死亡）：

```bash
ssh macmini-m5-jiuwen 'MD=$HOME/AA/Qwen3.8-Flash-Next; for i in $(seq 1 60); do if curl -fsS -m 3 http://127.0.0.1:18082/ready >/dev/null 2>&1; then echo "READY after ~$((i*10))s"; curl -fsS http://127.0.0.1:18082/ready; break; fi; if ! kill -0 $(cat $MD/results/splash_serve.pid) 2>/dev/null; then echo "SPLASH PROCESS DIED"; tail -30 $MD/results/splash_serve_*.log; exit 1; fi; sleep 10; done'
```

判据：`{"status":"ready"}`，且日志含 `text only` 与 `context 32K`。

## 4. 阶段 3：启动 powermetrics（用户手动，AI 不代劳）

powermetrics 属提权命令，由**用户**手动启动并指定输出路径；AI 任何时候不启动、不停它：

```text
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power -o ~/AA/Qwen3.8-Flash-Next/powermetrics_qwen38_flashnext.txt
```

脚本里 monitor 已按 `--follow-powermetrics --powermetrics-file ~/AA/Qwen3.8-Flash-Next/powermetrics_qwen38_flashnext.txt` 写好，别改回 35B 的 `powermetrics_qwen36_35b.txt`。

## 5. 阶段 4：启动资源竞争 sweep（R2，须批准）

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Qwen3.8-Flash-Next && TS=$(date +%Y%m%d_%H%M%S) && \
nohup bash tools/stress_sweep_qwen38_flash_next.sh > $MD/results/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/results/stress_sweep.pid; echo "sweep PID=$(cat $MD/results/stress_sweep.pid)"'
```

- 脚本自管理：每档起 stressor → 起该档 monitor → 前台 bench 跑固定 15 题 → 停 stressor/monitor → 切下一档，全程串行。
- Splash 使用请求级唯一 `cache_salt`：脚本传入 `--cache-salt-prefix <run_id>`，bench 为每个请求生成唯一后缀，避免同题跨档命中 prefix cache。
- bench 参数已固化：`--engine custom --api-model "ISTA-DASLab/...:Q2_0" --target-model "Qwen3.8-Flash-Next" --port 18082 --weight-format gguf --draft-model DFlash2 --kv-format int8 --state-format bf16 --quantization Q2_0 --concurrency 1 --mode stream --max-output-tokens 10000`。
- **耗时预期**：qwen4exp 默认 reasoning effort=xhigh，completion 会含大量 reasoning tokens，13 档全跑完耗时可能显著高于 35B 轮；后台运行即可。

验证（~10s 后）：

```bash
ssh macmini-m5-jiuwen 'kill -0 $(cat ~/AA/Qwen3.8-Flash-Next/results/stress_sweep.pid) && echo alive; ls -dt ~/AA/Qwen3.8-Flash-Next/results/stress_sweep_* | head -1 | xargs -I{} sh -c "echo {}; tail -3 {}/run.log"'
```

判据：最新 `stress_sweep_<TS>/run.log` 出现 `[unit] baseline 0 ... start`，随后按 `[unit] cpu 20 / 40 / ...` 顺序推进；`baseline_0/` 子目录先生成（无 stressor，正常表现）。

## 6. 阶段 5：验证与进度监控（R0）

```bash
# 进度：run.log 最新几行 + 已生成档位目录
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Qwen3.8-Flash-Next/results/stress_sweep_* | head -1); echo $OUT; ls "$OUT"; tail -5 "$OUT/run.log"'

# 每档 workload 行数（bench 逐请求计数，应 ≈ 固定清单题数）
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Qwen3.8-Flash-Next/results/stress_sweep_* | head -1); wc -l "$OUT"/*/workload.jsonl 2>/dev/null'
```

判据：`[unit] ${dim} ${tier} end ... bench_rc=0 workload=<固定清单题数>`，每档（含 baseline）workload≈15。

## 7. 阶段 6：停止与清理（R2，须确认）

**只用记录的 PID 逐个停，禁止按名称批量 kill。** stop 顺序：先停 sweep，再停 AI 启动的 splash（只停 18082 那个 Flash-Next 实例）；**powermetrics 任何时候都不动**；27B（18080）/35B（18081）的 splash 若在跑也不动。

```bash
# 1. 停 sweep（父 bash 进程；随后复查其子进程 stressor/monitor/bench）
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Qwen3.8-Flash-Next/results/stress_sweep.pid) 2>/dev/null'

# 2. 复查并补停孤儿子进程（如仍在跑，按显示的精确 PID 逐个 kill）
ssh macmini-m5-jiuwen 'pgrep -afil "stress_sweep_qwen38_flash_next|resource_stressor|monitor_machine|bench_accuracy_concurrency"'

# 3. 停 AI 启动的 splash（仅 Flash-Next 目录下 splash_serve.pid 存在时；用户手动启动的不动）
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Qwen3.8-Flash-Next/results/splash_serve.pid) 2>/dev/null'
```

注意：sweep 是进程树（bash → 每档 stressor/monitor/bench），kill 父 bash 后需按第 2 条复查残留，仍存活则按精确 PID 逐个补 kill，不得按名称批量杀。Splash 的 SSD 缓存临时文件由引擎自己管理（默认 `/var/folders/.../T/`），不手动删除。

## 8. 阶段 7：报告生成与 GPU 辅助监控（R0/R1）

sweep 跑完后生成报告与 GPU 负载图；可在本地执行（结果先拉回本地，或用远端 venv）。

### 7.1 生成评测报告（write_sweep_report.py）

```bash
cd /Users/augustus/Desktop/LLMBenchmark
python3 tools/write_sweep_report.py \
  --root results/<run_id>/stress_sweep_<TS> \
  --out-html docs/qwen38-flash-next-<TS>-stress-sweep_评测总结报告.html \
  --out-metrics docs/qwen38-flash-next-<TS>-stress-sweep_评测汇总.json \
  [--baseline-monitor results/<run_id>/monitor/metrics.jsonl]
```

- `--root`：sweep 根目录（含 `baseline_0/`、`cpu_20/` … 各档子目录与 `run.log`），先从远端拉回。
- 报告自动识别 baseline 档、按 prefill 口径修正 prefill_tps，并绘制 decode 有效带宽利用率。

### 7.2 GPU 负载图（gpu_stat_sampler.sh + plot_gpu_stat_tsv.py）

评测期间另起会话持续采样 GPU 利用率（`gpu_stat_sampler.sh` 优先 `x gpu stat`，未装 x-cmd 时回退 ioreg 同源；不覆盖已存在输出）：

```bash
cd /Users/augustus/Desktop/LLMBenchmark
bash tools/gpu_stat_sampler.sh --out results/<run_id>/gpu_stat_<TS>.tsv
# 评测结束后：
python3 tools/plot_gpu_stat_tsv.py --in results/<run_id>/gpu_stat_<TS>.tsv --out docs/gpu_stat_<TS>_load.png
```

保护：powermetrics 进程仍在运行则拒绝执行；只做头部截断，不移动/重命名/删除文件。

## 9. 关键注意点（Flash-Next 实测与派生差异）

1. **端口与注册名**：Flash-Next splash 固定 **18082**；`--model` 注册名与 bench `--api-model` 必须同为 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`；本模型无 splash preset，脚本用 `--engine custom` 显式传参，别误用 `splash-qwen38`（那是 27B）。
2. **SSD offload 三件套必须带**：`--ple-memory 2G`（n-gram 表只缓存 2GB，其余 28.8GB 留在 SSD）、`--expert-memory 16G`（专家只常驻约 49%，其余按 token 路由读 SSD）、`--sparse-kv-memory 1200M`（稀疏 KV 块缓存）；去掉任一都可能把 64GB 打满进 swap。
3. **CPU/Gpu/bandwidth stressor 语义与 27B/35B 完全一致**：CPU 是整机 total 闭环（模型自身 >20% 时退 worker 属预期）；GPU 档是 duty 时间片门控近似，平均吞吐/TTFT 单调趋势可信，p99 尾延迟会失真。
4. **GPU duty 不是利用率**：`effective_utilization/residency/power` 只作旁证，不作档位轴。
5. **powermetrics 路径**：统一写 `~/AA/Qwen3.8-Flash-Next/powermetrics_qwen38_flashnext.txt`，别改回 27B / 35B 的旧路径。
6. **baseline 档语义**：`run_dim baseline 0` 无任何 stressor，是正常表现对照；其余 12 档才有 stressor。
7. **历史结果不迁移**：`~/AA/Qwen3.8-27B/`、`~/AA/Qwen3.6-35B-A3B/` 只读引用，Flash-Next 产物绝不混写。
8. **固定清单只读**：`~/AA/results/stress_shards_fixed15/shard_01.jsonl` 是共享输入，切勿覆盖。
9. **prefill 口径**：`prefill_tokens = prompt_tokens − cache_hit_tokens`，`prefill_tps = prefill_tokens / prefill_s`；不要把 prefill_tps 当 `prompt_tokens / prefill_s`。
10. **输出上限统一 10K**：与 27B/35B 当前脚本一致 `--max-output-tokens 10000`，三轮才同口径。
11. **reasoning 默认 xhigh**：qwen4exp 模板默认会输出大量 reasoning tokens；`finish_reason` 若大量为 `length`，说明推理被 10K 截断，需要在正式口径决策是否提高上限，不在 sweep 内私自改。
12. **`--verify-rows auto`**：MoE 目标默认，贪心/带 seed 输出可能逐次不同；不要改 `all`，也不要据此判定“不稳定”就跑重复实验。
13. **内存预期**：SSD offload 后模型常驻约 22–26 GiB（实际观察 wired ≈ 26 GiB，available ≈ 24.6 GiB，swap 不随冒烟增长）；若启动前机器已高占用，先关无关应用（LM Studio / NVIDIA PAIR / Colima 等，需用户确认）。
14. **三模型服务端口独立，sweep 不并行**：18080（27B）/18081（35B）/18082（Flash-Next）可并存，但同一时间只跑一个模型的 sweep，否则资源竞争互相污染。

## 10. 结果落点

| 数据 | 路径（jiuwen） |
|---|---|
| sweep 结果 | `~/AA/Qwen3.8-Flash-Next/results/stress_sweep_<TS>/` |
| 每档子目录（monitor/bench/stressor 状态） | `stress_sweep_<TS>/${dim}_${tier}/` |
| sweep 启动器日志/PID | `~/AA/Qwen3.8-Flash-Next/results/stress_sweep_run_<TS>.log`、`stress_sweep.pid` |
| splash 日志/PID（AI 启动） | `~/AA/Qwen3.8-Flash-Next/results/splash_serve_<TS>.log`、`splash_serve.pid` |
| powermetrics | `~/AA/Qwen3.8-Flash-Next/powermetrics_qwen38_flashnext.txt` |
| 固定题目清单（只读输入） | `~/AA/results/stress_shards_fixed15/shard_01.jsonl` |
| 校准曲线（只读） | `~/AA/results/bandwidth_calibration_clean.json` |
| 27B / 35B 历史结果（只读对照） | `~/AA/Qwen3.8-27B/`、`~/AA/Qwen3.6-35B-A3B/` |

本地报告产物（`docs/`，由阶段 7 生成）：
- 评测报告：`docs/qwen38-flash-next-<TS>-stress-sweep_评测总结报告.html`、`docs/qwen38-flash-next-<TS>-stress-sweep_评测汇总.json`
- GPU 负载图：`docs/gpu_stat_<TS>_load.png`

## 11. 当前运行实例

以阶段 0 第一条的 `pgrep` 实际结果为准；无运行实例时本节留空。上轮会话启动的进程（若仍存活按阶段 6 停止）：

| 组件 | PID | 产物 |
|---|---|---|
| （待阶段 0 核对） | — | — |

powermetrics 由用户启动，写 `powermetrics_qwen38_flashnext.txt`，评测结束后不杀。
