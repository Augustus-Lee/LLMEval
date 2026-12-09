# 生图 / 生视频 资源占用竞争评测 · 操作 SOP

> 目的：让后续会话直接照本操作生图（Qwen-Image / mflux）与生视频（Wan2.2 / ComfyUI-GGUF）的资源竞争 sweep，不必重新推导命令与口径。
> 与文本线 `stress_sweep_15min/35b/...` 同源：13 档同题配对、单并发 batch=1，stressor 参数与语义完全一致，只把「Splash 服务 + API bench」换成生图/生视频 harness。
> 依据文档：《Mac mini M5 本地生成式大模型 Benchmark 实施方案.md》（v1.1）、《Qwen-Image与Wan2.2_生图生视频评测设计方案.md》。
> 最后整理：2026-12-08。状态会变化，涉及远端权重/环境/未提交脚本时先 R0 重新核实。

## 0. 硬性前提（每次先核对）

| 项 | 生图（Qwen-Image） | 生视频（Wan2.2） |
|---|---|---|
| 远端别名 | `macmini-m5-jiuwen`（评测机不固定，以用户点名/文档为准） | 同左 |
| 工作目录 | `~/AA` | `~/AA` |
| 推理框架 | mflux 0.24.0（MLX 原生） | ComfyUI + city96/ComfyUI-GGUF（torch MPS） |
| **产物目录** | `~/AA/Qwen-Image/results/…` | `~/AA/Wan2.2-T2V-A14B/results/…` |
| 模型权重 | `~/Models/Qwen-Image-8bit/`（8bit 质量基线） | `~/Models/Wan2.2-T2V-A14B-GGUF/`（Q4_K_M 为主）+ T5 + VAE |
| **sweep 用 Python** | `~/mflux-bench-venv/bin/python`（含 mflux + monitor/stressor 的 numpy/MLX） | `~/AA/.venv-314/bin/python`（项目 venv，numpy+MLX+HTTP/ws 客户端） |
| 服务/端口 | 本地进程（mflux Python API + CLI，无监听端口） | ComfyUI `http://127.0.0.1:8188`（独立 `~/comfyui-bench` 目录 + venv） |
| 固定清单 | `~/AA/results/t2i_fixed10/manifest.jsonl`（10 题，seed 内联） | `~/AA/results/t2v_fixed1/manifest.jsonl`（1 题） |
| 校准曲线 | `~/AA/results/bandwidth_calibration_clean.json`（机器级共享，只读） | 同左 |
| powermetrics 输出 | `~/AA/Qwen-Image/powermetrics_qwen_image.txt` | `~/AA/Wan2.2-T2V-A14B/powermetrics_wan22_t2v.txt` |
| 关键脚本 | `tools/stress_sweep_t2i.sh`、`tools/bench_t2i.py` | `tools/stress_sweep_t2v.sh`、`tools/bench_t2v.py`、`tools/snapshot_t2v_env.py` |
| workflow 模板 | —（mflux 无 workflow） | `tools/workflows/wan22_t2v_a14b_gguf_api.json`（**脚手架，待远端核对**）+ `tools/workflows/README.md` |

> 环境隔离底线：**绝不向文本基线 `~/mlx-bench-venv` 装 mflux/torch/diffusers/ComfyUI 依赖**；生图/生视频各自独立 venv，不与文本线互污染。

### 0.1 生成口径（同题配对锁定）

| 项 | 生图 | 生视频 |
|---|---|---|
| 量化 | 8bit（质量基线；4/6bit 只作性能摸底，分开报告） | Q4_K_M（Q8_0 视冒烟内存定） |
| 分辨率 | 1024×1024 | 480p |
| 步数 / 帧数 / 帧率 | 30 步 | 40 步 / 81 帧 / 16fps |
| 并发 / batch | 1 / 1 | 1 / 1 |
| 固定题数 | 10 题（GenEval 3 + DPG-Bench 3 + CVTG-2K 2 + ChineseWord 2） | 1 题（VBench `motion smoothness`） |
| 耗时量级（预估） | 2–6 分钟/张，完整 sweep 130 张 ≈ 6.5h | 20–60 分钟/条，完整 sweep 13 条 ≈ 4–13h |
| 内存量级 | 35–45GB（DiT ~20GB + TE bf16 ~14GB + VAE/激活） | 40–55GB |

> 视频叠 stressor 易 OOM/swap，**强烈建议先冒烟 4 档再全量**（见 §5）。

### 0.2 档位口径（共 13 档，两线一致）

| 顺序 | dim | tier | 语义 |
|---|---|---|---|
| 1 | baseline | 0 | 无任何 stressor 对照基线 |
| 2–5 | cpu | 20/40/60/80 | 整机 CPU used%（闭环 PID，`--reserve-cores 2`） |
| 6–9 | gpu | 20/40/60/80 | GPU duty%（带宽+算力混合内核，**不是利用率**） |
| 10–13 | bandwidth | 20/40/60/80 | 理论 273 GB/s 百分比（`--bandwidth-mode mixed`，校准曲线反推） |

## 1. 阶段 0：前置检查（只读 R0）

```bash
# 进程全景 / 端口 / 磁盘 / 内存 / swap
ssh macmini-m5-jiuwen 'pgrep -afil "splash|comfyui|mflux|resource_stressor|monitor_machine|bench_t2i|bench_t2v|stress_sweep|powermetrics"; lsof -nP -iTCP -sTCP:LISTEN | grep -E "8188|18080|18081|18082" || true'
ssh macmini-m5-jiuwen 'df -h /; vm_stat | head -6; sysctl vm.swapusage'

# 脚本 / 清单 / 校准就位
ssh macmini-m5-jiuwen 'ls -la ~/AA/tools/stress_sweep_t2i.sh ~/AA/tools/stress_sweep_t2v.sh ~/AA/tools/bench_t2i.py ~/AA/tools/bench_t2v.py ~/AA/results/bandwidth_calibration_clean.json ~/AA/results/t2i_fixed10/manifest.jsonl ~/AA/results/t2v_fixed1/manifest.jsonl 2>&1'

# 权重 / 环境就位（不存在则属待下载/待建，逐项 R2 批准）
ssh macmini-m5-jiuwen 'ls -ld ~/Models/Qwen-Image-8bit ~/Models/Wan2.2-T2V-A14B-GGUF ~/mflux-bench-venv ~/comfyui-bench 2>&1'
```

判据：
- 8188 端口空闲（无旧 ComfyUI 残留）；无旧 sweep/stressor/monitor/bench 进程。
- 生的两个清单存在且行数 10 / 1；缺则走 §2。
- 磁盘充足、swap 低水位、内存空闲（视频线尤其：叠 stressor 前确认 available 足够，否则先关无关应用）。

## 2. 阶段 1：固定清单验证 / 同步（R1/R2）

清单是共享只读输入，**先验证，缺了才同步**：

```bash
ssh macmini-m5-jiuwen 'wc -l ~/AA/results/t2i_fixed10/manifest.jsonl; wc -l ~/AA/results/t2v_fixed1/manifest.jsonl'  # 期望 10 / 1
```

仅当缺失时，从本地仓库同步（这两个清单已提交进 `origin/main`，`git pull` 即可，不覆盖远端已有文件）：

```bash
cd /Users/augustus/Desktop/LLMEval
wc -l results/t2i_fixed10/manifest.jsonl results/t2v_fixed1/manifest.jsonl  # 期望 10 / 1
ssh macmini-m5-jiuwen 'cd ~/AA && git fetch --quiet && git pull --ff-only origin main'
ssh macmini-m5-jiuwen 'wc -l ~/AA/results/t2i_fixed10/manifest.jsonl ~/AA/results/t2v_fixed1/manifest.jsonl'
```

## 3. 阶段 2：启动推理服务（R2，须批准）

### 3.1 生图（mflux）—— 无监听服务，batch 内直接调用

mflux 走 Python API，无独立服务进程、无端口。sweep 内 `bench_t2i.py` 逐张 `_import_mflux()` 加载并生成；冷加载耗时并入 `model_load_s` 统计。**无额外启动步骤**，但需先确认 mflux 环境可导入且权重路径正确：

```bash
ssh macmini-m5-jiuwen '~/mflux-bench-venv/bin/python -c "import mflux; print(mflux.__version__); import mlx.core; print(mlx.__version__)"'
ssh macmini-m5-jiuwen 'ls -l ~/Models/Qwen-Image-8bit/'
```

> 若 mflux 版本非 0.24.0 或 Qwen-Image 入口类名不一致，修改 [tools/bench_t2i.py](file:///Users/augustus/Desktop/LLMEval/tools/bench_t2i.py) 的 `_load` 适配层（当前为占位 + TODO，需本地静态核实后消掉）。

### 3.2 生视频（ComfyUI）—— 需手动起服务 + 校验 workflow 模板

ComfyUI 属 AI 不可代装的较重环境，已就绪则直接点服务；`bench_t2v.py --workflow` 的输入必须是
**API 格式** workflow（`Save (API Format)` 导出）。仓库已带脚手架模板
`tools/workflows/wan22_t2v_a14b_gguf_api.json`（节点 id / `class_type` / 权重文件名 / 枚举值**未在目标机验证**），
上线前必须先在目标机校验一次：

```bash
# 1) 启动 ComfyUI（独立目录 + venv，只绑 127.0.0.1）
ssh macmini-m5-jiuwen 'cd ~/comfyui-bench && nohup ~/comfyui-bench/venv/bin/python main.py --listen 127.0.0.1 --port 8188 > ~/comfyui-bench/comfy.log 2>&1 < /dev/null & echo $! > ~/comfyui-bench/comfy.pid'

# 2) 只校验 workflow 模板（不生成视频）：结构 / 占位符 / class_type / 输入类型 / 权重名与 --quant 一致性
ssh macmini-m5-jiuwen 'cd ~/AA && .venv-314/bin/python tools/bench_t2v.py \
  --manifest results/t2v_fixed1/manifest.jsonl --out /tmp/t2v_validate \
  --workflow tools/workflows/wan22_t2v_a14b_gguf_api.json --validate-workflow'
```

校验会逐项报 ERROR（未知 `class_type`、未知/缺失输入名、INT/FLOAT/STRING/BOOLEAN/枚举类型不符、
`.gguf` 文件名与 `--quant` 不一致）并打印该 loader 节点**实际可选的 .gguf 列表**（HINT 行）。
推荐做法：在 ComfyUI UI 里搭好一次正式 workflow → `Save (API Format)` → 把对应输入值替换成
`tools/workflows/README.md` 里的占位符 → 覆盖模板 → 重新校验（这样节点 id 与本机自定义节点 100% 对齐）。

> ⚠ 仍需人工确认的口径：`cfg_high/cfg_low`（默认 4.0/3.0）、`shift`（12.0）、`boundary`（0.875）、
> `sampler/scheduler`（uni_pc/simple）、**`negative_prompt`（默认空，sweep 会告警；建议显式导出官方负向提示词）**。
> 这些值会逐条写进记录，报告需与实际一致。

## 4. 阶段 3：启动 powermetrics（用户手动，AI 不代劳）

powermetrics 属提权命令，由**用户**手动启动并指定输出路径；AI 任何时候不启动、不停它：

```text
# 生图
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power -o ~/AA/Qwen-Image/powermetrics_qwen_image.txt
# 生视频
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power -o ~/AA/Wan2.2-T2V-A14B/powermetrics_wan22_t2v.txt
```

## 5. 阶段 4：启动资源竞争 sweep（R2，须批准）

### 5.1 生图完整 sweep

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Qwen-Image && TS=$(date +%Y%m%d_%H%M%S) && \
nohup bash tools/stress_sweep_t2i.sh > $MD/results/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/results/stress_sweep_t2i.pid; echo "sweep PID=$(cat $MD/results/stress_sweep_t2i.pid)"'
```

### 5.2 生视频完整 sweep

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Wan2.2-T2V-A14B && TS=$(date +%Y%m%d_%H%M%S) && \
NEGATIVE_PROMPT="<官方负向提示词>" SWEEP_MODE=full nohup bash tools/stress_sweep_t2v.sh > $MD/results/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/results/stress_sweep_t2v.pid; echo "sweep PID=$(cat $MD/results/stress_sweep_t2v.pid)"'

`stress_sweep_t2v.sh` 开头会做**前置检查**（venv/清单行数/workflow 存在、ComfyUI 可达、无残留
stressor/monitor/bench 进程、磁盘与 swap 水位、workflow 模板校验），任一硬错误直接 ABORT 不开跑；
随后写 `$OUT/env.json`（机器/系统/GPU 核数/git HEAD/ComfyUI 版本/权重清单/workflow+清单 sha256/口径参数）。
常用环境变量（都可覆盖）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `SWEEP_MODE` | `full` | `smoke` = baseline/cpu60/gpu60/bandwidth60 四档 |
| `WORKFLOW` | `tools/workflows/wan22_t2v_a14b_gguf_api.json` | API 格式模板 |
| `WARMUP` | `1` | 每档正式计时前的同参数预热条数（不进 workload，保证档位可比） |
| `RETRIES` | `0` | 单条失败重试次数（记 `retry_count`） |
| `NEGATIVE_PROMPT` | 空 | 建议显式传官方负向提示词；为空会告警 |
| `CFG_HIGH` / `CFG_LOW` / `SHIFT` / `BOUNDARY` | `4.0` / `3.0` / `12.0` / `0.875` | 采样口径，待与官方核对 |
| `SAMPLER` / `SCHEDULER` | `uni_pc` / `simple` | 采样器/调度器 |
| `MONITOR_DURATION` | `14400` | 单档监控时长上限（秒），需 ≥ 预热+正式两条耗时 |
| `COOLDOWN_S` | `60` | 档间冷却（温度/内存回落） |
| `STOP_ON_FAIL` | `0` | `1` = 某档失败即中止整轮 |
| `CLEAR_QUEUE` | `0` | `1` = 允许 bench 清空 ComfyUI 队列（仅限本次评测自己启动的实例） |
| `FREE_AFTER` | `0` | `1` = 每档跑完 `POST /free` |
| `HASH_WEIGHTS` | `0` | `1` = env.json 里对权重算 sha256（10GB 级，慢） |

每档产出：`<dim>_<tier>/{bench/,warmup/,monitor/,workload.jsonl,stressor_status.jsonl,sysmem_before.txt,sysmem_after.txt}`，
`run.log` 的 `[unit] ... end ... workload=n bench_rc=rc status=ok|FAILED` 行是成败判据。
```

### 5.3 关键档先行（冒烟，推荐先跑）

视频单条 20–60 分钟 + 内存 40–55GB，叠 stressor 易 OOM/swap。首次用冒烟模式跑 4 档确认内存/swap/耗时
（不再需要手改脚本末尾）：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && MD=$HOME/AA/Wan2.2-T2V-A14B && TS=$(date +%Y%m%d_%H%M%S) && \
SWEEP_MODE=smoke NEGATIVE_PROMPT="<官方负向提示词>" nohup bash tools/stress_sweep_t2v.sh > $MD/results/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/results/stress_sweep_t2v.pid'
```

注意：每档现在会先跑 `WARMUP=1` 条预热，所以单档墙钟 ≈ 2 条耗时；预热输出在 `<unit>/bench/warmup/`，不进 `workload.jsonl`。

判据：`run.log` 出现 `[unit] baseline 0 ... start` → 按 `cpu/gpu/bandwidth` 顺序推进；每档 `workload.jsonl` 行数 ≈ 清单题数（生图 10、生视频 1）；视频线持续盯 swap 是否异常增长。

## 6. 阶段 5：验证与进度监控（R0）

```bash
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Qwen-Image/results/stress_sweep_t2i_* | head -1); echo $OUT; ls "$OUT"; tail -3 "$OUT/run.log"'
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Wan2.2-T2V-A14B/results/stress_sweep_t2v_* | head -1); echo $OUT; ls "$OUT"; tail -3 "$OUT/run.log"'
# 每档 workload 行数（≈ 固定清单题数）
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/AA/Qwen-Image/results/stress_sweep_t2i_* | head -1); wc -l "$OUT"/*/workload.jsonl 2>/dev/null'
```

判据：`[unit] ${dim} ${tier} end ... workload=<题数> bench_rc=0`；失败记录显式写入 `workload.jsonl`（`error` 字段非空），不静默丢弃。

## 7. 阶段 6：停止与清理（R2，须确认）

**只用记录的 PID 逐个停，禁止按名称批量 kill。** 先停 sweep 父 bash，复查并补停孤儿子进程；ComfyUI 只停本次自己启动的实例；**powermetrics 任何时候都不动**：

```bash
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Qwen-Image/results/stress_sweep_t2i.pid) 2>/dev/null'
ssh macmini-m5-jiuwen 'kill $(cat ~/AA/Wan2.2-T2V-A14B/results/stress_sweep_t2v.pid) 2>/dev/null'
# 复查残留子进程（stressor/monitor/bench），按精确 PID 逐个补 kill
ssh macmini-m5-jiuwen 'pgrep -afil "resource_stressor|monitor_machine|bench_t2i|bench_t2v|stress_sweep"'
# 停本次自己启动的 ComfyUI（comfy.pid 存在时）
ssh macmini-m5-jiuwen 'kill $(cat ~/comfyui-bench/comfy.pid) 2>/dev/null'
```

## 8. 阶段 7：报告生成（R0/R1，本地可做）

把 sweep 根目录拉回本机（或不拉回、用远端 venv），用新增报告脚本生成 HTML：

```bash
cd /Users/augustus/Desktop/LLMEval
python3 tools/write_t2i_t2v_report.py \
  --root <拉回的 results/stress_sweep_t2i_<TS> 或 stress_sweep_t2v_<TS>> \
  --out-html docs/<模型>-<TS>-stress-sweep_评测总结报告.html \
  --out-metrics docs/<模型>-<TS>-stress-sweep_评测汇总.json \
  [--task t2i|t2v]   # 缺省 auto 从记录 task 字段推断
```

- 报告主度量 = 端到端耗时 + 加载耗时 + 吞吐（条/分钟）+ 每档资源监控 + stressor 达成值。
- 分段计时（生图 `text_encode_s / denoise_step_s / vae_decode_s`、生视频 `high_noise_s / low_noise_s / expert_switch_s / vae_decode_s`）首版为 null，字段补齐后由报告脚本自动展示，缺省不补 0。

## 9. 质量判分（并行线，判分器未就绪时先落盘）

资源竞争 sweep 的性能主度量由 §8 报告覆盖；**质量判分是独立流水线**，生成与评分解耦（先落盘生成物 + sha256，评分器升级后可重评）：

| 线 | 判分口径 | 当前状态 |
|---|---|---|
| 生图 GenEval/DPG 子集 | 官方检测器能跑就评分，否则 VLM + 人工兜底 | 判分脚本待补 |
| 生图文字渲染 CVTG/ChineseWord | OCR（PaddleOCR/EasyOCR）字符/词命中率 | 判分脚本待补 |
| 生视频 VBench 子集 | 官方辅助模型 DINO/RAFT/AMT/MUSIQ/LAION-aesthetic 分维度出分 | 判分脚本待补，辅助模型需额外下载（R2） |
| 兜底 | VLM 裁判 = mlx-vlm + Qwen3.8-27B（1–5 分 rubric），**只作辅助不替代人工** | 沿用文本线 |

> 注意事项：一致性维度必须与 `dynamic degree` 联看，防「画面几乎不动刷高一致性分」；VBench 子集分数注明「子集、非全量榜单」，不与论文分数直接对比；判分器版本 + vault/协议全记录。

## 10. 关键注意点

1. **环境隔离**：绝不向 `~/mlx-bench-venv` 装生图/生视频依赖；三条线（文本/生图/生视频）互不污染。
2. **GPU 归属进程名**：mflux 是 python 进程、ComfyUI 是 python/ComfyUI 主进程，监控与 GPU 采样别匹配错进程名（ollama/llama-server 教训）。
3. **GPU duty 不是利用率**：`gpu_usage_percent / residency / power` 只作旁证，不作档位轴。
4. **baseline 档语义**：`run_dim baseline 0` 无 stressor，是正常表现对照；其余 12 档才有 stressor。
5. **质量结论口径**：本机性能数据 ≠ 官方质量分数，二者分报告呈现；4/6bit 与 8bit 质量基线分开，不进同一总分。
6. **量化口径**：生视频质量基调价 Q4_K_M，Q8_0 只在冒烟确认内存可行后启用；Lightning 4 步 LoRA 只进性能对照，不进质量基线。
7. **固定清单 / 校准曲线只读**：`t2i_fixed10`、`t2v_fixed1`、`bandwidth_calibration_clean.json` 是共享输入，勿覆盖。
8. **同题配对**：跨 13 档必须同 prompt_id + seed + 分辨率 + 步数/帧数；ComfyUI workflow JSON 与 mflux 参数全量存档进 results。
9. **本轮已补（生视频）**：①`--workflow` 已接入 sweep，并带脚手架模板 + `--validate-workflow` 校验；
②每档同参数预热（`--warmup`），正式记录为热态耗时，冷加载体现在 `warmup_e2e_s`/`cold_minus_warm_s`；
③档前检查 ComfyUI 队列（非空默认拒绝，`--clear-queue` 才清空）；④采样口径参数化并逐条记录
（cfg/shift/boundary/sampler/scheduler/negative_prompt/split_step/batch_size）；⑤prompt 按节点替换（不再整份
文本替换）、输出只取视频扩展名；⑥轮询期间检查队列与存活，任务消失即快败（不再白等 2h）；⑦monitor 时长、
档间冷却、档前后 sysmem 快照、`env.json` 环境快照、unit 成败判定。
10. **仍待补（P1/P3）**：①每档 n=1 无方差，缺末尾 baseline 复测（需报告脚本支持 unit 后缀，否则会写进同一目录）；
②跨档 `output_sha256` 一致性校验（判断竞争是否影响画面，决定质量判分范围）；③OCR/VLM/VBench 判分脚本未实现；
④ComfyUI 进程级峰值 RSS、swap/thermal 峰值、GPU 采样器（`gpu_stat_sampler.sh`）未接入 t2v sweep；
⑤报告脚本未做档位完整性校验/失败标红/峰值列；⑥bench_t2i mflux 入口适配仍为占位；⑦模板的 `class_type`、
权重文件名与官方采样口径（cfg/shift/boundary/negative_prompt）**必须远端核对后才能正式跑**。

## 11. 结果落点

| 数据 | 生图路径 | 生视频路径 |
|---|---|---|
| sweep 结果 | `~/AA/Qwen-Image/results/stress_sweep_t2i_<TS>/` | `~/AA/Wan2.2-T2V-A14B/results/stress_sweep_t2v_<TS>/` |
| 每档子目录 | `…/${dim}_${tier}/`（`bench/` + `monitor/` + `stressor_status.jsonl` + `workload.jsonl`） | 同左 |
| 启动器日志/PID | `~/AA/Qwen-Image/results/stress_sweep_run_<TS>.log` | `~/AA/Wan2.2-T2V-A14B/results/stress_sweep_run_<TS>.log` |
| 固定清单（只读） | `~/AA/results/t2i_fixed10/manifest.jsonl` | `~/AA/results/t2v_fixed1/manifest.jsonl` |
| 校准曲线（只读） | `~/AA/results/bandwidth_calibration_clean.json` | 同左 |

本地报告产物（`docs/`，由 §8 生成）：
- 生图：`docs/Qwen-Image-<TS>-stress-sweep_评测总结报告.html` + 同名 `.json`
- 生视频：`docs/Wan2.2-T2V-A14B-<TS>-stress-sweep_评测总结报告.html` + 同名 `.json`

## 12. 当前运行实例

以阶段 0 第一条 `pgrep` 实际结果为准；无运行实例时本节留空。

| 组件 | PID | 产物 |
|---|---|---|
| （待阶段 0 核对） | — | — |