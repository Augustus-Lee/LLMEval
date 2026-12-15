# 生图 / 生视频 资源占用竞争评测 · 操作 SOP

> 目的：让后续会话直接照本操作生图（Qwen-Image / mflux）与生视频（Wan2.2 / ComfyUI-GGUF）的资源竞争 sweep，不必重新推导命令与口径。
> 与文本线 `stress_sweep_15min/35b/...` 同源：13 档同题配对、单并发 batch=1，stressor 参数与语义完全一致，只把「Splash 服务 + API bench」换成生图/生视频 harness。
> 依据文档：《Mac mini M5 本地生成式大模型 Benchmark 实施方案.md》（v1.1）、《Qwen-Image与Wan2.2_生图生视频评测设计方案.md》。
> 最后整理：2026-12-09（新增 ComfyUI 环境 / 自定义节点 / 权重下载记录，见 §13）。状态会变化，涉及远端权重/环境/未提交脚本时先 R0 重新核实。

## 0. 硬性前提（每次先核对）

| 项 | 生图（Qwen-Image） | 生视频（Wan2.2） |
|---|---|---|
| 远端别名 | `macmini-m5-jiuwen`（评测机不固定，以用户点名/文档为准） | 同左 |
| 工作目录（`REPO`） | `~/LLMEval`（jiuwen 当前仓库；脚本从自身位置推导，可用 `REPO=` 覆盖） | 同左 |
| 推理框架 | mflux 0.24.0（MLX 原生）——**未安装** | **已装**：ComfyUI `f45d1ff5` + ComfyUI-GGUF `6ea2651e` + VideoHelperSuite `775ae69`（`~/comfyui-bench`，Python 3.14.8 + torch 2.15.0，MPS 可用） |
| **产物目录**（`ARTIFACT_ROOT`） | `<REPO>/results/Qwen-Image/…` | `<REPO>/results/Wan2.2-T2V-A14B/…` |
| 模型权重 | `~/Models/Qwen-Image-8bit/`（8bit 质量基线）——**未下载** | `~/Models/Wan2.2-T2V-A14B-GGUF/{HighNoise,LowNoise,text_encoders,vae}/`：Q4_K_M 双专家 + `umt5_xxl_fp8` + `wan_2.1_vae`（**下载中**，revision / sha256 见 §13） |
| **sweep 用 Python**（`PY`） | `~/mflux-bench-venv/bin/python`（mflux + numpy/MLX） | 自动探测：`<REPO>/.venv-314` → `~/AA/.venv-314` → `python3`；preflight 校验 numpy+mlx 可导入 |
| 服务/端口 | 本地进程（mflux Python API + CLI，无监听端口） | ComfyUI `http://127.0.0.1:8188`（`~/comfyui-bench`；启动约 20s；**当前未启动**，验证后已停） |
| 固定清单（`MANIFEST`） | `<REPO>/results/t2i_fixed10_v2.jsonl`（10 题，seed 内联） | `<REPO>/results/t2v_fixed1_v2.jsonl`（1 题） |
| 校准曲线（`CALIBRATION_FILE`） | 默认 `<REPO>/results/bandwidth_calibration_clean.json`；jiuwen 上实际只在 `~/AA/results/…` → 用**绝对路径只读引用**，勿复制覆盖 | 同左 |
| powermetrics 输出（`PM_FILE`） | `<ARTIFACT_ROOT>/powermetrics_qwen_image.txt` | `<ARTIFACT_ROOT>/powermetrics_wan22_t2v.txt` |
| 关键脚本 | `tools/stress_sweep_t2i.sh`、`tools/bench_t2i.py` | `tools/stress_sweep_t2v.sh`、`tools/bench_t2v.py`、`tools/snapshot_t2v_env.py` |
| workflow 模板 | —（mflux 无 workflow） | `tools/workflows/wan22_t2v_a14b_gguf_api.json`（**脚手架，待远端核对**）+ `tools/workflows/README.md` |
| 模型目录映射 | — | `~/comfyui-bench/extra_model_paths.yaml` **只读引用** `~/Models/Wan2.2-T2V-A14B-GGUF`（不复制 26GB）；loader 路径键需与 `unet` / `clip` / `vae` 对齐 |
| ffmpeg | — | 系统无 ffmpeg；`imageio-ffmpeg` 自带 `ffmpeg-macos-aarch64-v9.0`，**无需 brew 装 ffmpeg** |
| 网络约束 | 本机无外网 → 下载只能在远端做 | HF 直连不稳；hf-mirror 会降速；**ModelScope 最稳且 sha256 与 HF 一致**；GitHub 直连不可达（走 `gh-proxy.com` / `codeload.github.com`）；pip 全局为清华镜像（滞后最新包，缺包时单包走真 PyPI） |

> 环境隔离底线：**绝不向文本基线 `~/mlx-bench-venv` 装 mflux/torch/diffusers/ComfyUI 依赖**；生图/生视频各自独立 venv，不与文本线互污染。

### 0.1 生成口径（同题配对锁定）

| 项 | 生图 | 生视频 |
|---|---|---|
| 量化 | 8bit（质量基线；4/6bit 只作性能摸底，分开报告） | Q4_K_M（Q8_0 视冒烟内存定） |
| 分辨率 | 1024×1024 | 480p |
| 步数 / 帧数 / 帧率 | 30 步 | **20 步 / 33 帧 / 16fps ≈ 2.06s**（帧数须 4n+1；81 帧已证不可行，见 §13.4；官方 `sample_steps=40`，20 步为加速口径） |
| 并发 / batch | 1 / 1 | 1 / 1 |
| 固定题数 | 10 题（官方：GenEval 4 + DPG-Bench 3 + CVTG-2K 3；ChineseWord 自建，默认丢弃） | 1 题（官方 VBench `human_action`）；质量线 5 题 `t2v_fixed5_v2` |
| 耗时量级（预估） | 2–6 分钟/张，完整 sweep 130 张 ≈ 6.5h | **≈40 分钟/条（外推，12-14 实测 ≈118–122 s/步）**，13 档 × 1 条 + 预热条 1 条 ≈ 9h |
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
ssh macmini-m5-jiuwen 'ls -la ~/LLMEval/tools/stress_sweep_t2i.sh ~/LLMEval/tools/stress_sweep_t2v.sh ~/LLMEval/tools/bench_t2i.py ~/LLMEval/tools/bench_t2v.py ~/LLMEval/tools/snapshot_t2v_env.py ~/LLMEval/tools/workflows/ ~/LLMEval/results/t2i_fixed10_v2.jsonl ~/LLMEval/results/t2v_fixed1_v2.jsonl 2>&1'
# 带宽校准曲线是机器级共享资产，可能只存在于旧仓库（只读引用，不要复制覆盖）
ssh macmini-m5-jiuwen 'ls -l ~/LLMEval/results/bandwidth_calibration_clean.json ~/AA/results/bandwidth_calibration_clean.json 2>&1'

# 权重 / 环境就位（不存在则属待下载/待建，逐项 R2 批准）
ssh macmini-m5-jiuwen 'ls -ld ~/Models/Qwen-Image-8bit ~/Models/Wan2.2-T2V-A14B-GGUF ~/mflux-bench-venv ~/comfyui-bench 2>&1'

# ComfyUI / 自定义节点 / 权重就位（2026-12-09 新增）
ssh macmini-m5-jiuwen 'ls -l ~/comfyui-bench/INSTALL_NOTES.md ~/comfyui-bench/requirements-lock.txt 2>&1; ls -1 ~/comfyui-bench/custom_nodes'
ssh macmini-m5-jiuwen 'cd ~/comfyui-bench && git rev-parse HEAD; for d in custom_nodes/ComfyUI-GGUF custom_nodes/ComfyUI-VideoHelperSuite; do printf "%s %s\n" "$d" "$(git -C $d rev-parse HEAD)"; done'
ssh macmini-m5-jiuwen 'ls -l ~/Models/Wan2.2-T2V-A14B-GGUF/*/ 2>&1; cat ~/Models/Wan2.2-T2V-A14B-GGUF/sha256_results.tsv 2>/dev/null || echo "(尚无校验结果)"'
```

判据：
- 8188 端口空闲（无旧 ComfyUI 残留）；无旧 sweep/stressor/monitor/bench 进程。
- 两个清单存在且**非空行数** 10 / 1（清单末尾可能无换行，`wc -l` 会少算一行，用 `awk 'NF{c++} END{print c+0}'`）；缺则走 §2。
- 带宽校准曲线可定位到（`CALIBRATION_FILE` 指向的路径存在）；缺则 bandwidth 四档无法反推目标，sweep 会直接 ABORT。
- 磁盘充足、swap 低水位、内存空闲（视频线尤其：叠 stressor 前确认 available 足够，否则先关无关应用）。
- ComfyUI 与两个节点存在且 commit 与 §13 记录一致；`requirements-lock.txt` / `INSTALL_NOTES.md` 在位。
- 4 个权重文件大小与 §13 一致、`sha256_results.tsv` 全为 `OK`；缺任一项不得开跑（模型目录映射未配好时 `--validate-workflow` 会报权重名不匹配）。

## 2. 阶段 1：固定清单验证 / 同步（R1/R2）

清单是共享只读输入，**先验证，缺了才同步**：

```bash
ssh macmini-m5-jiuwen 'for f in ~/LLMEval/results/t2i_fixed10_v2.jsonl ~/LLMEval/results/t2v_fixed1_v2.jsonl; do echo "$f -> $(awk '"'"'NF{c++} END{print c+0}'"'"' "$f")"; done'  # 期望 10 / 1
```

仅当缺失时，从本地仓库同步（这两个清单已提交进 `origin/main`，`git pull` 即可，不覆盖远端已有文件）：

```bash
cd /Users/augustus/Desktop/LLMEval
for f in results/t2i_fixed10_v2.jsonl results/t2v_fixed1_v2.jsonl; do echo "$f -> $(awk 'NF{c++} END{print c+0}' "$f")"; done  # 期望 10 / 1
ssh macmini-m5-jiuwen 'cd ~/LLMEval && git fetch --quiet && git pull --ff-only origin main'
ssh macmini-m5-jiuwen 'cd ~/LLMEval && for f in results/t2i_fixed10_v2.jsonl results/t2v_fixed1_v2.jsonl; do echo "$f -> $(awk '"'"'NF{c++} END{print c+0}'"'"' "$f")"; done'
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

ComfyUI 环境**已于 2026-12-09 安装并验证**（本次由用户明确授权 AI 代装，详见 §13）；`bench_t2v.py --workflow` 的输入必须是
**API 格式** workflow（`Save (API Format)` 导出）。仓库已带脚手架模板
`tools/workflows/wan22_t2v_a14b_gguf_api.json`（节点 id / `class_type` / 权重文件名 / 枚举值**未在目标机验证**），
上线前必须先在目标机校验一次：

```bash
# 1) 启动 ComfyUI（独立目录 + venv，只绑 127.0.0.1）
ssh macmini-m5-jiuwen 'cd ~/comfyui-bench && nohup ./venv/bin/python main.py --listen 127.0.0.1 --port 8188 --fast-disk --cache-none > comfy.log 2>&1 < /dev/null & echo $! > comfy.pid'
# ⚠ --cache-none 必加：13 档用同一 prompt+参数，不关缓存时第 2 档起会命中 ComfyUI 执行缓存（实测 e2e 0.004s、计时字段全 null）

# 1b) 节点注册自检（应含 UnetLoaderGGUF / DualCLIPLoaderGGUF / VHS_VideoCombine 等；2026-12-09 实测 1163 节点）
ssh macmini-m5-jiuwen 'curl -fsS http://127.0.0.1:8188/object_info -o /tmp/objinfo.json && python3 -c "import json; d=json.load(open(\"/tmp/objinfo.json\")); print(len(d)); print(sorted([k for k in d if \"GGUF\" in k])[:8]); print([k for k in d if k.startswith(\"VHS_\")][:5])"'

# 2) 只校验 workflow 模板（不生成视频）：结构 / 占位符 / class_type / 输入类型 / 权重名与 --quant 一致性
ssh macmini-m5-jiuwen 'cd ~/LLMEval && ~/AA/.venv-314/bin/python tools/bench_t2v.py \
  --manifest results/t2v_fixed1_v2.jsonl --out /tmp/t2v_validate \
  --workflow tools/workflows/wan22_t2v_a14b_gguf_api.json --validate-workflow'
```

校验会逐项报 ERROR（未知 `class_type`、未知/缺失输入名、INT/FLOAT/STRING/BOOLEAN/枚举类型不符、
`.gguf` 文件名与 `--quant` 不一致）并打印该 loader 节点**实际可选的 .gguf 列表**（HINT 行）。
推荐做法：在 ComfyUI UI 里搭好一次正式 workflow → `Save (API Format)` → 把对应输入值替换成
`tools/workflows/README.md` 里的占位符 → 覆盖模板 → 重新校验（这样节点 id 与本机自定义节点 100% 对齐）。

> ⚠ 仍需人工确认的口径：`cfg_high/cfg_low`（默认 4.0/3.0）、`shift`（12.0）、`boundary`（0.875）、
> `sampler/scheduler`（uni_pc/simple）、**`negative_prompt`（脚本默认已设为 Wan2.2 官方默认，137 字，来源 `Wan-Video/Wan2.2` @ main `wan/configs/shared_config.py:19`；13 档必须完全一致）**。
> 这些值会逐条写进记录，报告需与实际一致。
> 启动日志预期会打印 `comfyui-workflow-templates is not installed` 的 ERROR（本次主动跳过，仅影响前端模板库，**API 不受影响**）；其余 ERROR 才需处理。
> 停服务只用 `kill $(cat ~/comfyui-bench/comfy.pid)`（精确 PID），禁止按名称批量 kill。

## 4. 阶段 3：启动 powermetrics（用户手动，AI 不代劳）

powermetrics 属提权命令，由**用户**手动启动并指定输出路径；AI 任何时候不启动、不停它：

```text
# 生图
# 目录需先建好（powermetrics 要早于 sweep 启动）：mkdir -p ~/LLMEval/results/{Qwen-Image,Wan2.2-T2V-A14B}
# 生图
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power -o ~/LLMEval/results/Qwen-Image/powermetrics_qwen_image.txt
# 生视频
sudo powermetrics -i 1000 --samplers gpu_power,cpu_power -o ~/LLMEval/results/Wan2.2-T2V-A14B/powermetrics_wan22_t2v.txt
```

## 5. 阶段 4：启动资源竞争 sweep（R2，须批准）

### 5.1 生图完整 sweep

```bash
ssh macmini-m5-jiuwen 'cd ~/LLMEval && MD=$HOME/LLMEval/results/Qwen-Image && mkdir -p "$MD" && TS=$(date +%Y%m%d_%H%M%S) && \
CALIBRATION_FILE=$HOME/AA/results/bandwidth_calibration_clean.json \
nohup bash tools/stress_sweep_t2i.sh > $MD/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/stress_sweep_t2i.pid; echo "sweep PID=$(cat $MD/stress_sweep_t2i.pid)"'
```

### 5.2 生视频完整 sweep

```bash
ssh macmini-m5-jiuwen 'cd ~/LLMEval && MD=$HOME/LLMEval/results/Wan2.2-T2V-A14B && mkdir -p "$MD" && TS=$(date +%Y%m%d_%H%M%S) && \
CALIBRATION_FILE=$HOME/AA/results/bandwidth_calibration_clean.json \
SWEEP_MODE=full \   # NEGATIVE_PROMPT 默认已是官方值，无需再传
nohup bash tools/stress_sweep_t2v.sh > $MD/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/stress_sweep_t2v.pid; echo "sweep PID=$(cat $MD/stress_sweep_t2v.pid)"'

`stress_sweep_t2v.sh` 开头会做**前置检查**（venv/清单行数/workflow 存在、ComfyUI 可达、无残留
stressor/monitor/bench 进程、磁盘与 swap 水位、workflow 模板校验），任一硬错误直接 ABORT 不开跑；
随后写 `$OUT/env.json`（机器/系统/GPU 核数/git HEAD/ComfyUI 版本/权重清单/workflow+清单 sha256/口径参数）。
常用环境变量（都可覆盖）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `REPO` | 脚本所在仓库根（`tools/` 的上一级） | 仓库根，脚本会 `cd` 进去 |
| `PY` | `<REPO>/.venv-314` → `~/AA/.venv-314` → `python3` | 需能 `import numpy, mlx.core`（preflight 校验） |
| `MANIFEST` | `<REPO>/results/t2v_fixed1_v2.jsonl` | 固定 1 题清单 |
| `WORKFLOW` | `<REPO>/tools/workflows/wan22_t2v_a14b_gguf_api.json` | API 格式模板 |
| `CALIBRATION_FILE` | `<REPO>/results/bandwidth_calibration_clean.json` | 机器级共享只读资产；缺失即 ABORT，用绝对路径引用旧仓库那份 |
| `ARTIFACT_ROOT` | `<REPO>/results/<MODEL_NAME>` | 产物根（仓库 `.gitignore` 已忽略 `results/*/`） |
| `PM_FILE` | `<ARTIFACT_ROOT>/powermetrics_wan22_t2v.txt` | 用户手动启动的 powermetrics 输出 |
| `MODELS_ROOT` | `~/Models/Wan2.2-T2V-A14B-GGUF` | 权重根（写入 env.json 清单） |
| `SWEEP_MODE` | `full` | `smoke` = baseline/cpu60/gpu60/bandwidth60 四档 |
| `WORKFLOW` | `tools/workflows/wan22_t2v_a14b_gguf_api.json` | API 格式模板 |
| `FRAMES` | `33` | 帧数（须 4n+1；29/33/37/41/49/81 合法，30 会被取整成 29） |
| `STEPS` | **`20`** | 正式步数（官方 `sample_steps=40`；加速口径，13 档同口径）→ `split_step=18`（高噪 18 + 低噪 2） |
| `WARMUP` | `0` |
| `PREWARM` | `1` | sweep 前跑 1 条**不计入任何档位**的预热条（落 `$OUT/prewarm/`）；参数与正式档**完全一致**（共用 `run_bench`，步数恒等于 `STEPS`，已移除 `PREWARM_STEPS`） |
| `WARM_LOAD_THRESHOLD` | `5.0` | `load_s` 超过该值（秒）判定为发生了权重加载（`is_warm=false`） |
| `RETRIES` | `0` | 单条失败重试次数（记 `retry_count`） |
| `NEGATIVE_PROMPT` | **官方默认（137 字）** | 脚本默认已填 Wan2.2 官方 `sample_neg_prompt`；覆盖时 13 档必须一致，为空会告警 |
| `CFG_HIGH` / `CFG_LOW` / `SHIFT` / `BOUNDARY` | `4.0` / `3.0` / `12.0` / `0.875` | 已与官方 `wan_t2v_A14B.py` 核对一致（`sample_guide_scale=(3.0 低噪, 4.0 高噪)` / `sample_shift=12.0` / `boundary=0.875`） |
| `SAMPLER` / `SCHEDULER` | `uni_pc` / `simple` | 采样器/调度器 |
| `MONITOR_DURATION` | `14400` | 单档监控时长上限（秒），需 ≥ 预热+正式两条耗时 |
| `COOLDOWN_S` | `60` | 档间冷却（温度/内存回落） |
| `STOP_ON_FAIL` | `0` | `1` = 某档失败即中止整轮 |
| `CLEAR_QUEUE` | `0` | `1` = 允许 bench 清空 ComfyUI 队列（仅限本次评测自己启动的实例） |
| `MEM_GUARD` | **`low`** | 内存保护总开关：`off` = 只留档后判据标记；`low` = 尽量不干预（门槛 3/48 GiB 且不满足只告警、看门狗 1.5 GiB/180s、不重跑）；`strict` = 8/12 GiB、看门狗 4 GiB/60s、重跑 1 次。单项环境变量可覆盖预设 |
| `MEM_GATE` | 随预设（low `1`） | 档前内存门槛：不满足先等，超时 `POST /free` 释放模型再等一轮，仍不行按 `GATE_ON_FAIL` 处理 |
| `GATE_MIN_AVAIL_GIB` / `GATE_MAX_WIRED_GIB` | 随预设（low `3` / `48`） | 门槛阈值（GiB）；available = free + inactive + purgeable，与 `monitor_machine.py` 同口径 |
| `GATE_WAIT_S` / `GATE_FREE_ON_TIMEOUT` | 随预设（low `60` / `1`） | 每个等待阶段上限（秒）/ 超时是否先 `/free` |
| `GATE_ON_FAIL` | 随预设（low `warn`） | 门槛最终不满足：`warn` = 记日志后继续开跑（该档可能被污染，由档后判据标出）；`skip` = 放弃该档 |
| `MEM_WATCHDOG` | 随预设（low `1`） | 档内看门狗：available 持续低于阈值 → `POST /interrupt` 中止当前任务（bench 轮询到 error 自行退出） |
| `WATCHDOG_AVAIL_GIB` / `WATCHDOG_HOLD_S` | 随预设（low `1.5` / `180`） | 看门狗阈值（GiB）/ 持续时长（秒）；low 档只在系统接近 OOM 时才兜底中止 |
| `MAX_SWAPIN_PAGES` / `MAX_EXCESS_S` | `50000` / `50` | 档后判据：Δswapins（页）或 excess = denoise 合计 − steps×p50（秒）超阈值 → 判内存污染（三档预设相同） |
| `MAX_TIER_RETRY` / `RETRY_COOLDOWN_S` | 随预设（low `0` / `300`） | 内存污染或看门狗中止后的重跑次数（0 = 只标记不重跑）/ 重跑前冷却（秒）；污染现场保留为 `contaminated_<dim>_<tier>_<TS>/`（报告脚本自动跳过） |
| `FREE_AFTER` | `0` | `1` = 每档跑完 `POST /free` |
| `HASH_WEIGHTS` | `0` | `1` = env.json 里对权重算 sha256（10GB 级，慢） |

每档产出：`<dim>_<tier>/{bench/,monitor/,workload.jsonl,stressor_status.jsonl,sysmem_before.txt,sysmem_after.txt}`；
另有 sweep 级预热条 `<OUT>/prewarm/{bench/,workload.jsonl,bench.log}`（不计入任何档位），
`run.log` 的 `[unit] ... end ... workload=n bench_rc=rc status=ok|FAILED` 行是成败判据。
```

### 5.3 关键档先行（冒烟，推荐先跑）

视频单条 20–60 分钟 + 内存 40–55GB，叠 stressor 易 OOM/swap。首次用冒烟模式跑 4 档确认内存/swap/耗时
（不再需要手改脚本末尾）：

```bash
ssh macmini-m5-jiuwen 'cd ~/LLMEval && MD=$HOME/LLMEval/results/Wan2.2-T2V-A14B && mkdir -p "$MD" && TS=$(date +%Y%m%d_%H%M%S) && \
CALIBRATION_FILE=$HOME/AA/results/bandwidth_calibration_clean.json \
SWEEP_MODE=smoke \   # NEGATIVE_PROMPT 默认已是官方值
nohup bash tools/stress_sweep_t2v.sh > $MD/stress_sweep_run_$TS.log 2>&1 & echo $! > $MD/stress_sweep_t2v.pid'
```

注意：热启动口径改为 **sweep 前跑 1 条预热条**（`PREWARM=1`，落 `<OUT>/prewarm/`，不进任何档位，参数与正式档完全同参、步数 = `STEPS`），档内 `WARMUP=0`，单档墙钟 = 1 条耗时；
每档记录带 `is_warm`（`load_s ≤ WARM_LOAD_THRESHOLD`）与 `timing_source`（`ws_events`），报告按档统计热/冷/未知。
原注：每档现在会先跑 `WARMUP=1` 条预热

判据：`run.log` 出现 `[unit] baseline 0 ... start` → 按 `cpu/gpu/bandwidth` 顺序推进；每档 `workload.jsonl` 行数 ≈ 清单题数（生图 10、生视频 1）；视频线持续盯 swap 是否异常增长。

## 6. 阶段 5：验证与进度监控（R0）

```bash
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/LLMEval/results/Qwen-Image/stress_sweep_t2i_* | head -1); echo $OUT; ls "$OUT"; tail -3 "$OUT/run.log"'
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/LLMEval/results/Wan2.2-T2V-A14B/stress_sweep_t2v_* | head -1); echo $OUT; ls "$OUT"; tail -5 "$OUT/run.log"'
# 每档 workload 非空行数（≈ 固定清单题数；预热写在 bench/warmup/ 不计入）
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/LLMEval/results/Wan2.2-T2V-A14B/stress_sweep_t2v_* | head -1); for f in "$OUT"/*/workload.jsonl; do echo "$f -> $(awk '"'"'NF{c++} END{print c+0}'"'"' "$f")"; done'
# 解析后的路径与口径（run.log 开头 + env.json）
ssh macmini-m5-jiuwen 'OUT=$(ls -dt ~/LLMEval/results/Wan2.2-T2V-A14B/stress_sweep_t2v_* | head -1); head -8 "$OUT/run.log"; python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(d[\"calibration_file\"],d[\"workflow\"],d[\"params\"])" "$OUT/env.json"'
```

判据：`[unit] ${dim} ${tier} end ... workload=<题数> bench_rc=0`；失败记录显式写入 `workload.jsonl`（`error` 字段非空），不静默丢弃。

## 7. 阶段 6：停止与清理（R2，须确认）

**只用记录的 PID 逐个停，禁止按名称批量 kill。** 先停 sweep 父 bash，复查并补停孤儿子进程；ComfyUI 只停本次自己启动的实例；**powermetrics 任何时候都不动**：

```bash
ssh macmini-m5-jiuwen 'kill $(cat ~/LLMEval/results/Qwen-Image/stress_sweep_t2i.pid) 2>/dev/null'
ssh macmini-m5-jiuwen 'kill $(cat ~/LLMEval/results/Wan2.2-T2V-A14B/stress_sweep_t2v.pid) 2>/dev/null'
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
| 生图文字渲染 CVTG-2K | OCR（PaddleOCR/EasyOCR）字符/词命中率（ChineseWord 自建，默认丢弃） | 判分脚本待补 |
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
7. **固定清单 / 校准曲线只读**：`t2i_fixed10_v2`、`t2v_fixed1_v2`、`t2v_fixed5_v2`、`bandwidth_calibration_clean.json` 是共享输入，勿覆盖（旧 `t2i_fixed10`/`t2v_fixed1` 保留但非默认）；
   校准曲线用 `CALIBRATION_FILE` **绝对路径只读引用**（jiuwen 上在 `~/AA/results/`），不要复制进新仓库覆盖。
   清单末尾可能没有换行 → `wc -l` 会算成 0，统计一律用 `awk 'NF{c++} END{print c+0}'`。
8. **同题配对**：跨 13 档必须同 prompt_id + seed + 分辨率 + 步数/帧数；ComfyUI workflow JSON 与 mflux 参数全量存档进 results。
9. **本轮已补（生视频）**：①`--workflow` 已接入 sweep，并带脚手架模板 + `--validate-workflow` 校验；
②热启动：sweep 前 1 条预热条（`PREWARM=1`，不计入档位）+ 档内 `WARMUP=0`；逐档用 `load_s` 与 `is_warm` 校验是否真的发生权重加载；分段计时与逐步耗时改由 `/ws` 事件还原（`timing_source=ws_events`）；
③档前检查 ComfyUI 队列（非空默认拒绝，`--clear-queue` 才清空）；④采样口径参数化并逐条记录
（cfg/shift/boundary/sampler/scheduler/negative_prompt/split_step/batch_size）；⑤prompt 按节点替换（不再整份
文本替换）、输出只取视频扩展名；⑥轮询期间检查队列与存活，任务消失即快败（不再白等 2h）；⑦monitor 时长、
档间冷却、档前后 sysmem 快照、`env.json` 环境快照、unit 成败判定。
10. **仍待补（P1/P3）**：①每档 n=1 无方差，缺末尾 baseline 复测（需报告脚本支持 unit 后缀，否则会写进同一目录）；
②跨档 `output_sha256` 一致性校验（判断竞争是否影响画面，决定质量判分范围）；③OCR/VLM/VBench 判分脚本未实现；
④ComfyUI 进程级峰值 RSS、swap/thermal 峰值、GPU 采样器（`gpu_stat_sampler.sh`）未接入 t2v sweep；
⑤报告脚本未做档位完整性校验/失败标红/峰值列；⑥bench_t2i mflux 入口适配仍为占位；⑦模板的 `class_type`、
11. **环境与权重留档（2026-12-09 新增）**：ComfyUI `f45d1ff5` / ComfyUI-GGUF `6ea2651e` / VideoHelperSuite `775ae69`、
   Python 3.14.8 + torch 2.15.0（MPS）、`requirements-lock.txt`（pip freeze）见 `~/comfyui-bench/INSTALL_NOTES.md`；
   权重 revision 与 sha256 见 §13 与 `~/Models/Wan2.2-T2V-A14B-GGUF/sha256_results.tsv`。
   镜像/代理：ComfyUI 与节点经 `gh-proxy.com` 克隆、权重经 ModelScope 下载（sha256 与 HF 逐个核对一致）——属供应链风险，需评审知情。
   Python 3.14 未被 ComfyUI 上游验证，冒烟需重点观察；`comfyui-workflow-templates` 未装属预期。
   **远端脚本版本**：`~/LLMEval` 当前是已提交旧版（硬编码 `~/AA`），本地路径可配化改动未提交 → 跑前必须先冻结提交或显式设 `REPO`/`MANIFEST`/`CALIBRATION_FILE`/`ARTIFACT_ROOT`。
权重文件名与官方采样口径（cfg/shift/boundary/negative_prompt）**必须远端核对后才能正式跑**。

## 11. 结果落点

| 数据 | 生图路径 | 生视频路径 |
|---|---|---|
| sweep 结果 | `<ARTIFACT_ROOT>/stress_sweep_t2i_<TS>/`（默认 `~/LLMEval/results/Qwen-Image/…`） | `<ARTIFACT_ROOT>/stress_sweep_t2v_<TS>/`（默认 `~/LLMEval/results/Wan2.2-T2V-A14B/…`） |
| 每档子目录 | `…/${dim}_${tier}/`（`bench/` + `bench/warmup/` + `monitor/` + `stressor_status.jsonl` + `workload.jsonl` + `sysmem_before/after.txt`） | 同左 |
| 启动器日志/PID | `<ARTIFACT_ROOT>/stress_sweep_run_<TS>.log` + `stress_sweep_t2i.pid` | `<ARTIFACT_ROOT>/stress_sweep_run_<TS>.log` + `stress_sweep_t2v.pid` |
| 环境/口径快照 | `<sweep 根>/env.json`（机器、GPU 核、git HEAD、ComfyUI 版本、权重清单、workflow/清单/校准曲线 sha256、参数） | 同左 |
| 固定清单（只读） | `<REPO>/results/t2i_fixed10_v2.jsonl` | `<REPO>/results/t2v_fixed1_v2.jsonl` |
| 校准曲线（只读） | `CALIBRATION_FILE`（jiuwen：`~/AA/results/bandwidth_calibration_clean.json`） | 同左 |
| ComfyUI 环境（只读留档） | `~/comfyui-bench/{INSTALL_NOTES.md,requirements-lock.txt,comfy.log}` | 同左 |
| 权重（只读） | `~/Models/Wan2.2-T2V-A14B-GGUF/{HighNoise,LowNoise,text_encoders,vae}/` + `sha256_results.tsv` | 同左 |

本地报告产物（`docs/`，由 §8 生成）：
- 生图：`docs/Qwen-Image-<TS>-stress-sweep_评测总结报告.html` + 同名 `.json`
- 生视频：`docs/Wan2.2-T2V-A14B-<TS>-stress-sweep_评测总结报告.html` + 同名 `.json`

## 12. 当前运行实例

以阶段 0 第一条 `pgrep` 实际结果为准；无运行实例时本节留空。

| 组件 | PID | 产物 |
| 权重下载（`download_weights_v4.sh`） | 80940 | `~/Models/Wan2.2-T2V-A14B-GGUF/download_v4.log`（16:44：3.62/26.29 GB） |
| ComfyUI 服务 | —（未运行） | 8188 未监听；验证日志 `~/comfyui-bench/comfy.log` |
| splash（文本线，非本次任务） | 8213 / 8228 | 18082；起 ComfyUI / 冒烟前需确认内存已释放或由用户决定停用 |
|---|---|---|
| （待阶段 0 核对） | — | — |
## 13. 环境与权重记录（2026-12-09）

### 13.1 ComfyUI 与自定义节点（已装并验证）

| 项 | 值 |
|---|---|
| 目录 / venv | `~/comfyui-bench`（ComfyUI 仓库根）+ `~/comfyui-bench/venv`（Python 3.14.8） |
| ComfyUI | `f45d1ff5174be3a5afe6fa5e4921434438075069`（master，`--depth 1`，经 `gh-proxy.com`） |
| ComfyUI-GGUF | `6ea2651e7df66d7585f6ffee804b20e92fb38b8a`（gguf 0.19.0、protobuf 7.36.2） |
| VideoHelperSuite | `775ae691ecbab6a6d09a2c186f95d130cf8a10d3`（opencv-python 5.1.0.95、imageio-ffmpeg 0.8.2） |
| torch | 2.15.0（`mps built=True, available=True`） |
| 依赖安装 | 主体走 pip 全局清华镜像（`--only-binary=:all:`）；`comfy-kitchen==0.2.43` 单包走真 PyPI（镜像未同步当天版本）；**跳过 `comfyui-workflow-templates`**（约 350MB 媒体子包 + 镜像缺子包，仅影响前端模板库） |
| ffmpeg | 系统无；`imageio-ffmpeg` 自带 `ffmpeg-macos-aarch64-v9.0` |
| 启动验证 | 约 20s 就绪；`/object_info` 1163 节点，含 `UnetLoaderGGUF` / `DualCLIPLoaderGGUF` / `CLIPLoaderGGUF` / `VAELoader` / `VHS_VideoCombine` / `KSampler` / `ModelSamplingSD3` / `EmptyHunyuanLatentVideo`（GGUF 6 个、VHS 40 个）；验证后已停 |
| 留档 | `INSTALL_NOTES.md`、`requirements-lock.txt`（pip freeze 78 行）、`comfy.log` |
| workflow 模板 | 已按目标机修正并 `--validate-workflow` 通过：`CLIPLoader`(type=wan)+`umt5_xxl_fp8...safetensors`；`KSamplerAdvanced`；`add_noise`/`return_with_leftover_noise` 用 `enable`/`disable`；去 `trim_to_audio`/`crf` |
| 模型目录映射 | `~/comfyui-bench/models/{diffusion_models,text_encoders,vae}` 符号链接到 `~/Models/...`（不复制 26GB） |
| 启动建议 | **加 `--fast-disk`**：A/B 实测 Δswap 40.7GB→4.9GB、available 1.8→10.2GiB、e2e 1285→1201s；
**并加 `--cache-none`**（2026-12-14 实测：不关缓存时同 prompt+参数会命中执行缓存，e2e 0.004s、计时全 null） |

### 13.2 权重（已完成，4/4 sha256 OK）

`~/Models/Wan2.2-T2V-A14B-GGUF/{HighNoise,LowNoise,text_encoders,vae}/`

| 文件 | repo @ revision | 大小 | sha256 | 状态 |
|---|---|---:|---|---|
| `HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf` | QuantStack/Wan2.2-T2V-A14B-GGUF @ `73eafba5` | 9.65 GB | `e0c490c6e316fd91ff52034e4ca66b825717e33ff11624585c0ccfcb5d410c59` | ✅ 完成 |
| `LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf` | 同上 | 9.65 GB | `091a5bae02e14aa016bc9b10a7892efda4c629346b81c5dcebbe30ea2ac8923a` | ✅ 完成 |
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | Comfy-Org/Wan_2.1_ComfyUI_repackaged @ `d6258323` | 6.74 GB | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` | ✅ 完成 |
| `vae/wan_2.1_vae.safetensors` | 同上 | 0.25 GB | `2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b` | **已完成** |

- 源：ModelScope（与 HF 的 sha256 逐个核对一致）；`download_weights_v4.sh` 已跑完（2026-12-09 17:59），`sha256_results.tsv` 四行全 `OK`；可续传、不删文件。
- 测速：hf-mirror 1.6 → 0.39 MB/s；ModelScope 0.9–1.4 MB/s/路；v4 三路合计 ≈3 MB/s；全程约 1h38m。
- 未下 Q8_0（15.40 GB × 2；sha256：高噪 `e15fecd4…`、低噪 `71574f62…`）。

### 13.3 网络实测

| 目标 | 本机 | jiuwen |
|---|---|---|
| `huggingface.co` | ❌ | ⚠️ 偶发 reset |
| `hf-mirror.com` | ❌ | ✅ 会降速 |
| `modelscope.cn` | — | ✅ 最稳（sha256 与 HF 一致） |
| `pypi.org` | ❌ | ✅ 慢；pip 全局为清华镜像 |
| `github.com` | ❌ | ❌ 不可达 |
| `gh-proxy.com` / `codeload.github.com` | — | ✅ |

### 13.4 待办（2026-12-10 更新）

1. ~~权重下完 + 4 项 sha256 校验~~ ✅；~~workflow 模板校验~~ ✅；~~splash 处理~~ ✅（18082 已释放）；
2. ~~81 帧内存探针~~（已测，12-10）：`--fast-disk` 下未 OOM、swap 稳定，但首步 596.6s/步 → 40 步正式档 ≈7h/条 → **81 帧不可行，正式口径 33 帧**；
3. 两段/三段式内存拆分（SaveLatent/LoadLatent + `/free`，设计见评审方案 §12.6，待实现）；
4. 生图侧 `~/mflux-bench-venv` + Qwen-Image 8bit 权重 + `bench_t2i.py` mflux 入口；
5. 冻结并提交脚本改动（远端 `~/LLMEval` 仍是旧版）+ workflow 模板修正；
6. 修复 `bench_t2v.py` 枚举输入布尔值漏检。
