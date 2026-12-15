# Wan2.2 T2V-A14B 生视频评测方案（一页版 · 性能口径）

> 版本：v1.10｜撰写日期：2026-12-14（Asia/Shanghai）｜状态：待评审
> 范围：**只评生视频性能**（Wan2.2 T2V-A14B 文生视频的时延 / 吞吐 / 资源）；生图 Qwen-Image 不在本文范围。
> **v1.1 变更**：删除全部质量评测内容（VBench / VLM 裁判 / 人工抽检 / 画面一致性闸门）；新增对应文本线 **prefill / decode** 的生视频性能指标（§5）。
> **v1.2 变更**：①正式口径定为 **33 帧 × 20 步**（原「步数待拍板」）；②`first_step_s` 归入 prefill 侧并**独立记为「首次去噪耗时」**；③删除 `steps × frames` 生成量口径，吞吐改用**视频秒吞吐量**（视频秒/小时）。
> **v1.3 变更**：①E2E 曾拆成 Cold / Warm 两个口径；②明确 **`output_sha256` 只是文件字节指纹，不能证明画面质量一致**，本期不得用作质量判定条件（§5.4）。
> **v1.4 变更**：①取消每档冷/热两条流程，每档只跑 1 条；②e2e 降为非重点指标。
> **v1.5 变更**：口径改为**全档热启动**——sweep 前跑 1 条不计入档位的预热条，13 档全部为热态；逐档自动校验；ComfyUI 默认 RAM_PRESSURE 缓存可能在内存紧张时驱逐模型，缓存参数是否调整待冒烟 A/B 验证；冷启动归一化降为兜底（§5.2）。
> **v1.6 变更**：①分段计时与逐步耗时改为从 ComfyUI **`/ws` 事件**还原（`/history` 里没有逐节点 executing 事件），`bench_t2v.py` 已实现（仅标准库）；②热启动校验改为 `load_s` 阈值判定；③sweep 默认 `FRAMES=33` / `WARMUP=0` / `PREWARM=1`，报告补分段/校验/峰值列；④SOP 与评审方案同步 81 帧 → 33 帧。
> **v1.7 变更**：①热启动校验改为**双判据**（`load_s ≤ 阈值` **且** `first_step_ratio ≤ 1.5`；实测发现 loader 节点耗时不含权重真正载入）；②新增 `first_step_ratio` / `--warm-first-step-ratio`；③修复 `close()` 触发的 `ws_error` 假报错；④单条耗时改按 12-14 实测稳态步外推。
> **v1.8 变更（执行前必读）**：ComfyUI **必须以 `--cache-none` 启动**——12-14 实测同 prompt+参数会命中执行缓存（`end_to_end_s` 0.004 s、计时字段全 null），13 档同口径下第 2 档起会全部命中。
> **v1.9 变更**：`negative_prompt` 定为 **Wan2.2 官方默认值**（137 字，来源 `Wan-Video/Wan2.2` @ main `wan/configs/shared_config.py:19`）。
> **v1.10 变更（执行口径）**：正式步数改为 **20 步**（性能加速口径；官方 `sample_steps=40`，为控制时长降为 20，13 档同口径）。`split_step = round(20×0.875) = 18` → **高噪 18 步 + 低噪 2 步**。单条 ≈40 分钟/条，13 档 + 预热条 ≈9 小时。`bench_t2v.py` 与 `stress_sweep_t2v.sh` 的默认 steps 均已改为 20。同时确认官方 `sample_guide_scale=(3.0, 4.0)`（低噪 3.0 / 高噪 4.0）、`sample_shift=12.0`、`boundary=0.875`、`sample_fps=16` 与我们一致。
> 依据：`docs/生图生视频_资源竞争评测_评审方案.md`（v1.1）、`docs/生图生视频_资源竞争评测_操作SOP.md`、`docs/Qwen-Image与Wan2.2_生图生视频评测设计方案.md`。
> 数据来源：远端 `macmini-m5-jiuwen` 只读核查（2026-12-10）+ 已有冒烟实测；**标「外推」的数字不是实测值，不得写进报告当实测**。
> 一图速览：`docs/Wan2.2-T2V-A14B_生视频评测方案_一图速览.png`

---

## 0. 一页结论

1. **框架**：ComfyUI + ComfyUI-GGUF（torch MPS），已装好并验证；启动**必须加 `--fast-disk`（Δswap 40.7GB → 4.9GB）和 `--cache-none`**（否则同 prompt+参数会命中执行缓存，e2e 变成毫秒级）。
2. **权重**：4 个文件共 **26.29 GB**，Q4_K_M 双专家 + UMT5-XXL fp8 + Wan2.1 VAE，sha256 4/4 已锁定。
3. **视频多大**：**832×480 / 33 帧 / 16fps ≈ 2.06 秒**，正式 **20 步**（split_step 18 = 高噪 18 + 低噪 2；官方 40 步的加速口径），单条 mp4 实测 **1.80 MB**。81 帧（≈5.06 秒）记录为 596.6 秒/步，**不可用**。
4. **性能指标对应关系**：文本线的 **prefill → `text_encode_s` + `first_step_s`（首次去噪耗时，独立记录）**；**decode → `denoise_step_s` p50/p95**（高噪、低噪分开，类比 TPOT）；**吞吐 → 视频秒吞吐量（视频秒/小时）**。这些字段现在由 `bench_t2v.py` 从 **`/ws` 事件**还原（`timing_source=ws_events`）。没有 token，所以 tok/s、并发阶梯、准确率一律不适用。
5. **最大风险不是精度而是内存与时间**：正式口径 33 帧 × 20 步，按 12-14 实测稳态步耗时（≈118–122 s/步）外推 **≈40 分钟/条**，**13 档 × 1 条 + 预热条 1 条 ≈9 小时**；先跑 4 档冒烟校准再全量。
6. **全档热启动口径**：sweep 前跑 1 条不计入档位的预热条（`PREWARM=1`，落 `$OUT/prewarm/`），13 档全部为热态；每档用**双判据**判定 `is_warm`——`load_s ≤ WARM_LOAD_THRESHOLD`（默认 5s）**且** `first_step_ratio ≤ WARM_FIRST_STEP_RATIO`（默认 1.5，首步 ÷ 高噪 step p50）；ComfyUI 默认 RAM_PRESSURE 缓存可能在内存紧张时驱逐模型，缓存参数是否调整**待冒烟 A/B 验证**（§5.2）。

## 1. 评什么（模型口径）

| 项 | 口径 |
|---|---|
| 模型 | **Wan2.2 T2V-A14B（文生视频）** |
| 结构 | high-noise + low-noise **双专家 MoE**（总参约 27B，每步只激活一个约 14B 专家）+ UMT5-XXL 文本编码器 + Wan2.1 3D VAE（z=16） |
| 易混点 | **≠ 稠密 14B**；**≠ I2V-A14B**（权重/guidance/shift 不同，不可混标）；TI2V-5B 不在范围 |
| 机器 | `macmini-m5-jiuwen`（M5 Pro，20 核 GPU，64GB）；换机需重跑前置检查与带宽校准 |
| 固定题 | 性能 **1 题**：`results/t2v_fixed1_v2.jsonl`（VBench `human_action` 来源，"A person is riding a bike"，seed 42）；**本期不评质量** |

## 2. 用什么推理框架

| 项 | 值 |
|---|---|
| 框架 | **ComfyUI + city96/ComfyUI-GGUF**（torch MPS 路线） |
| 版本 | ComfyUI `f45d1ff5`；ComfyUI-GGUF `6ea2651e`（gguf 0.19.0）；VideoHelperSuite `775ae69` |
| 运行时 | `~/comfyui-bench` + 自带 venv：Python 3.14.8 + torch 2.15.0（`mps available=True`） |
| 服务 | `http://127.0.0.1:8188`，**只绑本机**；约 20 秒就绪；停服务只用 `comfy.pid` 精确 PID（当前该文件为陈旧 PID，ComfyUI 未运行） |
| 启动 | `cd ~/comfyui-bench && ./venv/bin/python main.py --listen 127.0.0.1 --port 8188 --fast-disk --cache-none`（**两者都必加**；启动后确认日志出现 `Disabling intermediate node cache.`） |
| ffmpeg | 系统无 ffmpeg；用 `imageio-ffmpeg` 自带二进制，**不要 brew 装** |
| workflow | `tools/workflows/wan22_t2v_a14b_gguf_api.json`（已按目标机修正并通过 `--validate-workflow`），JSON 即配置快照，sha256 进 `runtime.json` |
| 为什么不选别的 | MLX 视频（mlx-video）需先下 60–80GB bf16 再本地转换，列二期对照；官方 diffusers 在 MPS 上 bf16 内存过紧 |

## 3. 权重文件（`~/Models/Wan2.2-T2V-A14B-GGUF/`，合计 26.29 GB）

| 文件 | repo @ revision | 大小 | 状态 |
|---|---|---:|---|
| `HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf` | QuantStack/Wan2.2-T2V-A14B-GGUF @ `73eafba5` | 9.65 GB | ✅ sha256 OK |
| `LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf` | 同上 | 9.65 GB | ✅ sha256 OK |
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | Comfy-Org/Wan_2.1_ComfyUI_repackaged @ `d6258323` | 6.74 GB | ✅ sha256 OK |
| `vae/wan_2.1_vae.safetensors` | 同上 | 0.25 GB | ✅ sha256 OK |

- 源：ModelScope（与 HF 同文件 sha256 逐个核对一致）；`sha256_results.tsv` 四行全 OK。
- `~/comfyui-bench/models/{diffusion_models,text_encoders,vae}` 用**符号链接**引用，不复制 26GB。
- **Q8_0 未下载**（15.40 GB × 2），不进本期正式档。
- 澄清：Q4_K_M 是**存储格式**；`fp16` 只是 GGUF 推理时逐层反量化的计算 dtype，权重文件没变。

## 4. 视频多大（生成口径，同题配对锁定）

| 项 | 正式口径 | 依据 |
|---|---|---|
| 分辨率 | **832×480（480p）** | 720p 仅探索档 |
| 帧数 | **33 帧**（须满足 4n+1） | 81 帧 596.6 秒/步 → 40 步≈7 小时/条，**不可行**（引自评审方案 §12.4 / AGENTS.md §4.1；本次只读核查未复现该探针） |
| 帧率 / 时长 | 16 fps → **≈2.06 秒** | — |
| 文件大小 | 单条 mp4 **1,803,948 B ≈ 1.80 MB**（冒烟实测） | 远端 `stress_sweep_t2v_smoke_20261210_105621/bench/t2v_fixed_01.mp4` |
| 量化 | Q4_K_M（主档） | Q8_0 视内存再议 |
| 步数 | **20 步（正式口径）** | 12-14 实测稳态 ≈118–122 s/步 → 20 步外推 ≈40 分钟/条；官方 `sample_steps=40`，此为加速口径 |
| 采样 | shift 12.0；cfg 高噪 4.0 / 低噪 3.0；专家切换边界 0.875 → 20 步时 `split_step=18`（**高噪 18 步 + 低噪 2 步**）；`uni_pc` + `simple`；**negative prompt = 官方默认（137 字）**：`色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走` | 已与官方 `wan_t2v_A14B.py` 核对一致：shift 12.0 / cfg (3.0,4.0) / boundary 0.875 / fps 16；frame_num 官方 81 → 我们 33（时间） |
| 并发 / batch | 1 / 1 | 64GB 下双专家 + T5 已占满 |
| seed | 42（清单内联） | 跨档必须同 prompt_id + seed |

## 5. 性能评测指标：对应文本线的 prefill / decode（重点）

### 5.1 核心对应关系

| 文本线 | 生视频线对应指标 | 口径定义 | 增长规律 |
|---|---|---|---|
| **prefill**（prompt 处理） | **`text_encode_s`** + **`first_step_s`（首次去噪耗时，独立记录）** | UMT5-XXL 把 prompt 编成 conditioning（`text_encode_s`）；`first_step_s` = **首步去噪耗时**，单独成列、不与后续稳态步混算（首步含权重预热/首次调度，通常慢于稳态） | 固定开销，随 prompt token 数线性增长；与帧数/步数无关 |
| **decode**（逐 token 生成） | **`denoise_step_s` p50/p95**（**高噪、低噪分开**） | 每步 = 一次 14B 专家前向；`denoise_total_s = steps × step_s`（类比 TPOT） | 随**帧数 × 分辨率**近似平方增长；随步数线性 |
| **吞吐 tok/s** | **视频秒吞吐量 `video_sec_per_hour`（主口径）**；辅：条/小时、RTF、`steps/s` | `video_sec_per_hour = 3600 × (frames / fps) / end_to_end_s`，e2e 取 §5.2 归一化后的值；RTF = 视频秒 / 墙钟秒 | 随帧数增加而上升，随步数增加而下降 |
| 端到端 e2e（**非重点**） | `end_to_end_s` | 每档只跑 1 条，**全档热启动**（sweep 前预热 1 条）；逐档用 `is_warm`（`load_s ≤ 阈值`）校验，含加载的档按 §5.2 兜底 | — |

> 正式口径（33 帧 × 20 步，2.06 秒视频，按 ≈40 分钟/条）下，视频秒吞吐量**外推 ≈3.1 视频秒/小时**（RTF ≈0.0009，即生成 1 秒视频约需 19 分钟墙钟）。**外推值，非实测**。

### 5.2 热启动口径：预热条 + `load_s` 阈值校验 + 缓存策略待验证

**目标**：13 档全部为**热态**（模型已加载），e2e 与吞吐天然同口径；冷启动只出现在**不计入档位的预热条**里。

1. **预热条（sweep 前 1 条，不计入档位）**——已在 `stress_sweep_t2v.sh` 实现
   - `PREWARM=1`（默认开）、落 `$OUT/prewarm/`，**不进 workload、不参与任何档位统计**；预热条与正式档**完全同参**（共用脚本内 `run_bench`，步数恒等于 `STEPS`，已移除独立的 `PREWARM_STEPS`；2026-12-15 复盘：10 步预热条与 20 步正式档口径不一致，该轮 baseline 成为全程内存最紧的一档）；
   - 目的是把 26GB 双专家 + T5 + VAE 载入并热身 MPS 内核 / 内存池；预热之后 baseline 0 档即为热态；
   - 档内 `WARMUP=0`（脚本默认已改），单档墙钟 = 1 条耗时。

2. **不主动卸载**：`FREE_AFTER=0`（默认）、档间**不调 `/free`**、**不重启 ComfyUI**，档间只保留 `COOLDOWN_S=60` 冷却。

3. **逐档热启动校验（双判据，自动判定，不靠假设）**
   - **loader 节点一定会执行，而且它的耗时不含权重真正载入**（ComfyUI 在首个采样步内才把权重载入 MPS，12-14 短跑实测：`load_s` 仅 4.4 s，但 `first_step_s` 224.1 s vs 高噪 p50 121.8 s）——所以**单看 `load_s` 会把冷启动误判成热态**。
   - 判据（`bench_t2v.py` 逐条写入 `is_warm`）：
     - `load_s ≤ WARM_LOAD_THRESHOLD`（默认 5 s）；**且**
     - `first_step_ratio = first_step_s / denoise_high_step_p50_s ≤ WARM_FIRST_STEP_RATIO`（默认 1.5）。
   - 两个信号都缺 → `is_warm=null`（未知）；任一为假 → `is_warm=false`（含冷启动代价），该档用**该档自己的**冷启动代价扣除后参与比较并在报告标注，或重跑该档。
   - 报告按档统计 热 / 冷 / 未知，并展示 `first_step_ratio` 列。

4. **缓存策略待验证（一致性风险）**
   - 事实：本机 ComfyUI 默认 `CacheType.RAM_PRESSURE`（`~/comfyui-bench/main.py:352`），只有显式加 `--cache-classic` / `--cache-lru N` / `--cache-none` 才换；该模式下每个节点执行完按可用内存释放缓存，`cache_ram` 默认 = `min(10, max(2, 10% × 总内存))`，64GB 上约 **6.4 GB**，可用内存低于它就释放缓存、调 `free_pins`，严重时卸载模型。
   - 本任务占 40–55GB / 64GB，再叠 stressor（尤其 memory 探索档），**任何一档都可能被驱逐模型**，不只是 baseline。
   - 可选对策：启动加 `--cache-classic` 或 `--cache-lru N` 降低被动释放概率；代价是内存占用更高、OOM / swap 风险上升。
   - **先验证再决定**（冒烟阶段 A/B）：预热后连跑 2 条，看第 2 条的 `load_s` 与 `is_warm`、e2e 是否明显下降；据此决定正式 sweep 是否改缓存参数（待拍板 D5）。

5. **兜底（仅当出现含加载档时）**：对该档做归一化——A 忽略（扣该档自己的 `model_load_s`）或 B 补齐（其余档加同一 `model_load_s`）；`video_sec_per_hour` 随所选口径换算，报告写明。

6. **时间预算**：13 档 × 1 条（≈82 分钟/条，按 12-14 实测稳态步外推）+ 预热条 1 条（10 步 ≈21 分钟）→ 合计 **≈18 小时**（外推）。

### 5.3 分段计时与逐步耗时（`/ws` 事件，已实现）

`model_load_s`（**仅预热条 / 被驱逐的档产生，不计入分段**）→ `text_encode_s` → `first_step_s`（**首次去噪耗时**，prefill 侧，独立记录）→ `denoise_high_noise_s` → `expert_switch_s`（双专家特有）→ `denoise_low_noise_s` → `vae_decode_s`（3D VAE 单独记）→ `save_s`（视频编码，**CPU 档最敏感**）→ `end_to_end_s`

- **数据源**：ComfyUI 的 `/history` 里只有 `execution_start` / `execution_cached` / `execution_success` / `execution_error` / `execution_interrupted`，**没有逐节点 `executing` 事件**（逐节点只走 WebSocket）；因此 `bench_t2v.py` 用提交时的 `client_id` 订阅 `ws://<host>/ws?clientId=`，从 `executing` 还原**节点级**耗时、从 `progress`（`value/max/node`）还原**逐步**耗时（`first_step_s`、`denoise_high/low_step_p50|p95`、`denoise_step_p50|p95`）。
- **权重载入发生在首个采样步内**（不在 loader 节点）：因此 `first_step_s` 是冷启动/驱逐代价的主要体现，`first_step_ratio` 是热启动校验的主信号。
- **实现**：仅标准库
- **现状缺口已闭环**：冒烟记录里 `node_timings: []`、分段全 null 的原因已定位并修复（数据源缺失 → 改 `/ws`）；**仍需在远端用 1 条短跑实测确认事件齐全**（见 §6 阶段 2）。

### 5.4 资源与可靠性（每档必记）

| 类别 | 指标 |
|---|---|
| 内存 | 峰值统一内存、进程 RSS、**Δswap**、**available 最低值**、compressor 峰值 |
| GPU / 竞争 | GPU 忙时占比（按实际推理进程匹配）、stressor **achieved vs target** |
| 可靠性 | 失败率、OOM 次数、超时、重试次数（失败显式写 `error`，不静默丢弃） |
| 预热 / 校验 | sweep 前预热 1 条（`$OUT/prewarm/`，不计档位）；每档 `is_warm`（`load_s ≤ 阈值` **且** `first_step_ratio ≤ 1.5`）、`first_step_ratio`、`loader_node_count`、`timing_source`、`ws_event_count` |
| 产物 | 视频路径 + `output_sha256`（**仅文件字节指纹，限制见下**） |

> **`output_sha256` 的限制（必须写进报告）**：Hash 只能证明**文件内容是否逐字节一致**，**不能说明画面质量是否一致**——Hash 相同 ≠ 画质相同，Hash 不同 ≠ 画质下降（可能只是编码/数值噪声）。本期**不评质量**，因此**不得**把 Hash 一致性当作模型质量的判定条件；它只用于产物可复现与跨档文件比对。

### 5.5 文本线指标中**不适用**的（差异说明）

| 文本线 | 生视频线 | 原因 |
|---|---|---|
| TTFT / TPOT 本身 | 改用 `first_step_s` / `denoise_step_s` | 扩散管线没有 token 生成 |
| tok/s | 改用**视频秒吞吐量（视频秒/小时）**，辅以条/小时、RTF、steps/s | 输出是视频不是 token |
| 并发阶梯 2 / 4 / 8 | 单并发 batch=1 | 双专家 + T5 已把 64GB 占满 |
| 准确率 / 判分 | **本期不评质量** | 无标准答案；质量线已从本方案移除 |
| 固定 15 题 | 1 题 | 单条数十分钟级；n=1 无方差，需末尾 baseline 复测 |
| 内存只作旁证 | 内存 / swap 是**主变量** | 40–55GB / 64GB，已逼近上限 |
| 失败 = HTTP 错误 | 失败 = OOM / swap 抖动 / 小时级超时 | 显式记 `error` |

### 5.6 与文本线**保持一致**的部分（便于横向对照）

13 档定义与 stressor 语义（baseline + CPU/GPU/带宽 × 20/40/60/80；**GPU 档是 duty% 不是利用率**）、单并发 batch=1、`monitor_machine.py` 采样、报告样式、以 baseline 为基准的 **Δ% 与每 10% 档位退化斜率**。

## 6. 实验设计

| 阶段 | 内容 | 产出 |
|---|---|---|
| 0 前置（R0） | 进程 / 端口 8188 / 磁盘 / 内存 / swap / 清单 / 校准曲线 / 权重 sha256 / **确认 ComfyUI 以 `--cache-none` 启动（日志含 `Disabling intermediate node cache.`）** | 机器空闲、无残留 stressor、缓存已禁用 |
| 1 同步（R2） | 本地脚本同步到远端 `~/LLMEval`（**远端仍是 `6dc13ab` 旧版**，本地已到 `0df146b` + 本轮改造），`rsync` 不带 `--delete`、不覆盖远端未跟踪文件 | 远端脚本与本文口径一致 |
| 2 冒烟（R2） | **先 1 条 10 步短跑**验证 `/ws` 分段计时与 `is_warm` 字段是否齐全（≈20 分钟）；再按正式口径 **33 帧 × 20 步**跑 4 档（`SWEEP_MODE=smoke`：baseline + cpu60 + gpu60 + bandwidth60，每档 1 条 + 预热条） | 实测单条耗时、峰值内存、分段字段完整性；给出缓存参数建议 |
| 3 性能 sweep（R2） | **预热条 1 条**（`PREWARM=1`，`$OUT/prewarm/`，不计档位）+ 13 档 × 1 题，**每档 1 条**（`WARMUP=0`） | 每档 `workload.jsonl`（含分段计时、逐步 p50/p95、`is_warm`）+ 视频 + `output_sha256` |
| 4 报告（R1） | CSV/JSONL + HTML 报告，图与数成组更新 | `docs/Wan2.2-T2V-A14B-<TS>-stress-sweep_评测总结报告.html` |

**时间预算（外推）**：12-14 实测稳态 ≈118–122 s/步 → 20 步 ≈39 分钟 + 文本编码 11 s + VAE 8 s + 落盘/切换 ≈1 s ≈ **40 分钟/条** → 13 档 × 1 条 ≈8.7 小时，另加预热条 1 条（10 步 ≈20 分钟）→ 合计 **≈9 小时**。叠 stressor 的档位会略慢（cpu60 实测 130 s/it，+10%）。

## 7. 最重要的 6 个点（红线）

1. **口径先冻结**：33 帧 / **20 步**（split_step 18 = 高噪 18 + 低噪 2）/ 832×480 / Q4_K_M / seed 42 / `--fast-disk` **+ `--cache-none`**。81 帧与 Q8_0 不进正式档；**缓存不关会让第 2 档起全部命中缓存**。
2. **内存是生死线**：必开 `--fast-disk`（Δswap 40.7GB → 4.9GB，available 最低 1.8 → 10.2 GiB）；逐档记 Δswap / available / compressor；后续降内存走两段/三段式（`SaveLatent`/`LoadLatent` + 段间 `/free`）。
3. **时间预算决定可行性**：每档只跑 1 条 + 预热条 1 条（合计 ≈18 小时，外推）；先 4 档冒烟校准单条耗时，再决定是否跑全量；机器互斥，不与文本线同时跑。
4. **预热与双判据 `is_warm` 校验必须落地**：预热条不进档位统计；每档必须同时满足 `load_s ≤ 阈值` 与 `first_step_ratio ≤ 1.5`（loader 节点耗时不含权重载入，单看它会误判），含冷启动代价的档需扣除或重跑；分段计时（主指标，来自 `/ws`）不能是 `null`。
5. **不混标**：≠ I2V-A14B、≠ 稠密 14B；Q4_K_M vs Q8_0、基础步数 vs Lightning 4 步 LoRA 一律分报告。
6. **脚本与环境先对齐**：远端脚本与本地一致（已 rsync 校验）；采样口径（cfg / shift / boundary）仍须与官方核对后逐条写入记录；`negative_prompt` 已定为官方默认。

## 8. 待拍板

| # | 决策 | 建议 |
|---|---|---|
| ~~D1~~ | ~~正式档步数~~ | **已定：33 帧 × 20 步**（split_step 18，加速口径）；13 档 × 1 条 + 预热条 1 条，全量外推 ≈9 小时 |
| D2 | 是否加 memory 探索档 | 建议加「baseline vs memory +6GiB」一组；生视频内存受限，不能照搬文本线「内存几乎无影响」的结论 |
| D3 | 远端脚本同步方式 | `rsync`（不带 `--delete`）同步本地已提交版本，不覆盖远端已有产物 |
| D4 | 质量线是否二期再做 | 本期已移除；如需补，走 VBench 子集 + 辅助模型下载（数 GB，R2），另立文档 |
| D5 | 是否调整 ComfyUI 缓存策略 | 默认 RAM_PRESSURE 在 40–55GB / 64GB 下可能驱逐模型；建议冒烟阶段 A/B（预热后连跑 2 条，看第 2 条是否出现 loader、e2e 是否下降）后再决定是否加 `--cache-classic` / `--cache-lru N`；**未验证前不改** |
| D6 | 出现含加载档时怎么处理 | 建议先重跑该档一次；仍出现 loader 则扣**该档自己的** `model_load_s` 并在报告标注；不用 baseline 的加载时间去补其他档 |

---

## 附：与既有文档的差异说明

- 帧数/步数：SOP 与评审方案已同步为 **33 帧 × 20 步**（官方 frame_num=81、sample_steps=40；我们因时间降为 33×20）。
- 质量评测：评审方案 §4.2 / §4.4 / §5.4 的 VBench、VLM 裁判、人工抽检与画面一致性闸门**本期不纳入**；`output_sha256` 仅作文件字节指纹，**不构成质量判定**（§5.4）。
- **负向提示词来源（2026-12-14 核对）**：`Wan-Video/Wan2.2` @ main `wan/configs/shared_config.py:19` → `wan_shared_cfg.sample_neg_prompt` = `色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走`（137 字）；已作为 `stress_sweep_t2v.sh` 的 `NEGATIVE_PROMPT` 默认值。
- **12-14 缓存命中事故（已修复）**：
- **12-14 短跑实测（33 帧 × 10 步，冷启动首条）**：
- **本轮已完成的改造（2026-12-14）**：
- 热启动口径依据：
- 冒烟产物 `prompt_id=t2v_fixed_01`
- 本文未执行任何远端写操作；仅做只读核查。
