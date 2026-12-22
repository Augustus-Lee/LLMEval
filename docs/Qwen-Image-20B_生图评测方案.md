# Qwen-Image 20B 生图评测方案（一页版 · 性能口径）

> 版本：**v1.2**｜修订日期：2026-12-21（Asia/Shanghai）｜上一版：v1.1（2026-12-21）
> 状态：**权重已就绪 + 冒烟已跑通，待正式 sweep**（v1.0 时为「待评审」）
> 范围：**只评生图性能**（Qwen-Image 20B 文生图的时延 / 吞吐 / 资源）。质量线（GenEval / DPG-Bench / CVTG-2K 判分）列二期；本期只做**跨档画面一致性闸门**（§5.5）。生视频口径见 `docs/Wan2.2-T2V-A14B_生视频评测方案.md`（v1.10）。
> 依据：`docs/生图生视频_资源竞争评测_评审方案.md`（v1.1）、`docs/生图生视频_资源竞争评测_操作SOP.md`、`docs/Qwen-Image与Wan2.2_生图生视频评测设计方案.md`、`docs/Wan2.2-T2V-A14B_资源竞争评测报告_20261215.md`（12-15 复盘）。
> 事实来源：2026-12-16 远端只读核查（R0）；**2026-12-17 权重下载、2026-12-21 `mflux-save` 8bit 量化 + 1024²×30 步冒烟 + 清理策略 A/B（均为 R2，已执行）**；本地代码核对；远端 `~/mflux-bench-venv` 内 mflux 0.24.0 源码通读。
> 数字纪律：标「预估 / 外推」者**不是实测值**；**标注「实测」者来自 2026-12-21 冒烟**（`~/t2i_smoke/`）。缺失字段保持 `null`，不补 0、不估算。
> **v1.2 相对 v1.1 的变化（口径调整）**：正式口径由「30 步 / 10 题」改为「**20 步 / 6 题**（每评测集 2 条，分层抽样）」——
> 性能测试不评画质，20 步 + 6 题把 13 档从 ≈15.7 h 压到 **≈7.2 h**；**与 30 步 / 10 题的旧数据不可混比**（旧数据见附 D，标为口径 A）。
> v1.1 相对 v1.0 的变化：权重状态更新为已就绪；内存/时间预算由预估改为实测；**内存机制由「门槛+看门狗+污染重跑」改为「只记录、不拦截」**；计时实现与 harness 落地状态更新；新增 12-21 冒烟与 A/B 记录（附 D）。

---

## 0. 一页结论

1. **框架已就绪**：`~/mflux-bench-venv`（2026-12-10 建）已装 **mflux 0.24.0**（Python 3.14.8 + mlx / mlx-metal 0.32.5 + numpy 2.5.5）；入口 `QwenImage(...)` / `generate_image(...)` + callbacks，**无服务端口**（进程内调用）。
2. **权重已就绪（实测）**：
   - bf16 原版 `Qwen/Qwen-Image`（2025-08）：**32 文件 / 57.70 GB**（57,704,595,508 B），2026-12-17 下载完成（`done=32 fail=0`，逐文件 sha256 校验通过），`mflux-check` **pass**。
   - 8bit 预量化（`mflux-save`，2026-12-21 14:20:24→14:20:37，**约 13 s**）：**25 文件 / 36.12 GB**（36,119,531,161 B），`mflux-check` **pass / format: mflux**，`sha256_results.tsv` 留档（25 行 + 抽 2 文件复核 OK）。
3. **三个口径陷阱（执行前必读）**：① mflux 0.24.0 的 `qwen-image` 别名**默认指向 `Qwen/Qwen-Image-2512`**，不显式传 `model_path` 就会评错模型；② 文本编码器**不量化**（`skip_quantization=True`），`--quantize 8` 只量化 DiT；③ mflux 默认 `MemorySaver` 会在首图前**删掉文本编码器**，多 prompt 的 harness 直接注册会让第 2 条崩（我们的 harness 自管回调，不注册它）。
4. **远端已有的生图权重不是目标模型**：`~/qwen-image-bench/models-mlx` 是 **Qwen-Image-2.1-Turbo MLX-Serve 8bit**（他人任务资产）→ **只读不动、严禁混用/混标**。
5. **正式口径（v1.2）**：1024×1024、**20 步**、guidance **4.0**、scheduler `linear`、negative prompt `" "`、seed 内联、batch=1、**13 档 ×（1 预热图 + 6 计分图）**；DiT 8bit + TE bf16。
6. **指标对应**：prefill → `text_encode_s` + `first_step_s`；decode → `denoise_step_s` p50/p95（**主口径 = step p50**）；吞吐 → 张/小时 + 百万像素/小时；无 token，tok/s、并发阶梯、准确率不适用。
7. **计时实现已落地并真机验证**：`tools/bench_t2i.py` v2 的 3 个 hook + `TimingCallback` 在真实 mflux 上**全部生效、字段全非 `null`**（`timing_source=mflux_callbacks`）。
8. **冷热口径**：mflux 进程内 → **每档新起进程 → 每档必然冷启动**（生视频那种 sweep 级预热条不成立）。方案：每档 `model_load_s` 单列 + **1 张预热图（不计分）** + 10 张计分图；`is_warm` 双判据 + `excess_s` 记录。
9. **画面一致性闸门**：必须**关闭 EXIF/元数据嵌入**（`ImageUtil.embed_metadata_enabled = False`），同时记 `pixel_sha256`；二级判据 SSIM/PSNR。
10. **时间预算**：step p50 **≈11.9 s**（30 步实测；20 步下预期一致，**待冒烟确认**）。
    - 旧口径 A（30 步 / 10 题，**实测**）：每张 6.30–6.64 min，一档 71.0 min，13 档 ≈15.7 h。
    - **新口径（20 步 / 6 题，外推）**：每张 ≈4.5 min，一档（1+6 张）**≈33 min**，13 档 ≈ **7.2 h**。
    - 50 步（官方口径）≈ 25 h（不建议用于性能 sweep）。
11. **内存（实测）**：`mlx_peak` **47.96–47.97 GiB**（v1.0 预估 40–45 GB，**实测偏高**）、进程 `peak_rss` 22.57 GiB。**A/B 已证明每张后的 `gc.collect() + mx.clear_cache()` 必须保留** —— 去掉 `clear_cache` 会让 e2e +60 s、swap 从 ~3 GB 涨到 **31 GB**（详见附 D）。
12. **内存机制改为「只记录、不拦截」（2026-12-21 决定）**：不做门槛跳档、不做看门狗杀 bench、不保留 `contaminated_` 现场、不重跑；档前采样 / 档内观测 / 档后指标全部写进 `run.log` 与 `<unit>/mem_metrics.json`，报告阶段**标注但不跳过任何档位**。
13. **机器前置**：`mlx_lm.server`（8081，非本任务启动）已按**精确 PID** 停掉（用户授权），释放 compressor 14.8→0.4 GiB、swap 6.1→2.5 GB、available 26.7→41.5 GiB；其余常驻服务（`qwen4-vl/proxy.py`:8092、ollama:11440、NVIDIA PAIR:8080/11434/1234/14318–14323 等）**一律不动**。

---

## 1. 评什么（模型口径）

| 项 | 口径 |
|---|---|
| 模型 | **Qwen-Image 20B（文生图，原版 2025-08）**：`Qwen/Qwen-Image` |
| 结构 | MMDiT 扩散主干 **20B**（60 层 / 24 头 / head_dim 128 / joint_attention_dim 3584 / patch 2 / in_channels 64）+ **Qwen2.5-VL-7B 文本编码器**（bf16）+ Qwen-Image VAE（16 通道） |
| 易混点 | **≠ Qwen-Image-2512**（mflux 0.24.0 `qwen-image` 别名的默认指向）；**≠ Qwen-Image-2.1 / 2.1-Turbo**（远端 `~/qwen-image-bench/models-mlx` 即 2.1-Turbo）；**≠ Qwen-Image-Edit** |
| 机器 | `macmini-m5-jiuwen`（M5 Pro，18 核 CPU，20 核 GPU，64 GB 统一内存，macOS 27.2）；换机需重跑前置检查与带宽校准 |
| 固定题 | 性能 **6 题（v1.2 默认）**：`results/t2i_fixed6_v2.jsonl` —— 从官方 v2 的 10 条里**按类别分层**抽：GenEval 2（single_object 1 + two_object 1）+ DPG-Bench 2 + CVTG-2K 2；seed 沿用原值（42/44/46/47/49/50），prompt 逐字不改；只读共享输入，**不覆盖**。<br>10 题版 `results/t2i_fixed10_v2.jsonl` 保留（GenEval 4 + DPG 3 + CVTG 3），需要时 `MANIFEST=...` 覆盖；ChineseWord 自建默认丢弃 |
| 质量 | **本期不评**；只做像素级一致性闸门（§5.5） |

> 清单核对（2026-12-21）：10 条 prompt **全部唯一**、prompt_id 唯一、与预热图 prompt 无重叠；10/10 能在 `datasets/subsets/{geneval,dpg,cvtg}_subset.jsonl` 逐字命中；本地与远端清单 md5 一致（`d6675199…`）。**注意**：这是官方集的**抽样子集**，不是官方全量；seed 为本项目内联；本地子集与上游官方发布的逐字一致性本次未核对（`datasets/` 不入库）。

## 2. 用什么推理框架

### 2.1 现状（2026-12-21 已核实）

| 项 | 值 |
|---|---|
| 框架 | **mflux 0.24.0**（MLX 原生，第三方开源 MIT），`~/mflux-bench-venv`（2026-12-10 建） |
| 运行时 | Python 3.14.8 + mlx / mlx-metal 0.32.5 + numpy 2.5.5 + transformers 5.24.1 + tokenizers 0.23.3 + safetensors 0.8.0 |
| 图像 / 数值 | pillow 13.0.0、opencv-python 5.1.0.95、matplotlib 3.11.2；**无 psutil / scipy / skimage**（SSIM/PSNR 用 cv2 + numpy 自实现） |
| 服务 | **无监听端口**；进程内 Python API，每档一个进程 |
| 入口（已核实） | `QwenImage(quantize=8, model_path=..., model_config=ModelConfig.qwen_image())` → `generate_image(seed, prompt, num_inference_steps, height, width, guidance, scheduler, negative_prompt)` → `GeneratedImage` |
| CLI（已核实） | `mflux-generate-qwen` / `mflux-save`（预量化落盘）/ `mflux-check model <path>`（包校验）/ `mflux-capabilities` |
| 为什么不选别的 | ComfyUI 生图走 GGUF/fp8 需另备权重与 workflow，且放弃 MLX 原生口径；官方 diffusers 在 MPS 上 bf16（DiT 40.86 GB + TE 16.58 GB）内存过紧；远端 `mlx-serve` 路线只针对 2.1-Turbo（他人环境，不动） |

### 2.2 ⚠ 三个已核实的口径陷阱（执行前必读）

1. **别名陷阱**：`qwen-image` 别名 → `Qwen/Qwen-Image-2512`。harness 必须 `model_path=<原版本地目录>`，并把 repo / revision / 文件 sha256 写进 `env.json` 与逐条记录。
2. **文本编码器不量化**：`QwenWeightDefinition` 中 text_encoder 为 `skip_quantization=True`、`precision=bfloat16` → `--quantize 8` **只量化 DiT**；内存预算必须按此计算（§3.4）。
3. **默认 `MemorySaver` 会删文本编码器**：多 prompt 的 harness 若注册默认 MemorySaver，**第 2 条 prompt 编码时直接崩**。必须自管回调（§5.3）：TE 常驻 + 每张结束 `gc.collect(); mx.clear_cache()`（**clear_cache 必须保留**，见附 D）。

## 3. 权重与环境

### 3.1 远端现状（2026-12-21）

| 项 | 状态 |
|---|---|
| `~/mflux-bench-venv` | ✅ 已存在（mflux 0.24.0） |
| `~/Models/Qwen-Image-bf16/` | ✅ **已下载**（2026-12-17）：32 文件 / 57.70 GB，逐文件 sha256 校验通过（`download.log`: `done=32 fail=0`），`mflux-check` pass |
| `~/Models/Qwen-Image-8bit/` | ✅ **已生成**（2026-12-21 `mflux-save`）：25 文件 / 36.12 GB，`mflux-check` pass（format: mflux），`sha256_results.tsv` 留档 |
| `~/qwen-image-bench/models-mlx` | ⚠ **Qwen-Image-2.1-Turbo MLX-Serve 8bit**（17 GB，他人任务资产）→ **只读不动、不混用** |
| 常驻内存大户 | `mlx_lm.server`（8081）**已按精确 PID 停掉**（用户授权）；其余常驻服务不动 |
| 磁盘 | 根卷可用 **241 GiB**（8bit 产物落盘后） |
| 带宽校准曲线 | 只在 `~/AA/results/bandwidth_calibration_clean.json` → 绝对路径**只读引用**，勿复制覆盖 |

### 3.2 权重清单（实测）

| 包 | 文件数 | 大小 | 校验 |
|---|---:|---|---|
| `Qwen-Image-bf16`（ModelScope `Qwen/Qwen-Image`，`master@ea93a423`） | 32 | **57.70 GB**（57,704,595,508 B） | 逐文件 sha256（下载脚本内联清单）；`mflux-check` pass / safetensors |
| `Qwen-Image-8bit`（`mflux-save --quantize 8`） | 25 | **36.12 GB**（36,119,531,161 B / 33.64 GiB） | `mflux-check` pass / format mflux；`sha256_results.tsv`（25 行，抽 2 文件复核 OK） |

8bit 产物构成（实测）：`transformer/` **20 GiB**（q8，11 分片）、`text_encoder/` **13 GiB**（bf16，7 分片）、`vae/` 242 MB、`tokenizer/` 11 MB、`mflux_model.json`。

> **两处与 v1.0 预估不同**：① 产物 36.12 GB < 预估 ≈38 GB；② **text_encoder 只有 13 GiB**（bf16 原包 15 GiB）—— mflux 的 txt2img 文本编码器不保留 Qwen2.5-VL 的视觉塔权重（只有 edit 变体才挂 `VisionTransformer`）。

### 3.3 量化落盘（已完成，命令留档）

```bash
~/mflux-bench-venv/bin/mflux-check model ~/Models/Qwen-Image-bf16            # pass
~/mflux-bench-venv/bin/mflux-save --model ~/Models/Qwen-Image-bf16 \
  --base-model qwen-image --quantize 8 --path ~/Models/Qwen-Image-8bit       # 14:20:24 → 14:20:37
~/mflux-bench-venv/bin/mflux-check model ~/Models/Qwen-Image-8bit            # pass / mflux / 36.11 GB
```

⚠️ **`mflux_model.json` 的 `upstream.repo_id / revision` 都是 `null`**（因为传的是本地路径），只记了 `base_model: qwen-image` / `quantize: 8` / `mflux_version: 0.24.0` / `text_encoders: ["qwen2_5_vl"]` → **repo / revision 必须由我们显式留档**：bench 传 `--model-repo Qwen/Qwen-Image --model-revision ea93a423`，并写进 `env.json`。

> `--base-model qwen-image` 用的是 mflux 0.24.0 里指向 2512 的别名配置，但**权重走显式本地路径**，它只决定架构/配置。原版权重在该配置下**已验证可加载、可出图**（附 D），「`strict=False` 静默漏键」的未核实项可结案（人工查看 `geneval_00_1` 画面正常）。

### 3.4 内存预算（实测，替换 v1.0 预估）

| 项 | v1.0 预估 | **2026-12-21 实测** |
|---|---|---|
| `mlx_peak_memory_gb` | ≈40–45 GB | **47.96–47.97 GiB** |
| 进程 `peak_rss_gb` | — | **22.57 GiB** |
| TE 常驻 | 16.58 GB（bf16） | **13 GiB**（8bit 包内，txt2img 不含视觉塔） |
| 64 GB 判断 | ⚠ 可行但紧 | ⚠ **更紧**：47.96 + 系统 wired ≈15 ≈ 63 GiB / 64 GiB → 首步换页风险真实存在 |

## 4. 生成口径（同题配对锁定）

| 项 | 正式口径 | 官方口径 | 依据 / 差异 |
|---|---|---|---|
| 权重 | `Qwen/Qwen-Image`（2025-08）bf16 → `mflux-save` 8bit | 同 | **显式 `model_path`，不用 `qwen-image` 别名** |
| 量化 | DiT 8bit（group 64）；**TE bf16 不量化** | — | mflux `QwenWeightDefinition`（§2.2-2） |
| 分辨率 | **1024×1024** | 1:1 = 1328×1328 | 1024² → 4096 latent token，1328² → 6889（×1.68） |
| 步数 | **20**（v1.2） | **50** | 13 档同口径；性能测试不评画质，20 步 + 6 题把 13 档压到 ≈7.2 h（30 步 / 10 题为旧口径 A，**不可混比**）；质量线二期用官方 50 步 |
| guidance | **4.0**（true CFG） | **4.0** | mflux API 默认 4.0；**CLI 默认 3.5 → 必须显式传 4.0** |
| 调度器 | `linear` | `FlowMatchEulerDiscreteScheduler`（dynamic shifting） | 已逐项核对官方 `base_shift 0.5 / max_shift 0.9 / base_image_seq_len 256 / max_image_seq_len 8192 / shift_terminal 0.02 / exponential` 与 mflux 一致 |
| 每步前向 | **2 次**（cond + uncond） | 同 | `QwenImage.generate_image` 循环内两次 `self.transformer(...)` |
| negative prompt | **`" "`（单空格）** | `" "` | 显式传 `" "` 避免歧义 |
| positive magic 后缀 | **不追加** | 官方示例追加 `", Ultra HD, 4K, cinematic composition."` | 清单是官方 benchmark prompt，逐字不改；报告注明差异 |
| seed | 清单内联 42–51 | — | 跨档同 `prompt_id` + seed |
| 并发 / batch | 1 / 1 | — | 64 GB 下不做并发阶梯 |
| 预热图 | 每档 1 张：固定 prompt `a photo of a red apple on a wooden table`、seed 1000、同分辨率 / 步数 / guidance；**不计入任何统计** | — | 与 10 条计分题不重叠，避免命中 `prompt_cache`（缓存键 = 正向+负向 prompt 组合） |
| 每张后清理 | `gc.collect()` + `mx.clear_cache()`（`--image-cleanup gc-cache`，**默认且必须保留**） | — | 附 D 的 A/B 证明：去掉 `clear_cache` → e2e +60 s、swap 3→31 GB |
| 落盘 | PNG，**关闭 EXIF / 元数据嵌入** + `overwrite=True` | — | mflux 默认把含 `created_at` / `generation_time_seconds` 的 JSON 嵌进 PNG，同像素文件 sha256 也会不同 |

## 5. 性能评测指标：对应文本线的 prefill / decode（重点）

### 5.1 核心对应关系

| 文本线 | 生图线对应指标 | 口径定义 | 实测（**口径 A**：1024²/30 步，附 D） |
|---|---|---|---|
| **prefill** | **`text_encode_s`** + **`first_step_s`** | `text_encode_s` = 正 + 负两条 prompt 编码（**强制 `mx.eval` 后**才停表）；`first_step_s` = 循环起点 → 第 1 个 in-loop 时间戳 | text_encode 1.57–18.22 s（中位 2.09）；first_step 22.06–40.91 s（预热图 14.14） |
| **decode** | **`denoise_step_s` p50 / p95（主口径 = step p50）** | 每步 = 2 次 20B 前向；p50 / p95 **排除首步** | **p50 11.51–12.01 s（中位 11.92）**；p95 11.71–12.17 s |
| **吞吐 tok/s** | **`images_per_hour`（主）**、`megapixels_per_hour`、`steps_per_s` | `n_ok / Σ end_to_end_s × 3600`；MP/h = 张/h × 1.048576（1024²） | 每张 6.30–6.64 min → ≈9.2 张/小时（单并发） |
| 端到端 e2e（非重点） | `end_to_end_s`（= 生成 + PNG 落盘） | 另记 `generate_s`（不含落盘）与 `save_s` | e2e 377.8–398.6 s（中位 390.4）；save ≤0.085 s |
| 稳态校验 | **`excess_s = denoise_total_s − steps × step_p50`** | 衡量「相对自身稳态步时的额外停顿」 | 档均值 **22.89 s**（max 28.49；预热图 0.64）→ **仅记录，不判污染** |

### 5.2 冷 / 热口径：每档 1 张预热图 + 10 张计分图（与生视频不同）

**事实**：mflux 是**进程内**模型，每档新起进程 → **每档必然冷启动**；生视频那种「sweep 前 1 条预热条 → 13 档全热」在这里**不成立**（没有常驻服务）。

1. 每档顺序：`model_load_s`（单列，不进 e2e）→ **预热图 1 张（不计分，落 `<unit>/bench/warmup/`）** → 计分图 10 张（`workload.jsonl`）。
2. `WARMUP=1`（默认）；**没有** sweep 级 `PREWARM`；档间 `COOLDOWN_S=60`，档间**不重启任何服务**（本来就没有）。
3. **双判据（只用于标注，不拦截）**：
   - 逐张：`first_step_ratio = first_step_s / denoise_step_p50_s ≤ WARM_FIRST_STEP_RATIO`（默认 1.5）；
   - 档级：`first_image_ratio = 预热图 e2e / 计分图 e2e 中位数 ≤ WARM_FIRST_IMAGE_RATIO`（默认 1.5）；
   - 追加记录 `excess_s`（单张与档均值），**不再据此判污染/重跑**（§5.4）。

**实测暴露的判据局限（重要）**：12-21 冒烟中档级 `first_image_ratio = 0.919 → tier_is_warm = true`，但**逐张 10/10 计分图 `is_warm = False`**（`first_step_ratio` 1.87–3.44，首步 22–41 s vs 预热图 14.1 s）。即 `first_image_ratio` **抓不到「每张首步都被拉长」这种 per-image 效应**（预热图本身反而更快）。→ 建议报告阶段补一条标注指标：**计分图 `first_step_ratio` 中位数**（本轮实测 **3.05**），与 `excess` 均值一起作为「内存压力」标注，**不跳过任何档位**。

### 5.3 分段计时实现（已落地，真机验证非 `null`）

- **三个 hook**（`tools/bench_t2i.py` v2 已实现）：
  1. 包装 `QwenPromptEncoder.encode_prompt`：调用原函数后 `mx.eval(prompt_embeds, prompt_mask, neg_embeds, neg_mask)` 再停表；
  2. 自定义 `TimingCallback` 注册到 `model.callbacks`：`call_before_loop` 记循环起点；`call_in_loop` **先 `mx.eval(latents)` 再取时间戳**（mflux 是在 `ctx.in_loop(...)` **之后**才 `mx.eval(latents)`）；`call_after_loop` 记循环终点；
  3. 包装 `VAEUtil.decode`（计时 + `mx.eval(decoded)`）；`ImageUtil.to_image` **只计时不 eval**（返回的是 `GeneratedImage`，不是 mx 数组，eval 会直接抛错）。
- **回调签名**：mflux 用**关键字传参**（`seed=/prompt=/latents=/config=/time_steps=`），实现已按 0.24.0 源码对齐。
- **不注册默认 `MemorySaver`**（§2.2-3）；每张结束 `gc.collect(); mx.clear_cache()`（策略可用 `--image-cleanup {gc-cache,gc,none}` 切换，**默认 `gc-cache`**）；每张开始 `mx.reset_peak_memory()`，结束记 `mlx_peak_memory_gb` / `mlx_active_memory_gb`，进程级记 `ru_maxrss`。
- `timing_source = "mflux_callbacks"`；任一 hook 缺失 → 对应字段 `null` + `timing_source=partial:...`（不估算）。**12-21 冒烟：11/11 条全为 `mflux_callbacks`，字段全非 `null`**。

⚠️ **`model_load_s` 口径失真（实测 0.911 s）**：safetensors 是 **mmap 惰性加载**，36 GB 权重的真实换入代价被摊到第一张图（预热图首步 14.14 s）。→ 报告里**不得**把 `model_load_s` 当「加载耗时」；如需单独量化，应加显式 `mx.eval` 预热或改口径（待办）。

### 5.4 资源与可靠性（每档必记；**内存只记录、不拦截**）

| 类别 | 指标 | 处置 |
|---|---|---|
| 内存 | 峰值统一内存、进程 RSS、**Δswap**、**available 最低值**、compressor 峰值、MLX peak / active memory | 记录 |
| 档前采样 | available / wired 是否达参考门槛（24 / 16 GiB） | **只记录**（`mem_metrics.json.gate`），**不等待、不跳档** |
| 档内观测 | available 是否持续 < 4 GiB 达 120 s | **只记录**（`watchdog.low_mem_observed` + `watchdog.log`），**不终止 bench** |
| 档后指标 | Δswapins（页）、`excess` 均值 / 最大值 | **只记录 + 标注**（`flags`），**不保留 `contaminated_` 现场、不重跑** |
| GPU / 竞争 | GPU 忙时占比（powermetrics / `gpu_stat_sampler.sh`，**系统级**，逐进程归因不可靠 → 只作旁证）、stressor **achieved vs target** | 记录 |
| 可靠性 | 失败率、OOM 次数、超时、重试次数（失败显式写 `error`，不静默丢弃） | 记录；`STOP_ON_FAIL=1` 才会中止整轮（默认 0） |
| 产物 | PNG 路径 + `output_sha256`（文件字节）+ **`pixel_sha256`（像素指纹）** | 记录 |

**`<unit>/mem_metrics.json` 字段**：`mode: "record_only"`、`gate{avail_gib, wired_gib, min_avail_gib, max_wired_gib, met}`、`swapin_pages`、`excess_mean_s`、`excess_max_s`、`watchdog_low_mem_observed`、`thresholds{...}`、`flags[]`（`gate_unmet` / `watchdog_low_mem` / `swapin_over` / `excess_over` / `excess_mean_over`）。

> **取消拦截的代价要知道**：污染档会**直接进报告**（不再有 `contaminated_` 前缀可供跳过）→ 归因时必须靠 `mem_metrics.json` + 逐条 `first_step_ratio` / `excess_s` 标注，报告脚本需要相应支持（见 §7 待办）。

### 5.5 跨档画面一致性闸门（本期唯一的「质量」交付）

1. **一级（零成本）**：跨 13 档比较同一 `prompt_id` 的 **`pixel_sha256`**（PIL `tobytes()` 的 sha256）。全一致 → 竞争**不改变画面**，质量线只需在 baseline 评一次。
2. **二级（本地可算）**：与 baseline 同题算 **SSIM / PSNR**（cv2 + numpy 自实现；skimage 不可用）。
3. **三级（仅当二级显示实质差异）**：二期对该档加 OCR / VLM / 官方检测器判分。

> **必须关闭 EXIF**：mflux 的 `GeneratedImage.save()` 默认把 `_get_metadata()`（含 `created_at`、`generation_time_seconds`）以 EXIF UserComment + MetadataBuilder 写进 PNG，**同像素文件的 sha256 也会不同**。因此：`ImageUtil.embed_metadata_enabled = False` + 同时记 `pixel_sha256`；`output_sha256` 只作文件字节指纹，**不得当画质判据**。（12-21 冒烟：11 张 `pixel_sha256` 与 `output_sha256` 全部唯一，符合"不同 prompt"的预期。）

### 5.6 文本线指标中不适用 / 保持一致的部分

| 文本线 | 生图线 | 原因 |
|---|---|---|
| TTFT / TPOT 本身 | 改用 `first_step_s` / `denoise_step_s` | 扩散管线没有 token 生成 |
| tok/s | 改用张/小时 + 百万像素/小时 | 输出是图片不是 token |
| 并发阶梯 2 / 4 / 8 | 单并发 batch=1 | 48 GiB 峰值已把 64 GB 占到紧 |
| 准确率 / 判分 | **本期不评质量** | 无标准答案；质量线列二期 |
| 固定 15 题 | 10 题 | 官方 v2 清单；**n=10 可给档内方差** |
| 内存只作旁证 | 内存 / swap 是**主变量** | 48 GiB / 64 GB，已逼近上限 |

**保持一致**：13 档定义与 stressor 语义（baseline + CPU/GPU/带宽 × 20/40/60/80；**GPU 档是 duty% 不是利用率**；带宽档 = 理论 **307 GB/s** 的百分比，`--bandwidth-mode mixed`，CPU `--reserve-cores 2`）、单并发 batch=1、`monitor_machine.py` 采样、报告样式、以 baseline 为基准的 **Δ% 与每 10% 档退化斜率**。

## 6. 实验设计

| 阶段 | 内容 | 级别 | 状态 |
|---|---|---|---|
| 0 前置 | 复查进程 / 端口 / 磁盘 / 内存 / swap / 清单 / 校准曲线；powermetrics（用户 `sudo`，AI 不代启） | R0 + 批准 | ✅ 已做（`mlx_lm.server` 已按精确 PID 停，用户授权） |
| 1 权重 | 下载 bf16 → `mflux-check` → `mflux-save` 8bit → `mflux-check` → **冒烟** | R2 | ✅ **已完成**（附 D） |
| 2 脚本 | `bench_t2i.py` v2、`stress_sweep_t2i.sh` v2、`snapshot_t2i_env.py`、测试；`compileall` + `unittest` | R1/R2 | ✅ **已完成**（报告脚本 t2i 补列仍待做） |
| 3 冒烟 | 4 档冒烟 sweep（baseline + cpu60 + gpu60 + bandwidth60） | R2 | ⬜ 待跑（单档冒烟已跑通） |
| 4 性能 sweep | **13 档 ×（1 预热 + 10 计分）** | R2 | ⬜ 待跑 |
| 5 闸门 + 报告 | 像素一致性（`pixel_sha256` / SSIM / PSNR）；`write_t2i_t2v_report.py --task t2i`；相邻档增量统计 | R1 | ⬜ 待做 |
| 6 二期（另立文档） | 质量线、memory 探索档、1328² 探索档、4bit 对照 | — | — |

**时间预算（实测，替换 v1.0 外推）**：

| 项 | 数值 |
|---|---|
| step p50 | **≈11.9 s**（30 步实测；20 步待冒烟确认） |
| 每张 e2e | 旧口径 A（30 步）**6.30–6.64 min**（实测）；新口径（20 步）**≈4.5 min**（外推） |
| 一档 | 旧口径 A（1+10 张）**71.0 min**（实测）；新口径（1+6 张）**≈33 min**（外推） |
| 13 档全量 | 旧口径 A ≈15.7 h；**新口径 ≈7.2 h**（均不含 stressor 减速 / 档间冷却 60 s × 12 / 异常重跑） |
| 50 步（官方） | ≈25 h（不建议用于性能 sweep） |

- 高压档（尤其带宽 80%）可能再 +50–70% → 整体墙钟再 +10–25%（**外推，非实测**）。
- 机器互斥：**不与生视频、文本线同时跑**。

## 7. 脚本改造清单（阶段 2）

| 文件 | 状态 | 说明 |
|---|---|---|
| `tools/bench_t2i.py` | ✅ **v2 已完成** | 真 `QwenImage` 入口 + 显式 `model_path`；3 个计时 hook；预热图；`is_warm` / `first_step_ratio` / `excess_s`；`pixel_sha256`；关 EXIF + `overwrite=True`；MLX 内存字段；失败显式 `error`；`run_summary.json`；逐条 `started_at_epoch/ended_at_epoch`；`--image-cleanup {gc-cache,gc,none}`；口径守卫（缺 `--model-path` / 未知 `--quant` / `batch≠1` / 分辨率非 16 倍数 → fail fast）；**任一计分图失败 → rc=1** |
| `tools/stress_sweep_t2i.sh` | ✅ **v2 已完成** | 默认 `MANIFEST=results/t2i_fixed6_v2.jsonl` / `EXPECT_N=6` / `STEPS=20`（v1.2 口径）；`SWEEP_MODE=smoke｜full｜units`；preflight（numpy+mlx、清单非空行=10、**权重目录存在**、校准曲线、产物可写、powermetrics 新鲜度、残留进程、磁盘/swap、bench `--dry-run`）；`env.json`；`WARMUP=1`；`COOLDOWN_S=60`；`sysmem_before/after`；**内存机制 = 只记录不拦截**（`<unit>/mem_metrics.json`）；`STOP_ON_FAIL`；**无末尾 baseline 复测**；`MONITOR_DURATION=14400` |
| `tools/snapshot_t2i_env.py` | ✅ **新建完成** | mflux / mlx / mlx-metal / numpy / transformers / tokenizers 版本、权重目录文件清单（可选 sha256）、清单 sha256、校准曲线路径 + sha256、口径参数 |
| `tools/write_t2i_t2v_report.py` | ⬜ **待做** | t2i 增列：张/小时、MP/小时、step p50 / p95 的档内中位数与 p95、`first_image_ratio`、**计分图 `first_step_ratio` 中位数**、`excess` 均值/最大值、像素一致性小节、**读 `mem_metrics.json` 做标注（不跳过单元）** |
| `tools/write_t2v_increment_report.py` | ⬜ 待做 | 泛化到 t2i（相邻档增量 20→40 / 40→60 / 60→80） |
| `tests/test_bench_t2i_t2v.py` | ✅ 已更新 | t2i 用例 6 → 30（含 hook 计时、EXIF 关闭、`pixel_sha256`、预热图不进 workload、缺 `--model-path` 报错、清理策略开关） |
| `tests/test_stress_sweep_scripts.py` | ✅ 已更新 | 新增 13 个**真跑脚本**的行为测试（假 PY + 临时产物）+ 3 个 snapshot 测试 |

**缓存防护（待加，3 层）**：① 启动时校验清单 prompt 无重复、且与预热 prompt 不重复 → 否则 rc=1；② `encode_prompt` hook 调用前查 `cache_key in prompt_cache`，逐条记 `prompt_cache_hit`，命中则 `text_encode_s` 标 `null`；③ 可选 `--clear-prompt-cache`（每张前清空）。当前设计下不会命中（每档新进程 + 清单 10 条 prompt 唯一 + 预热 prompt 不重叠），但**若把预热图改成用清单第 1 条（生视频 `bench_t2v.py` 就是这么写的）就会命中**。

## 8. 最重要的 8 个点（红线）

1. **口径先冻结**：权重版本（原版 2025-08，**显式 `model_path`**）/ 1024×1024 / 30 步 / guidance 4.0 / scheduler `linear` / negative `" "` / seed 内联 / 关 EXIF；13 档同参，**不许用 `qwen-image` 别名默认（=2512）**。
2. **不混标**：≠ Qwen-Image-2.1-Turbo（远端 `~/qwen-image-bench/models-mlx`）、≠ 2512、≠ Qwen-Image-Edit；8bit 与 4bit、1024² 与 1328² 一律分报告。
3. **预热与判据必须落地**：每档 1 预热图 + 10 计分图；预热图不进任何统计；分段计时（主指标）不能是 `null`；`is_warm` 双判据 + `excess_s` **只记录**。
4. **内存是生死线但只记录**：`mlx_peak` 实测 **47.96 GiB**；档前采样 / 档内观测 / 档后指标全部写 `run.log` + `mem_metrics.json`，**不跳档、不杀进程、不重跑**；清场（停他人服务）**必须用户授权**，且只按精确 PID。
5. **主口径用 step p50**：不用 e2e 直接对基线算百分比（12-15 教训）；`excess_s` 与 Δswapins 一起看。
6. **一致性闸门靠像素不靠文件 hash**：关 EXIF；`pixel_sha256` + SSIM / PSNR；`output_sha256` 只是文件字节指纹。
7. **机器互斥 + 不动他人资产**：生图与生视频 / 文本线串行；`qwen_image_mcp.py`、`~/qwen-image-bench/`、远端未跟踪文件一律不动；停止进程只用本次任务记录的精确 PID。
8. **数字纪律**：预估 / 外推不写成实测；缺失字段 `null`，不补 0；图与 CSV / JSON 成组更新；带宽档标签是「理论 307 GB/s 的百分比」，报告必须并列达成值。

## 9. 待拍板

| # | 决策 | 现状 / 建议 |
|---|---|---|
| **D1** | 权重版本 | ✅ **已定：原版 `Qwen/Qwen-Image`（2025-08）**；8bit 已生成，冒烟出图正常 |
| **D2** | 正式步数 | ✅ **已定 20 步（v1.2）**：性能口径不评画质；step p50 与步数基本无关；13 档 ≈7.2 h。**与 30 步旧数据不可混比**；质量线二期用官方 50 |
| **D3** | 分辨率 | **1024×1024** 为正式档；1328² 列探索档（单独批准） |
| **D4** | 是否加 memory 探索档 | 建议加「baseline vs memory +6 GiB」一组（48 GiB 峰值下更值得看）；单独时段 |
| **D5** | 预热 / 内存策略 | ✅ **每档 1 预热图 + TE 常驻 + 每张后 `gc + mx.clear_cache()`**（A/B 已证明 clear_cache 必须保留）；备选「编码后驱逐 TE / 单图单进程」仅在内存压力无法缓解时启用 |
| **D6** | 档位顺序与末尾 baseline 复测 | 默认 `baseline→cpu→gpu→bandwidth`；**不做末尾 baseline 复测**（已决定） |
| **D7** | 带宽档标签口径 | 沿用「理论 307 GB/s 百分比」并在报告并列达成值 |
| **D8** | 是否采 powermetrics | 建议采；需用户 `sudo`，不授权就不采、字段留 `null` |
| **D9** | 清场范围 | `mlx_lm.server`（8081）**已按精确 PID 停**（用户授权）；其余常驻服务不动 |
| **D10** | 质量线是否二期 | 本期只做一致性闸门 |
| **D11** | 远端脚本同步方式 | `rsync`（不带 `--delete`）；冒烟用的是**新目录副本**（`~/t2i_smoke/`），未覆盖远端仓库文件 |
| **D12** | 生图 vs 生视频补跑优先级 | 串行；两者并行必 OOM |

## 附 A：与生视频方案的差异对照

| 项 | 生视频（Wan2.2 T2V-A14B，v1.10） | 生图（Qwen-Image 20B，本文 v1.1） |
|---|---|---|
| 框架 / 服务 | ComfyUI + ComfyUI-GGUF，**常驻服务** | mflux 0.24.0，**进程内、无服务** |
| 冷热口径 | sweep 前 1 条预热条 → 13 档全热 | 每档新进程 → **每档 1 预热图 + 10 计分图** |
| 每档样本 | n=1（无方差） | **n=10（可给档内方差与逐题配对增量）** |
| 计时来源 | ComfyUI `/ws` 事件 | mflux callbacks + 3 处包装 + 显式 `mx.eval` |
| 缓存 / 可比性陷阱 | 必须 `--cache-none` | 必须**关 EXIF**；`prompt_cache` 每档新进程天然空 |
| 权重 | GGUF Q4_K_M 26.29 GB（已下载） | bf16 57.70 GB + **8bit 36.12 GB（均已就绪，实测）** |
| 内存 | 40–55 GB | **mlx_peak 47.96 GiB（实测）** |
| 内存保护 | 门槛 / 看门狗（`/interrupt`）/ 污染重跑 | **只记录、不拦截**（`mem_metrics.json`） |
| 质量 | 本期不评 | 本期不评（只做像素一致性闸门） |

## 附 B：逐条记录字段（JSONL schema，v1.1）

```text
task(t2i), prompt_id, benchmark, category, prompt_text, seed, is_warmup, index_in_tier,
model_path, model_repo, model_revision, quantization, quantization_bits, text_encoder_precision,
runtime(mflux), runtime_version, mlx_version, machine, macos_version,
resolution, width, height, steps, guidance, scheduler, negative_prompt, batch_size,
image_cleanup(gc-cache|gc|none),
model_load_s, text_encode_s, first_step_s,
denoise_step_s(均值), denoise_step_s_list(逐段, 排除首步), denoise_step_p50_s, denoise_step_p95_s,
denoise_total_s, excess_s, vae_decode_s, postprocess_s, generate_s, save_s, end_to_end_s,
first_step_ratio, is_warm, timing_source, missing_hooks,
mlx_peak_memory_gb, mlx_active_memory_gb, peak_rss_gb,
started_at_epoch, ended_at_epoch,          # 用于把 monitor 样本切窗到「加载 / 预热 / 计分」
output_path, output_sha256, pixel_sha256,
error, retry_count；null 字段显式保留
（待加：prompt_cache_hit）
```

**`run_summary.json`（每档一份）**：`model_load_s` / `model_load_started_at_epoch` / `model_load_ended_at_epoch` / `warmup_runs` / `warmup_end_to_end_s` / `scored_e2e_median_s` / `first_image_ratio` / `tier_is_warm` / `n_scored` / `n_ok` / `timing_source` / `missing_hooks` / 口径参数。

**`<unit>/mem_metrics.json`**：见 §5.4。

## 附 C：事实核查来源

- **2026-12-16 远端只读（R0）**：`hostname / whoami / sw_vers / hw.memsize / df / vm_stat / sysctl vm.swapusage / pgrep / lsof / ps`；`~/Models`、`~/mflux-bench-venv`、`~/qwen-image-bench`、`~/AA/results/bandwidth_calibration_clean.json`、`~/LLMEval`。
- **mflux 0.24.0 源码通读**（远端 venv 内）：`models/qwen/variants/txt2img/qwen_image.py`、`qwen_initializer.py`、`weights/qwen_weight_definition.py`、`model/qwen_text_encoder/qwen_prompt_encoder.py`、`models/common/config/*`、`callbacks/*`（含 `generation_context.py` 关键字传参）、`utils/{generated_image,image_util}.py`、`models/common/weights/{loading,saving}/*`。
- **2026-12-17 权重下载**：`tools/download_qwen_image_bf16.sh`（ModelScope resolve + 逐文件 sha256），`download.log` / `manifest.json`。
- **2026-12-21（R2，已执行）**：`mflux-check`（bf16 / 8bit）、`mflux-save --quantize 8`（日志 `~/mflux_save_qwen_image_8bit.log`）、`sha256_results.tsv`、**1024²×30 步冒烟**（`~/t2i_smoke/out/`、`bench.log`、`run_summary.json`）、**清理策略 A/B**（`~/t2i_smoke/ab_gc/`）、按精确 PID 停 `mlx_lm.server`。
- **本地代码**：`tools/bench_t2i.py`（v2）、`tools/stress_sweep_t2i.sh`（v2）、`tools/snapshot_t2i_env.py`、`tests/test_bench_t2i_t2v.py`、`tests/test_stress_sweep_scripts.py`、`results/t2i_fixed10_v2.jsonl`。

## 附 D：2026-12-21 冒烟与 A/B 实测记录（**口径 A：30 步 / 10 题**，与 v1.2 的 20 步 / 6 题不可混比）

### D.1 单档冒烟（正式口径：1024² / 30 步 / guidance 4.0 / linear / negative `" "` / 8bit / batch=1；1 预热 + 10 计分）

| 项 | 实测 |
|---|---|
| 墙钟（首图开始 → 末图结束） | **4262.8 s = 71.0 min** |
| e2e | 377.8–398.6 s（中位 **390.4**） |
| step p50 / p95 | 11.51–12.01（中位 **11.92**）/ 11.71–12.17 |
| first_step | 22.06–40.91（预热图 **14.14**） |
| text_encode | 1.57–18.22（中位 2.09） |
| vae_decode | 6.20–6.79 |
| save / postprocess / 图间空档 | ≤0.085 s / ≤0.102 s / 0.04–0.24 s |
| excess | 均值 **22.89**（max 28.49；预热图 0.64） |
| is_warm | 预热图 True；**计分图 0/10 True** |
| first_image_ratio → tier_is_warm | **0.919 → true**（与逐张判据矛盾，见 §5.2） |
| mlx_peak / peak_rss | **47.96–47.97 GiB** / 22.57 GiB |
| model_load_s | **0.911 s**（mmap 惰性，口径失真，见 §5.3） |
| timing_source / error | 11/11 `mflux_callbacks` / 全 `None` |
| 产物 | 11 张 PNG 1024×1024 8-bit RGB；`pixel_sha256` 与 `output_sha256` 各 11/11 唯一；人工查看 `geneval_00_1`（*a photo of a bench*）**画面正常** → 原版权重在 mflux 0.24.0 下兼容，「静默漏键」未核实项可结案 |

### D.2 清理策略 A/B（同一 prompt、同一口径，只差每张后的清理）

| 字段 | **A：`gc + mx.clear_cache()`**（现口径） | **B：只 `gc`** |
|---|---:|---:|
| 预热图 e2e | 358.9 s | 362.0 s（+0.9%，机器状态可比） |
| `geneval_00_1` e2e | **388.6 s** | **449.2 s（+60.6 s / +15.6%）** |
| text_encode | 18.22 s | 42.92 s |
| first_step | 22.06 s | 54.17 s |
| step p50（主口径） | 11.81 s | 11.94 s（几乎不变） |
| excess | 9.45 s | 42.69 s |
| 运行中 swap | ~3 GB | **31 GB** ⚠️ |

**结论**：① **`mx.clear_cache()` 必须保留** —— 去掉它 e2e +60 s、excess ×4.5、swap 3→31 GB（不清缓存 = 内存囤积 = 换页）；② 首步膨胀 / excess 的根因**不是**清理策略，而是**内存本身紧**（47.96 GiB 峰值 + 系统 wired ≈15 GiB ≈ 63/64 GiB）；③ **主口径 step p50 对清理策略不敏感**（11.81 vs 11.94）—— 主指标干净，受影响的是 `first_step` / `excess` / `text_encode` / `e2e`。

> B 变体在 swap 涨到 31 GB 时按红线**提前中止**（按精确 PID，未动其他进程）；停后 20 s 机器恢复（free 43.8 GiB、compressor 0.15 GiB、swap 2.96/4 GiB），其余常驻服务全部仍在。

### D.3 由此产生的口径决定

1. 内存机制 → **只记录、不拦截**（§5.4）；`excess` 原阈值（单张 >30 s / 档均值 >10 s 判污染）**取消**（实测档均值 22.9 s，会把每档都判污染）。
2. 每张后清理 → **保留 `gc + mx.clear_cache()`**（`--image-cleanup gc-cache` 默认）。
3. 报告标注需补：**计分图 `first_step_ratio` 中位数** + `excess` 均值/最大值 + `mem_metrics.json.flags`（不跳过单元）。
4. `model_load_s` 口径需修（mmap 惰性）。
5. 档前内存参考门槛（available ≥ 24 GiB / wired ≤ 16 GiB）需按 47.96 GiB 峰值重新评估。
