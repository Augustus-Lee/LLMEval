# Qwen-Image 20B / Wan2.2 14B 生图生视频评测设计方案

> ⚠ **现行执行口径以 `docs/Wan2.2-T2V-A14B_生视频评测方案.md`（v1.10）为准：480p×33 帧×20 步**（官方 `frame_num=81` / `sample_steps=40`，因时间降档）；本文的 81 帧 / 40 步为原始设计。

> 目标机器：`macmini-m5-jiuwen`（192.168.3.5，Apple M5 Pro，20 核 GPU，64GB 统一内存）
> 撰写日期：2026-12-07（Asia/Shanghai）
> 状态：设计方案，待用户确认后执行；所有安装/下载/起服务均为 R2，需逐项批准
> 关联文档：`docs/MLX_文本与生图模型运行时规划.md`（2026-11-23，已规划 mflux 生图路线，本文在其基础上补齐视频路线与完整评测设计）
>
> **后续更新（2026-12-09）**：本文是 12-07 设计稿；落地口径与执行进展以 `docs/生图生视频_资源竞争评测_评审方案.md`（v1.1）与 `docs/生图生视频_资源竞争评测_操作SOP.md`（§13）为准。已变化的关键点：
> 1. 框架组合按 **A（mflux + ComfyUI-GGUF）** 推进：ComfyUI `f45d1ff5` + ComfyUI-GGUF `6ea2651e` + VideoHelperSuite `775ae69` 已装并验证（`/object_info` 1163 节点）；mflux 侧尚未开始。
> 2. 视频量化定为 **Q4_K_M**：双专家 9.65GB×2 + UMT5-XXL fp8 6.74GB + Wan2.1 VAE 0.25GB ≈ 26.29GB，下载中；Q8_0 未下。
> 3. 网络现实与设计假设不同：HF 直连不稳、hf-mirror 会降速、**ModelScope 最稳且同文件 sha256 与 HF 一致**；GitHub 直连不可达（走 `gh-proxy.com` / `codeload.github.com`）；pip 全局为清华镜像（滞后最新包）。
> 4. ComfyUI 装在 **Python 3.14.8 + torch 2.15.0**（MPS 可用），上游未验证 3.14；`comfyui-workflow-templates` 主动跳过（仅影响前端模板库）。
> 5. 系统无 ffmpeg，由 `imageio-ffmpeg` 自带二进制满足 `VHS_VideoCombine`（无需 brew 装 ffmpeg）。
> 6. §4.3 的耗时 / 内存数字仍是**量级预估**，冒烟实测后才会替换；§8 待确认项中「框架组合」「视频量化」已有结论，「是否采 powermetrics」「裁判模型」仍待定。
> 7. **固定清单已改官方 v2 并设为脚本默认**（`t2i_fixed10_v2` / `t2v_fixed1_v2` / `t2v_fixed5_v2`）；**ChineseWord 自建，默认丢弃**。

---

## 1. 结论速览

| 问题 | 结论 |
|---|---|
| 生图框架 | **mflux（MLX 原生）**，沿用仓库已有规划；Qwen-Image 20B 用 8bit 做质量基线 |
| 生视频框架 | **首选 ComfyUI + ComfyUI-GGUF**（社区最成熟、免转换、内存可控）；MLX 原生对照可选 **mlx-video**（已支持 Wan2.2 A14B 双专家管线） |
| jiuwen 可行性 | **生图：可行**（8bit 约 35–45GB，单任务）。**视频：480p 可行，720p 属探索档**（双专家 Q4/Q8 + T5 + 激活，64GB 内需实测峰值与 swap） |
| 评测框架 | 性能：自建轻量 harness，复用 `tools/monitor_machine.py` 与 ioreg GPU 采样；质量：生图用官方 benchmark 子集（4–5 集 × 10–20 条，约 3h）+ 评分，视频用 **VBench 子集（约 5 条，约 3h）** + 人工抽检 |
| 最大风险 | 视频单条生成耗时为数十分钟量级（待冒烟校准），质量矩阵必须小；720p/8bit 组合可能触发 swap；所有时间数字在冒烟前均为量级预估 |

**不推荐**：官方 diffusers/Wan 仓库 + torch MPS 直跑 bf16（Wan A14B bf16 双专家约 56GB + T5 约 11GB，超 64GB 预算；Qwen-Image bf16 约 54GB+ 也过紧）；DiffusionKit（2025-04 后停更，不支持这两个模型）。官方仓库仅留作云端/参考基线。

---

## 2. 模型口径确认（执行前必须锁定）

### 2.1 Qwen-Image 20B = 原版 Qwen-Image（2025-08）

- 20B 指 MMDiT 扩散主干；另有 **Qwen2.5-VL-7B 文本编码器**（mflux 实现通常保留 bf16，约 14GB）与 VAE。
- HF 上现有更新的 **Qwen-Image-2.1（7.1B 主干 + 8B 编码器）/ 2512** 等后续版本，**不是本次目标**，不要混用权重或把 2.1 的结果标成 20B。
- 权重锁定：`Qwen/Qwen-Image`（或 mflux 社区转换版，记录 repo + revision + 量化位数）。
- 已知特性：中英文文字渲染强 → 质量套件必须含文字渲染专项（OCR 判分）。
- mflux 文档提示 **6bit 及以下可能明显画质退化** → 性能摸底可用 4/6bit，质量基线用 8bit，两者分开报告。

### 2.2 Wan2.2 "14B" = A14B 双专家 MoE（已确认 T2V-A14B 文生视频）

- Wan2.2-T2V-A14B / I2V-A14B 均为 **high-noise + low-noise 两个约 14B 专家**（总参数约 27B，每步只激活一个），不是单模型 14B；另有 TI2V-5B 稠密小模型，**不在本次范围**。
- **已确认（2026-12-07）**：本次"生视频"指 **T2V-A14B（文生视频）**。I2V-A14B（图生视频，需另备输入图集）不纳入本期。两者权重、guidance、shift 不同，结果不可混标。
- 官方参考口径（来自 Wan2.2 仓库与 mlx-video 文档，执行时以所用运行时默认值复核）：
  - T2V-A14B：40 步，shift 12.0，guidance 3.0/4.0（低/高噪），480p 与 720p，81 帧 @16fps ≈ 5s；
  - I2V-A14B：40 步，shift 5.0，guidance 3.5/3.5；
  - 帧数须满足 4n+1（33/49/81）。
- 组件：UMT5-XXL 文本编码器（bf16 约 11GB，fp8 约 6.7GB）+ 3D VAE（Wan2.1 VAE，z=16）。
- 加速选项：**Wan2.2-Lightning LoRA（4 步蒸馏）** 可作性能对照档，但质量结论必须用基础 20 步管线（本期性能口径；官方 40 步），不得用蒸馏档替代质量基线。

---

## 3. 框架选型对比

| 框架 | 生图 Qwen-Image | 视频 Wan2.2 A14B | Apple Silicon 适配 | 量化 | 可测性/自动化 | 判断 |
|---|---|---|---|---|---|---|
| **mflux 0.24.0**（MLX） | ✅ 原版 20B，3–8bit | ❌ | 原生 MLX/Metal，与仓库 MLX 主线一致 | 3/4/5/6/8bit | Python API + CLI，易插桩每步计时 | **生图首选** |
| **ComfyUI + city96/ComfyUI-GGUF**（torch MPS） | ✅（GGUF/fp8 repack，执行时确认原版 20B 权重源） | ✅ T2V/I2V A14B，社区验证最多（QuantStack GGUF 下载量百万级） | MPS 成熟路线，双专家顺序加载/卸载 | GGUF Q2–Q8 | HTTP `/prompt` + websocket 进度事件，workflow JSON 即配置快照 | **视频首选**；也可作生图统一备选 |
| **Blaizzy/mlx-video**（MLX） | ❌ | ✅ Wan2.2 T2V/I2V-14B 双模型管线、TI2V-5B、Lightning LoRA | 原生 MLX；项目较新（约 335 star，2026-05 仍在更新） | 转换时 4/8bit（group 32/64/128） | CLI/Python，易插桩 | **MLX 视频对照/二期**；需先下载官方 bf16 原始权重（约 60–80GB）再本地转换 |
| 官方 diffusers / Wan 仓库 + MPS | 管线存在但 bf16 内存过紧 | bf16 超预算，offload 复杂 | CUDA 导向，MPS 算子/量化支持有缺口 | bitsandbytes 不支持 MPS | 一般 | 不作端侧主路线 |
| argmaxinc/DiffusionKit | 仅 SD3/FLUX 时代 | ❌ | 2025-04 后停更 | — | — | 排除 |
| Draw Things（GUI App） | ✅ | ✅ | 成熟但闭源 | 自有 | 有 API 但逐步计时/口径不可控 | 仅作交叉验证，不作主框架 |

### 推荐组合

```text
生图：mflux（~/mflux-bench-venv，独立环境，沿用既有规划）
生视频：ComfyUI + ComfyUI-GGUF（独立 venv + 独立目录）
质量/性能 harness：仓库内新增 tools/bench_t2i.py、tools/bench_t2v.py（复用 bench_common 计时与 monitor_machine 监控模式）
可选二期：mlx-video 做 MLX vs MPS 视频运行时对照（同一 prompt/seed/步数口径）
```

理由：
1. 生图走 mflux 与仓库 MLX 主线、既有规划文档一致，且 8bit 质量基线内存可行；
2. 视频走 ComfyUI-GGUF 免掉"下载 60–80GB bf16 → 本地转换"的重环节，Q4_K_M/Q8_0 直接下载即用，双专家内存策略社区已验证；
3. 两条线各自独立 venv，互不污染，也不动现有 `~/mlx-bench-venv` 文本基线；
4. 若用户更希望"一个框架管两件事"，可统一 ComfyUI（生图也走 GGUF），代价是放弃 MLX 原生口径与既有 mflux 规划——**列为待确认选项**。

---

## 4. jiuwen 机器可行性（2026-12-07 实测基线）

### 4.1 实测基线（R0 只读检查）

| 项 | 实测值 |
|---|---|
| 主机/用户 | Jiuwen-MacMini / jiuwen（与预期一致） |
| 硬件 | Apple M5 Pro，20 核 GPU，18 核 CPU，64GB 统一内存，Metal 4 |
| 系统 | macOS 27.2（26B123），arm64 |
| 磁盘 | 数据卷 926Gi，已用 507Gi，**可用 380Gi** |
| 内存/swap | swap 已用约 0.75GB（正常水位），无内存压力告警 |
| 推理负载 | **当前无 Splash/Ollama/ComfyUI 推理进程**，机器空闲，适合开新评测线 |
| 已有环境 | `~/mlx-bench-venv`（Python 3.14.8，mlx 0.32.4，mlx-vlm 0.8.0；无 torch/diffusers/mflux） |
| 已有权重 | `~/Models/` 仅文本模型（Qwen3.8-27B-4bit 等）+ splash；**无生图/生视频权重，需新下载** |
| 需留意 | 有 python PID 92919 监听 `*:52424/52425`、llmster 监听 127.0.0.1:41343；正式跑前复查归属与活跃度，避免污染结果 |

### 4.2 内存预算（粗估，正式结论以冒烟实测峰值 + swap 为准）

| 配置 | 权重占用粗估 | 64GB 判断 |
|---|---|---|
| Qwen-Image 8bit（mflux）：DiT ~20GB + TE bf16 ~14GB + VAE/激活数 GB | **35–45GB** | ✅ 单任务可行，1024×1024 为正式档 |
| Qwen-Image 4bit：DiT ~10–12GB + TE ~14GB | 25–32GB | ✅ 性能摸底档；质量与 8bit 分开报告 |
| Qwen-Image bf16：DiT ~40GB + TE ~14GB | 54GB+ | ⚠️ 过紧，不作端侧基线 |
| Wan2.2 T2V-A14B GGUF Q4_K_M：2×9.7GB + T5 fp8 ~6.7GB + VAE/激活 | 30–40GB（480p） | ✅ 480p×33 帧可行（81 帧已证不可行） |
| 同上 Q8_0：2×15.4GB + T5 ~11GB + 激活 | 45–55GB（480p） | ⚠️ 480p 大概率可行但需盯 swap；720p 高风险 |
| Wan2.2 720p×33 帧（Q4） | 激活约为 480p 的 2.5–3 倍 | ⚠️ 探索档：先单条试跑，记录峰值/swap，失败即降档，不硬试 |
| Wan2.2 bf16 原始权重直跑 | 2×28GB + T5 ~11GB ≈ 67GB | ❌ 超预算；bf16 只作为 mlx-video 转换源落盘，不直跑 |

磁盘预算：Qwen-Image（mflux 8bit + 4bit）约 35–50GB；Wan GGUF（Q4_K_M + Q8_0 + T5 + VAE）约 40–55GB；若二期走 mlx-video 另需原始 bf16 约 60–80GB + 转换产物 16–31GB。合计远小于 380Gi 可用，但**每项下载单独 R2 批准**，下载前复查磁盘与同名目录。

### 4.3 耗时量级预估（⚠️ 全部待冒烟实测校准，不得写入报告当实测值）

按 FLOPs 粗算（M5 Pro GPU 有效算力按 15–30 TFLOPS 量级假设）：

- Qwen-Image 8bit，1024×1024，30–50 步：**数分钟/张**（约 2–6 分钟量级）；
- Wan2.2 T2V-A14B Q4，480p（832×480）×33 帧×20 步：**≈40 分钟/条（12-14 实测外推）**；720p 再乘约 2.5–3；
- Lightning 4 步 LoRA：约为 20 步档的 1/5 耗时（官方 40 步档的 1/10），仅作性能/吞吐对照。

推论：生图质量子集控制在 4–5 集 × 10–20 条（约 3 小时）、生视频 VBench 子集约 5 条（约 3 小时）。

### 4.4 可行性结论

- **生图：可行，直接按既有 mflux 规划推进。**
- **视频：480p 档可行；720p 与 Q8_0 组合为探索档**，冒烟不过就降分辨率/量化，不硬试、不长时间 swap。
- 并发：扩散模型在 64GB 上**只做单并发（batch=1）正式评测**；文本线的 2/4/8 并发阶梯不适用，最多另做"排队串行吞吐"口径。

---

## 5. 评测设计

### 5.1 总体口径

- 沿用仓库原则：结果可复现（命令、配置、repo+revision、量化、seed、输出路径全记录）；缺失字段记 null，不补 0 不估算；`(prompt_id, seed)` 严格对齐做跨配置对比。
- 生图/生视频**不使用** Prefill/Decode/TTFT 口径，改用扩散管线分段计时。
- 每条产物（图/视频）落盘 + 同名 JSON 元数据；性能汇总 JSONL/CSV；最终报告 HTML（沿用仓库报告样式），设计/笔记类 Markdown。

### 5.2 性能指标（两线共用骨架）

| 指标 | 生图 | 生视频 |
|---|---|---|
| 冷启动加载时间 | ✅（DiT+TE+VAE 分项） | ✅（双专家+T5+VAE 分项，含专家切换/卸载耗时） |
| 文本编码耗时 | ✅ | ✅ |
| 每步去噪耗时 p50/p95 | ✅ | ✅（高噪/低噪两段分开统计） |
| VAE 解码耗时 | ✅ | ✅（3D VAE，单独记） |
| 端到端总耗时 | ✅ | ✅ |
| 吞吐 | 张/分钟 | 视频秒数/墙钟分钟（real-time factor）、条/小时 |
| 峰值统一内存 / 进程 RSS / swap 增量 | ✅ | ✅ |
| GPU 忙时占比（ioreg AGX AppUsage，按进程匹配实际推理进程） | ✅ | ✅ |
| 功率/热状态（powermetrics，**需 sudo 单独批准**） | 可选 | 可选 |
| 失败率 / OOM / 重试次数 | ✅ | ✅ |

监控复用：`tools/monitor_machine.py`（interval 2s，输出到 `results/<run_id>/monitor/`）+ 现有 ioreg GPU 采样脚本；ComfyUI 路线注意 GPU 归属进程是 python/ComfyUI 主进程，mflux 路线是对应 python 进程，**不要匹配错进程名**（参照 ollama/llama-server 教训）。

### 5.3 生图测试矩阵

```text
阶段 P（性能摸底，4bit 或 8bit）：
  分辨率：512×512 / 768×768 / 1024×1024（可选加原生 1328×1328）
  步数：10 / 20 / 30（可选 50）
  prompt：固定 8 条性能专用（短/中/长各档）
  seed=42，batch=1，guidance 固定默认，negative prompt 固定
  每格 3 次重复取 p50/p95；记录全部分段计时与内存

阶段 Q（质量基线，8bit 单档，约 3 小时预算）：
  1024×1024，30 步（若冒烟显示 50 步才收敛则改 50 并记录），固定 seed 列表
  官方 benchmark 子集，控制 4–5 个评测集 × 每集 10–20 条（合计约 50–60 张，以约 3 小时为上限；单张耗时按冒烟实测校准条数）：
    - GenEval 子集：对象数量/类别/颜色/位置/属性（官方检测器 / VLM+人工）
    - DPG-Bench 子集：密集提示词遵循/属性/对象关系（同上）
    - CVTG-2K 子集：英文文字渲染（OCR 判分）
    - ChineseWord 子集：中文汉字渲染（OCR 判分）
    - 可选第 5 个：OneIG-Bench 或 LongText-Bench
  4bit vs 8bit 并排对比：抽同 seed 双跑，人工 + VLM 双评
  子集样本数与 seed 清单固定，记录官方数据版本与覆盖率；结果标注"子集、非全量榜单"

阶段 S（步数/量化质量敏感性，小样本）：
  10/20/30/50 步 × 8 条 prompt，看质量-耗时拐点
```

### 5.4 生视频测试矩阵（T2V-A14B 文生视频）

```text
阶段 P（性能摸底，Q4_K_M）：
  480p（832×480）× 33 帧 × 20 步：基线档，3 条 prompt × 2 重复
  480p × 33/49 帧：帧数扩展曲线（各 1–2 条）
  720p（1280×720）× 33 帧：探索档，先 1 条，盯峰值内存/swap，不过即降档
  Q8_0 vs Q4_K_M：480p 同 prompt 同 seed 各 1–2 条
  Lightning 4 步 LoRA：同 prompt 对照（只进性能报告，不进质量基线）
  记录高噪/低噪每步耗时、专家切换耗时、3D VAE 解码耗时

阶段 Q（质量基线，Q4_K_M 或 Q8_0 以冒烟内存定，480p×33 帧×20 步，约 3 小时预算）：
  VBench 子集约 5 条（单条 20–60 分钟，按冒烟实测校准条数；约 5 条 ≈ 2–3 小时）
  从主要维度各抽 1 条：subject consistency / background consistency /
            motion smoothness / dynamic degree / aesthetic quality（或 imaging quality / overall consistency）
  每条固定 seed；失败/超时显式记录，不静默丢弃；结果注明"子集、非全量榜单"
```

### 5.5 质量评测方法

**生图：**
1. **OCR 文字渲染正确率**（PaddleOCR/EasyOCR，本地运行）：若纳入 CVTG-2K/ChineseWord 子集，用官方文字 prompt 逐条算字符级/词级命中率——Qwen-Image 核心卖点；
2. **VLM 裁判**：用本机已有 mlx-vlm + Qwen3.8-27B（或用户指定裁判）按固定 rubric 打提示词遵循度（主体/数量/颜色/空间/风格，1–5 分）；裁判模型、版本、prompt、温度全记录；**VLM 评分只作辅助，不替代人工基准**（沿用既有规划文档原则）；
3. **参考无关偏好分**（可选）：ImageReward / HPSv2 / PickScore（CLIP 系小模型，Mac 可跑）作横向参考；CLIPScore 对组合性不敏感，只作弱参考；
4. **人工抽检**：4bit/8bit 并排 + 抽子集双盲排序；
5. 官方评分器（GenEval/DPG 检测器）能跑就评分，跑不动的用 VLM + 人工兜底；GenEval/DPG-Bench 全量较重，**本期只做子集**，二期对标论文再补全量。

**生视频：**
1. **VBench 子集**（官方 prompt 列表 + 官方辅助模型：DINO/RAFT/AMT/MUSIQ/LAION-aesthetic 等，需额外数 GB 下载，R2）：按维度出分，注明"子集、非全量榜单"，不得与论文全量分数直接对比；
2. 辅助模型在 Mac 上跑不动的维度（如部分检测器）→ 显式标注跳过原因，不静默缺项；
3. **VLM 裁判**：每条视频均匀抽 8–16 帧 + 光流/帧差统计，评运动合理性与文本对齐；
4. **人工抽检**：全部质量档视频人工过一遍（约 5 条可承受），重点看闪烁、肢体崩坏、运动静止化（dynamic degree 作弊：画面几乎不动也能拿高一致性分，必须与 dynamic degree 联看）；
5. FVD 需参考视频分布，端侧小样本意义有限，本期不做。

### 5.6 逐条结果字段（JSONL schema 骨架）

```text
run_id, task(t2i|t2v), prompt_id, prompt_text, category,
model_repo, model_revision, quantization, text_encoder_precision,
runtime(mflux|comfyui|mlx-video), runtime_version, mlx_or_torch_version,
machine, macos_version, gpu_cores,
resolution, steps, guidance, shift, negative_prompt, seed,
num_frames, fps, lora(名称/版本/步数档),
load_s, text_encode_s, denoise_step_s_p50/p95, expert_switch_s, vae_decode_s, e2e_s,
peak_unified_mem_gb, peak_rss_gb, swap_delta_gb, gpu_busy_pct, power_w(可选), thermal_state,
output_path, output_sha256, correct/quality_scores(ocr_hit, vlm_score, vbench_dim_scores...),
error, retry_count, null 字段显式保留
```

### 5.7 产物目录约定（jiuwen 侧）

```text
~/Models/Qwen-Image-<quant>/            # 新下载权重（R2）
~/Models/Wan2.2-T2V-A14B-GGUF/<quant>/  # 新下载权重（R2）
~/mflux-bench-venv/                     # 生图独立环境（R2 安装）
~/comfyui-bench/                        # ComfyUI 独立目录 + venv（R2 安装）
/Users/jiuwen/AA/results/t2i_<run_id>/  # 图 + 逐条 JSON + monitor/
/Users/jiuwen/AA/results/t2v_<run_id>/  # 视频 + 逐条 JSON + monitor/
本地仓库 docs/                           # 设计方案（本文）与最终 HTML 报告
```

只新建、不覆盖（`set -o noclobber`、`cp -n`）；任务结束列出新增物，不清理。

---

## 6. 执行阶段与审批点

| 阶段 | 内容 | 级别 |
|---|---|---|
| 0 | 用户确认：T2V vs I2V；框架组合（mflux+ComfyUI vs 统一 ComfyUI）；质量档量化；是否要 mlx-video 二期 | 对话确认 |
| 1 | R0 复查：磁盘/内存/swap/活跃进程（含 PID 92919 归属）/端口；确认 `~/Models` 无同名目录 | R0 |
| 2 | 下载权重：Qwen-Image（mflux 8bit，必要时 4bit）；Wan2.2 GGUF Q4_K_M（Q8_0 视阶段 P 结果再批）；T5/VAE；记录 repo/revision/大小/sha256 | **R2 逐项** |
| 3 | 建环境：`~/mflux-bench-venv`（mflux，先核对 Python 3.14/macOS 27.2 兼容性，必要时 3.12）；`~/comfyui-bench` venv（torch MPS + ComfyUI + ComfyUI-GGUF，建议 Python 3.12）；各自 pip freeze 锁版本 | **R2 逐项** |
| 4 | 冒烟：生图 512×512×4 步×1 张；视频 480p×33 帧×低步数×1 条（或 Lightning 4 步先通链路）；验证加载/出图/出视频/内存/swap；**用冒烟实测校准第 4.3 节耗时预估** | R2（起进程）+ R1（产物） |
| 5 | 性能矩阵（5.3/5.4 阶段 P）+ monitor 并行；720p 探索档单独批准 | R2（满载任务，先确认机器空闲）|
| 6 | 质量矩阵（阶段 Q）+ VBench 辅助模型下载（R2）+ OCR/VLM 判分 + 人工抽检 | R1/R2 混合 |
| 7 | 汇总：CSV/JSONL + HTML 报告（沿用仓库样式），同步回本地 `docs/`；列出全部新增文件/进程/端口 | R1 |

每阶段立即验证退出码、产物、PID、端口健康、资源变化；同一问题连续失败两次即停（AGENTS.md §7.6）。

---

## 7. 注意事项（重点）

1. **环境隔离**：绝不向 `~/mlx-bench-venv` 装 mflux/torch/diffusers/ComfyUI 依赖，保护文本基线可复现性（既有规划文档明确要求）。
2. **量化/版本标注**：每条结果必须带 repo+revision+量化+TE 精度+分辨率+步数+guidance+seed+runtime 版本；4bit 与 8bit、GGUF Q4 与 Q8、基础管线与 Lightning 蒸馏**分开报告，不混算**。
3. **模型口径**：Qwen-Image 20B ≠ Qwen-Image-2.1/2512；Wan2.2 A14B 是双专家 MoE，报告写清"总参约 27B/激活 14B"，避免与稠密 14B 混淆。
4. **内存红线**：正式跑前查 swap 与内存压力；720p/Q8 探索档一旦 swap 持续增长或内存压力告警即停止降档，不硬试；不修改系统内存/压缩策略。
5. **热与功率**：视频单条数十分钟满载，注意热节流对 p95 的影响；长时间跑记录 thermal state；powermetrics 需 sudo，**先获用户批准**，不授权就不采。
6. **单并发**：正式口径 batch=1、单任务；跑前确认机器无他人负载（当前空闲，但 llmster/未知 python 服务需复查）；不在别人用机器时启动满载任务。
7. **数字纪律**：第 4.3 节全部是量级预估；冒烟前不得把任何耗时/内存数字写进报告当实测；缺失字段 null，不补 0。
8. **质量裁判偏差**：VLM 裁判与偏好分只作辅助，人工基准兜底；VBench 子集分数注明口径，不与全量榜单混比；一致性维度必须与 dynamic degree 联看，防"静止画面刷分"。
9. **安全规范**：下载/安装/起停服务全部 R2 逐项批准；只绑定 127.0.0.1；只新建不覆盖不删除；停止服务只用本次记录的精确 PID；凭据不落盘不回显。
10. **可复现对齐**：跨量化/跨运行时对比必须同 prompt_id+seed+分辨率+步数；ComfyUI workflow JSON 与 mflux 命令行全量存档进 results；样本缺失显式报告，不静默 inner join。
11. **磁盘与权重**：下载前查同名目录与剩余空间；中断保留未完成文件并报告占用，不自行清理；GGUF 大文件下载建议断点续传并校验 sha256。
12. **报告风格**：最终评测总结用 HTML 沿用仓库现有样式；本设计方案与过程笔记用 Markdown；图表与 CSV 成组更新。

---

## 8. 待用户确认事项

1. ~~Wan2.2 14B 指 T2V-A14B（文生视频）还是 I2V-A14B（图生视频）？~~ **已确认：T2V-A14B（文生视频）**。
2. **框架组合**：A) mflux（图）+ ComfyUI-GGUF（视频）【推荐】；B) 统一 ComfyUI（图+视频，少一套 harness，但偏离既有 MLX/mflux 规划）；C) 全 MLX（mflux + mlx-video，需多下载 60–80GB 原始权重并本地转换）。
3. **视频质量档量化**：Q4_K_M（省内存、社区主流）还是 Q8_0（更接近原画质、480p 下内存偏紧）？建议冒烟后定。
4. **是否采集功率/热数据**（需 sudo powermetrics 批准）？
5. ~~质量子集规模：生图 GenEval/DPG 子集、视频 VBench 子集 20–40 条是否接受？~~ **已定：生图 4–5 集 × 10–20 条（约 3h）、视频 VBench 子集约 5 条（约 3h）**。
6. 裁判模型用本机 Qwen3.8-27B（mlx-vlm）还是另行指定？

---

## 附：本方案事实核查来源

- 机器基线：2026-12-07 SSH R0 实测（hostname/whoami/sw_vers/hw.memsize/df/vm_stat/swap/进程/端口/SPDisplaysDataType）。
- mflux 0.24.0：PyPI 元数据 + GitHub README 模型支持表（Qwen Image 20B 原版在列；Qwen-Image 2.1 为另一模型）。
- mlx-video：GitHub README 与 `mlx_video/models/wan_2/README.md`（Wan2.2 T2V/I2V-14B 双模型管线、转换支持 4/8bit、Lightning LoRA、默认 40 步/shift/guidance）。
- Wan2.2 GGUF：HF `QuantStack/Wan2.2-T2V-A14B-GGUF` 文件清单实测大小（Q4_K_M 9.7GB/专家，Q8_0 15.4GB/专家）。
- ComfyUI-GGUF：city96/ComfyUI-GGUF（活跃维护，MPS 可用）。
- 既有规划：`docs/MLX_文本与生图模型运行时规划.md`（mflux 路线、8bit 质量基线、≤6bit 退化提示、环境隔离要求）。
- 耗时预估：按参数量×latent token 数×有效算力假设的 FLOPs 粗算，**非实测**。
