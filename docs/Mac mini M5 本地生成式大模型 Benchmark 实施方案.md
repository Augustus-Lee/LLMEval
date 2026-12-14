

# **Mac mini M5 Pro 本地生成式大模型 Benchmark 实施方案**

> ⚠ **现行执行口径以 `docs/Wan2.2-T2V-A14B_生视频评测方案.md`（v1.10）为准：480p×33 帧×20 步**（官方 `frame_num=81` / `sample_steps=40`，因时间降档）；本文的 81 帧 / 40 步为原始设计。

**版本：** v1.1（依据《Qwen-Image与Wan2.2_生图生视频评测设计方案》适配优化）  
**日期：** 2026-12-07  
**硬件目标：** Mac mini M5 Pro（20 核 GPU / 18 核 CPU）/ 64GB 统一内存  
**评测模型：** Qwen-Image 20B、Wan2.2 T2V-A14B（文生视频，双专家 MoE）

## **1. 项目目标**

建立一套可重复执行的本地生成式大模型评测系统，分别回答三个问题：

1. **生成质量如何：** 使用模型官方采用的质量 Benchmark，评估提示词遵循、图片文字渲染、视频生成质量等。

2. **本机推理性能如何：** 测量模型加载时间、阶段耗时、端到端耗时、吞吐量和峰值统一内存。

3. **资源竞争影响多大：** 测量 CPU 与 GPU 同时访问 Apple Silicon 统一内存时的带宽竞争，以及竞争对模型推理性能的影响。

### **1.1 本期范围**

| 类别              | 内容                                         | 处理方式                    |
| --------------- | ------------------------------------------ | ----------------------- |
| Qwen-Image 质量评测 | 官方 benchmark 子集（GenEval/DPG）+ 评分；全量二期                           | 必须纳入                    |
| Wan2.2 质量评测     | 官方 VBench 子集 + 评分；Wan-Bench 2.0 二期                              | 必须纳入                    |
| 模型性能            | 两个模型的本机推理性能                                | 必须纳入                    |
| CPU 压力          | 保留现有 CPUStressor                           | 不重复开发                   |
| GPU 压力          | 保留现有 GPUStressor 计算压力                      | 不重复开发                   |
| 统一内存带宽          | 扩展 BandwidthStressor，增加 GPU 访存和 CPU+GPU 并发 | 本期重点                    |
| 内存容量压力          | 不新增                                        | 模型加载已造成较高内存占用，不重复测试容量压力 |

### **1.2 三类结果必须分开**

- **质量 Benchmark：** 评估图片或视频生成质量。

- **性能 Benchmark：** 评估模型在 M5 上的耗时、吞吐量和内存占用。

- **资源压力测试：** 评估 CPU、GPU 计算压力及统一内存带宽竞争。

不能将本机性能数据称为官方质量分数，也不能把软件估算的有效带宽称为硬件 DRAM 控制器实测带宽。

## **2. 硬件与软件环境**

### **2.1 硬件**

| 项目           | 配置                                 |
| ------------ | ---------------------------------- |
| 设备           | Apple Mac mini M5 Pro                  |
| CPU           | 18 核                              |
| GPU           | 20 核（Metal 4）                    |
| 统一内存         | 64GB                               |
| SSD          | 1TB（实测数据卷 926Gi，可用约 380Gi）                                |
| CPU/GPU 内存关系 | CPU 与 GPU 共享统一内存物理资源               |
| 主要观察瓶颈       | 统一内存带宽、统一内存容量、GPU 计算、CPU 调度和存储 I/O |

Apple Silicon CPU 和 GPU 并非两套独立的物理 DRAM 带宽池。CPU+GPU 并发测试用于观察二者对同一统一内存系统的竞争。

### **2.2 每次运行必须记录的软件信息**

- macOS 版本、系统 build、设备型号。

- Python 版本、依赖版本、MLX/Metal 版本。

- 模型仓库、模型 revision、权重文件校验值。

- 模型精度/量化方式：mflux 3/4/5/6/8-bit、GGUF Q2–Q8（如 Q4_K_M/Q8_0）、FP16/BF16/FP8 等。

- 推理框架、后端、代码 commit。

- CPU/GPU offload、分块解码、缓存等优化开关。

- 分辨率、帧数、帧率、采样步数、CFG、seed、batch size。

- 启动参数和运行时环境变量。

**框架选型（已定，来自设计文档）：**

| 任务 | 框架 | 量化 | 说明 |
| --- | --- | --- | --- |
| 生图 Qwen-Image 20B | mflux（MLX 原生） | 8bit 质量基线，4/6bit 性能摸底 | 独立 `~/mflux-bench-venv` |
| 生视频 Wan2.2 A14B | ComfyUI + ComfyUI-GGUF（torch MPS） | GGUF Q4_K_M 为主，Q8_0 视冒烟内存定 | 独立目录 + venv |
| 二期对照 | mlx-video（MLX） | 4/8bit（本地转换） | 需另下载 bf16 原始权重再转换 |

**兼容性提示：** 官方 diffusers/Wan 仓库 + torch MPS 直跑 bf16 超 64GB 预算（Wan2.2 A14B bf16 双专家 + T5 约 67GB、Qwen-Image bf16 约 54GB+），不作为端侧主路线；DiffusionKit 2025-04 后停更、不支持这两个模型，排除。所有量化/社区移植版本必须明确标注 repo+revision+量化，不能称为官方 CUDA 环境复现。

## **3. 质量评测**

质量评测分两轮口径：

- **本期（官方 benchmark 子集）**：直接使用官方 benchmark 的端侧可落地子集——生图 GenEval/DPG 子集、生视频 VBench 子集；评分器能跑就评分，跑不动的显式标注跳过，VLM 裁判 + 人工抽检兜底。
- **二期（官方 benchmark 全量，对标论文/榜单）**：DPG-Bench、GenEval、OneIG-Bench、TIIF-Bench、CVTG-2K、ChineseWord、LongText-Bench、Wan-Bench 2.0 全量，对标论文时再补。

### **3.1 生图质量评测（官方 benchmark 子集，约 3 小时）**

控制 **4–5 个评测集 × 每集 10–20 条**（合计约 50–60 张，以约 3 小时为预算上限；单张耗时按冒烟实测校准条数）：

| 官方 Benchmark | 子集口径 | 判分方式 |
| --- | --- | --- |
| GenEval | 10–20 条（对象数量/类别/颜色/位置/属性） | 官方检测器能跑则评分，否则 VLM + 人工兜底 |
| DPG-Bench | 10–20 条（密集提示词遵循/属性/对象关系） | 同上 |
| CVTG-2K | 10–20 条（英文文字渲染） | OCR（PaddleOCR/EasyOCR，轻量本地） |
| ChineseWord | 10–20 条（中文汉字渲染） | OCR（PaddleOCR/EasyOCR） |
| OneIG-Bench / LongText-Bench（可选第 5 个） | 10–20 条 | VLM + 人工 |

- 8bit 质量基线：1024×1024、30 步（若冒烟显示 50 步才收敛则改 50 并记录）、固定 seed。
- 子集样本数与 seed 清单固定，记录官方数据版本与子集覆盖范围；结果标注"子集、非全量榜单"，不与论文全量分数直接对比。
- 4bit vs 8bit 并排：抽同 seed 双跑，人工 + VLM 双评。

### **3.2 生视频质量评测（官方 VBench 子集，T2V-A14B 文生视频，约 3 小时）**

- **VBench 子集约 5 条**（约 3 小时；单条 20–60 分钟，按冒烟实测校准条数），从主要维度各抽 1 条：subject consistency / background consistency / motion smoothness / dynamic degree / aesthetic quality（或 imaging quality / overall consistency）。
- 480p×33 帧×20 步（量化 Q4_K_M 或 Q8_0 以冒烟内存定）；每条固定 seed；失败/超时显式记录，不静默丢弃；结果注明"子集、非全量榜单"。
- VBench 约 5 条只能扫少量维度，结论只作端侧摸底，不与论文全量分数直接对比。

### **3.3 评测方法**

1. **官方评分器能跑就评分**：GenEval/DPG 的官方检测器、VBench 的辅助模型（DINO/RAFT/AMT/MUSIQ 等）在 Mac 上能跑的维度正常出分；跑不动的显式标注跳过原因，不静默缺项。
2. **OCR 文字渲染**（CVTG-2K/ChineseWord 子集，PaddleOCR/EasyOCR 本地运行）：字符/词级命中率——Qwen-Image 核心卖点，轻量可落地。
3. **VLM 裁判兜底**：官方评分器跑不动的，用本机 mlx-vlm + Qwen3.8-27B（或用户指定裁判）按固定 rubric 打提示词遵循度（主体/数量/颜色/空间/风格，1–5 分）；裁判模型、版本、prompt、温度全记录；**VLM 评分只作辅助，不替代人工基准**。
4. **参考无关偏好分（可选）**：ImageReward / HPSv2 / PickScore 作横向弱参考。
5. **人工抽检兜底**：4bit/8bit 并排 + 抽子集双盲排序；视频重点看闪烁、肢体崩坏、运动静止化（dynamic degree 必须联看，防静止画面刷分）。
6. FVD 需参考视频分布，端侧小样本意义有限，本期不做。

### **3.4 Qwen-Image 20B 官方 Benchmark（二期对标论文）**

Qwen-Image 技术报告覆盖通用文生图、文字渲染和图像编辑。以下评测组为二期对标论文时必测（本期以 3.1 官方 benchmark 子集覆盖同类能力）。

#### **A. 通用文生图**

| Benchmark       | 评测重点                  | 本项目要求         |
| --------------- | --------------------- | ------------- |
| **DPG-Bench**   | 密集提示词遵循、属性、对象和关系理解    | 二期必测            |
| **GenEval**     | 对象数量、类别、颜色、位置、属性和组合关系 | 二期必测            |
| **OneIG-Bench** | 综合文生图能力，包括中文和英文评测     | 二期必测，分别记录 EN/ZH |
| **TIIF-Bench**  | 文本指令理解和遵循             | 二期必测            |

#### **B. 图片文字渲染**

| Benchmark          | 评测重点            | 本项目要求         |
| ------------------ | --------------- | ------------- |
| **CVTG-2K**        | 英文文字渲染准确性和可读性   | 二期必测            |
| **ChineseWord**    | 中文汉字渲染准确性       | 二期必测            |
| **LongText-Bench** | 长文本渲染能力，包含英文和中文 | 二期必测，分别记录 EN/ZH |

#### **C. Qwen-Image 扩展评测（第二阶段）**

| Benchmark       | 评测重点                  | 处理方式   |
| --------------- | --------------------- | ------ |
| GEdit-Bench     | 图像编辑指令遵循、语义一致性、感知质量   | 第二阶段   |
| ImgEdit         | 添加、删除、替换、调整和风格修改等编辑能力 | 第二阶段   |
| GSO             | 新视角合成等相关能力            | 第二阶段   |
| AI Arena 人类偏好评测 | 盲选比较和 Elo 偏好评分        | 可选人工评测 |

说明：

1. 二期必测核心为 DPG-Bench、GenEval、OneIG-Bench、TIIF-Bench、CVTG-2K、ChineseWord、LongText-Bench。

2. GEdit、ImgEdit、GSO 属于扩展方向；如果项目加入图像编辑任务，再纳入。

3. Qwen-Image 与 Qwen-Image-2512 是不同模型版本。必须锁定模型 ID 和 checkpoint，不可混用分数。

4. 每个 Benchmark 必须保存数据集版本、样本数、提示词、评分器版本和指标定义。

### **3.5 Qwen-Image 评分结果**

优先保留各评测集官方脚本输出的原始指标，不自行发明统一评分公式。

| Benchmark      | 建议保存结果                 |
| -------------- | ---------------------- |
| DPG-Bench      | 官方 Overall；若有则保存各维度分数  |
| GenEval        | 官方 Overall 和各子任务分数     |
| OneIG-Bench    | EN、ZH 的 Overall 和官方子维度 |
| TIIF-Bench     | 官方定义的总体分数及数据划分分数       |
| CVTG-2K        | 官方文本识别/相似度指标，按具体评测实现记录 |
| ChineseWord    | 官方字符或样本准确率、难度分层结果      |
| LongText-Bench | EN、ZH 结果及官方定义的子项       |

同名指标可能因数据版本、OCR 引擎、文本归一化和阈值不同而产生差异。报告必须记录实际使用的评测代码和依赖版本。

### **3.6 Wan2.2 官方质量评测（二期对标论文）**

| Benchmark         | 官方属性   | 评测目标             | 本项目要求 |
| ----------------- | ------ | ---------------- | ----- |
| **Wan-Bench 2.0** | Wan 官方 | 视频生成综合质量和多维度能力比较 | 二期必测    |

实施要求：

1. 优先获取 Wan 团队公开的 Wan-Bench 2.0 数据、提示词、评分协议和脚本。

2. 固定任务类型：T2V-A14B（文生视频）或 I2V-A14B（图生视频），不得混合汇总。

3. I2V 必须固定输入图片及其 SHA256。

4. 固定分辨率、帧数、帧率、采样步数、seed 和生成参数。

5. 保存每条生成视频、提示词、参数和评分明细。

6. 若公开材料不足以完整复现，应标记为“基于公开协议的部分复现”或“官方基准子集”，列明缺失项，不得宣称完整复现 Wan-Bench 2.0。

### **3.7 Wan2.2 第三方扩展评测**

| Benchmark  | 属性  | 评测内容                         | 优先级      |
| ---------- | --- | ---------------------------- | -------- |
| VBench     | 第三方 | 主体一致性、背景一致性、运动平滑度、动态程度、画面质量等 | 本期必测（子集）       |
| VBench-I2V | 第三方 | 图生视频的输入图像保持和视频质量             | P2，仅 I2V |

VBench/VBench-I2V 不是 Wan 官方 Benchmark，报告中必须与 Wan-Bench 2.0 分开呈现；本期 VBench 子集用于端侧质量基线（见 3.2）。

## **4. 质量评测流水线**

### **4.1 架构**

```
Benchmark Dataset
       |
       v
Prompt / Input Loader
       |
       v
Model Adapter (Qwen-Image / Wan2.2)
       |
       v
Image / Video Generation
       |
       v
Artifact Store (images / videos / metadata)
       |
       v
Official Evaluator / Scoring Script
       |
       v
Per-sample Results
       |
       v
Aggregate Scores + Report
```

生成和评分必须解耦：

- 生成阶段只负责模型推理、保存图片/视频及生成参数。

- 评分阶段读取已生成文件，执行对应评测脚本。

- 评分器升级后可重新评分，不需要重新生成。

### **4.2 数据集目录**

```
datasets/
  qwen_image/
    dpg/
    geneval/
    oneig/
      en/
      zh/
    tiif/
    cvtg_2k/
    chinese_word/
    longtext/
      en/
      zh/
  wan22/
    wan_bench_2_0/
      t2v/
      i2v/
  optional/
    vbench/
    vbench_i2v/
```

数据集 manifest 应保存：

- 下载来源和许可证。

- 数据集版本或 commit。

- 样本 ID、prompt、输入图片路径（若有）。

- 参考答案/评分元数据（若有）。

- 文件 SHA256。

- 预处理脚本版本。

不要把未获许可的数据集原文件提交到公开仓库；可保存下载脚本、manifest 和校验值。

### **4.3 统一样本清单格式**

```
{
  "sample_id": "qwen_dpg_000001",
  "benchmark": "DPG-Bench",
  "split": "test",
  "task": "text_to_image",
  "prompt": "A sample prompt...",
  "input_image": null,
  "expected_metadata": {},
  "dataset_version": "exact-version",
  "seed": 42
}
```

这是项目内部统一格式示例，不代表官方数据集原始文件采用相同结构。应通过 Loader 转换，不要直接改写原始数据。

### **4.4 固定生成参数**

必须固定或记录：

- seed；

- 分辨率/宽高比；

- diffusion steps；

- CFG/guidance；

- sampler/scheduler；

- 输出数量；

- 模型精度和量化方式；

- prompt extension 开关；

- 图片输入及预处理参数；

- 视频帧数、帧率和时长；

- 软件版本、运行环境。

如果官方 Benchmark 协议指定参数，以官方协议为准。不能为了提高速度擅自减少步数，再把结果称为官方配置。

## **5. 本机推理性能 Benchmark**

质量评测与性能评测分开运行。性能评测可使用固定的小型提示词集，不必每次都执行全部质量数据集。

扩散模型在 64GB 统一内存上正式评测**只做单并发（batch=1）**；文本线的 2/4/8 并发阶梯不适用，最多另做“排队串行吞吐”口径。不同量化/运行时/分辨率/步数结果**分开报告，不混算**。

### **5.1 Qwen-Image 20B 性能指标**

| 阶段   | 指标                                |
| ---- | --------------------------------- |
| 模型加载 | 模型加载耗时、权重读取耗时                     |
| 文本编码 | Text Encoder 耗时                   |
| 去噪   | 首步耗时、平均 step 耗时、P95 step 耗时、总去噪耗时 |
| VAE  | VAE Decode 耗时                     |
| 端到端  | 总生成耗时、images/min                  |
| 资源   | 峰值统一内存、CPU/GPU 利用率、带宽压力           |

图像扩散模型不使用 LLM 的 Prefill TPS/Decode TPS。建议使用 diffusion steps/s、image generation time、images/min。

Qwen-Image 走 mflux（MLX 原生）：8bit 质量基线，4/6bit 性能摸底；6bit 及以下可能明显画质退化，质量与性能分档报告。

### **5.2 Wan2.2 A14B（双专家 MoE）性能指标**

| 阶段    | 指标                                |
| ----- | --------------------------------- |
| 模型加载  | 加载耗时、offload/权重搬运耗时               |
| 文本编码  | T5 编码耗时                           |
| 高噪声专家 | 高噪声专家阶段耗时                         |
| 专家切换  | 高噪声到低噪声专家的切换/搬运耗时                 |
| 低噪声专家 | 低噪声专家阶段耗时                         |
| 解码    | VAE Decode 耗时                     |
| 导出    | 视频编码和封装耗时                         |
| 端到端   | 总生成耗时、Generated Frames/s、视频秒数/min |
| 资源    | 峰值统一内存、CPU/GPU 利用率、带宽压力           |

Wan2.2 A14B 使用高噪声和低噪声两个专家，每个专家约 14B 参数，模型总参数规模约 27B，但每个去噪步骤只激活其中一个专家。因此应分别计时专家阶段和专家切换。

输出视频的 24 FPS 是播放帧率，不等于模型每秒生成 24 帧。必须单独计算 Generated Frames/s。

Wan2.2 走 ComfyUI-GGUF（torch MPS）：Q4_K_M 为主，Q8_0 视冒烟内存定；Lightning 4 步 LoRA 只作性能/吞吐对照，不进质量基线。480p×33 帧×20 步为正式档（官方 frame_num=81 / sample_steps=40，因时间降档），720p 属探索档。

### **5.3 性能提示词集**

建立独立 `performance_prompts.jsonl`：

- Qwen-Image：短 prompt、复杂构图 prompt、文字渲染 prompt。

- Wan2.2 T2V：简单运动、复杂运动、多主体场景。

- Wan2.2 I2V（非本期，T2V 已锁定）：固定输入图片，观察主体保持和运动变化。

不同分辨率、帧数、采样步数的结果不能直接横向比较。

### **5.4 官方性能数据的使用边界**

Wan 官方仓库提供不同 GPU 上的推理耗时和峰值 GPU 内存测试，包含 offload、精度转换、多 GPU 配置及预热后多次样本平均等设置。

这些结果仅作为官方 CUDA 环境参考，不能直接与 M5 统一内存数据对比：

- GPU、驱动、CUDA、框架和 offload 行为不同。

- Peak GPU Memory 不等于 Apple Silicon 统一内存峰值。

- 对比必须列出运行时、精度、分辨率、帧数和参数。

### **5.5 内存与耗时量级预估（⚠️ 待冒烟实测校准，不写入报告当实测值）**

| 配置 | 权重占用粗估 | 64GB 判断 |
| --- | --- | --- |
| Qwen-Image 8bit（mflux） | DiT ~20GB + TE bf16 ~14GB + VAE/激活 | 35–45GB，单任务可行 |
| Qwen-Image 4bit（mflux） | DiT ~10–12GB + TE ~14GB | 25–32GB，性能摸底 |
| Wan2.2 T2V-A14B GGUF Q4_K_M | 2×9.7GB + T5 fp8 ~6.7GB + VAE/激活 | 30–40GB（480p）可行 |
| Wan2.2 T2V-A14B GGUF Q8_0 | 2×15.4GB + T5 ~11GB + 激活 | 45–55GB（480p），盯 swap |
| Wan2.2 720p×33 帧（Q4） | 激活约为 480p 的 2.5–3 倍 | 探索档，先单条试跑 |

耗时量级（FLOPs 粗算，M5 Pro GPU 有效算力按 15–30 TFLOPS 假设）：Qwen-Image 8bit 1024×1024×30–50 步约 **2–6 分钟/张**；Wan2.2 Q4 480p×33 帧×20 步约 **≈40 分钟/条（12-14 实测外推）**；720p 再乘约 2.5–3。推论：生图质量子集控制在 4–5 集 × 10–20 条（约 3 小时）、生视频 VBench 子集约 5 条（约 3 小时）。

## **6. 统一内存带宽压力测试**

### **6.1 现有 BandwidthStressor 的问题**

现有实现主要通过 NumPy 在 CPU 侧执行大数组复制/求和，例如：

```
dst[:] = src
_ = float(src.sum())
```

这能形成 CPU 侧访存压力，但不能代表 GPU 侧流式访存，也不能测量 CPU 和 GPU 同时访问统一内存时的竞争。

现有 GPU matmul 属于计算负载，不是纯粹的 GPU 内存带宽测试。因此本次不新增重复的 GPU Compute Stress，而是在 BandwidthStressor 内扩展 GPU 访存能力。

### **6.2 改造目标**

BandwidthStressor 增加三种模式：

| 模式      | CPU 访存 | GPU 访存 | 用途                    |
| ------- | ------ | ------ | --------------------- |
| `cpu`   | 是      | 否      | CPU 侧有效带宽             |
| `gpu`   | 否      | 是      | GPU 侧有效带宽             |
| `mixed` | 是      | 是      | CPU+GPU 同时访问统一内存，观察竞争 |

不新增内存容量压力测试，不新增重复的 CPU 计算压力测试。

### **6.3 组件结构**

```
BandwidthStressor
  ├── CPU Bandwidth Worker
  │     └── NumPy large-array streaming read/write
  ├── GPU Bandwidth Worker
  │     └── MLX / Metal streaming read-write kernel
  ├── Mixed Coordinator
  │     ├── barrier start
  │     ├── synchronized duration
  │     └── collect CPU/GPU metrics
  └── Result Aggregator
```

核心控制逻辑集中在 BandwidthStressor，但 GPU 侧需要独立 MLX/Metal kernel/helper，不应将 GPU kernel 硬塞进 CPU NumPy 实现。

### **6.4 GPU 带宽 Kernel**

概念伪代码：

```
# 伪代码：表达访存设计，不代表 MLX API 的最终签名
def gpu_streaming_step(a, b):
    out = a + b
    mx.eval(out)  # 确保计算被执行
    return out
```

正式实现要求：

1. 工作集足够大，尽量降低缓存命中对估算的影响。

2. 预分配输入和输出 buffer。

3. 每轮迭代确保 GPU 工作完成后再计时或采样。

4. 尽可能使用 Metal 自定义 kernel，明确读写字节数。

5. 记录字节数估算方法。

6. 不把 GPU matmul 当作 GPU 带宽测试。

### **6.5 Mixed 并发策略**

1. CPU/GPU Worker 先完成 buffer 分配和预热。

2. Coordinator 建立同步 barrier。

3. CPU 和 GPU 同时开始 streaming loop。

4. 按固定运行时间或迭代次数结束。

5. 结束时同步 GPU，避免把异步提交时间当作执行时间。

6. 分别收集 CPU/GPU 字节数和耗时。

7. 汇总有效带宽，并标记为软件估算值。

### **6.6 带宽指标**

建议记录：

- `cpu_effective_gbps`

- `gpu_effective_gbps`

- `mixed_cpu_effective_gbps`

- `mixed_gpu_effective_gbps`

- `mixed_total_effective_gbps`

- `cpu_slowdown_ratio`

- `gpu_slowdown_ratio`

计算：

```
effective_bandwidth_GBps =
    estimated_bytes_transferred / elapsed_seconds / 1e9

mixed_total_effective_gbps =
    mixed_cpu_effective_gbps + mixed_gpu_effective_gbps

cpu_slowdown_ratio =
    1 - mixed_cpu_effective_gbps / cpu_only_effective_gbps

gpu_slowdown_ratio =
    1 - mixed_gpu_effective_gbps / gpu_only_effective_gbps
```

以上是按数组/Kernel 逻辑估算的有效带宽，不是硬件 DRAM 控制器计数器直接测得的物理带宽。CPU/GPU cache、读写合并、编译器优化等都会影响估算。慢化比例即使为负也应保留原始值，结合噪声和缓存行为分析，不要强行截断。

### **6.7 压力等级和校准**

CPU 和 GPU 压力等级分别校准：

- CPU：数组规模、线程数、占空比。

- GPU：buffer 大小、kernel 并发、占空比。

- Mixed：分别设置 CPU/GPU 压力，不直接把两个单独峰值相加当作统一内存上限。

建议档位：

- Low：轻度竞争。

- Medium：中度持续竞争。

- High：高压力，观察吞吐下降和推理退化。

- Max：接近可持续峰值，必须有温度、内存和系统稳定性保护。

每档独立预热、重复测试，报告均值、标准差、P50/P95。

## **7. 模型推理与资源竞争测试矩阵**

| 场景  | 模型推理       | CPU 压力 | GPU 计算压力 | 带宽压力          | 目的               |
| --- | ---------- | ------ | -------- | ------------- | ---------------- |
| B0  | 无          | 无      | 无        | 无             | 系统空闲基线           |
| B6  | Qwen-Image | 无      | 无        | 无             | Qwen 推理基线        |
| B7  | Qwen-Image | 有      | 无        | 无             | CPU 计算对 Qwen 的影响 |
| B8  | Qwen-Image | 无      | 有        | 无             | GPU 计算对 Qwen 的影响 |
| B9  | Qwen-Image | 无      | 无        | mixed         | 统一内存带宽对 Qwen 的影响 |
| B10 | Wan2.2     | 无      | 无        | 无             | Wan 推理基线         |
| B11 | Wan2.2     | 有      | 无        | 无             | CPU 计算对 Wan 的影响  |
| B12 | Wan2.2     | 无      | 有        | 无             | GPU 计算对 Wan 的影响  |
| B13 | Wan2.2     | 无      | 无        | mixed         | 统一内存带宽对 Wan 的影响  |

**档位口径与题目分配（沿用文本 sweep 的 13 档同题配对口径）：**

- 档位：`baseline 0` + `cpu / gpu / bandwidth` × `20 / 40 / 60 / 80`，共 **13 档**。
- **生图（Qwen-Image）：每档 10 题**，跨评测集抽（GenEval 3 + DPG-Bench 3 + CVTG-2K 2 + ChineseWord 2），13 档共用同一份题；10 题 × 13 档 = 130 张 ≈ 6.5 小时/完整 sweep。
- **生视频（Wan2.2）：每档 1 题**，13 档共用同一道题；1 题 × 13 档 = 13 条 ≈ 6.5 小时/完整 sweep。
- **关键档先行**：冒烟后先跑 `baseline + cpu60 + gpu60 + bandwidth60`（4 档，生图约 2h、生视频约 2h）摸底内存/swap/耗时，再决定是否全量 13 档或裁剪高风险档（bandwidth / memory 叠加易 OOM）。
- 每档同题配对（同 prompt + seed + 分辨率 + 步数/帧数），生成与 stressor 单并发、推理侧 batch=1；质量与竞争结果分 run_id，不混算。

**固定生图 10 题清单（每档共用，同题配对）：**

| # | 评测集 | 能力维度 | 固定 prompt |
| --- | --- | --- | --- |
| 1 | GenEval | 数量+颜色 | A photo of three red apples on a wooden table. |
| 2 | GenEval | 颜色+位置 | A green apple on the left side of a blue bowl. |
| 3 | GenEval | 数量+位置 | Two cats to the right of a dog. |
| 4 | DPG-Bench | 多属性+对象关系 | A small white rabbit wearing a red bowtie, sitting next to a large brown dog, in a sunny garden, with a wooden fence in the background. |
| 5 | DPG-Bench | 多对象+空间 | A black car parked in front of a red brick house, with a green tree on the left and blue sky above. |
| 6 | DPG-Bench | 人物+属性+数量 | A chef in a white hat and blue apron holding a yellow plate with three green apples, standing in a modern kitchen. |
| 7 | CVTG-2K | 英文文字渲染 | A storefront sign with the text "OPEN 24 HOURS" in bold white letters. |
| 8 | CVTG-2K | 英文文字渲染 | A poster with the text "SALE 50% OFF" in large red letters. |
| 9 | ChineseWord | 中文汉字渲染 | 一张写着「兰州拉面」四个大字的红色招牌。 |
| 10 | ChineseWord | 中文汉字渲染 | 一张海报，上面用书法体写着「新年快乐」四个字。 |

- 每题固定 seed（建议 seed=42 起逐题递增，或统一 seed 列表），跨 13 档完全一致；分辨率 1024×1024、30 步、8bit 质量基线，产出逐条落盘 + SHA256。
- 判分：题 1–6 用官方检测器 / VLM + 人工，题 7–10 用 OCR（字符/词命中率）。本清单与 §3.1 质量子集的类别对齐（GenEval / DPG / CVTG-2K / ChineseWord）。
- 清单落盘为 manifest：`results/t2i_fixed10_v2.jsonl`（官方 v2；字段 `prompt_id / benchmark / category / prompt / seed`），harness `bench_t2i.py` 用 `--manifest` 读取。

**固定生视频 1 题清单（每档共用，同题配对）：**

- VBench `motion smoothness`：`A red car driving down a city street, with buildings on both sides.`（seed=42；480p×33 帧×16fps×20 步，量化 Q4_K_M 或 Q8_0 以冒烟内存定）。
- 清单落盘为 manifest：`results/t2v_fixed1_v2.jsonl`（官方 v2；质量线 5 题用 `t2v_fixed5_v2.jsonl`），harness `bench_t2v.py` 用 `--manifest` 读取。

### **7.1 运行规则**

- 固定 prompt、seed、分辨率和采样参数。

- 扩散模型推理只做单并发（batch=1）；CPU/GPU/带宽 stressor 可多档位，但推理侧不并发。

- 测试前记录空闲内存、可用温度/功耗指标和后台负载。

- 生图/生视频题目数与关键档先行见上方「档位口径与题目分配」；完整 sweep 前必须先冒烟确认内存/swap。

- 模型推理与质量评分分开运行，避免评分器成为额外负载。

## **8. 结果数据结构**

所有结果建议以 JSONL 保存，便于聚合和报告生成。

### **8.1 模型性能结果**

```
{
  "run_id": "qwen_image_perf_20261207_001",
  "task": "t2i",
  "model": "Qwen-Image",
  "model_repo": "Qwen/Qwen-Image",
  "model_revision": "exact-revision",
  "quantization": "8bit",
  "text_encoder_precision": "bf16",
  "runtime": "mflux",
  "runtime_version": "0.24.0",
  "mlx_version": "0.32.4",
  "machine": "macmini-m5-jiuwen",
  "resolution": "1024x1024",
  "steps": 30,
  "guidance": 4.0,
  "seed": 42,
  "timing_s": {
    "model_load": null,
    "text_encode": null,
    "denoise_step_s_p50": null,
    "denoise_step_s_p95": null,
    "vae_decode": null,
    "end_to_end": null
  },
  "memory": {
    "peak_unified_memory_gb": null,
    "peak_rss_gb": null,
    "swap_delta_gb": null
  },
  "gpu_busy_pct": null,
  "system": {
    "macos": "record-version",
    "chip": "Apple M5 Pro",
    "gpu_cores": 20,
    "unified_memory_gb": 64
  },
  "output_path": null,
  "output_sha256": null,
  "error": null
}
```

未采集数据使用 `null`，不要用 0 冒充真实测量值。

### **8.2 质量评测结果**

```
{
  "run_id": "qwen_dpg_20261207_001",
  "model": "Qwen-Image",
  "model_revision": "exact-revision",
  "benchmark": "DPG-Bench",
  "benchmark_version": "exact-version",
  "evaluator_revision": "exact-commit",
  "num_samples": null,
  "metrics": {
    "overall": null
  },
  "artifacts_dir": "artifacts/qwen_image/dpg/",
  "status": "completed"
}
```

每个 Benchmark 使用自己的 metrics，不要把不同 Benchmark 分数强行合并为一个无依据的总分。本期质量结果以 `ocr_hit`、`vlm_score` 等字段承载，官方 Benchmark 全量分数（二期）单独落库，不与子集混算。

### **8.3 带宽结果**

```
{
  "run_id": "bandwidth_mixed_001",
  "mode": "mixed",
  "duration_s": 60,
  "cpu": {
    "estimated_bytes": null,
    "effective_gbps": null
  },
  "gpu": {
    "estimated_bytes": null,
    "effective_gbps": null
  },
  "mixed_total_effective_gbps": null,
  "notes": "Software-estimated effective bandwidth; not hardware DRAM counter"
}
```

## **9. 项目目录结构**

```
mac-genai-benchmark/
├── README.md
├── pyproject.toml
├── configs/
│   ├── hardware.yaml
│   ├── qwen_image.yaml
│   ├── wan22_t2v.yaml
│   ├── wan22_i2v.yaml
│   ├── quality_benchmarks.yaml
│   └── contention.yaml
├── datasets/
│   ├── qwen_image/
│   │   ├── dpg/
│   │   ├── geneval/
│   │   ├── oneig/
│   │   ├── tiif/
│   │   ├── cvtg_2k/
│   │   ├── chinese_word/
│   │   └── longtext/
│   └── wan22/
│       └── wan_bench_2_0/
├── models/
│   ├── qwen_image/
│   └── wan22/
├── adapters/
│   ├── base.py
│   ├── qwen_image_adapter.py
│   └── wan22_adapter.py
├── benchmarks/
│   ├── quality/
│   │   ├── qwen_image/
│   │   │   ├── dpg/
│   │   │   ├── geneval/
│   │   │   ├── oneig/
│   │   │   ├── tiif/
│   │   │   ├── cvtg_2k/
│   │   │   ├── chinese_word/
│   │   │   └── longtext/
│   │   └── wan22/
│   │       └── wan_bench_2_0/
│   └── performance/
│       ├── qwen_image_profiler.py
│       └── wan22_profiler.py
├── stressors/
│   ├── cpu_stressor.py
│   ├── gpu_stressor.py
│   ├── bandwidth_stressor.py
│   └── gpu_bandwidth_kernel.py
├── runner/
│   ├── run_quality.py
│   ├── run_performance.py
│   ├── run_contention.py
│   └── run_matrix.py
├── monitor/
│   └── monitor_machine.py
├── reports/
│   ├── report_generator.py
│   └── templates/
└── results/
    ├── quality/
    ├── performance/
    ├── contention/
    └── reports/
```

> **落地说明**：以上为独立项目参考结构。实际实现按设计文档落入本仓库（LLMEval）`tools/` 与 `results/`：生图/生视频 harness 统一为 `tools/bench_t2i.py` / `tools/bench_t2v.py`，复用 `tools/monitor_machine.py` 与现有 ioreg GPU 采样；报告生成沿用仓库现有样式，设计/笔记类文档入 `docs/`。jiuwen 侧权重与产物目录约定见设计文档 5.7 节。

## **10. 配置文件示例**

### **10.1 Qwen-Image**

```
model:
  name: Qwen-Image
  repo: Qwen/Qwen-Image
  revision: exact-model-revision
  runtime: mflux
  quantization: 8bit              # 质量基线；性能摸底 4/6bit
  text_encoder_precision: bf16

generation:
  width: 1024
  height: 1024
  steps: 30
  seed: 42
  guidance_scale: 4.0
  batch_size: 1                   # 正式评测单并发

# 二期对标论文（本期以官方 benchmark 子集 + 评分，见第 3 节）
quality_benchmarks:
  - dpg
  - geneval
  - oneig_en
  - oneig_zh
  - tiif
  - cvtg_2k
  - chinese_word
  - longtext_en
  - longtext_zh

performance:
  warmup_runs: 1
  measured_runs: 5
```

示例参数不能覆盖 Benchmark 自身规定的参数，正式运行应以具体模型版本和官方评测协议为准。

### **10.2 Wan2.2**

```
model:
  name: Wan2.2
  variant: T2V-A14B
  repo: QuantStack/Wan2.2-T2V-A14B-GGUF
  revision: exact-model-revision
  runtime: comfyui-gguf          # ComfyUI + ComfyUI-GGUF（torch MPS）
  quantization: Q4_K_M           # Q8_0 视冒烟内存定

generation:
  resolution: 480p
  frames: 81
  fps: 16
  steps: 40
  shift: 12.0
  guidance: record-guidance      # 低/高噪声分别 3.0/4.0
  seed: 42
  batch_size: 1

# 二期对标论文
quality_benchmarks:
  - wan_bench_2_0

performance:
  warmup_runs: 1
  measured_runs: 5
```

T2V-A14B 和 I2V-A14B 使用独立配置和结果目录。

### **10.3 统一内存带宽**

```
bandwidth:
  modes:
    - cpu
    - gpu
    - mixed

  duration_seconds: 60
  warmup_seconds: 10
  measured_runs: 5

  cpu:
    workers: auto
    working_set_gb: 8

  gpu:
    working_set_gb: 8

  mixed:
    synchronize_start: true
    synchronize_end: true
```

工作集应根据模型运行时剩余内存动态调整，避免占用过多内存造成 swap 或 OOM。

## **11. 命令行接口建议**

```
# 生图官方 benchmark 子集（mflux，GenEval/DPG 子集 + 评分）
python tools/bench_t2i.py --model qwen_image --quant 8bit --resolution 1024x1024 --steps 30

# 生视频 VBench 子集（ComfyUI-GGUF）
python tools/bench_t2v.py --task t2v --quant Q4_K_M --resolution 480p --frames 81 --steps 40

# 统一内存带宽（沿用现有 resource_stressor）
python tools/resource_stressor.py --mode bandwidth --kind cpu
python tools/resource_stressor.py --mode bandwidth --kind gpu
python tools/resource_stressor.py --mode bandwidth --kind mixed

# 模型 + 统一内存带宽竞争（单并发，batch=1）
python tools/run_contention_bench.py --model qwen_image --stress bandwidth_mixed
python tools/run_contention_bench.py --model wan22 --task t2v --stress bandwidth_mixed

# 报告生成（沿用仓库现有样式）
python tools/write_sweep_report.py --input results/
```

以上为建议 CLI，实际实现应与现有工程入口统一。

## **12. 报告内容**

最终报告至少包含：

### **12.1 环境信息**

- Mac mini M5 Pro 硬件信息。

- macOS、Python、MLX/Metal、模型运行时版本。

- 模型版本、量化精度和启动参数。

### **12.2 质量评测**

本期（官方 benchmark 子集）：

- 生图 GenEval/DPG 子集：官方检测器能跑就评分，否则 VLM + 人工抽检；文字渲染（可选）用 CVTG-2K/ChineseWord 子集 + OCR。

- 生视频 VBench 子集约 5 条：分维度分数 + 人工抽检，注明“子集、非全量榜单”。

二期（官方 Benchmark，对标论文）：

Qwen-Image：

- DPG-Bench

- GenEval

- OneIG-Bench EN/ZH

- TIIF-Bench

- CVTG-2K

- ChineseWord

- LongText-Bench EN/ZH

Wan2.2：

- Wan-Bench 2.0

- 若为部分复现，明确数据集覆盖率、缺失项和偏差。

每个 Benchmark 展示：

- 官方指标名称和定义。

- 样本数、成功数、失败数。

- 总分和子项分数。

- 数据集版本、评分器版本。

- 典型成功/失败样例。

### **12.3 推理性能**

- 模型加载耗时。

- 各阶段耗时。

- 总生成耗时。

- 图片生成 images/min。

- 视频生成 Frames/s。

- 峰值统一内存。

- 重复测试均值、标准差、P50/P95。

### **12.4 资源竞争**

- CPU-only 有效带宽。

- GPU-only 有效带宽。

- CPU+GPU mixed 有效带宽。

- CPU/GPU 单独吞吐下降比例。

- 推理耗时变化率。

- 内存压力和系统稳定性。

### **12.5 结论**

分别回答：

1. 模型质量表现如何？

2. M5 是否能够稳定运行？

3. 哪个阶段最耗时？

4. CPU/GPU 计算竞争影响多大？

5. CPU/GPU 同时访问统一内存时，推理性能下降多少？

6. 量化、offload 或社区移植对结果有多大影响？

## **13. 开发优先级**

### **P0：资源压力测试**

- 盘点现有 `resource_stressor.py`。

- 保留 CPUStressor。

- 保留 GPUStressor 计算压力测试。

- 扩展 BandwidthStressor，增加 CPU/GPU/mixed。

- 实现 GPU MLX/Metal streaming kernel。

- 增加并发同步、预热、重复测试和 JSONL 输出。

- 验证 Mixed 模式确实同时产生 CPU 和 GPU 访存。

### **P1：模型推理性能**

- 确认 mflux（Qwen-Image 8/4bit）在目标机可用。

- 确认 ComfyUI-GGUF（Wan2.2 A14B Q4_K_M/Q8_0）在目标机可用。

- 实现 Qwen-Image 阶段计时。

- 实现 Wan2.2 阶段计时。

- 记录统一内存峰值和端到端耗时。

- 建立固定性能提示词集。

### **P2：官方 benchmark 子集评测**

- 接入 GenEval 子集、DPG-Bench 子集（生图），VBench 子集（生视频），固定 seed 与子集清单。

- 官方评分器（检测器/辅助模型）能跑就评分，跑不动的标注跳过。

- 文字渲染（可选）用 CVTG-2K/ChineseWord 子集 + OCR（PaddleOCR/EasyOCR）判分。

- VLM 裁判（mlx-vlm + Qwen3.8-27B）与人工抽检兜底。

- 4bit vs 8bit、Q4_K_M vs Q8_0 并排对比。

- 失败/超时样本显式记录，不静默丢弃。

### **P3：官方 Benchmark 二期与扩展**

- 接入 DPG-Bench、GenEval、OneIG-Bench EN/ZH、TIIF-Bench。

- 接入 CVTG-2K、ChineseWord、LongText-Bench EN/ZH。

- 获取并接入 Wan-Bench 2.0 可用公开材料；不能完整复现时明确标注，不用自定义分数冒充官方结果。

- 增加 VBench/VBench-I2V 全量第三方评测（本期已做子集）。

- 增加 Qwen-Image 图像编辑评测：GEdit、ImgEdit、GSO。

- 完整测试矩阵自动运行 + Markdown/HTML 报告 + 不同量化/分辨率/步数对比。

## **14. 验收标准**

### **14.1 统一内存带宽**

- `cpu`、`gpu`、`mixed` 三种模式可独立运行。

- Mixed 能同步启动 CPU 和 GPU Worker。

- GPU kernel 有明确读写行为，避免重复分配引入噪声。

- 输出 CPU/GPU 分项有效带宽和混合总有效带宽。

- 报告说明带宽为软件估算，不冒充硬件 DRAM 计数器数据。

### **14.2 质量评测**

本期（官方 benchmark 子集）：

- 子集样本与 seed 清单可复现，逐条产物 + JSON 元数据落盘，记录官方数据版本与子集覆盖范围。

- 官方评分器能跑就评分，跑不动的显式标注跳过原因；OCR 与 VLM 裁判模型/版本/prompt/温度全记录，VLM 分数不替代人工基准。

- 失败/超时样本显式报告，不静默丢弃；子集分数注明非全量榜单，不与论文全量分数直接对比。

二期（官方 Benchmark）：

- 每个必测 Benchmark 有独立 loader、runner 和 evaluator 适配层。

- 模型版本、数据集版本、生成参数和评分器版本可追溯。

- 可从已有生成结果重新评分。

- 失败样本可通过 sample_id 定位。

- 保留官方原始指标，不强行归一化成一个总分。

- Wan-Bench 2.0 部分复现时明确标注覆盖范围。

### **14.3 性能 Benchmark**

- 记录模型加载、阶段耗时和端到端耗时。

- 至少 1 次预热、5 次正式测试（资源允许时）。

- 记录均值、标准差、P50/P95。

- 结果包含运行时、量化、offload 和系统环境元数据。

## **15. 官方资料与参考链接**

### **Qwen-Image**

1. [Qwen-Image Technical Report](https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/Qwen_Image.pdf?utm_source=chatgpt.com)  
   官方技术报告，介绍 DPG、GenEval、OneIG-Bench、TIIF、CVTG-2K、ChineseWord、LongText-Bench、GEdit、ImgEdit、GSO 等评测。

2. [Qwen-Image 官方 GitHub](https://github.com/QwenLM/Qwen-Image?utm_source=chatgpt.com)  
   模型、推理示例和项目说明。

3. [Qwen-Image 官方博客](https://qwenlm.github.io/blog/qwen-image/?utm_source=chatgpt.com)  
   官方模型能力和 Benchmark 概览。

### **Wan2.2**

1. [Wan2.2 官方 GitHub](https://github.com/Wan-Video/Wan2.2?utm_source=chatgpt.com)  
   官方模型仓库、推理说明、Wan-Bench 2.0 和性能测试说明。

2. [Wan2.2 Hugging Face 模型组织](https://huggingface.co/Wan-AI?utm_source=chatgpt.com)  
   检查 T2V-A14B、I2V-A14B 等模型版本和权重信息。

### **第三方扩展**

1. [VBench](https://github.com/Vchitect/VBench?utm_source=chatgpt.com)  
   第三方视频生成质量评测框架。

## **16. 最终实施建议**

按以下顺序推进（与设计文档执行阶段对齐）：

1. **口径已锁定**：Wan2.2 走 T2V-A14B（文生视频）。剩余待确认：框架组合（mflux 生图 + ComfyUI-GGUF 生视频）与视频质量档量化（Q4_K_M 或 Q8_0）。

2. **R0 复查目标机**：磁盘/内存/swap/活跃进程/端口，确认无同名权重目录、机器空闲。

3. **BandwidthStressor 的 CPU/GPU/mixed 改造**——本项目资源压力测试中最明确的缺口，先于扩散模型就位。

4. **下载权重 + 建环境**：Qwen-Image（mflux 8bit/4bit）、Wan2.2 GGUF（Q4_K_M，Q8_0 视冒烟）；独立 `~/mflux-bench-venv` 与 `~/comfyui-bench`，不污染文本基线 venv。

5. **冒烟校准**：生图 512×512×低步数、视频 480p×33 帧×低步数先通链路，用实测校准 5.5 节的耗时/内存量级预估。

6. **本机性能基线**（单并发 batch=1）：Qwen-Image 与 Wan2.2 分段计时 + 峰值内存 + swap。

7. **官方 benchmark 子集评测**：生图 GenEval/DPG 子集、生视频 VBench 子集，评分器能跑就评分，跑不动的标注跳过。

8. **资源竞争矩阵**：CPU/GPU 计算与统一内存带宽压力对推理性能的影响（视频只取最小样本档）。

9. **二期官方 Benchmark**：DPG/GenEval/OneIG/TIIF/CVTG-2K/ChineseWord/LongText + Wan-Bench 2.0，对标论文时再补。

最终系统形成三条相互独立、可通过 `run_id` 关联的流水线：

- `quality pipeline`：回答生成质量如何。

- `performance pipeline`：回答模型在 M5 上运行多快、占用多少资源。

- `contention pipeline`：回答 CPU/GPU 同时访问统一内存时，模型推理受到多大影响。

这三条流水线共同构成 Mac mini M5 Pro 本地生成式大模型的完整 Benchmark 体系。

**官方资料：**

- [Qwen-Image Technical Report](https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/Qwen_Image.pdf?utm_source=chatgpt.com)

- [Qwen-Image GitHub](https://github.com/QwenLM/Qwen-Image?utm_source=chatgpt.com)

- [Wan2.2 GitHub](https://github.com/Wan-Video/Wan2.2?utm_source=chatgpt.com)

- [VBench GitHub（第三方）](https://github.com/Vchitect/VBench?utm_source=chatgpt.com)
