# Qwen3.8-Flash-Next 在 jiuwen（M5 Pro / 64GB）部署可行性分析

> 分析日期：2026-12-03（Asia/Shanghai）
> 目标机器：`macmini-m5-jiuwen`（192.168.3.5，jiuwen，Apple M5 Pro，18 核 CPU，64GB 统一内存）
> 分析性质：只读检查 + 公开模型/引擎资料核对；**尚未做任何下载、启动或写入远端机器的动作**。

---

## 一、结论（TL;DR）

1. **模型本身能装，但“完整权重全部驻留 64GB 内存”不现实，也不需要。**
   - Qwen3.8-Flash-Next 是 `qwen4exp` 新架构的对外开放权重实验型号：**核心 125B（激活 6B） + 51B n-gram 嵌入表 + 4B MTP**，总量约 180B。
   - BF16 全量约 360GB；即使 Q8_0 也要约 188GB；最激进的 1-2bit 变体文件也有 66GB 起——**单个文件就已经等于或超过整机 64GB**。

2. **该模型天然支持“把部分权重放 SSD”的部署方式，这正是它的设计卖点之一。**
   - 51.2B 的 n-gram 嵌入表（约 28.8GB @ IQ4_NL）是**查表（lookup）而不是矩阵乘法权重**，每 token 只按 n-gram 哈希读取几行。
   - llama.cpp 对其标记为 `TENSOR_READ_LAZY`，配合 `--mmap --lazy-mode on` 可以让这一整块只 mmap 到 SSD，按需读盘，不必常驻统一内存。

3. **在 64GB 上最现实的方案：用 ISTA-DASLab 的 GSQ-RCO 分片 GGUF，把“必须常驻”的 transformer 权重控制在 37–47GB，28.8GB 的 n-gram 表放 SSD。**
   - 首选 `Q2_0`（常驻 37.6GB，总文件 66.4GB）：余量充足。
   - 质量优先可选 `IQ3_XXS`（常驻 47.0GB，总文件 75.8GB）：勉强可驻留，但余量较少。
   - `IQ3_S`（常驻 54.8GB）在 64GB 机器上不推荐，接近触发交换/压缩。

4. **运行时引擎必须换成 llama.cpp（Metal），不能用当前 jiuwen 的 Splash 主链路。**
   - llama.cpp 上游（截至分析时最新 release `v1.1.0`，2026-11-26）已包含 `qwen4exp` 架构，且 Metal 后端已实现其关键的 Gated DeltaNet、DSV4 HyperConnection、top-k-mask 等算子。
   - jiuwen 当前 Splash 已解析的模型是 `qwen3_5` / `df...` 家族，未见到 `qwen4exp` 支持迹象，需要另行确认。
   - 这是非常新的实验架构：**“能加载”已有上游支持证明，但正式能力/性能评测必须先在 jiuwen 上做冒烟实测**，不能仅凭模型页声明下结论。

---

## 二、模型参数与磁盘/内存账

来源：`Qwen/Qwen3.8-Flash-Next` 官方 README/config，以及
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`、`unsloth/Qwen3.8-Flash-Next-GGUF` 的文件清单。

### 2.1 架构与参数

| 项目 | 数值 |
|---|---|
| 架构 | `qwen4exp`（Gated DeltaNet 线性注意力 + Qwen Sparse Attention 稀疏注意力 + 512 专家 MoE + n-gram 嵌入） |
| 上下文 | 原生 262,144 token，可扩展至 1M |
| 核心参数 | 125B，其中 **每 token 激活约 6B** |
| n-gram 嵌入参数 | 51B（bigram/trigram，层 2） |
| MTP | 4B（1 层多步预测头） |
| 视觉编码器 | image-text-to-text，`mmproj` 约 0.91GB（纯文本评测可不用） |
| 专家结构 | 512 routed experts / 层，每 token 激活 10 routed + 1 shared |

要点：核心 125B 是稠密线性层 + 大 MoE 表；**n-gram 的 51B 是嵌入查找表**，访问模式与传统权重完全不同。

### 2.2 关键量化/文件大小（以 GSQ-RCO 分片 GGUF 为例）

> GSQ-RCO 把模型拆成两个分片：
> - **Shard 1 = transformer 权重（matmul，需常驻统一内存）**
> - **Shard 2 = n-gram 查找表（28.8GB，可 mmap 在 SSD，按行读取）**

| 型号 | Shard1（必须常驻） | Shard2（可留 SSD） | 总下载 | 结论 |
|---|---:|---:|---:|---|
| `Q2_0` | 37.6GB | 28.8GB | 66.4GB | **64GB 上首选，余量好，速度最快** |
| `IQ2_XS` | 39.2GB | 28.8GB | 68.0GB | 同档质量略好，速度慢于 Q2_0 |
| `IQ3_XXS` | 47.0GB | 28.8GB | 75.8GB | 64GB 上“质量优先但紧凑”的边界选择 |
| `IQ3_S` | 54.8GB | 28.8GB | 83.6GB | 64GB 上不推荐，余量过小 |
| `mmproj-BF16` | 0.91GB | — | 0.91GB | 仅多模态时需要；六个文本数据集不需要 |

参考：unsloth 的动态量化的最小档 `UD-IQ1_S` 文件约 66.4GB，但质量/速度权衡弱于 GSQ-RCO 的 `Q2_0`，本分析不作为首选。

### 2.3 为什么 n-gram 表可以放 SSD

每次 generate 一步，PLE 层只做一次 n-gram 哈希近邻查找：

- `ngram_size=3`，`heads_per_ngram=8` → 每 token 读 `16` 行；
- 每行 `ple_head_dim=2560`；
- 每 token 读 `16 × 2560 = 40,960` 个元素；
- 按 IQ4_NL（4.5 bpw ≈ 0.5625B/元素）≈ **23 KB/token**。

即便 decode 到 100 token/s，也就约 2.3MB/s 的 SSD 顺序/随机小读，Apple 内建 SSD 毫无压力。**真正每 token 都要整体触碰的 transformer 权重才必须常驻**，而这部分就是 Shard1。

### 2.4 64GB 内存可行性

jiuwen 实测（只读）：

- `hw.memsize` = 68,719,476,736（64GB 统一内存）；
- SSD 可用约 442GB，容量不是问题；
- 采样时段系统已占用：free ≈ 7GB、inactive ≈ 27GB、active ≈ 27GB、wired ≈ 4GB、swap ≈ 1.6GB。实际部署前需再确认并尽量关闭非本次任务的应用/服务（**他人服务不能自己停，需用户确认**）。

模型侧内存预算估算（纯文本、`-ngl all`、n-gram 表 mmap/lazy）：

| 方案 | 常驻模型/统一内存 | 对 64GB 的宽松度 |
|---|---:|---|
| `Q2_0` | ≈ 38–41GB（Shard1 + token/输出嵌入 + KV/状态 + 少量运行页） | 适中，推荐 |
| `IQ3_XXS` | ≈ 48–50GB | 偏紧，需先释放内存，存在 swap 风险 |
| `IQ3_S` | ≈ 56GB+ | 高风险，不建议 |

KV/状态对短上下文（如 2048/4096 token）很小；但若跑超长上下文，QSA 索引/线性状态会增长，64GB 下应限制 `--ctx-size`。

---

## 三、运行时引擎

### 3.1 当前机器可用引擎（只读核对）

- 未发现 `llama-cli`/`llama-server` 系统命令；Ollama/LM Studio 存在但未确认是否已支持 `qwen4exp`。
- Splash 的应用支持模型解析目前是 `qwen3_5` / `qwen3.8-27B-DFlash2` / `qwen3.6-35B-A3B-DFlash2` 一类，未看到 `qwen4exp`。
- 结论：**默认需要引入 llama.cpp（Metal）作为 qwen4exp 运行后端**。

### 3.2 llama.cpp 支持证据（已核对上游源码）

- `src/models/qwen4exp.cpp` 存在；`LLM_ARCH_QWEN4EXP = "qwen4exp"`；
- n-gram 表以 `TENSOR_READ_LAZY` 加载，支持 `--lazy-mode on`（默认 auto：>4GiB 的此类张量自动按需读盘，需 `--mmap`）；
- Metal 后端存在 `gated_delta_net.metal`、`ssm.metal`、`ggml_metal` 的 `DSV4_HC_*`、`TOP_K_MASK`、`GATED_DELTA_NET`、`SSM_CONV/SCAN` 实现；
- 因此“架构加载 + Apple Silicon Metal 跑”具备上游依据，**但仍属新架构，需实测吞吐/TTFT/E2E 与稳定性**。

### 3.3 部署形态建议

用 `llama-server` 的 OpenAI-compatible 接口，替代 Splash 的 `--engine splash-qwen38` 链路；纯文本六个数据集不需要 `--mmproj`。

参考命令（仅示意，实际参数需按版本/实测调整；正式执行属 R2，需逐项批准）：

```bash
llama-server \
  -m /path/to/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  -m /path/to/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf \
  -ngl all \
  --mmap \
  --lazy-mode on \
  --ctx-size 4096 \
  -ngl 999 2>/dev/null
```

（多分片模型在 llama.cpp 中把两个 `.gguf` 都放进 `-m` 或指定目录；以最终版本用法为准。）

---

## 四、部署前必须确认/校验的项

1. **引擎可行性实测**：在 jiuwen 上先做 1–3 题冒烟（`--limit-per-dataset 1`、`--max-output-tokens 256`、`--concurrency 1`），确认 qwen4exp 在该版 llama.cpp / Metal 能正确 decode、字段返回、无 NaN/OOM。
2. **内存落地**：用现有 `tools/monitor_machine.py` 采 CPU/GPU/内存/swap，重点看 `Compressed`、`Swapouts`、GPU 内存占用是否把系统逼到交换。
3. **速度基线**：同步记录 TTFT、decode token/s、GPU 利用率（`llama-server` 进程，而非 `ollama`）、每 token SSD 读放大是否异常。
4. **磁盘与下载**：442GB 可用足够；但下载 66–84GB 属 R2，需逐项批准，并使用 `hf-mirror.com` 以规避国际链路不通。
5. **质量口径**：Q2_0 与 IQ3_XXS 是“较小显存 vs 高分”的权衡。若评测目标是和现有 Qwen3.8-27B 比精度，建议优先 IQ3_XXS；若目标是吞吐/可行性验证，Q2_0 更稳。
6. **明确边界**：`Qwen3.8-Flash-Next` 是 open-weight 实验预览；官方生产版 `Qwen3.8-Flash`（默认 1M 上下文/内置工具）目前只在 Qwen Cloud，本地只能部署 Next 版本。

---

## 五、结论

**可行，但正确姿势是“小量化 transformer 权重常驻 64GB 统一内存 + 28.8GB n-gram 表 mmap 到 SSD”，而不是把 66–84GB 文件全部塞进内存。**

- 推荐方案：GSQ-RCO `Q2_0`（37.6GB 常驻）或 `IQ3_XXS`（47.0GB 常驻） + `llama.cpp Metal` + `--lazy-mode on`。
- 最不建议：在 64GB 机器上尝试把 `IQ3_S`（54.8GB 常驻）或 Q8_0 全量驻留。
- 所有“下载模型、安装推理后端、启动服务”均为 R2 级操作，需在当前对话按“单台主机、明确操作、明确影响”逐项获批后再执行；本分析只做只读检查与资料核对。

---

## 六、补充更新（2026-12-03 14:15）：MLX 引擎与“下载是否影响现有进程”

### 6.1 能否用 MLX

分两层结论：

1. **Apple 官方 `mlx-lm` 已经支持 `qwen4_exp` 架构。**
   - 上游 `mlx_lm/models/qwen4_exp/` 已存在（`model.py` / `layers.py` / `config.py` / `checkpoint.py`），实现了 Gated DeltaNet、QSA 稀疏注意力（带 Metal 内核）、SparseMoE、NGramEmbedding / PLELayer。
   - 也就是说 MLX 生态层面“能跑 Qwen3.8-Flash-Next”，不再是纯 GGUF/llama.cpp 独占。

2. **但标准 `mlx-lm` 在 64GB 上装不下，因为它没有内置“n-gram 表留 SSD 按行读”的 lazy 流式路径。**
   - `NGramEmbedding` 被实现成一组 `nn.Embedding`，加载后整体进入统一内存；
   - 51B 的 n-gram 表即便量化到 4-bit 也要约 25.5GB，全模型 4-bit 总量约 88–90GB，仍然超过 64GB；
   - 若表不量化（fp16），单 n-gram 表就约 102GB，更不可能。
   - 因此：**如果只装 `mlx-lm` 官方包直接 `mlx_lm.generate`，64GB 机器不可行。**

3. **MLX 的现实路线是社区专做 SSD 流式 n-gram 的引擎。** 已出现的项目（需逐一评估成熟度/真伪）例如：
   - `carloslfu/slotstream`（Swift + MLX/Metal，把模型从 SSD 流式加载，面向 16–64GB Mac）
   - `thomas-hiddenpeak/Qwen4-MLX`（MLX/Metal + SSD-streamed n-gram embeddings）
   - `PipeNetwork/qwen38-flash-next-mlx`、`Cerynitius/mlx-inference-qwen38-flash`、`KrakowiakK/ENGINE` 等
   - 这些都是第三方实现，不是 Apple 官方 `mlx-lm` 的默认行为，使用前必须做冒烟和代码审查。

4. **对比结论：** 若目标是“64GB + SSD offload + 尽量少折腾”，**llama.cpp（Metal）+ GSQ-RCO 分片 GGUF + `--lazy-mode on` 仍是最省事的首选**，因为 offload 是上游内置的；MLX 可行，但需要引入并验证社区流式引擎，或自行实现 n-gram 表的按需读盘。

### 6.2 下载模型权重是否影响 jiuwen 正在进行的进程（本次只读核查）

当前机器状态（2026-12-03 14:13，R0 只读）：

- `load averages: 0.67 0.71 0.96`（18 核），CPU 总体空闲；
- 未发现 `splash` / `ollama` / `mlx` / `llama` 推理进程在跑；
- 主要常驻：NVIDIA PAIR（Renderer，约 1% CPU）、DeepSeek Harness（0.1%）、一个 exo Python（约 1%）、limactl（Lima VM）、LM Studio 工具、WebKit 等，均为低负载；
- 内存：free ≈ 12.5GB、inactive ≈ 24.3GB（可回收）、active ≈ 24.4GB、wired ≈ 4.0GB、swap ≈ 1.6GB；
- 磁盘：约 442GB 可用，足够放下 66–84GB 模型。

结论：

- **基本不影响现有进程。** 下载 66–84GB 权重主要消耗网络带宽和 SSD 顺序写入，不碰 GPU、不新增常驻匿名内存、不改端口、不停止任何服务。
- 写入文件只占可回收的 page cache，不会明显推高 swap。
- 需要注意的两点：
  1. **不要在正式评测（GPU 满载 + 监控采样）进行中同时下载**，避免磁盘 I/O 和带宽干扰评测结果；建议在无评测任务窗口下载，或对下载限速。
  2. 下载本身属 **R2 级操作**（大体积产物），执行前按规范逐项确认；建议走 `hf-mirror.com`，并记录来源/量化/文件大小/校验值。

---

## 七、引擎更正（2026-12-03 14:30）：应沿用 Splash 1.5.0，而不是 llama.cpp

核对 `docs/MAC文本模型正式评测SOP.md` §1.2 与 §13.4 后，需要更正本文件前文“llama.cpp 首选”的结论：

- 本仓库对 `Qwen3.8-Flash-Next` 的正式评测**本来就指定用 Splash**：端口 **18082**、单独成表、`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`。
- jiuwen 已安装 **Splash 1.5.0**（`/opt/homebrew/bin/splash`），且 `splash serve --help` 已确认原生支持该模型，并带针对性的 SSD offload 参数：
  - `--ple-memory`：PLE n-gram 表的 RAM 行缓存，其余按需从 SSD 流式读取；
  - `--expert-memory`：MoE routed experts 的 RAM 槽位，未命中时从 SSD 读；
  - `--sparse-kv-memory`：块稀疏模型（Flash-Next）的 KV 块 RAM 缓存，其余落 SSD；
  - `--max-memory`：Metal 内存预算上限。
- 这些参数与 Flash-Next 的“n-gram 表 + 512 专家 MoE + 稀疏 KV”结构一一对应，比 llama.cpp 的通用 `--lazy-mode` 更贴合本仓库口径。

因此最终引擎选择：

1. **主选 Splash 1.5.0**（沿用 §13.4 的命令与 18082 端口），无需再安装新引擎；
2. llama.cpp（Metal）作为**备选/交叉验证引擎**保留，但不再作为主推荐；
3. MLX-LM 官方包无内置 n-gram SSD 流式路径，不作为主选。

下载的 ISTA-DASLab `Q2_0` 双分片 GGUF 与 Splash 的 `--model ISTA-DASLab/...:Q2_0` / `--model-dir` 口径一致，可直接复用。
