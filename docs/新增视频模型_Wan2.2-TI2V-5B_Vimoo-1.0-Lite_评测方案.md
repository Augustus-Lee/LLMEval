# 新增视频模型评测方案：Wan2.2 TI2V-5B 与 Vimoo 1.0 Lite（双 MLX 路线）

> 版本：v0.4（草案，待评审）｜撰写日期：2026-12-18（Asia/Shanghai）
> 范围：把 **Wan2.2 TI2V-5B** 与 **Vimoo 1.0 Lite** 纳入本仓库「资源占用竞争评测」（**只评性能**，与 `docs/Wan2.2-T2V-A14B_生视频评测方案.md` v1.10 同源）；不评质量。
> **v0.2 变更**：①两个模型都用 MLX（TI2V-5B 从 ComfyUI 改为 `mlx-video`；Vimoo 用官方 MLX）；②Vimoo 步数口径列为待确认。
> **v0.3 变更（按用户指示）**：①**TI2V-5B 定为 30 步 + 8bit**（DiT q8）；②**Vimoo 定为官方 Lite 12 步**；③新增「Vimoo 能否 8bit」的结论（§2.3 / 附录 E：官方运行时不支持，需改运行时才能做）；④补充 Vimoo「每个去噪步都重读权重」的口径事实（§5.3）。
> **v0.4 变更（按用户确认）**：①口径拍板——**TI2V-5B = 30 步 + DiT 8bit；Vimoo = 官方 Lite 12 步 bf16（不做 8bit）**；②**TI2V-5B 官方权重已开始下载到远端 `~/Models/Wan2.2-TI2V-5B/`**（ModelScope，34.20 GB，记录见 §3.1）；未做转换、未改脚本。
> 状态：除上述下载外，本文只做方案设计；远端仅做过 2026-12-18 R0 只读核查。
> 标注纪律：**实测** = 本机跑过；**粗估 / 外推** = 按 FLOPs 或官方数字折算，**不得写进报告当实测**；**待核实** = 需在目标机冒烟确认。

---

## 0. 一页结论

1. **两个模型都跑 MLX，但只有 Vimoo 是官方运行时**：
   - **Vimoo 1.0 Lite → 官方 `Vimoo-1.0-MLX`**（`vimoo-mlx 0.2.0.dev0`），**12 步**蒸馏固定网格。
   - **Wan2.2 TI2V-5B → 社区 `mlx-video`（Blaizzy，MIT）**，其 Wan2.2 管线明确支持 TI2V-5B（单模型 + Wan2.2 VAE z=48），**30 步 + DiT 8bit**。它是第三方代码，**必须钉 commit、冒烟验证**。
2. **「8bit」只作用在 DiT 上**：mlx-video 的 `--quantize --bits 8` 只量化 transformer 的 attn QKVO + FFN（10.0 GB → ≈5.4 GB）；**T5 仍是 bf16 文件、加载时升 fp32（常驻 ≈22.7 GB，瞬时 ≈34 GB），VAE 仍 fp32**。所以 8bit 之后内存最高点仍在 T5 载入那一下，memory 档位仍要谨慎。
3. **Vimoo 官方运行时不能直接 8bit**（无量化路径，权重按 bf16 原样载入，LoRA 每步单独算）。要做 8bit 必须**改官方运行时**（离线 `mx.quantize` + 改 `Backend.linear` 走 `mx.quantized_matmul` + 绕过 `recipe.json` 的文件 sha256 绑定），属非官方分支；收益是常驻权重 19.3 → ≈10.3 GB、每步权重重载流量 −42%，**速度收益未知**。建议只作探索档（附录 E）。
4. 统一生成口径 **1280×704 / 121 帧 / 24 fps（5.04 s）/ batch=1 / 同一 prompt + seed**：两个模型都合法，每次前向都是 **27,280 token**（粗算），横向可比。
5. 指标沿用 A14B 线：**主指标 = 稳态去噪步 p50（去掉首步）**，辅以 clean e2e、视频秒/小时、分段计时、Δswapins / excess 污染判据。
6. **两条 MLX 管线的权重复用方式完全不同，这是本方案最值得关注的差异**：
   - **Vimoo**：transformer 权重**按 block 流式载入，每个去噪步都把 40 个 block 的 19.3 GB + LoRA 2.3 GB 重读一遍**（12 步 ≈ 260 GB 页缓存流量）；页缓存一旦被挤掉，步耗时直接上升。
   - **TI2V-5B**：T5 → 释放 → DiT → 释放 → VAE，**每条读一次**（q8 档 ≈ 11.4 + 5.4 + 2.8 ≈ 19.6 GB）。
   两者「热启动」都只是**页缓存热**；预计 memory 档位对 Vimoo 的影响明显更大。
7. **配对陷阱**：Vimoo CLI 无 seed 参数（默认 1234），必须走 Python API 传 `noise_seed` 并用 `initial_noise.sha256` 校验；TI2V-5B 用 `generate_video(seed=…)`，另做同 seed 双跑比对 `output_sha256`。
8. 时间预算（**粗估，非实测**）：TI2V-5B 30 步 ≈ 32–52 分钟/条 → 13 档 + 预热 ≈ **8–12 h**（高档位可能到 14 h）；Vimoo 12 步 ≈ 12–17 分钟/条 → **≈3–4 h**。先跑 Vimoo 验证全链路，再跑 TI2V-5B。
9. 机器当前**不空闲**（R0：Splash 20 GB RSS、swap 已用 19.1/20 GB、free 13%）→ 权重转换（峰值粗估 ≈45 GB）与正式轮都必须独占。

---

## 1. 评什么（模型口径）

### 1.1 Wan2.2 TI2V-5B

| 项 | 口径 |
|---|---|
| 官方名 | Wan2.2-TI2V-5B（Text-Image-to-Video，**稠密 5B**，非 MoE） |
| 结构 | DiT：dim 3072 / 30 层 / 24 头 / ffn 14336 / in=out=48 / text_len 512；UMT5-XXL；**Wan2.2-VAE**（4×16×16 压缩，patch (1,2,2) → 总 4×32×32） |
| 官方生成口径 | 1280×704、121 帧、24 fps、50 步、shift 5.0、CFG 5.0、官方默认负向提示词（137 字） |
| **本期口径** | **30 步 + DiT 8bit（q8，group_size 64）**；T2V only |
| 易混点 | ≠ T2V-A14B / I2V-A14B（双专家 MoE）；≠ `wan2.2_fun_control_5B` / `wan2.2_fun_inpaint_5B`；VAE 必须 Wan2.2 VAE（z=48）；`mlx-video` 配置默认步数是 40（官方 50），我们显式传 30 |

### 1.2 Vimoo 1.0 Lite

| 项 | 口径 |
|---|---|
| 官方名 | Vimoo-1.0-Lite（去噪器 ≈9.5B，单模型 T2V/I2V）；MLX 仓库是 **TI2V Distilled**（base + rank128 LoRA，alpha 64，effective_scale 0.5） |
| 结构 | 40 个 dual-stream MMDiT block，hidden 3072 / 24 头 / in=out=48 / patch (1,2,2) + `hidden_merge_split`；文本条件 = **Qwen2.5-VL-7B 文本塔** + **Glyph ByT5**（**CPU fp32**）；图像条件 = SigLIP so400m（仅 I2V）；VAE = Wan2.2 VAE（z=48） |
| 官方生成口径 | 1280×720、121 帧、24 fps；**12 步**蒸馏固定网格 `[1000, 998.3, 996.5, 994.7, 991.0, 983.9, 973.0, 952.4, 923.1, 878.0, 800.0, 631.6]`、euler、flow_shift 12、CFG 1、guidance_rescale 0、负向提示词为空 |
| **本期口径** | **官方 12 步，bf16**；T2V only |
| 易混点 | ≠ Vimoo 1.0（≈11.7B，T2V/I2V 分开；其蒸馏版才是 8 步，且只有 ComfyUI 权重、无 MLX 运行时）；≠ Lite 非蒸馏版（50 步）；T2V / I2V / Lite 的蒸馏 LoRA 不可互换 |

> 备查：曾讨论的「Lite + 自定义 8 步网格」已不采用（官方 Lite 蒸馏为 12 步；8 步网格只属于非 Lite 的 Vimoo-1.0 Distilled）。如需重启该口径，见 v0.2 文档或附录 E 的同类思路。

---

## 2. 用什么推理框架

### 2.1 两条 MLX 路线

| 项 | Wan2.2 TI2V-5B | Vimoo 1.0 Lite |
|---|---|---|
| 运行时 | **`mlx-video`**（Blaizzy，MIT）@ `87db56a5`（无 release tag，**钉 commit**） | **官方 `Vimoo-1.0-MLX`** @ `ac849f71`（`vimoo-mlx 0.2.0.dev0`） |
| 调用入口 | `mlx_video.models.wan_2.generate.generate_video(...)` | `vimoo_mlx.VimooPipeline.from_pretrained(dir)(prompt, output=…, noise_seed=…)` |
| MLX 版本 | 与 Vimoo 统一钉 `mlx==0.32.2`（cp314 wheel 已核实） | `mlx==0.32.2`（硬钉） |
| venv | 新建 `~/mlx-video-venv`（Python 3.14） | 新建 `~/vimoo-mlx-venv`（Python 3.14） |
| 依赖 | `mlx / numpy / safetensors / huggingface_hub / transformers / tqdm / opencv-python / Pillow / imageio / imageio-ffmpeg / ftfy / rich`；转换 `.pth` 另需 `torch` | `pip install -e .` |
| 安装 | 远端 GitHub raw 不可达、codeload 可达 → **codeload tarball（钉 commit）→ `pip install --no-deps .` + 手工装依赖**（整包会拉 `mlx-vlm` / `librosa`，Python 3.14 风险高） | 同样可走 codeload tarball |
| 视频导出 | `imageio` + 自带 ffmpeg（libx264），不依赖 PATH ffmpeg；失败会退回 cv2 / PNG 帧，**harness 必须断言产出 mp4** | **强制 `shutil.which("ffmpeg")`**，找不到直接报错 |
| 计时来源 | 库只打印阶段总耗时；逐步耗时需 harness 打点（§5.2 / 附录 C） | metadata + sidecar JSON（`stages_seconds` / `steps_seconds` / `stages_peak_bytes`） |
| 服务 | 无服务，进程内 | 无服务，进程内 |

### 2.2 通用注意

- **ComfyUI 不参与这两个模型**（A14B 线保持原样）；v0.1 里「新增 TI2V-5B workflow 模板 / 改 `bench_t2v.py`」的工作全部取消。
- **不要动 `~/AA/.venv-314`（mlx 0.32.5）**；两个新 venv 独立，stressor / monitor 继续用原 venv。
- **ffmpeg 包装**（Vimoo 必需）：远端 PATH 无 ffmpeg，但已有 `imageio-ffmpeg` 二进制（`~/comfyui-bench/venv/lib/python3.14/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0`）。在 vimoo venv 的 `bin/` 放名为 `ffmpeg` 的包装脚本转调它，**不 brew 装**。
- **离线化**：mlx-video 每次运行 `AutoTokenizer.from_pretrained("google/umt5-xxl")`；Vimoo 共享组件走 `snapshot_download`。两者都固定 `HF_HOME=~/Models/hf-cache`，首次联网拉齐后一律 `HF_HUB_OFFLINE=1`。

### 2.3 量化口径

| 模型 | 正式档 | 说明 |
|---|---|---|
| TI2V-5B | **DiT q8**（`--quantize --bits 8 --group-size 64`，`nn.quantize` → `QuantizedLinear`） | 只量化 attn QKVO + FFN（≈95% 权重）；embeddings / norms / 输出头保持 bf16；**T5、VAE 不量化** |
| Vimoo | **bf16（官方）** | 官方运行时**无量化路径**；8bit 需改运行时 → 探索档，见附录 E |

### 2.4 量化位数怎么选（结合 jiuwen 机器与耗时）

机器：M5 Pro / 64 GB 统一内存 / 理论带宽 307 GB/s；A14B 线实测折算有效算力 ≈8.8 TFLOPS（123.2 s/步 ÷ 2 次前向，每前向 ≈5.4e14 FLOPs）。

**关键判断：去噪步是算力瓶颈，量化位数几乎不改变单步时间。** 27,280 token（CFG 时 B=2 → 54,560 行）× 3072 / 12288 的矩阵乘，算术强度 ≈3,000–12,000 FLOPs/byte，远高于机器 ≈29 FLOPs/byte 的拐点；权重在 GEMM 里被大量复用，8bit / 4bit 的解量化开销被摊薄。所以位数主要影响**内存占用与权重重载流量**，不是速度（**未在本机实测**）。

| 模型 | 档位 | 权重 | 重读流量 | 对耗时的影响（粗估） | 官方支持 |
|---|---|---|---|---|---|
| TI2V-5B | bf16 | DiT 10.0 GB | 每条 24.2 GB | 基准 | ✅ 库默认 |
| TI2V-5B | **q8（建议）** | DiT 5.4 GB | 每条 19.6 GB | ±10% 内（待 A/B） | ✅ `--bits 8` |
| TI2V-5B | q4 | DiT ≈3.0 GB | 每条 17.2 GB | 未知，解量化更重 | ✅ `--bits 4` |
| Vimoo | **bf16（建议）** | 19.3 GB | 每步 21.6 GB | 基准 | ✅ 官方 |
| Vimoo | q8 | ≈10.3 GB | 每步 ≈12.5 GB | baseline <1%；内存档 ≈3% | ❌ 需补丁 |
| Vimoo | q4 | ≈5.4 GB | 每步 ≈7.7 GB | 同上，数值风险更高 | ❌ 需补丁 |

**建议**

- **TI2V-5B 维持 8bit**：比 bf16 多 ≈4.6 GB 内存余量，时间代价预计 ±10% 内；不建议 4bit（只多省 ≈2.4 GB，数值风险更高）。
- TI2V-5B 的内存峰值其实在 **T5**（fp32 常驻 ≈22.7 GB、瞬时 ≈34 GB），不在 DiT。若 memory 档位吃紧，第一刀应砍 T5（官方 Wan 的 `t5_dtype` 就是 bf16；mlx-video 升 fp32 是它自己的选择），而不是把 DiT 降到 4bit。
- **Vimoo 正式档 bf16**：权重是文件页缓存（可回收，不产生 swap 风险），匿名内存峰值低；8bit 要改官方运行时（非官方、约 1–2 天工作量），baseline 时间收益 <1%，不值得。只有冒烟显示 memory 档位跑不动时才需要 q8。
- **何时推翻**：① TI2V-5B 的 q8 vs bf16 A/B 若显示 q8 慢 >10% → 回到 bf16；② Vimoo 冒烟若出现 compressor / swap 增长或 +8 GiB 档跑不了 → 再上 q8。

---

## 3. 权重与下载清单

### 3.1 Wan2.2 TI2V-5B（官方权重 → 自转换 q8）

| 步骤 | 内容 | 大小 |
|---|---|---:|
| 下载 | `Wan-AI/Wan2.2-TI2V-5B`（**ModelScope 有**）：`models_t5_umt5-xxl-enc-bf16.pth` + `Wan2.2_VAE.pth` + `diffusion_pytorch_model-0000{1,2,3}-of-00003.safetensors`（fp32）+ `config.json` + `google/umt5-xxl/`（tokenizer） | 34.2 GB |
| 转换（正式档） | `python -m mlx_video.models.wan_2.convert --checkpoint-dir … --output-dir ~/Models/Wan2.2-TI2V-5B-MLX-q8 --dtype bfloat16 --quantize --bits 8 --group-size 64` | `model.safetensors` ≈5.4 GB + `t5_encoder.safetensors` 11.36 GB + `vae.safetensors` 2.82 GB（fp32）+ `config.json` ≈ **19.6 GB** |
| 对照档（可选） | 同命令去掉 `--quantize` → bf16 | `model.safetensors` 10.0 GB（合计 ≈24.2 GB） |
| tokenizer | `google/umt5-xxl` 的 `spiece.model / tokenizer.json / tokenizer_config.json / special_tokens_map.json`（官方仓库子目录里就有）放进 HF 缓存 | 17 MB |

**下载记录（2026-12-18，进行中）**

- 源：ModelScope `Wan-AI/Wan2.2-TI2V-5B` @ `master`（直连 HTTP + `curl -C -` 续传；远端未装 `modelscope` 包，故不走 CLI）。
- 落点：远端 `~/Models/Wan2.2-TI2V-5B/`（新建目录；脚本 `download_weights.sh`、日志 `download.log`、`download.pid`、校验结果 `sha256_results_<TS>.tsv`）。
- 行为：3 路并行大文件 → 2 路中文件 → 小文件；**只新增 / 续传，不删除、不覆盖已有文件**；大小匹配则跳过；下载后逐个 sha256 校验。
- 速度：实测合计约 4.5 MB/s（与 A14B 线历史 ≈5.5 MB/s 同量级；jiuwen 到 ModelScope 的带宽上限），34.20 GB 全程约 2 小时。

| 文件 | 大小 | sha256（ModelScope 清单；5 个大文件与 HF LFS oid 一致） |
|---|---:|---|
| `diffusion_pytorch_model-00001-of-00003.safetensors` | 9,825,014,472 | `720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1` |
| `diffusion_pytorch_model-00002-of-00003.safetensors` | 9,995,661,736 | `09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283` |
| `diffusion_pytorch_model-00003-of-00003.safetensors` | 178,558,176 | `6306f7894c345de9093ad588771c2abfaeb668a81f7a6d9a918bd26ba3568e49` |
| `models_t5_umt5-xxl-enc-bf16.pth` | 11,361,920,418 | `7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d` |
| `Wan2.2_VAE.pth` | 2,818,839,170 | `20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36` |
| `config.json` | 251 | `d1fea36899d00c2501b836c13ad65af56e2f9529ba622e50886d3f5c3e6c02bc` |
| `diffusion_pytorch_model.safetensors.index.json` | 72,865 | `bfa2337f1163e195d24151a72298daf34a620543898109be47e414c8daa5b3fe` |
| `google/umt5-xxl/spiece.model` | 4,548,313 | `e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458` |
| `google/umt5-xxl/tokenizer.json` | 16,837,417 | `6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b` |
| `google/umt5-xxl/tokenizer_config.json` | 61,728 | `ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05` |
| `google/umt5-xxl/special_tokens_map.json` | 6,623 | `7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d` |

- 转换会读 `config.json` 的 `model_type="ti2v"` + `dim=3072` → 自动套用 `WanModelConfig.wan22_ti2v_5b()`；量化信息写进 `config.json` 的 `quantization` 字段，`load_wan_model` 加载时自动 `nn.quantize`。
- **转换内存峰值（粗估）**：T5 `.pth` 走 `torch.load` → 逐张量 `.float().numpy()` → `mx.array` → 统一 `astype(bf16)`，峰值 ≈ 11.4 + 22.7 + 11.4 ≈ **45 GB**；DiT fp32 20 GB → bf16 10 GB 峰值 ≈30 GB。**必须机器空闲时做**；内存吃紧就改逐张量流式 cast（只改 cast，不改 sanitize 映射），或分两步（先 DiT，再 T5/VAE）。
- 磁盘：下载 34.2 + 产出 19.6（q8）≈ 54 GB（远端 `/` 余 293 GiB，够）。
- **交叉校验**：`Anes1032/Wan2.2-TI2V-5B-mlx-q8`（mlx-video 格式，README 写明用同一条 `--quantize --bits 8 --group-size 64` 命令，3,541 下载）可用来核对我们转换产物的形状 / 数值；社区权重只作校验，正式档用自转换产物并记 sha256。

### 3.2 Vimoo 1.0 Lite（官方 MLX 权重，bf16）

| 组件 | 来源 @ revision | 大小 |
|---|---|---:|
| transformer（5 shards） | `Vimoo-AI/Vimoo-1.0-Lite-MLX` @ `e1361b43`（2026-12-04） | 19.30 GB |
| LoRA `lora/lite_ti2v_distilled` | 同上 | 2.27 GB |
| Qwen2.5-VL-7B-Instruct（config + 5 shards + tokenizer） | @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` | 16.60 GB |
| SigLIP so400m patch14-384 | `google/siglip-so400m-patch14-384` @ `9fdffc58afc957d1a03a25b10dba0329ab15c2a3` | 3.51 GB（T2V 不载入内存，但 `ModelBundle` 初始化时会下载 / 解析） |
| Wan2.2 VAE | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` @ `b8fff7315c768468a5333511427288870b2e9635` `vae/` | 2.82 GB |
| Glyph ByT5 源 | `nlpcvcode/Glyph-SDXL-v2` @ `a5aac7f4…`（`checkpoints/byt5_model.pt` 0.88 GB + `assets/*.json`）+ `google/byt5-small` @ `68377bdc…` | ≈0.9 GB → 转换 |

合计 ≈ **45.4 GB**，落 `~/Models/Vimoo-1.0-Lite-MLX/`。

- **下载路线（Vimoo 只在 HF）**：ModelScope 搜索 "Vimoo" 0 结果。远端 R0：HF `200`、hf-mirror `200`、codeload `200`。顺序：① 远端 `hf download`（续传 / 重试）→ ② `HF_ENDPOINT=https://hf-mirror.com` → ③ 本机下载 + `rsync`（**不带 `--delete`**）+ sha256。代码仓库走 codeload tarball。
- **sha256**：`recipe.json` 钉死 transformer 5 shard + LoRA（附录 D），loader 加载时逐个核对；共享组件 loader 不核对 → 我们自己算并写 `sha256_results.tsv`。
- **Glyph 转换**：`tools/convert_byt5.py --format diffusers`（需 `torch>=2.6` + `transformers==4.57.1` + `safetensors`）→ `text_encoder_2/model.safetensors` + `tokenizer_2/`；缺文件 loader 直接报错。单独 venv（`~/vimoo-glyph-venv`），可与 §3.1 的转换共用 torch。

---

## 4. 生成口径（同题配对锁定）

| 项 | Wan2.2 TI2V-5B（mlx-video） | Vimoo 1.0 Lite（官方 MLX） |
|---|---|---|
| 分辨率 | **1280×704** | **1280×704**（官方默认 1280×720） |
| 帧数 / fps / 时长 | 121 / 24 / 5.04 s | 121 / 24 / 5.04 s |
| 步数 | **30**（官方 50 的加速口径） | **12**（官方固定网格） |
| 量化 | **DiT q8**（g64） | **bf16** |
| 采样器 | `unipc`（库默认，与官方一致） | euler + 固定 `custom_timesteps` |
| shift | **5.0**（官方） | 12（配方固定） |
| CFG | **5.0** → 每步 1 次 B=2 前向 | 1 → 每步 1 次 B=1 前向 |
| 负向提示词 | 官方默认 137 字 | 空（配方固定） |
| 编译 | 库默认 `mx.compile` 开启 | 库内 `metal_gelu` 已 compile |
| VAE 解码 | `tiling="auto"`（冒烟确认） | `causal_spatial_tiled` |
| seed | 清单 seed 42 → `generate_video(seed=42)` | 清单 seed 42 → **`noise_seed=42`（Python API）** |
| 并发 / batch | 1 / 1 | 1 / 1 |
| 固定题 | `results/t2v_fixed1_v2.jsonl`（`vbench_04`，"A person is riding a bike"，seed 42） | 同一清单（共享只读，不改不覆盖） |

**为什么统一到 1280×704×121**：两个模型的 latent 都是 48 通道、31 帧、44×80，patch (1,2,2) 后**每次前向都是 31×22×40 = 27,280 个 token**（粗算）；A14B 线（832×480×33 帧）是 14,040。

**与 A14B 线的对照边界**：A14B 是 ComfyUI + torch MPS + GGUF Q4、832×480×33 帧@16fps（2.06 s）；新口径是 MLX、1280×704×121 帧@24fps → 只比「相对 baseline 的 Δ% 与每 10% 档斜率」和「视频秒/小时」，并在报告里标注**引擎不同**。

---

## 5. 指标体系

### 5.1 沿用 A14B 线的统一口径

- **主指标：稳态去噪步 p50 = 去掉首步后的 p50**（两个运行时的首步都含一次性开销：Vimoo 含 transformer 首次载入，mlx-video 含 `mx.compile` 追踪）；同时报「全步 p50」便于与 A14B 线对齐。A14B 报告已证明 e2e 会被内存换页污染，**不要用 e2e 直接对基线算百分比**。
- 辅：clean e2e（扣除 excess）、`video_sec_per_hour = 3600 × 5.04 / e2e`、条/小时、RTF。
- 分段：`text_encode_s` → `first_step_s` → `denoise_total_s` → `vae_decode_s` → `save_s`。
- 污染判据：Δswapins、excess = denoise_total − steps × 稳态 p50、available 最低、compressor 峰值。
- 资源：stressor achieved vs target（A14B 线实测带宽档只达成目标的 50–64%，必须照实写）、GPU duty、powermetrics（用户手动起）。
- 可靠性：失败显式写 `error`，OOM / 超时 / 重试计数，不静默丢弃。
- 质量：**不评**。`output_sha256` 只作文件字节指纹。

### 5.2 两个 harness 的字段映射

| 统一字段 | Vimoo（官方 MLX，metadata / sidecar） | TI2V-5B（mlx-video，harness 打点） |
|---|---|---|
| `load_s` | `model_load_seconds`（bundle 初始化：sha256 身份缓存 + snapshot 解析；不含张量载入） | 各 loader 耗时之和（`load_t5_encoder` / `load_wan_model` / `load_vae_decoder` 包装计时） |
| `text_encode_s` | `stages_seconds.text`（含 Qwen 载入 + 编码 + ByT5 CPU fp32） | T5 载入 + `encode_text` × 2（cond + 负向） |
| `first_step_s` | `steps_seconds[0]`（含 transformer 首次载入） | 第 1 次前向（含 `mx.compile` 追踪） |
| `denoise_total_s` | `stages_seconds.denoise` | 第 1 次前向开始 → 最后一次 scheduler step 结束 |
| `denoise_step_p50/p95` | `steps_seconds` 的 p50 / p95 | 每次前向耗时（+ scheduler/eval 尾巴）的 p50 / p95 |
| `vae_decode_s` | `stages_seconds.decode`（含 VAE 载入） | VAE 载入 + `decode_tiled` |
| `save_s` | `stages_seconds.export`（ffmpeg libx264 crf 18） | `save_video`（imageio libx264） |
| `end_to_end_s` | `generation_seconds`；另记 `process_wall_s` | `generate_video` 墙钟；另记 `process_wall_s` |
| 峰值内存 | `stages_peak_bytes` / `mlx_peak_bytes` | 各阶段边界采样 `mx.get_peak_memory()` |
| 配对校验 | `prompt_id` + `noise_seed` + **`initial_noise.sha256`** | `prompt_id` + `seed` + **同 seed 双跑 `output_sha256` 一致** |
| 热态判据 | `first_step_ratio ≤ 1.5` 且 `model_load_seconds` 小；语义是**页缓存热** | 同式；首步含编译，阈值冒烟校准 |
| 不适用 | `expert_switch_s`、高 / 低噪分列（单模型） | 同左 |

### 5.3 权重复用方式（两个模型差异很大）

- **Vimoo：每个去噪步都重读权重**。`VimooTransformer.__call__` 对 40 个 block 逐个 `store.prefetch(prefix)` → 算完 `store.clear()`；而 `TensorStore` 的 shard 缓存是「用完即 pop」，所以**每一步都要把 5 个 shard（19.3 GB）+ LoRA（2.3 GB）重新读一遍**，12 步 ≈ 260 GB 的页缓存流量。页缓存被挤掉 → 每步变成 SSD 读盘，步耗时直接上升。
- **TI2V-5B：每条读一次**。T5 → `del` + `gc.collect()` + `mx.clear_cache()` → DiT → 释放 → VAE，q8 档每条 ≈19.6 GB。
- 因此：每个 stage / 每步的耗时都是**权重载入 + 计算**；「热启动」= 预热条把权重读进页缓存，不是常驻显存热；内存压力挤掉页缓存是**真实效应**（不是污染），但要与 swap 抖动区分（Δswapins 判据仍适用）。**预计 memory 档位对 Vimoo 的影响明显大于 TI2V-5B。**
- **TI2V-5B 的 T5 是 fp32**：`load_t5_encoder` 把 bf16 权重 `astype(mx.float32)`（常驻 ≈22.7 GB，加载瞬时 ≈34 GB），是全流程内存最高点，**memory 档位以此为门槛设计**（§6.4）。
- **进程模型**：每档 1 条 = 1 个新进程；预热条同样是独立进程，作用是暖页缓存与 MLX 磁盘内核缓存。

---

## 6. 实验设计

### 6.1 阶段

| 阶段 | 内容 | 级别 / 审批 |
|---|---|---|
| 0 前置检查 | 机器空闲（无 splash / mlx_lm / comfyui / stressor 残留；swap used ≈ 0）、磁盘、版本、网络、远端仓库状态 | R0，只读 |
| 1 环境与权重 | 建两个 venv；codeload 取两份代码（钉 commit）；下载 Vimoo 45 GB；下载 Wan 官方 34 GB 并转 q8；Glyph 转换；ffmpeg 包装；tokenizer / HF 缓存离线化 | **R2，下载模型权重需先问用户** |
| 2 脚本改造 | 见 §7，本地改 + 单测 | 本地 |
| 3 冒烟 | 每模型 1–2 条，校准单条耗时 / 内存 / 字段完整性 / 产物可用性 | R2 |
| 4 正式 sweep | 13 档 + 预热条（+ memory 探索档） | R2；powermetrics 由用户起 |
| 5 报告 | 每模型 HTML / MD + 跨模型汇总 | R1 |

### 6.2 冒烟必须回答的问题

**TI2V-5B（mlx-video，30 步 q8）**
1. 转换产物能加载；`config.json` 是 TI2V-5B + `quantization{bits:8, group_size:64}`；与 `Anes1032/…-mlx-q8` 比对形状 / 数值（可选）。
2. 1 条短跑（如 121 帧 × 4 步）确认打点齐全：loader / encode / 每次前向 / scheduler step / VAE decode / save；前向次数 = 步数。
3. 正式口径 1 条 baseline：实测 s/步、`mx.get_peak_memory()` 各阶段峰值、vm_stat 的 Δswap / available 最低；**重点看 T5 fp32 载入那一下**。
4. **q8 vs bf16 各 1 条**（可选但建议）：步耗时与内存差异；若 q8 反而更慢或数值异常，停下来报告。
5. `tiling="auto"` vs `"none"`：解码耗时与内存；`no_compile` True / False：编译收益与首步开销。
6. 同 seed 连跑 2 条：`output_sha256` 是否一致；第 2 条是否更快（页缓存）。
7. **人工看一眼**：首条产物必须是连贯画面（不是灰屏 / 噪声），否则说明转换、量化或 VAE 归一化有问题，停下来查。

**Vimoo（12 步 bf16）**
1. 正式口径 1 条：各 stage 耗时、`steps_seconds` 分布、`first_step_ratio`、`mlx_peak_bytes`、`initial_noise.sha256` 对应清单 seed。
2. 连跑 2 条：第 2 条是否更快；`model_load_seconds` 在身份缓存命中后是否回落。
3. `HF_HUB_OFFLINE=1` 下可跑；人工看一眼产物。

### 6.3 时间预算（**粗估，非实测**）

按 A14B 线实测「123.2 s/步（torch MPS + GGUF Q4，每步 ≈1.09e15 FLOPs）」折算；MLX + q8 的效率**未验证**，按 1.3–2× 假设：

| 模型 | 步数 | 单条 | 13 档 + 预热（14 条） |
|---|---:|---|---|
| A14B（参考） | 20 | ≈41 min（**实测**） | 11.8 h（**实测**） |
| **TI2V-5B（MLX q8）** | **30** | **32–52 min** | **≈8–12 h**（高档位可能到 14 h） |
| **Vimoo（MLX bf16）** | **12** | **12–17 min** | **≈3–4 h** |

不确定度很大（q8 核效率、27K token 的注意力、VAE fp32 解码、内存压力），**以冒烟实测为准**。若 TI2V-5B 冒烟显示整轮会超过 12 h，先跑 4 档 smoke 再决定是否全量（不擅自改 30 步）。

### 6.4 档位

- 主轮：**13 档**（baseline 0 + cpu / gpu / bandwidth × 20/40/60/80），固定顺序 baseline→cpu→gpu→bandwidth；每档 1 条同题同 seed；sweep 前 1 条同参预热条（不计档位）；建议末尾再跑 1 条 baseline 复测量漂移。
- 探索档：**memory +8 GiB 起步**（`resource_stressor.py --kind memory --extra-gib N`，绝对值非百分比）。TI2V-5B 因 T5 fp32 峰值（≈34 GB）余量小，**+16 GiB 只有在冒烟确认 available 最低值足够时才跑**；Vimoo 建议 +8 / +16（它对页缓存敏感，预期效应最明显）。**单独批准、单独时段，swap 持续增长即停**。
- 不做：并发阶梯、质量判分、I2V（二期）。

---

## 7. 脚本改造清单（本地，尚未实施）

1. **`tools/bench_t2v_mlx.py`（新建，统一 MLX harness，两个 backend）**
   - `BACKEND=vimoo`：`VimooPipeline.from_pretrained(model_dir)` → 逐条 `pipe(prompt, output=…, noise_seed=seed, width=, height=, num_frames=, fps=, sol=False)`；读 metadata / sidecar 映射成统一 schema（附录 B）。
   - `BACKEND=wan`：调用 `generate_video(..., steps=30, seed=…)`；**非侵入打点**（附录 C）：包装 `generate` 模块里的 `load_t5_encoder` / `load_wan_model` / `load_vae_decoder` / `encode_text` / `save_video`，包装 `mx.compile` 拿每次前向耗时，包装 scheduler `step` 与 `Wan22VAEDecoder.decode_tiled` / `__call__`；各阶段边界采样 `mx.get_peak_memory()`；打点缺失或次数不符（`len(forwards) != steps`）时字段写 `null` 并记 `timing_source="partial"`，**不估算、不补 0**。
   - 两条 backend 共有：读同一 manifest；输出路径每档唯一（Vimoo 管线拒绝覆盖）；`output_sha256`；`process_wall_s`；失败显式写 `error`；`runtime.json`（mlx 版本、两个库的 commit、模型目录文件大小 / sha256、量化配置、ffmpeg 实际路径、HF 离线状态）。
   - **上游漂移兜底**：包装点失效时，退回「钉 commit 后 vendor 一份加计时的 `generate.py`」，并在 `runtime.json` 记录。
2. **`tools/stress_sweep_t2v_mlx.sh`（新建，从 `stress_sweep_t2v.sh` 派生）**
   - 去掉 ComfyUI 依赖（无 `/free`、`/interrupt`、队列检查）；看门狗改为按**本档 bench 的精确 PID** 结束；bench 走对应 venv（`PY` 可配）。
   - `BACKEND` / `MODEL_NAME` / 步数 / 分辨率 / 帧数 / fps / shift / cfg / 负向提示词 / 量化 / memory 档位全部环境变量可配；预热条同参；13 档顺序、内存门槛、污染判据（Δswapins / excess）、`smoke|full|units` 沿用。
3. **`tools/write_t2v_models_report.py`（新建）或扩展 `write_t2i_t2v_report.py`**：读 MLX workload schema；单模型字段为 `null` 时不报错；跨模型汇总表（A14B / TI2V-5B / Vimoo 的 baseline、Δ%、每 10% 档斜率、引擎与口径标注）。
4. **`tools/snapshot_t2v_env.py`（改）**：加 MLX / vimoo-mlx / mlx-video 环境、ffmpeg 路径、HF 缓存状态。
5. **测试**：`tests/test_bench_t2v_mlx.py`（两个 backend 的字段映射、seed 透传、拒绝覆盖、打点次数校验、失败写 `error`）、`tests/test_stress_sweep_scripts.py`（新脚本默认参数与 preflight）。验证：`python -m compileall -q tools evaluation generators common tests` + `python -m unittest discover -s tests -v`。
6. **不改动**：`tools/bench_t2v.py`、`tools/stress_sweep_t2v.sh`、`tools/workflows/*`（A14B 线保持原样）。
7. **（可选，待 D13）Vimoo 8bit 探索**：`tools/vimoo_mlx_q8/`（离线量化脚本 + 运行时补丁），见附录 E；**与正式档分开报告**。
8. 远端同步：`rsync`（**不带 `--delete`**）同步本地已提交版本，不覆盖远端已有产物；同步前重新核实远端 `~/AA`（`ff0c47b`，11 项未提交）与 `~/LLMEval`（`2571328`，4 项未提交）的现状。

---

## 8. 风险与红线

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | 机器不空闲（当前 swap 19.1/20 GB、Splash 20 GB RSS、free 13%） | 转换与全部档位被污染 | 转换、正式轮前 R0 复核；只停**本次任务自己启动**的进程 |
| R2 | **mlx-video 是第三方代码**（无 release tag，TI2V-5B 路径未必与官方逐位一致） | 测的不是模型而是管线 bug | 钉 commit `87db56a5`；冒烟人工看画面；与社区 q8 转换比对；记录 `runtime.json` |
| R3 | **8bit 只覆盖 DiT**；T5 仍 fp32（常驻 ≈22.7 GB，瞬时 ≈34 GB） | memory 档位直接换页 / OOM | memory 档从 +8 GiB 起步；逐档记 available 最低；必要时该档只标「污染」不重跑 |
| R4 | q8 数值路径（`QuantizedLinear`）与 bf16 不同 | 步耗时 / 数值异常 | 冒烟做 q8 vs bf16 对照；异常即停下来报告，不擅自改口径 |
| R5 | 权重转换内存峰值 ≈45 GB | 转换中途被换页 / 失败 | 机器空闲时做；必要时改流式 cast 或分两步 |
| R6 | **Vimoo 每个去噪步重读 21.6 GB 权重**（12 步 ≈260 GB 页缓存流量） | 内存 / 带宽档位效应被放大，且与 TI2V-5B 不可直接类比 | 报告单列「权重重载流量」口径；memory 档单独解读；预热条必需 |
| R7 | **Vimoo CLI 无 seed 参数**（默认 1234） | 同题配对静默失效 | 走 Python API 传 `noise_seed`；每档校验 `initial_noise.sha256` |
| R8 | mlx-video 首步含 `mx.compile` 追踪（每进程一次） | 首步偏大，污染 p50 | 主指标用去首步的稳态 p50；`first_step_ratio` 单列 |
| R9 | tokenizer / 共享组件要联网 | 正式轮中断 | 固定 `HF_HOME`，预热后 `HF_HUB_OFFLINE=1`；冒烟验证离线可跑 |
| R10 | 远端无 ffmpeg（Vimoo 强制要求） | 导出直接报错 | imageio-ffmpeg 二进制做 PATH 包装；不 brew 装 |
| R11 | venv / mlx 版本混用 | 影响文本线 / stressor | 两个独立 venv，统一钉 `mlx==0.32.2`；不动 `~/AA/.venv-314` |
| R12 | Python 3.14 + 清华镜像缺包 | 装不上依赖 | 单包走真 PyPI；mlx-video 用 `--no-deps` + 手工依赖 |
| R13 | Vimoo 权重只在 HF（≈45 GB） | 下载失败 / 慢 | 三条路线（HF → hf-mirror → 本机 + rsync）；sha256；下载前需批准 |
| R14 | 时间预算失准（TI2V-5B 30 步整轮可能 8–14 h） | 跑不完 / 中途口径变更 | 先 4 档 smoke；不擅自改 30 步；先 Vimoo 后 TI2V-5B |
| R15 | 跨引擎 / 跨口径（与 A14B 线） | 绝对值不可直接比 | 报告只比相对 baseline 的 Δ% 与斜率，标注引擎与口径 |
| R16 | 把 `output_sha256` 当质量判据 | 错误质量结论 | 只作文件指纹；本期不评质量 |
| R17 | 远端仓库已有未提交改动 | 同步覆盖未提交内容 | 同步前 `git status`；`rsync` 不带 `--delete` |
| R18 | `sudo powermetrics` | AI 不能代启 | 由用户启动并 `-o` 指向 sweep 目录 |
| R19 | （若做）Vimoo 8bit 属改官方运行时 | 非官方口径、升级即失效 | 只作探索档；补丁与量化脚本入库并钉版本；与 bf16 分报告 |

**红线**

1. **口径先冻结**：1280×704 / 121 帧 / 24 fps / seed 42 / batch 1；TI2V-5B **30 步 + q8** + shift 5.0 + CFG 5.0 + unipc + 官方负向提示词；Vimoo 官方 **12 步 bf16** 配方。改任何一项整轮重跑。
2. **内存是生死线**：逐档记 Δswap / available / compressor / MLX 峰值；swap 持续增长即停该档。
3. **每档 1 条 + 预热条 1 条**；n=1 无方差 → 末尾 baseline 复测，报告写明。
4. **配对校验必须落地**：Vimoo 查 `noise_seed` + `initial_noise.sha256`；TI2V-5B 查 `seed` + 同 seed 双跑 `output_sha256`。
5. **不混标**：TI2V-5B ≠ A14B ≠ fun_control / inpaint 5B；q8 与 bf16 分报告；Vimoo Lite Distilled ≠ Lite 非蒸馏 ≠ Vimoo 1.0；Vimoo bf16 与（若做）8bit 分报告；compile 开 / 关、`tiling` 档位分报告。
6. **脚本与环境先对齐**：两个库都钉 commit；分段计时不能是 `null`；采样口径逐条写进记录。

---

## 9. 验收标准

- [ ] 两个模型各有一条**冒烟实测**记录：单条耗时、s/步、分段字段齐全、MLX 峰值与 vm_stat 内存、Δswap；首条产物人工看过是连贯画面。
- [ ] TI2V-5B：转换产物 `config.json` 为 TI2V-5B + q8；前向打点次数 = 步数（30）；同 seed 双跑 `output_sha256` 一致；`HF_HUB_OFFLINE=1` 可跑；q8 vs bf16 对照已记录。
- [ ] Vimoo：`initial_noise.sha256` 13 档一致且对应清单 seed；`stages_seconds` / `steps_seconds`（12 步）/ `stages_peak_bytes` 齐全；离线可跑。
- [ ] 13 档全部成功，或失败显式记 `error`；污染档（Δswapins / excess 超阈值）已标注或重跑。
- [ ] 报告含：每档稳态 step p50 / 全步 p50 / clean e2e / 视频秒每小时 / 分段 / 内存列 / stressor achieved vs target；每维 Δ% 与每 10% 档斜率；跨模型汇总表（标注引擎、量化、步数、权重重载方式）。
- [ ] 结果可复现：命令、两个库的 commit、模型 revision + sha256、量化配置、mlx 版本、清单 sha256、输出路径齐全。

---

## 10. 待拍板

| # | 决策 | 状态 / 建议 |
|---|---|---|
| D2 | Vimoo 步数 | **已定：官方 Lite 12 步（bf16）** |
| D4 | TI2V-5B 步数 | **已定：30 步** |
| D5 | TI2V-5B 量化 | **已定：DiT 8bit（q8，g64）**；T5 / VAE 不量化 |
| **D13** | **Vimoo 是否也做 8bit** | 官方运行时**不支持**；需改运行时（附录 E），非官方口径。按 §2.4 的判断（位数不改变单步时间，Vimoo bf16 无 swap 风险），建议：**正式档 bf16，不做 8bit**；只有冒烟显示 memory 档位跑不动时再做 q8 探索档 |
| D14 | TI2V-5B 是否留 bf16 对照 | 建议冒烟阶段各 1 条（看 q8 是否更快 / 数值是否正常），正式 13 档只跑 q8（未确认，按建议执行） |
| D1 | 范围 | **只评 T2V**；I2V 二期 |
| D3 | 统一分辨率 | **1280×704**；Vimoo 官方 1280×720 只做 1 条 baseline 对照 |
| D6 | TI2V-5B 编译 / tiling | `mx.compile` 开（库默认）、`tiling="auto"`；冒烟若显示换页再调 |
| D7 | memory 探索档 | Vimoo +8 / +16 GiB；TI2V-5B 先 +8，+16 视 T5 峰值余量；单独批准、单独时段 |
| D8 | 下载路线 | Wan 官方权重走 ModelScope；Vimoo 走 HF → hf-mirror → 本机 + rsync；下载前需你批准（合计 ≈ 80 GB） |
| D9 | mlx 版本 | 两个 venv 统一钉 `mlx==0.32.2` |
| D10 | 机器与时段 | `macmini-m5-jiuwen`；转换与正式轮都需独占 |
| D11 | 每档条数 | 1 条（与 A14B 线一致）；Vimoo 便宜，可加「baseline 3 条」量方差 |
| D12 | 转换正确性校验 | 与社区 q8 转换比对（建议做，只读比对，不把第三方权重进正式档） |

---

## 附录 A：（已不采用）Vimoo 自定义 8 步网格

官方 Lite 蒸馏为 12 步；8 步网格 `[1000, 988.2, 973.0, 952.4, 923.1, 878.0, 800.0, 631.6]`（u = 1 − k/8 均匀、shift 12、post-shift）属非官方口径，本期不采用。官方非 Lite 的 8 步网格是 `[999, 988, 974, 951, 923, 880, 808, 622]`（solver `renoise`），仅 ComfyUI 权重、无 MLX 运行时。

---

## 附录 B：统一记录字段（JSONL 骨架，两个 backend 共用）

```json
{
  "prompt_id": "vbench_04", "benchmark": "VBench", "category": "human_action", "seed": 42,
  "backend": "vimoo_mlx | mlx_video_wan", "model": "Vimoo-1.0-Lite-TI2V-Distilled | Wan2.2-TI2V-5B",
  "width": 1280, "height": 704, "frames": 121, "fps": 24, "steps": 12,
  "quant": "bf16 | q8_g64", "compile": true, "tiling": "auto | n/a",
  "load_s": null, "text_encode_s": null, "first_step_s": null,
  "denoise_total_s": null, "denoise_step_s": null,
  "denoise_step_p50_s": null, "denoise_step_p95_s": null,
  "steady_step_p50_s": null, "steady_step_p95_s": null, "steps_seconds": null,
  "denoise_high_noise_s": null, "denoise_low_noise_s": null, "expert_switch_s": null,
  "vae_decode_s": null, "save_s": null, "end_to_end_s": null, "process_wall_s": null,
  "first_step_ratio": null, "is_warm": null, "warm_first_step_ratio": 1.5,
  "noise_seed": 42, "initial_noise_sha256": null, "sampler_seed_used": false,
  "mlx_peak_bytes": null, "stages_peak_bytes": null,
  "timing_source": "sidecar | hooks | partial", "hook_counts": null,
  "backend_info": null, "output_path": null, "output_sha256": null, "error": null, "retry_count": 0
}
```

- Vimoo 映射：`text_encode_s ← stages_seconds.text`；`denoise_total_s ← stages_seconds.denoise`；`vae_decode_s ← stages_seconds.decode`；`save_s ← stages_seconds.export`；`load_s ← model_load_seconds`；`first_step_s ← steps_seconds[0]`；`end_to_end_s ← generation_seconds`。
- TI2V-5B 映射：见附录 C；`steady_step_p50_s` = 去掉首步后的 p50（两个 backend 都算）。

---

## 附录 C：mlx-video 非侵入打点（草案）

```python
import time
import mlx.core as mx
import mlx_video.models.wan_2.generate as G

events = {"loads": {}, "encodes": [], "forwards": [], "sched": [], "vae": [], "save": []}

def _timed(orig, sink):
    def wrapper(*a, **k):
        mx.synchronize(); t0 = time.monotonic()
        out = orig(*a, **k)
        mx.synchronize(); sink.append(time.monotonic() - t0)
        return out
    return wrapper

# 1) 模块级 loader / encode / save（generate.py 顶部已 import 到本模块命名空间）
G.load_t5_encoder  = _timed(G.load_t5_encoder,  lambda dt: events["loads"].__setitem__("t5", dt))
G.load_wan_model   = _timed(G.load_wan_model,   lambda dt: events["loads"].__setitem__("dit", dt))
G.load_vae_decoder = _timed(G.load_vae_decoder, lambda dt: events["loads"].__setitem__("vae", dt))
G.encode_text      = _timed(G.encode_text,      events["encodes"].append)
G.save_video       = _timed(G.save_video,       events["save"].append)

# 2) 每次前向：库内 m._compiled = mx.compile(m)，_call = getattr(model, "_compiled", model)
_orig_compile = mx.compile
def _timed_compile(fn):
    compiled = _orig_compile(fn)
    def wrapper(*a, **k):
        mx.synchronize(); t0 = time.monotonic()
        out = compiled(*a, **k)
        mx.synchronize(); events["forwards"].append(time.monotonic() - t0)
        return out
    return wrapper
mx.compile = _timed_compile          # 仅本进程；wan_2 里只有 generate.py 用到 mx.compile

# 3) scheduler step 与 VAE 解码（类级包装）
from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler
from mlx_video.models.wan_2.vae22 import Wan22VAEDecoder
FlowUniPCScheduler.step = _timed(FlowUniPCScheduler.step, events["sched"].append)
Wan22VAEDecoder.decode_tiled = _timed(Wan22VAEDecoder.decode_tiled, events["vae"].append)
Wan22VAEDecoder.__call__ = _timed(Wan22VAEDecoder.__call__, events["vae"].append)
```

- 校验：`len(forwards) == steps`、`len(sched) == steps`、`len(encodes) == 2`（CFG 开启时）；不符则 `timing_source="partial"`，字段写 `null`。
- 各阶段边界采样 `mx.get_peak_memory()`（T5 载入后 / 每次前向后 / VAE 载入后 / 解码后）。
- 首次前向含 `mx.compile` 追踪 → `first_step_s`；稳态 p50 去掉首步。
- 每次打点前后都 `mx.synchronize()`，否则 MLX 的惰性求值会让计时落在错误的边界上。
- 上游若改动这些入口，或 `mlx.core` 不允许替换 `compile` 属性，退回「钉 commit 后 vendor 一份加计时的 `generate.py`」，并在 `runtime.json` 记录。

---

## 附录 D：事实核查来源（2026-12-18）

**Wan2.2 TI2V-5B**

- 模型卡与 `config.json`：https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B （T5 `.pth` 11.36 GB、`Wan2.2_VAE.pth` 2.82 GB、DiT fp32 20.0 GB，合计 34.2 GB）；ModelScope `Wan-AI/Wan2.2-TI2V-5B` 存在
- 官方采样口径：`Wan-Video/Wan2.2` @ `1ea34ff4` 的 `wan/configs/wan_ti2v_5B.py`（`sample_fps=24` / `sample_shift=5.0` / `sample_steps=50` / `sample_guide_scale=5.0` / `frame_num=121`）、`wan/configs/shared_config.py`（负向提示词）
- MLX 运行时：`Blaizzy/mlx-video` @ `87db56a5`（MIT，无 tag）——`mlx_video/models/wan_2/README.md`（支持 TI2V-5B；分辨率须 32 的倍数；4n+1 帧；量化说明）、`config.py`（`wan22_ti2v_5b()`：40 步 / shift 5.0 / CFG 5.0 / fps 24 / `max_area=704*1280`）、`generate.py`（`generate_video(...)` 参数；`mx.random.seed`；T5 → 释放 → DiT → 释放 → VAE；CFG 合成 B=2 单次前向；`mx.compile`；`tiling`；`save_video` 走 imageio）、`utils.py`（**T5 升 fp32**、VAE fp32、`nn.quantize` 加载量化权重）、`convert.py`（`.pth` 需 torch；`model_type="ti2v"` + `dim=3072` → TI2V 配置；`--quantize --bits/--group-size`）、`vae22.py`（Wan2.2 VAE z=48，`decode_tiled`）
- 社区转换（仅作校验）：`Anes1032/Wan2.2-TI2V-5B-mlx-q8`（mlx-video 格式，q8 g64，3,541 下载）、`rickylin20260522/Wan2.2-TI2V-5B-mlx`（bf16）、`SceneWorks/wan2.2-ti2v-5b-mlx`（SceneWorks App 自带 Rust 转换器的产物，是否与 mlx-video 兼容未验证）
- 官方 ComfyUI 模板（仅作口径参考，本方案不用）：`Comfy-Org/workflow_templates` 的 `video_wan2_2_5B_ti2v.json`（shift 8、20 步、cfg 5、uni_pc / simple、1280×704×121）

**Vimoo 1.0 Lite**

- 模型卡：https://huggingface.co/Vimoo-AI/Vimoo-1.0-Lite-Video 、`-Lite-MLX` @ `e1361b43` 、`-Lite-ComfyUI` @ `00c144b1` 、`Vimoo-1.0-ComfyUI`（非 Lite，8 步蒸馏）
- MLX 配方：`lora/lite_ti2v_distilled/{recipe,inference_defaults}.json`（**12 步** `custom_timesteps`、euler、flow_shift 12、CFG 1、seed / initial_noise_seed 1234、1280×720×121@24）
- 8 步网格出处：`Vimoo-AI/ComfyUI-Vimoo` @ `b6a0fbc6` 的 `vimoo_sampler.py`（`DISTILLED_SCHEDULES`：`t2v_distilled` 8 步、`i2v_distilled` 8 步、**`lite_ti2v_distilled` 12 步**）
- 运行时源码：`Vimoo-AI/Vimoo-1.0-MLX` @ `ac849f71`
  - `cli.py`：无 seed 参数；`pipeline.py`：`__call__(..., noise_seed=…)`、每 stage `release()`、sidecar 写 `stages_seconds` / `steps_seconds` / `stages_peak_bytes` / `initial_noise.sha256`；`video.py`：导出强制 `ffmpeg` 在 PATH
  - `models/transformer.py`：**每个去噪步按 block `prefetch` → 算 → `clear()`**；`models/common.py`（`Operations.linear`：权重 `astype(dtype)` 后 `flat @ weight.T`；LoRA 每步单独算 `B·A`）；`backend.py`（`Backend.linear`）；`tensors.py`（`TensorStore.prefetch` / `clear`）→ **无任何量化路径**
  - `loaders.py`：硬编码 Lite（`numerical_profile="lite"`、`model_id="Vimoo-1.0-Lite-TI2V-Distilled"`）；`recipe.json` 钉死 5 个 shard 的文件名与 sha256（`set(bindings) != required` 即拒）
- 共享组件 revision：`modular_model_index.json`（Qwen2.5-VL-7B-Instruct `cc594898`、SigLIP `9fdffc58`、Wan2.2 VAE `b8fff731`、Glyph-SDXL-v2 `a5aac7f4`、byt5-small `68377bdc`）
- 钉死的 sha256（`recipe.json`）：transformer shard 1–5 = `8bae6383…e49c5` / `c188a75b…19708` / `623f7def…442c8` / `414f4cc6…60884a` / `b2746482…88506`；LoRA = `25bf91bd…df576`
- PyPI：`mlx 0.32.2` 有 `cp314` macOS arm64 wheel；清华镜像有 0.32.2
- ModelScope：搜索 "Vimoo" 0 结果（**HF-only**）

**远端 R0 只读核查（2026-12-18，`macmini-m5-jiuwen`）**

- macOS 27.2；`/` 余 293 GiB；swap 已用 19.1/20 GB；Splash 引擎 20 GB RSS；整机 free 13%
- ComfyUI `f45d1ff`（0.47.0）仍在（A14B 线用）；Python 3.14.8 / torch 2.15.0 / mps True；PATH 无 ffmpeg；imageio-ffmpeg 二进制在位
- `~/Models` 无 TI2V-5B / Vimoo；`~/AA` `ff0c47b`（11 项未提交）、`~/LLMEval` `2571328`（4 项未提交）；`~/AA/.venv-314` mlx 0.32.5
- 网络：ModelScope 200 / HF 200 / hf-mirror 200 / GitHub raw 不可达 / codeload 200

**本地仓库代码级核对**：`tools/bench_t2v.py`、`tools/stress_sweep_t2v.sh`（13 档、预热条、内存门槛 / 看门狗 / 污染判据；无 memory 维度分支）、`docs/Wan2.2-T2V-A14B_资源竞争评测报告_20261215.md`（baseline step p50 123.2 s、e2e 污染、带宽达成率 50–64%）。

---

## 附录 E：Vimoo 8bit 可行性（探索档，非官方）

**结论**：官方 `vimoo-mlx` **不支持** 8bit；可以实现，但必须改官方运行时，属非官方分支。

**为什么官方跑不了**（源码事实）

- `TensorStore` 直接 `mx.load` bf16 权重，注释写明 "No dtype conversion is performed when mapping a BF16 payload"；没有 `nn.QuantizedLinear`、没有 `mx.quantize` / `mx.quantized_matmul` 调用。
- `Operations.linear`：`weight = store.get(name + ".weight")` → `astype(dtype)` → `Backend.linear` → `flat @ weight.T`（或 `mx.addmm`）。
- LoRA 不融合进权重：每步额外算 `B·A`（rank 128）再乘 scale 0.5。
- `loaders.local_release` 按 `recipe.json` 钉死 5 个 shard 的**文件名集合与 sha256**，多一个文件 / 换一个文件都会被拒。

**要做的三处改动**

1. **离线量化脚本**：对 transformer 5 个 shard 里所有 2D 线性权重（`attn.to_qkv` / `to_q,k,v` / `add_*_proj` / `out_proj` / `attn.to_out` / mlp `fc1,fc2` 等，末维 3072 / 12288 / 3584 / 1472 / 1152 都能被 group_size 64 整除）做 `mx.quantize(w, group_size=64, bits=8)`，存 `<name>.weight`（uint32 packed）+ `.scales` + `.biases`。19.3 GB → **≈10.3 GB**（粗估：8bit 权重 + 每 64 个元素一组 bf16 scale/bias）。
2. **运行时补丁**：`Operations.linear` / `Backend.linear` 检测到量化三元组时走 `mx.quantized_matmul(flat, w_q, scales, biases, transpose=True, group_size=64, bits=8)`；fp32 输入的 time embedder / `block_projection` 不量化；`separate_bias` / `upcast_bias` / 单行 duplicate / `deferred projection` 四条分支要逐一核对；确认 `mx.quantized_matmul` 接受 bf16 输入（冒烟验证）。
3. **绕过文件绑定校验**：改 `loaders.py` 接受量化后的文件集合（或另建模型目录约定），并保留原 bf16 目录用于对照。

**收益与代价**

- 常驻权重 19.3 → ≈10.3 GB；**每个去噪步的重载流量 21.6 → ≈12.5 GB（−42%）**——在内存 / 带宽档位下可能比 baseline 更明显。
- 速度收益**未知**：27K token 的大 GEMM 更偏算力瓶颈，q8 核可能更快也可能持平，必须冒烟 A/B。
- 非官方分支：数值变化（8bit 分组量化叠加蒸馏 LoRA，画质未验证）；官方库升级即需重做补丁。

**建议**：正式 13 档跑 bf16；8bit 只在 baseline 跑 1–2 条做对照，单独成节报告。若你要求两个模型主口径都 8bit，再把它升为正式档，并接受上述代价。
