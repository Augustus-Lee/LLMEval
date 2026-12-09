# ComfyUI workflow 模板（生视频）

`bench_t2v.py --workflow` 的输入。**必须是 ComfyUI 的 API 格式**（`Save (API Format)` 导出，
即 `节点 id -> {"class_type": ..., "inputs": {...}}`），不是 UI 格式（UI 格式带 `nodes` / `links` 数组，
提交 `/prompt` 会被拒）。

## 当前文件

| 文件 | 用途 | 状态 |
|---|---|---|
| `wan22_t2v_a14b_gguf_api.json` | Wan2.2 T2V-A14B（双专家 GGUF）480p×81 帧×40 步 | **脚手架，待远端核对** |

⚠ 脚手架的节点 id / `class_type` / 权重文件名 / 枚举值（`format`、`type`、sampler 等）是按社区常见
Wan2.2 GGUF workflow 写的，**未在目标机验证**。上线前必须在装了 ComfyUI + ComfyUI-GGUF +
VideoHelperSuite 的机器上跑一次校验：

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && .venv-314/bin/python tools/bench_t2v.py \
  --manifest results/t2v_fixed1/manifest.jsonl --out /tmp/t2v_validate \
  --workflow tools/workflows/wan22_t2v_a14b_gguf_api.json --validate-workflow'
```

校验会逐项报：未知 `class_type`、未知/缺失输入名、INT/FLOAT/STRING/BOOLEAN/枚举类型不符、
`.gguf` 文件名与 `--quant` 不一致，并打印该 loader 节点**实际可选的 .gguf 列表**（HINT 行）。
推荐做法：在 ComfyUI UI 里搭好一次正式 workflow → `Save (API Format)` → 把对应输入值替换成下表占位符
→ 覆盖本文件 → 重新校验。这样节点 id 与本机已装自定义节点 100% 对齐。

## 占位符（模板里一律写成 JSON 字符串，提交前由 `bench_t2v.py` 按节点替换）

| 占位符 | 类型 | 来源 | 说明 |
|---|---|---|---|
| `{prompt}` | 文本 | 清单 `prompt` | 正向提示词 |
| `{negative_prompt}` | 文本 | `--negative-prompt` | Wan2.2 官方 workflow 带默认负向提示词，口径需固定并记录 |
| `{seed}` | 整数 | 清单 `seed` | **两个 KSampler 的 `noise_seed` 都要填**（双专家同题配对） |
| `{steps}` | 整数 | `--steps` | 总步数（高噪+低噪共用同一 steps） |
| `{frames}` | 整数 | `--frames` | `EmptyHunyuanLatentVideo.length`，须满足 4n+1 |
| `{fps}` | 整数 | `--fps` | 合成帧率 |
| `{width}` / `{height}` | 整数 | `--resolution` | 480p → 832×480 |
| `{batch_size}` | 整数 | `--batch-size` | 固定 1 |
| `{high_end_step}` / `{low_start_step}` | 整数 | `round(steps × --boundary)` | 专家切换步：高噪 `end_at_step`、低噪 `start_at_step` |
| `{cfg_high}` / `{cfg_low}` | 浮点 | `--cfg-high` / `--cfg-low` | 高噪/低噪 guidance |
| `{shift}` | 浮点 | `--shift` | Wan2.2 T2V-A14B 参考 12.0 |
| `{boundary}` | 浮点 | `--boundary` | 专家切换边界比例，仅记录用 |
| `{sampler}` / `{scheduler}` | 字符串 | `--sampler` / `--scheduler` | 采样器/调度器 |
| `{lora}` | 字符串 | `--lora` | 质量基线应留空（Lightning LoRA 只进性能对照档） |
| `{quant}` | 字符串 | `--quant` | 拼进 GGUF 文件名，便于切 Q4_K_M / Q8_0 |

数值占位符提交前会转成 `int`/`float`（避免 ComfyUI 输入类型校验失败）；文本占位符按节点赋值，
prompt 里含 `"`、`\`、`{seed}` 都不会破坏 JSON。

## 节点角色（分段计时按 `class_type` 归类）

| 角色 | 识别方式 | 记录字段 |
|---|---|---|
| 模型加载 | `class_type` 含 `Loader` | `load_s` |
| 文本编码 | `CLIPTextEncode` | `text_encode_s` |
| 高噪去噪 | 含 `end_at_step` 的 `KSampler` | `denoise_high_noise_s` |
| 低噪去噪 | 含 `start_at_step` 的 `KSampler` | `denoise_low_noise_s` |
| 专家切换 | 高噪结束 → 低噪开始的时间差 | `expert_switch_s` |
| 3D VAE 解码 | `VAEDecode` | `vae_decode_s` |
| shift 施加 | `ModelSamplingSD3`（每个专家各一个，串在 loader 与 KSampler 之间） | 不单独计时 |
| 视频编码落盘 | `VHS_VideoCombine` / `Save*` | `save_s` |

分段计时来自 `/history/<id>` 的 `status.messages` 逐节点时间戳；该结构随 ComfyUI 版本变化，
取不到时字段保持 `null`（`segment_source` 为 `null`），不估算、不补 0。

## 注意事项

1. `shift` 在 ComfyUI 里由 `ModelSamplingSD3` 节点施加（不是 KSampler 参数）：模板中两个专家各串一个，
   `shift` 填 `{shift}`；缺这个节点时校验会提示 `{shift}` 未被使用。
2. 模板里**不要加 `_meta`、`_comment` 之类非节点键**——`/prompt` 会把每个顶层键当节点校验。
3. 输出节点必须产出 `_VIDEO_EXT`（`.mp4/.webm/.gif/.mov/.avi`）里的文件；harness 只下载视频，
   预览 png 会被跳过。`VHS_VideoCombine` 依赖 VideoHelperSuite；没装时改用核心节点 `SaveWEBM`
   （输出 `.webm`，同样被接受）。
4. 换量化只改 `--quant`（模板用 `{quant}` 拼文件名）；改完务必重跑 `--validate-workflow`，
   它会检查 loader 的 `.gguf` 文件名与 `--quant` 是否一致。
5. 模板属于评测口径的一部分：改动后 `runtime.json` 里的 `workflow_sha256` 会变，报告需与 sweep 同批更新。
