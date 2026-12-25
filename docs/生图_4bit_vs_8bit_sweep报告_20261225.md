# Qwen-Image 生图资源竞争 sweep 报告（4bit 最新轮 + 8bit 对照）

> 生成：2026-12-25 09:15（Asia/Shanghai）。由 `tools/write_t2i_t2v_report.py` 生成的 HTML/metrics 为正式产物，本 Markdown 为摘要与结论索引。
> 机器：Jiuwen-MacMini（M5 Pro，18 核 CPU / 20 核 GPU / 64GB，理论带宽 307 GB/s）。

## 1. 两轮评测基本信息

| 项 | 8bit 轮 | 4bit 轮（最新） |
|---|---|---|
| 起止 | 12-24 10:11:55 → 19:20:04（≈9.1h） | 12-24 19:53:53 → 12-25 03:43:42（≈7.8h） |
| 权重 | `~/Models/Qwen-Image-8bit`（34GB，mflux-save 8bit） | `~/Models/Qwen-Image-4bit`（26GB，mflux-save 4bit，12-24 19:25 本地量化自同源 bf16） |
| 口径 | 1024×1024 / 20 步 / guidance 4.0 / linear / batch 1 / 固定 6 题（t2i_fixed6_v2）+ 1 预热 / full 13 档 | 同左（同题同参配对） |
| 结果 | units_ok=13 fail=0 | units_ok=13 fail=0 |
| 门禁 | record-only（12-22 口径） | **MEM_GATE=1 硬拦**：启动时 swap 3101MB≤4096 / avail 41.12GiB>40，通过（`mem_gate_20261224_195353.json`） |
| 产物根 | `~/LLMEval/results/Qwen-Image/stress_sweep_t2i_20261224_101155/` | `~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_20261224_195353/` |
| GPU 档内核 | **compute 纯算力**（FFN 512→2048→512 ×16，duty 门控；status.jsonl 留证） | 同左 |

## 2. 正式报告产物（脚本生成，本地已同步副本）

| 文件 | 说明 |
|---|---|
| `results/Qwen-Image-4bit/report_t2i_4bit_20261224_195353_v4.html` | **4bit 轮 HTML v4（现行）**：主判据 `text_encode_plus_first_step_s`；无组成项拆分图；含「单张生成耗时 vs 档位」图；生图专属指标表已删 SSIM/PSNR 列（v1–v3 留档） |
| `results/Qwen-Image-4bit/report_t2i_4bit_20261224_195353_v4_metrics.json` | 4bit 汇总 metrics v4（组成项与 ssim/psnr 均值仍保留在 JSON 供追溯） |
| `results/Qwen-Image/report_t2i_8bit_20261224_101155_v4.html` | 8bit 轮 HTML v4（同口径） |
| `results/Qwen-Image/report_t2i_8bit_20261224_101155_v4_metrics.json` | 8bit 汇总 metrics v4 |
| 旧版 `report_t2i_*`（v1–v3） | 留档只读：v1 旧名 prefill_total_s + 组成项拆分图；v2 无单张耗时图；v3 含 SSIM/PSNR 列 |

命令（远端 `~/LLMEval`，可复现）：
```bash
python3 tools/write_t2i_t2v_report.py --root results/Qwen-Image-4bit/stress_sweep_t2i_20261224_195353 \
  --out-html results/Qwen-Image-4bit/report_t2i_4bit_20261224_195353_v4.html \
  --out-metrics results/Qwen-Image-4bit/report_t2i_4bit_20261224_195353_v4_metrics.json \
  --task t2i --powermetrics-file results/Qwen-Image-4bit/powermetrics_qwen_image.txt \
  --theoretical-bandwidth-gb-s 307
# 8bit 轮同理，root/输出/powermetrics 换为 Qwen-Image 目录
```

## 3. 核心数据对比（e2e=计分中位数；step=去噪 p50 中位；excess=档均值；swapin=Δ页，百万）

| 档位 | e2e 8bit | e2e 4bit | step 8bit | step 4bit | excess 8bit | excess 4bit | swapin 8bit | swapin 4bit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_0 | 277.4 | 259.9 | 11.98 | 11.60 | 21.0 | 14.1 | 5.44M | 4.15M |
| cpu_20 | 286.5 | 270.2 | 12.62 | 12.27 | 17.9 | 12.0 | 5.19M | 3.84M |
| cpu_40 | 300.4 | 276.9 | 13.10 | 12.44 | 23.1 | 16.6 | 5.14M | 3.54M |
| cpu_60 | 311.4 | 287.7 | 13.53 | 12.93 | 25.6 | 10.3 | 5.52M | 3.34M |
| cpu_80 | 318.6 | 289.3 | 14.01 | 13.19 | 23.0 | 9.8 | 5.61M | 3.15M |
| gpu_20 | 295.9 | 279.1 | 12.89 | 12.55 | 23.7 | 11.9 | 5.57M | 3.87M |
| gpu_40 | 315.7 | 298.2 | 13.91 | 13.46 | 22.6 | 11.0 | 5.19M | 3.87M |
| gpu_60 | 332.7 | 312.0 | 14.58 | 14.13 | 23.0 | 14.5 | 5.76M | 3.90M |
| gpu_80 | 350.7 | 332.5 | 15.60 | 15.19 | 26.5 | 10.1 | 5.47M | 3.79M |
| bandwidth_20 | 301.8 | 281.2 | 13.03 | 12.50 | 25.2 | 12.7 | 5.68M | 4.20M |
| bandwidth_40 | 330.1 | 303.8 | 14.33 | 13.78 | 26.3 | 10.0 | 5.65M | 3.48M |
| bandwidth_60 | 388.0 | 357.5 | 16.99 | 16.36 | 30.6 | 13.3 | 6.43M | 3.41M |
| bandwidth_80 | 427.5 | 397.8 | 18.95 | 18.09 | 27.2 | 17.0 | 6.17M | 3.87M |

## 4. 结论

1. **4bit 全面更快**：baseline e2e −6.3%（277.4→259.9s），各竞争档 e2e 均低于 8bit 同档 6–10%；excess_mean 下降 30–60%，单张 excess_max 全部 ≤20.2s（8bit 最高 41.8s），`excess_over`（>30s）标记消失。
2. **竞争敏感性主序不变**：两轮均 **bandwidth > gpu > cpu**。带宽 80 档最痛：e2e 相对 baseline +53%（4bit：259.9→397.8s；8bit：277.4→427.5s，+54%）。GPU 纯算力档单调上升（4bit step p50 12.55→15.19s）。CPU 档影响最温和。
3. **换页噪声缓解但未根除**：Δswapins 从 5.1–6.4M 页降至 3.2–4.2M 页（约 −30~40%），`swapin_over` 仍全档命中。归因：text_encoder 13GB 不量化 + wired ~16.5GB 常驻底噪（UURemote top MEM 实测 7.6GB 等）。excess 指标仍含换页成分，跨档趋势可用、绝对值归因需谨慎；4bit 轮 cpu 高档 excess 反低于低档，即噪声主导迹象。
4. **画面确定性完好**：两轮各自 13 档 × 6 题输出像素 sha256 **跨档全一致**——资源竞争只影响时延，不改画面（同 seed 确定性成立），质量判分只需每轮评一次。
5. `gate_unmet` 全档存在：wired 16.4–16.8GiB 略超 16GiB 参考线，属常驻服务底噪，只记录未拦截（sweep 侧口径）。
6. **4bit 与 8bit 质量口径分开**：本报告只比性能；4bit 画质是否可接受需走独立质量判分线（GenEval/DPG/CVTG 判分器待补）。

## 5. 后续建议

- 若需"无换页干净口径"：授权退出 UURemote（7.6GB）等常驻大户，把 wired 压到 16GB 以下后复测（可只跑 baseline+bandwidth_80 对照档）。
- 文档修正待办：`stress_sweep_t2i.sh` 头注释与 AGENTS.md §2 中"gpu=混合内核"应更正为"gpu=纯算力 compute + duty%"（代码与运行留档均为 compute）。
