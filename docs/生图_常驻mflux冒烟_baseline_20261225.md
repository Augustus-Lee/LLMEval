# Qwen-Image 常驻 mflux 冒烟（baseline 档）结果与验收 — 2026-12-25

> 结论先行：**架构验收全部通过（协议/缓存/确定性/预热判据），但「常驻消除换页翻腾」的核心预期未达成**——
> baseline 档 Δswapins 4.28M 页，与 12-24 in_process 轮（4.15M）同量级。根因是**生成期瞬态内存**
> （单张 peak ≈ 40GB MLX + wired 底噪 17–40GB > 64GB 物理内存），不是权重冷加载。
> 下一步建议先做 `gc` vs `gc-cache` A/B 与退出常驻大户（需授权），再决定是否跑全量 13 档。

## 1. 运行信息（可复现）

| 项 | 值 |
|---|---|
| 主机 / 用户 | Jiuwen-MacMini（macmini-m5-jiuwen，M5 Pro 64GB）/ jiuwen |
| 仓库 / 产物 | `~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_20261225_104604/` |
| 启动命令 | `RUNTIME_MODE=resident SWEEP_MODE=smoke MODEL_PATH=$HOME/Models/Qwen-Image-4bit QUANT=4bit MODEL_NAME=Qwen-Image-4bit ./tools/stress_sweep_t2i.sh`（上一会话 10:46:04 启动） |
| 口径 | 4bit、1024×1024、20 步、guidance 4.0、linear、6 题（t2i_fixed6_v2）、batch=1、WARMUP=1、image_cleanup=gc-cache |
| 服务 | mflux_server pid 68255，127.0.0.1:18092，mflux 0.24.0 / mlx 0.32.5，load_s=0.862（懒加载，首次 generate 才真正驻留权重） |
| 时间线 | prewarm 10:46:10–11:15:30（1 预热+6 计分全 ok）→ baseline 11:15:30–11:45:26（6/6 ok）→ 11:45:44 收尾完成 |
| 停止方式 | 用户要求只跑 baseline。脚本无 INT/TERM trap，改为 baseline end 后 60s 冷却窗内：本机 watcher（`results/Qwen-Image-4bit/smoke_watch_20261225/`）核对命令行后精确 TERM sweep 68190 + `POST /shutdown` 优雅停服务；server.log 见 `stopped`，端口 18092 释放，无残留 bench/stressor/monitor 进程。cpu60/gpu60/bandwidth60 未启动。 |

## 2. 资源门禁与运行中观察（AGENTS §6.6 口径）

- 本会话未启动新评测进程；sweep 由上一会话启动（其门禁留档见该轮日志）。本会话只读观察记录如下。
- 运行中多次体检（11:01 / 11:11 / 11:23 / 11:34 / 11:44）：load 0.7–1.3（远低于核数），CPU 大部分 idle；
  PhysMem 48–49G used（wired 22–23G）、unused 14–15G；swap used 3.98→4.28GB 缓慢波动，无暴涨；
  无他人评测/训练进程；磁盘充裕。判定：继续运行安全，无需干预。
- 档前 gate 记录（record_only）：avail=21.41GiB ≥12 ✅；wired=22.28GiB >16 参考线 ❌（常驻+底噪，预期内，标 `gate_unmet`）。
- baseline 档内 monitor 峰值：**available 最低 2.2GiB**、wired 最高 40.16GiB、compressor stored 最高 21.28GiB、
  swap used 4167→12804MiB（Δ≈+8.6GB，swap 总量 5GB→13GB 动态扩容）。看门狗低内存标记未触发（未持续 120s）。

## 3. 冒烟验收清单（对照改造方案 §4）

| 验收项 | 结果 |
|---|---|
| 服务只启动一次，bench 全走 `--server-url` | ✅ pid 68255 全程唯一；逐条 `runtime="mflux-resident"`、客户端 `model_load_s=0` |
| `prompt_cache_reset.total` 非 null | ✅ `{"cleared":{"QwenImage.prompt_cache":7},"total":7}`（prewarm 1+6；挂载点与远端 mflux 源码 `qwen_initializer.py:69` 核实一致，生成路径共享同一 dict） |
| 计分题 `prompt_cache_hit` 全 false | ✅ prewarm 6/6 + baseline 6/6 全 false；text_encode_s 5.4–14.0s（真实编码） |
| 同题同 seed `pixel_sha256` 跨轮一致 | ✅ **baseline 6/6 与 12-24 in_process 轮 13 档全部逐字节一致**（确定性保住） |
| `tier_is_warm` | ✅ True，`first_image_ratio=0.994`（旧 in_process baseline 0.895，档首冷启动瞬态已消除） |
| server 指纹与 env.json 一致 | ✅ model_path/quant/res/steps/guidance/scheduler/negative_prompt 逐项一致 |
| 结束服务退出、端口释放 | ✅ `/shutdown` 优雅退出（server.log `stopped`），18092 free，无残留进程 |
| Δswapins 相对 in_process 数量级下降 | ❌ **未达成**，见 §4 |

## 4. 性能与内存对比（baseline vs 12-24 in_process baseline）

| 指标 | in_process（12-24） | resident（本轮） | 变化 |
|---|---:|---:|---|
| Δswapins（页） | 4,147,993 | **4,278,601** | ≈持平（未降） |
| swap Δ（MiB） | +11,537 | +8,638 | 略降 |
| available 最低（GiB） | 3.01 | 2.20 | 略更紧 |
| compressor stored 峰值（GiB） | 25.53 | 21.28 | 略降 |
| 计分 e2e 均值（s） | 259.1 | 255.6 | ≈持平 |
| 去噪步 p50（s） | 11.60 | 11.07–11.57 | ≈持平 |
| excess 均值 / 最大（s） | 14.1 / 19.6 | 12.7 / 17.3 | 略降 |
| first_image_ratio | 0.895 | 0.994 | ✅ 档首瞬态消除 |
| 档 flags | gate_unmet, swapin_over, excess_mean_over | 同左 | 未变 |

**归因**：常驻确实消除了「每档冷加载权重」的翻腾（first_image_ratio≈1、load_s 只付一次），
但换页大头来自**每张生成期的瞬态**：MLX peak ≈40.07GB（常驻权重 25.6GB active + 去噪激活 ~14.5GB），
叠加 wired 底噪（档内峰值 40GB），单张瞬时需求逼近/超过 64GB 物理内存 → 系统压缩/换出长闲页
（text_encoder ~13GB 等），下一张再换回。这与「每档新进程」无关，所以常驻单独解决不了。
`gc-cache` 每张后 `mx.clear_cache()`（首步 +18–29s 的来源）很可能加剧激活反复分配，是首要嫌疑。

## 5. 逐题明细（baseline，6/6 ok，全部 cache_hit=false）

| prompt_id | e2e(s) | 首步(s) | 步p50(s) | text_encode(s) | excess(s) |
|---|---:|---:|---:|---:|---:|
| geneval_00_1 | 253.6 | 18.72 | 11.417 | 12.50 | 6.66 |
| geneval_01_3 | 254.4 | 23.10 | 11.428 | 9.21 | 10.89 |
| dpg_00 | 250.2 | 20.91 | 11.074 | 14.00 | 9.25 |
| dpg_01 | 258.1 | 28.27 | 11.553 | 5.42 | 16.00 |
| cvtg_00 | 259.0 | 29.56 | 11.485 | 6.03 | 17.26 |
| cvtg_01 | 258.5 | 28.22 | 11.570 | 5.51 | 15.87 |

（warmup_01 e2e=254.6s；prewarm 计分 6 题 e2e 248–257s，与档内一致。）

## 6. 结论与下一步建议

1. **方案 A 工程实现验收通过**：协议、指纹校验、缓存重置、确定性、预热判据、优雅收尾全部符合设计，可放心作为后续口径的基础设施。
2. **性能预期要修正**：「常驻 → Δswapins 数量级下降」在 baseline 不成立；翻腾主因是生成期瞬态内存而非权重冷加载。
   全量 13 档若现在跑，预计 swapin_over 仍会全档命中（竞争档只会更紧）。
3. 建议按序验证后再定全量：
   - a) **`gc` vs `gc-cache` A/B**（方案 §3 第 4 条预留项）：baseline 单档各跑一轮，看首步惩罚与 Δswapins 是否显著改善；
   - b) 若仍紧：与用户确认**退出 UURemote 等常驻大户**（wired 底噪 17–22GB 的主要来源，需用户授权）后重测 baseline；
   - c) 两段式（text_encode 与去噪分离、SaveLatent/LoadLatent）是更重的备选，见评审方案 §12.6。
4. 竞争档验证缺口：本轮只跑了 baseline（用户指定），cpu60/gpu60/bandwidth60 未跑；
   「档内预热是否可省」需竞争档证据（建议 `SWEEP_MODE=units UNITS="bandwidth 60"` 单档）后再定。

## 7. 产物索引

- 远端：`~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_20261225_104604/`（env.json、run.log、server.log、server_health.json、prewarm/、baseline_0/{bench,monitor,workload.jsonl,mem_metrics.json,sysmem_before/after.txt}）
- 本地收尾记录：`results/Qwen-Image-4bit/smoke_watch_20261225/watch_stop.log`
- 对比基线：`results/Qwen-Image-4bit/report_t2i_4bit_20261224_195353_v7_metrics.json`（12-24 in_process 13 档）
- 改造方案：`docs/Qwen-Image_常驻mflux改造方案.md`
