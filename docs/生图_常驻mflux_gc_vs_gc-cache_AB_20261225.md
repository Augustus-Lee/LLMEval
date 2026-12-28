# Qwen-Image 常驻 mflux `gc` vs `gc-cache` A/B（baseline 单档）结果 — 2026-12-25

> 结论先行：**保留 `gc-cache` 默认**。
> ⚠️ **2026-12-26 修正**：原版把 `denoise_step_s_list[0]` 误当首步——该列表**排除首步**，`list[0]` 实为**第 2 步**
> （定义见 `bench_t2i.py::_denoise_metrics`）。真实 `first_step_s`：**A 22.0–29.0s、B 14.5–36.9s，两轮均有首步惩罚**，
> 原结论①「首步惩罚证伪」错误，已修正（§3/§4/§5）。12-26 重启回收 ~14GiB wired 后重测：
> 首步 10.9–11.4s ≈ p50、惩罚消失 → **首步惩罚是内存压力环境的产物，与清理策略无关**。
> ② `gc`（不清 MLX 分配器缓存）反而更差：Δswapins 6.69M 页 vs gc-cache 4.19M（+60%），
> text_encode 均值 4.7→28.9s，e2e +25s/张——保留缓存挤占内存，text_encoder 长闲页被换出、每张换回。
> ③ 换页翻腾主因：生成期瞬态（单张即把 swap 3.5→13.8GB）+ wired 底噪；**12-26 已实锤底噪为内核/GPU 驱动层残留
> （UURemote / 图形栈归因均证伪），重启后翻腾消除**（swapins 4 页 / excess −0.2s），见
> `results/Qwen-Image-4bit/ab_gc_watch_20261225/uuremote_wired_test_20261226.md`。

## 1. 运行信息（可复现）

| 项 | 值 |
|---|---|
| 主机 / 用户 | Jiuwen-MacMini（macmini-m5-jiuwen，M5 Pro 64GB）/ jiuwen |
| 仓库 | 远端 `~/LLMEval` HEAD `caa6017` + 本地未提交改动同步（见 §6） |
| 口径 | resident / 4bit / 1024×1024 / 20 步 / guidance 4.0 / linear / 6 题 t2i_fixed6_v2 / batch=1 / WARMUP=1 / **PREWARM_N=1（新口径）** |
| A 轮命令 | `RUNTIME_MODE=resident SWEEP_MODE=units UNITS="baseline 0" IMAGE_CLEANUP=gc-cache PREWARM_N=1 MODEL_PATH=$HOME/Models/Qwen-Image-4bit QUANT=4bit MODEL_NAME=Qwen-Image-4bit CALIBRATION_FILE=$HOME/AA/results/bandwidth_calibration_clean.json ./tools/stress_sweep_t2i.sh` |
| B 轮命令 | 同上，仅 `IMAGE_CLEANUP=gc` |
| A 轮产物 | `~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_ab_gccache_20261225_154454/`（sweep 2691 / server 2755） |
| B 轮产物 | `~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_ab_gc_20261225_162211/`（sweep 11735 / server 11801） |
| A 时间线 | 15:44:54 启动 → prewarm 15:45:00–15:48:51（1 张，3m51s）→ baseline 15:48:51–16:18:32（6/6 ok）→ 16:19:32 收尾 |
| B 时间线 | 16:22:11 启动 → prewarm 16:22:17–16:26:11（1 张）→ baseline 16:26:11–16:58:30（6/6 ok）→ 16:59:30 收尾 |
| 停止方式 | units 模式跑完 baseline 自动 `server_stop`（POST /shutdown），两轮均优雅退出、18092 释放、无残留进程 |
| 中止记录 | 第一次 A 轮（14:59:32 启动，7 张预热旧口径）在 prewarm 3/7 时按用户决定精确 TERM 停止（改 1 张预热重启）；不完整产物 `stress_sweep_t2i_ab_gccache_20261225_145932/` 保留未删，**不计入对比** |

## 2. 资源门禁（AGENTS §6.6，三次均通过并留档）

| 时间 | 用途 | load | CPU idle | available | swap used | 磁盘可用 | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| 14:56:02 | A 第一次启动 | 1.32 | 93.5% | ≈43.5GiB | 3715M（稳定） | 199Gi | 通过 |
| 15:44:45 | A 重启 | 1.07 | 92.8% | ≈44.2GiB | 3497M（回落） | 199Gi | 通过 |
| 16:21:45 | B 启动 | 1.30 | 92.5% | ≈45.1GiB | 4840M（A 遗留，内存已回落 44G unused，判稳定） | 198Gi | 通过 |

- 无他人评测/训练进程；UURemote 4 进程全程 0% CPU（未动，两轮同底噪）；18092 每次启动前空闲。
- 档前 gate（record_only）：A avail=20.17GiB ✅ / wired=25.28GiB ❌；B avail=5.08GiB ❌ / wired=28.84GiB ❌ → 均标 `gate_unmet`（常驻+底噪，预期内，不拦截）。
- 完整留档：`results/Qwen-Image-4bit/ab_gc_watch_20261225/gate_and_launch.log`。

## 3. A/B 对比（baseline，均 1 张预热；上午轮为 7 张预热旧口径，仅作参照）

| 指标 | A：gc-cache | B：gc | 上午 gc-cache（7 张预热） |
|---|---:|---:|---:|
| Δswapins（页） | 4,192,188（≈64.0GiB） | **6,694,498（≈102.1GiB，+60%）** | 4,278,601 |
| Δswapouts（页） | 4,077,385（≈62.2GiB） | 7,018,602（≈107.1GiB） | — |
| swap used 档前→档后（MiB） | 13730→11797 | 13832→12620 | 4167→12804 |
| 首步 first_step_s（逐题，s）【修正】 | 21.98–28.99 | 14.53–36.92 | 18.72–29.56 |
| 第 2 步 list[0]（s，原版误标为首步） | 10.50–10.98 | 10.57–11.08 | — |
| 步 p50（s） | 11.00–11.50 | 11.29–11.63 | 11.07–11.57 |
| text_encode 均值（s） | **4.70** | **28.85** | ≈8.8 |
| e2e 均值（s） | 252.8 | 277.8（+25s/张） | 255.6 |
| excess 均值 / 最大（s） | 14.9 / 17.2 | 12.7 / 25.5 | 12.7 / 17.3 |
| available 最低（GiB） | 2.20 | 2.43 | 2.20 |
| wired 峰值（GiB） | 40.15 | 36.75 | 40.16 |
| compressor stored 峰值（GiB） | 23.73 | 28.26 | 21.28 |
| swap used 档内峰值（MiB） | 12839 | 12918 | 12804 |
| first_image_ratio / tier_is_warm | 1.0117 / True | 0.9549 / True | 0.994 / True |
| 档 flags | gate_unmet, swapin_over, excess_mean_over | 同左 | 同左 |
| prompt_cache_reset.total / 计分 hit | 1 / 全 false | 1 / 全 false | 7 / 全 false |

**确定性**：A vs B `pixel_sha256` **6/6 逐字节一致**（清理策略不影响生成结果）。

**换页形态**：两轮都是双向翻腾（档内 swap used 净量反而略降，但换入/换出各 60–107GiB，平均 35–60MB/s 双向流量）；
步 p50 稳定 ≈11.4s，说明翻腾主要砸在长闲页（text_encoder 等），去噪热路径基本驻留。
**prewarm 单张即把 swap 3.5→13.7GB（A）/ 13.8GB（B）**——单张生成瞬态需求超过物理内存，与清理策略无关。

## 4. 逐题明细

### A：gc-cache（6/6 ok，全 hit=false）

| prompt_id | e2e(s) | 首步(s) | 步p50(s) | text_encode(s) | excess(s) |
|---|---:|---:|---:|---:|---:|
| geneval_00_1 | 257.0 | 24.20 | 11.356 | 11.55 | 12.50 |
| geneval_01_3 | 251.8 | 28.80 | 11.397 | 1.41 | 16.57 |
| dpg_00 | 244.7 | 28.84 | 11.003 | 1.60 | 17.19 |
| dpg_01 | 254.1 | 28.99 | 11.497 | 1.41 | 16.80 |
| cvtg_00 | 255.5 | 21.98 | 11.444 | 10.86 | 9.88 |
| cvtg_01 | 253.4 | 28.64 | 11.498 | 1.39 | 16.34 |

### B：gc（6/6 ok，全 hit=false）

| prompt_id | e2e(s) | 首步(s) | 步p50(s) | text_encode(s) | excess(s) |
|---|---:|---:|---:|---:|---:|
| geneval_00_1 | 287.6 | 26.65 | 11.509 | 36.35 | 15.89 |
| geneval_01_3 | 270.7 | 36.92 | 11.500 | 10.62 | 25.54 |
| dpg_00 | 266.9 | 20.45 | 11.290 | 28.21 | 7.54 |
| dpg_01 | 282.1 | 14.53 | 11.633 | 39.95 | 3.44 |
| cvtg_00 | 297.1 | 28.98 | 11.596 | 39.72 | 18.48 |
| cvtg_01 | 262.4 | 17.02 | 11.603 | 18.23 | 5.02 |

## 5. 结论与混杂说明

1. **首步惩罚存在，但与清理策略无关【2026-12-26 修正】**：真实 `first_step_s` A 均值 26.9s、B 均值 24.1s，
   两种清理策略下惩罚幅度相当（原版误用 `list[0]`=第 2 步得出「证伪」结论，作废）。
   12-26 重启回收 ~14GiB wired 后同口径重测（gc-cache）：首步均值 11.15s ≈ p50、excess −0.2s、swapins 4 页
   → **首步惩罚是内存压力（swap 翻腾 + wired 残留）的产物**，不是 `mx.clear_cache()` 的固有代价。
2. **gc 更差，保留 gc-cache 默认**：不清分配器缓存 → 常驻 footprint 更大 → text_encoder（~13GB 长闲页）被换出，
   每张编码时换回（te 均值 4.7→28.9s，e2e +25s/张，Δswapins +60%）。
3. **混杂**：顺序执行，B 档起点 avail 5.08GiB vs A 20.17GiB（A 遗留 swap + prewarm 瞬态），B 劣势幅度可能被起点放大；
   但 te 变慢的方向与「保留缓存挤占内存」机理一致。如需精确幅度，可两轮间充分冷却后复测 B。
4. **翻腾主因不变**：生成期瞬态（MLX peak ~40GB）+ wired 底噪（17–25GB）> 64GB 物理内存。
   常驻架构验收（上午报告 §3）继续有效；`swapin_over` 预计全量 13 档仍会全档命中。
5. **口径备注**：本轮 A/B 为 `PREWARM_N=1` 新口径，与上午 7 张预热轮**不可直接混比 te 字段**；
   首步惩罚在重启前各轮（上午/A/B）均存在，方向一致；Δswapins 量级结论不受影响。

**下一步（2026-12-26 更新）**：
- a) ~~退出 UURemote 重测~~ **已执行并证伪**：UURemote 全退 wired 降幅 ≈0；注销 GUI 会话仅回收 0.44GiB；
  实锤为内核/GPU 驱动层残留（17 天 uptime 累积）。**重启后 wired 16.31→2.27GiB，baseline 重测
  swapins 4 页 / excess −0.2s / e2e 227.7s（−10%）/ pixel 6/6 一致 → 翻腾与首步惩罚均消除，无需换框架**。
  全程留档：`results/Qwen-Image-4bit/ab_gc_watch_20261225/uuremote_wired_test_20261226.md`；
- b) 可选：充分冷却后复测 B，排除起点混杂（重启后环境下优先级降低）；
- c) ~~两段式~~ 重启后内存余量充足（avail 26GiB），暂不需要；
- d) 竞争档验证缺口仍在：`SWEEP_MODE=units UNITS="bandwidth 60"` 单档后再定全量 13 档；
- e) **运维结论**：此类评测机连续跑 MLX 数天后应定期重启回收驱动层 wired（本次 17 天累积 ~14GiB）。

## 6. 脚本改动与验证

- `tools/stress_sweep_t2i.sh`（本地未提交，已 scp 同步远端，md5 `ef18a2620258754ceb5e13f35f061f2b` 两端一致）：
  - 新增 `PREWARM_N`：设 N 时预热条只跑清单前 N 题（warmup=0，共 N 张）；留空 = 完整预热条（旧行为不变）；
  - `run_bench` 增可选 manifest/warmup 覆盖参数；`env.json.params` 增 `prewarm_n`；
  - 另含此前未提交的 `IMAGE_CLEANUP` 透传（sweep → bench → /generate → 服务端 cleanup）。
- `tests/test_stress_sweep_scripts.py` 新增 `test_prewarm_n_limits_prewarm_manifest_and_warmup` /
  `test_prewarm_n_rejects_non_positive_integer`。
- 验证：`compileall` ✅；改动前 sweep+server 70 用例 OK（368s）；改动后 `tests.test_stress_sweep_scripts` 46 用例 OK（366s）。

## 7. 产物索引

- 远端 A：`~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_ab_gccache_20261225_154454/`
- 远端 B：`~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_ab_gc_20261225_162211/`
  （各含 env.json、run.log、server.log、server_health.json、prewarm/、baseline_0/{bench,monitor,workload.jsonl,mem_metrics.json,sysmem_before/after.txt}）
- 中止的第一次 A（保留不用）：`~/LLMEval/results/Qwen-Image-4bit/stress_sweep_t2i_ab_gccache_20261225_145932/`
- 本地门禁/启动/结论留档：`results/Qwen-Image-4bit/ab_gc_watch_20261225/gate_and_launch.log`
- 参照：`docs/生图_常驻mflux冒烟_baseline_20261225.md`（上午 7 张预热轮）、`docs/Qwen-Image_常驻mflux改造方案.md`