# MLX prefill_s 缺失与 TTFT 近似口径记录

> 记录时间：2026-12-04（Asia/Shanghai）
> 影响：Gemma-4-26B-A4B（MLX）评测报告的 Prefill（预填充吞吐）指标为空；本文记录根因、采用的近似口径、实现位置与验证结果。

## 1. 现象

- `stress_sweep_20261204_000049`（Gemma-4-26B-A4B，MLX，SynCo-MacMini）报告中「预填充吞吐 Prefill vs 档位」无数据点，档位均值表 Prefill 列为 `N/A`。
- 逐请求数据里 `prefill_s = null`、`prefill_tok_per_s = null`，而 `prompt_tokens / completion_tokens / ttft_s / decode_s` 均有值；`timing_source = client`。

## 2. 根因

1. `tools/bench_common.py` 取服务端 prefill 耗时用的是 **llama.cpp / Splash 风格** 的 `timings.prompt_ms / generation_ms`（`extract_server_timings`）；响应里没有 `timings` 时回退客户端计时（`timing_source=client`），此时 `prefill_s = None`。
2. `mlx_lm.server`（mlx-lm **0.32.2**）的 `/v1/chat/completions` 响应只有标准 `usage`（`prompt_tokens` / `completion_tokens` / `total_tokens`，可选 `prompt_tokens_details.cached_tokens`），**没有 `timings` 字段**。
3. 但框架内部其实算了这个值：`mlx_lm/generate.py` 的 `stream_generate` 返回 `GenerationResponse.prompt_tps`（`prompt_tps = prompt_tokens / prompt_time`，服务端 `perf_counter` 真实计时），`server.py` 走 `stream_generate`（line 1097）拿到了它，只是组装响应时**没有透出**。

结论：与模型无关，是 **MLX 服务端（框架层）未实现 timing 字段**；请求格式本身没有错。

## 3. 方案对比与决策

| 方案 | 说明 | 优缺点 |
|---|---|---|
| A（本次采用） | 客户端近似：`prefill_s ≈ ttft_s − decode_s/completion_tokens` | 零侵入、立即可用；属估算口径，跨框架对比需注明 |
| B（备选，未实施） | patch `mlx_lm/server.py`，把 `GenerationResponse.prompt_tps` 透出到响应 `usage`（或新增 `timings`） | 服务端真实计时、与 Splash/llama.cpp 口径一致、跨模型可比；但需修改 Homebrew Cellar 框架文件，brew 升级会被覆盖，需备份/留档，且属远端机器软件变更（R2，需批准） |

决策：先采用 **方案A** 补齐 Gemma 报告与后续评测；若后续需要与 Splash/Qwen 做 prefill_tps 的严格跨模型对比，再评估实施方案B。

## 4. 采用口径定义（降低误差）

```
prefill_s ≈ ttft_s − (decode_s / completion_tokens)
prefill_tps = prefill_tokens / prefill_s
prefill_tokens = prompt_tokens − cache_hit_tokens（MLX 本轮 cache_hit=0）
```

- **为什么要减首 token decode**：TTFT 覆盖 prefill + 首 token 生成 + 调度；直接拿 TTFT 当 prefill_s 会系统性高估耗时。用平均 decode 速率（`decode_s/completion_tokens`）近似首 token 生成时间后扣除，可修正约 **7–9%** 的偏差（baseline：1/73.9≈13.5ms / TTFT≈187ms；gpu80：1/32.5≈30.8ms / TTFT≈353ms）。
- 剩余误差源：首 token 生成速率与平均 decode 速率略有差异、tokenizer/模板/本地网络开销（127.0.0.1、单并发、无排队，量级很小）。残余误差估计 <5%，趋势可信。
- 数据可追溯：bench 流式回退时输出新增字段 `prefill_s_source`（`server` / `ttft_approx` / `null`），便于区分真实计时与近似计时。

## 5. 实现位置

| 文件 | 改动 |
|---|---|
| `tools/bench_common.py` | 流式分支：服务端 `timings` 缺失时按上式回退计算 `prefill_s`；返回结构新增 `prefill_s_source`（仅新评测生效） |
| `tools/write_sweep_report.py` | `_metric_value` 对 `prefill_tps/prefill_tok_per_s` 加同样的回退（让**已有**无服务端 timing 的数据也能出图）；3.1 说明文案补口径标注 |

## 6. 验证结果（重跑 stress_sweep_20261204_000049 报告）

档位均值 `prefill_tps`（tok/s，近似口径）：

| 档位 | baseline | cpu20 | cpu40 | cpu60 | cpu80 | gpu20 | gpu40 | gpu60 | gpu80 | bw20 | bw40 | bw60 | bw80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill_tps | 1091.6 | 1118.9 | 1086.6 | 1067.4 | 1050.4 | 1026.4 | 846.9 | 733.7 | **574.1** | 1070.9 | 1010.8 | 956.5 | 875.6 |

趋势合理：GPU 竞争对 prefill 吞吐压制最强（baseline → gpu80 降约 47%）；`field_stats` 的 omitted 列表中 `prefill_tps` 消失。

## 7. 限制与后续

1. 该值是**客户端近似口径**，不是服务端真实 prefill 计时；与 Splash/llama.cpp 的 `timings.prompt_ms` 口径不同，跨模型对比 prefill_tps 时必须注明来源差异。
2. 非流式请求无法用 TTFT 回退，`prefill_s` 仍为空（本轮全部为流式，不受影响）。
3. `server_wall_s`、`reasoning_tokens=-1` 等其余空值字段仍按原口径不补 0。
4. 若要严格口径，可实施方案B（patch `mlx_lm/server.py` 透出 `prompt_tps`），实施前需备份原文件并留档 patch。

## 8. 历史数据回填（2026-12-04）

对 `stress_sweep_20261204_000049` 的 13 个档位 `stage_1_requests.jsonl`（共 195 条）执行了 prefill 字段回填：

- 工具：`tools/backfill_prefill_approx.py`（可复用，支持 `--dry-run`，写盘前自动备份原文件到 sweep 目录下 `prefill_backfill_backup_<ts>/`）。
- 填充字段：`prefill_s`、`prefill_tok_per_s`（均原为 null）→ 按 TTFT 近似口径计算；并追加 `prefill_s_source="ttft_approx"` 标记来源。
- 范围：**仅本地副本** `/Users/augustus/Desktop/Huawei/Gemma-4-26B-A4B/stress_sweep_20261204_000049/`；远端 synco 原始数据保持未改。
- 验证：195/195 条回填成功；重跑报告，各档 prefill_tps 均值与回填前报告完全一致（公式相同）：baseline 1091.6 → gpu80 574.1 tok/s。
- 注意：该回填值为**近似口径**（TTFT − 首 token decode），不是服务端真实 prefill 计时；跨框架对比仍需注明。
