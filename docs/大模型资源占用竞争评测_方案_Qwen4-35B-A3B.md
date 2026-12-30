# 大模型资源占用竞争评测方案 — Qwen4-35B-A3B（Splash / MLX 4bit / n-gram 表驻留）

> 版本：v1.0（2026-12-28，Asia/Shanghai）
> 目标机：`macmini-m5-jiuwen`（192.168.3.5，jiuwen，M5 Pro / 20 核 GPU / 64GB / macOS 27.2）
> **工作目录：`~/LLMEval`**（2026-12-28 用户确认，评测统一在 LLMEval 项目下；产物目录 `~/LLMEval/results/Qwen4-35B-A3B/`，powermetrics 输出 `~/LLMEval/results/Qwen4-35B-A3B/powermetrics_qwen4.txt`）。venv 仍用 `~/AA/.venv-314/bin/python`，带宽校准曲线绝对路径只读引用 `~/AA/results/bandwidth_calibration_clean.json`（不复制）。
> 口径基线：与 Qwen3.6-35B-A3B 轮次一致的 **13 档固定 15 题同题配对 sweep**（`tools/stress_sweep_35b_a3b.sh`）。
> 用户已确认的两项决策：**① 4bit 权重（MLX 格式，Splash 原生路径）；② n-gram 表驻留内存（`--ple-memory off`）**。

## 1. 模型与权重资产

Qwen4-35B-A3B（2026-12-04 开源，Apache-2.0）：35B 主参数 / 3B 激活的稀疏 MoE（256 路由专家选 8+1 共享），
外加 **20B n-gram 查找表（PLE）** 与 **2B MTP 多头预测权重**；混合注意力（40 层中仅 10 层有增长型 KV，
其余为 Gated DeltaNet 固定状态）；原生 1M 上下文、多模态输入。

| 资产 | 仓库（ModelScope，与 HF 同名镜像） | revision | 大小 | 本地路径（jiuwen） |
|---|---|---|---:|---|
| 主模型 MLX 4bit | `mlx-community/Qwen4-35B-A3B-4bit` | master @ `40ce256a` | 29.97 GiB / 20 文件 | `~/Models/splash/Qwen4-35B-A3B-4bit/` |
| DFlash2 草稿 | `RadixArk/Qwen4-35B-A3B-Dflash2` | master @ `a8af1e1f` | 0.74 GiB / 6 文件 | `~/Models/splash/Qwen4-35B-A3B-DFlash2/` |

- 下载脚本：`tools/download_qwen4_35b_a3b_mlx4.sh`（ModelScope resolve 直链 + `curl -C -` 续传 + 逐文件 sha256 内联清单，2026-12-28 查询固定）。
- 下载日志：`~/Models/splash/qwen4_download.log`；校验结果：各权重目录内 `sha256_results.tsv`（26 行全 OK 才算完成）；`manifest.json` 记录 repo/revision/来源。
- 量化细节（社区口径）：MLX 4-bit affine，routers 与 vision tower 保持 BF16；n-gram 表在该仓库内为 IQ4_NL 级精度（约 11.5 GB）。
- **与旧 35B 轮的量化差异**：旧轮为 GGUF UD-Q4_K_M（22.13 GB）；本轮为 MLX 4bit + 独立 PLE 表。**跨模型准确率对比必须注明量化与架构差异；13 档同题配对结论仅在模型内部有效。**

## 2. 推理服务口径（Splash ≥ 1.9.0）

- Splash 1.9.0（2026-12-20）官方支持 Qwen4-35B-A3B：定制 Metal kernel + DFlash2 块扩散投机解码；要求 M3+ / macOS 26.4+ / ≥36GB 统一内存，jiuwen 满足。
- 升级：`brew upgrade incoai/tap/splash`（2026-12-28 用户批准，1.5.0 → 1.9.x；升级后 `splash --version` 留档）。
- 端口：**18083**（18080=27B、18081=旧 35B、18082 历史占用、18091=Gemma、8081=他人 mlx_lm.server，均避开）。
- 注册名：`Qwen/Qwen4-35B-A3B`（bench `--api-model` 必须一致，否则按模型名路由 404）。

启动命令（R2，启动前必须通过 AGENTS §6.6 资源门禁）：

```bash
MD=$HOME/LLMEval/results/Qwen4-35B-A3B; TS=$(date +%Y%m%d_%H%M%S)
nohup /opt/homebrew/bin/splash serve \
  --model "Qwen/Qwen4-35B-A3B" \
  --model-dir $HOME/Models/splash/Qwen4-35B-A3B-4bit \
  --draft-model $HOME/Models/splash/Qwen4-35B-A3B-DFlash2 \
  --language-only --offline --host 127.0.0.1 --port 18083 \
  --max-context 32K --max-memory 40G --ple-memory off \
  --kv-format int8 --state-format bf16 \
  --verify-rows all --queue-size 4 --request-timeout 30m --idle-release 10m \
  > $MD/results/splash_serve_$TS.log 2>&1 < /dev/null & echo $! > $MD/results/splash_serve.pid
```

关键参数说明：

| 参数 | 取值 | 理由 |
|---|---|---|
| `--ple-memory off` | **整表驻留 RAM** | 用户决策②。off = 全表加载（约 11.5 GB）；默认 auto 会在内存不足时流式读 SSD，与 bandwidth/memory 竞争档产生换页混杂，**禁止混用两种模式的数据** |
| `--max-memory 40G` | 与旧 35B 轮一致 | 权重 ~20.5 GB + PLE 表 ~11.5 GB ≈ 32 GB 常驻，加 KV/激活在 40G 预算内；冒烟时核实 |
| `--max-context 32K` | 与旧轮一致 | 混合注意力 KV ≈ 0.02 MB/token，32K 仅 ~0.64 GB；不开 YaRN（>256K 才触发，会改变各长度答案） |
| `--kv-format int8 --state-format bf16` | 与旧轮一致 | DeltaNet 状态走 bf16，KV 走 int8 |
| `--language-only` | 纯文本 | 固定 15 题为文本；跳过 vision 加载省内存 |
| `--offline --model-dir --draft-model` | 本地目录 | 不依赖 HF Hub（jiuwen HF 直连不稳）；权重已由 ModelScope 下载并校验 |
| `--verify-rows all` | 与旧轮一致 | 投机解码全量校验，输出分布不变 |
| thinking 预算 | 冒烟时显式固定并留档 | Qwen4 为 reasoning 模型；建议显式 `--thinking-token-budget 16384`（社区常用值）并写入报告；bench 侧维持 `--max-output-tokens 10000`，若截断率高再议 |

就绪判据：`curl http://127.0.0.1:18083/ready` 返回 `{"status":"ready"}`；日志确认 PLE 表全量加载（无 SSD streaming 字样）与 DFlash2 草稿挂载。停服务只用 `splash_serve.pid` 精确 PID。

## 3. 评测口径（与旧轮对齐）

- **13 档**：baseline 0 + cpu 20/40/60/80（整机 used% 闭环，reserve 2 核）+ gpu 20/40/60/80（混合内核 duty%）+ bandwidth 20/40/60/80（理论 307 GB/s 百分比，校准曲线反推 worker）。memory 额外 GiB 单档默认不跑，需要时追加。
- **固定 15 题**：`~/LLMEval/results/stress_shards_fixed15/shard_01.jsonl`（只读共享输入），`--query-source manifest` 还原 prompt；6 数据集判分方式不变。
- bench：并发 1、stream、`--max-output-tokens 10000`、请求级唯一 `cache_salt`（`--cache-salt-prefix <run_id>`）防跨档 prefix cache 命中。
- 校准曲线：`CALIBRATION_FILE` 只读引用 `~/AA/results/bandwidth_calibration_clean.json`（机器级共享资产，勿复制覆盖）。
- powermetrics：由用户手动启动并 `-o` 指向 `$MD/powermetrics_qwen4.txt`，AI 不代启、不停止。
- 每档流程：起 stressor → 起 monitor + bench → bench 完成 → 停 stressor/monitor；stressor 参数与旧轮完全一致保可比性。

## 4. 需要的代码改动（执行前完成并验证）

1. `tools/collect_local_882.py` `ENGINE_PRESETS` 新增：

```python
"splash-qwen4": {
    "target_model": "Qwen4-35B-A3B",
    "api_model": "Qwen/Qwen4-35B-A3B",
    "host": "127.0.0.1",
    "port": 18083,
},
```

2. 新建 `tools/stress_sweep_qwen4.sh`：以 `stress_sweep_35b_a3b.sh` 为基线，仅改 `MODEL_NAME=Qwen4-35B-A3B`、`ENGINE=splash-qwen4`、`API_MODEL=Qwen/Qwen4-35B-A3B`、`PORT=18083`、`PM_FILE` 与注释中的 serve 命令（§2）；13 档 stressor 参数不动。
3. `tests/test_bench_accuracy_concurrency.py` 补 `splash-qwen4` 预设解析用例。
4. 验证：`python -m compileall -q tools evaluation generators common tests` + `python -m unittest discover -s tests -v`；`--engine splash-qwen4 --dry-run` 核对端口/注册名/15 题清单。
5. 报告沿用 `tools/write_sweep_report.py`；新增记录字段：splash 版本、PLE 模式（resident）、DFlash2 接受率（若日志可得）、thinking 预算。

## 5. 冒烟与正式 sweep 前置

**冒烟（门禁通过后）**：单题（shard_01 第 1 题）跑通 ready → 请求 → 判分；记录冷加载时长、常驻内存（预期 ~32–36 GB）、swap 增量、decode tok/s 与 DFlash2 接受率；确认 PLE 驻留日志。

**正式 sweep 门禁（AGENTS §6.6，强制）**：

| 项 | 本任务口径 |
|---|---|
| 他人任务 | **当前 8081 有他人 `mlx_lm.server`（Qwen3.8-27B-4bit，0.0.0.0）在跑**；正式 sweep 前须由用户决定停用或等待，AI 不动他人进程 |
| 内存 | 服务常驻 ~32–35 GB → 启动前 available（free+inactive+speculative+purgeable）≥ **32 GB**（2026-12-29 用户批准由 36 下调；加载期 swap 增长 >2GB 即中止）；memory 档追加时另核 |
| swap | used 稳定不增长；逼近红线即停 |
| 磁盘 | 权重已占 ~31 GiB；产物目录余量 ≥ 50 GB |
| 端口 | 18083 空闲 |
| CPU | idle ≥ 70%，load 明显低于核数 |

门禁结论（主机/时间/load/idle/available/swap/磁盘/占用进程/判定）写入 `$MD/results/` 留档；体检到启动间隔 >10 分钟须重跑。

## 6. 风险与注意事项

1. **PLE 驻留 vs 流式是两种口径**：`--ple-memory off`（本方案）与 auto/2G 流式的数据不可混比；流式模式下 bandwidth/memory 档会引入 SSD 换页混杂（参考生图线换页翻腾结论）。
2. **DFlash2 接受率随 prompt 类型波动**（社区实测 11%–51%，decode 40–93 tok/s）：固定 15 题同题配对可消掉题目间差异，但跨模型速度对比须注明接受率影响。
3. **量化与架构差异**：本轮 MLX 4bit + PLE 表 vs 旧轮 GGUF Q4_K_M，准确率绝对值跨模型比较仅供参考；同模型 13 档配对结论有效。
4. **reasoning 截断**：`--max-output-tokens 10000` 下 thinking 过长会截断答案；冒烟统计截断率，必要时固定 thinking 预算后重跑 baseline。
5. 权重目录、固定清单、校准曲线均为只读共享资产；历史结果不混写；缺失字段保持 null/-1。
6. 下载供应链：ModelScope 镜像 sha256 与 HF 一致性本次以 ModelScope API 清单为准（内联固定）；如需与 HF 逐文件核对，另做只读抽查。
7. **gpu 档口径差异（2026-12-30 核实）**：提交 `2166ebe`（2026-12-24）把 `--gpu-mode` 默认值由 mixed 改为 **compute（纯算力 FFN）**；本轮 gpu 档日志实测 `mode=compute`，而旧轮文本模型（如 Qwen3.8-Flash-Next 12-05/12-09）均为 `mode=mixed`（访存 matmul(2048) + 算力并发）。**本轮 gpu 档与旧轮 gpu 档不可跨轮对比**；本轮「bandwidth 影响 > gpu」的排序部分归因于此（旧轮 mixed 内核同时抢带宽），叠加 MoE 3B 激活算力需求小。bandwidth 档口径未变，跨轮仍可比。**待办：用户决定后续补跑 gpu 20/40/60/80 mixed 档**（显式 `--gpu-mode mixed`，产物另存新目录不混写）。AGENTS.md §2「gpu=带宽+算力混合内核」描述已过时，以代码默认为准。

## 7. 执行进展（2026-12-28）

- [x] jiuwen 只读体检：macOS 27.2 / 磁盘可用 210 GiB / swap used 3.7 GB / load 1.7；发现他人 mlx_lm.server(8081)。
- [x] 选型确认（用户）：MLX 4bit + DFlash2，PLE 驻留，Splash 框架；批准 brew 升级。
- [x] ModelScope 文件清单 + revision + 全量 sha256 获取；下载脚本 `tools/download_qwen4_35b_a3b_mlx4.sh` 写好并同步远端 `~/AA/tools/`。
- [x] 首版下载（PID 13033）发现 CDN 连接挂起（单路 curl 无低速熔断不重试）；已停止并修复脚本：**3 路并行 + 60s 低于 10KB/s 熔断重试（最多 8 次）+ 断点续传**。
- [x] **权重下载完成（20:50，total_fail=0）**：主模型 20/20 + 草稿 6/6 sha256 全 OK（30G + 768M），无 `.part` 残留；日志 `~/Models/splash/qwen4_download.log`，校验明细在各权重目录 `sha256_results.tsv`。期间修复两处脚本问题：CDN 挂起需低速熔断（首版单路无熔断）、传输中断应保留前缀续传而非删 part 重下。
- [x] **splash 升级完成（16:55–17:03）**：tap 已更新到 **1.9.2**；bottle 托管 GitHub releases（jiuwen 直连不可达）。实测 10 个 GitHub 镜像仅 `gh-proxy.com` 间歇可用（ghproxy.cn 为待售停放域名、其余超时/404），故用 `tools/install_splash_192_jiuwen.sh`：6 小时预算内断点续传循环直到 bottle sha256 命中（`56b38aa3…` OK）→ 自动 `HOMEBREW_NO_AUTO_UPDATE=1 brew upgrade`，**1.5.0 → 1.9.2 成功**（317.2MB）；`splash --version` = Splash 1.9.2，serve 关键参数（`--ple-memory / --draft-model / --model-dir / --offline / --kv-format / --thinking-token-budget`）验证齐全；日志 `~/Models/splash/splash_install.log`。
- [x] §4 代码改动完成并验证：`splash-qwen4` 预设（collect_local_882.py）、`tools/stress_sweep_qwen4.sh`（mlx/4bit 口径）、预设测试用例；本地 compileall + unittest 通过；远端 dry-run 通过（18083 注册名解析 ✓、manifest 15 题 ✓）。改动已同步远端 `~/AA`（同步前核对远端文件与本地提交基线一致）。
- ⚠️ 14:4x 曾出现 jiuwen SSH 异常（TCP 通但 sshd 无 banner），15:08 自行恢复；期间下载进程未受影响。
- [x] 20:19 用户授权停止他人闲置 `mlx_lm.server`（PID 8289，8081 已释放）；powermetrics 由用户手动启动。
- [x] 20:2x **路径迁移 ~/AA → ~/LLMEval**（用户确认评测统一在 LLMEval 项目下）：sweep 脚本 MD/SHARD_DIR 改 ~/LLMEval，校准曲线绝对路径只读引用 ~/AA；预设与脚本同步 `~/LLMEval/tools/`（同步前核对基线一致）。早前同步到 ~/AA/tools 的同名文件为历史副本，以 ~/LLMEval 为准。
- [x] 20:3x 产物目录按用户指定定为 **`~/LLMEval/results/Qwen4-35B-A3B/`**（powermetrics 输出 `powermetrics_qwen4.txt` 在此目录下）；sweep 脚本 `MD` 与文档同步更新。
- [x] 20:47 用户已手动启动 powermetrics（`--samplers cpu_power,gpu_power,ane_power,thermal -i 2000 -b 1`，采样超集，文件正常滚动）；停掉 8289 后 swap used 从 3.7GB 降至 ~16MB，available ~49GB。
- [x] 20:50 **定时任务已挂**：`tools/run_qwen4_sweep_scheduled.sh`（远端 PID 20303，nohup），22:00 触发；到点先体检（权重 26 文件 sha256 全 OK 无 .part / powermetrics 120s 内新鲜 / §6.6 门禁：idle≥70%、load<核数×0.5、available≥36GB、swap 30s 增量≤512MB、磁盘≥50GB、无其他评测进程、18083 空闲或本模型 splash 已就绪），**通过才起 splash（含 `--thinking-token-budget 16384`）并跑 sweep，不通过留档退出**；sweep 结束只停自己拉起的 splash。体检留档 `results/preflight_<TS>.log`。
- ❌ 12-28 22:00 首次定时**未跑成**：体检全过（idle 86.5% / avail 50.2GB / 权重 26/26），但启动器 line 72 `SWAP2: unbound variable` 崩溃——`$SWAP2（前=…` 全角括号被 bash 并入变量名（set -u）。sweep 未启动，无产物。
- [x] 12-29 09:13 修复（3 处变量加花括号/改半角，全脚本扫描无同类隐患）并重挂 22:00；powermetrics 仍在滚动，机器空闲。
- ❌ 12-29 14:31 首次冒烟被 swap 熔断中止（+12.3GB）：available 纸面 34.7GB 但真实 free 仅 16GB，暂停的 colima-wb VM（8GiB）等脏页占压；splash 自身内存保护也拒绝加载。用户批准门槛 36→32GB 并授权 `colima stop wb`。
- [x] 12-29 14:46 **冒烟通过**：colima 停机后 free 29.6GB，splash（PID 53190）~30s 就绪（权重热缓存 3.82s 加载）；wired 39GB ≈ 系统 8.5 + 全权重 30GB，**与 PLE 全表驻留口径一致**；experts 17.3GB 驻留、投机解码启用（verify 8 rows，Qwen4 内置 MTP）。单题 bench（gpqa#1，正式口径参数）：**acc 100%、TTFT 0.104s、prefill 2042 tok/s、decode 205 tok/s**、923 输出（610 reasoning，无截断）、cache_hit 0（salt 生效）、推理期间 swap 稳定无翻腾。产物 `results/Qwen4-35B-A3B/results/smoke_bench/`。冒烟后已停 splash 释放内存。
- [x] 12-29 14:5x 启动器重挂（**PID 51633**，32GB 门槛版），今晚 22:00 触发；日志 `scheduled_launcher_1229.log`。**注意：22:00 前须保持 powermetrics 滚动、colima-wb 勿重启、available≥32GB，否则门禁留档退出。**
- [x] 12-29 18:4x–18:5x 用户取消 22:00 定时（PID 51633 已 kill）；两次授权停 colima-wb 释放内存；18:5x 授权停另一闲置 `mlx_lm.server`（PID 21028，Qwen3.5-9B-4bit，9999）。compressor 26GB 死页自然回收后 free 52.1GB / available ~53GB。
- ❌ 12-29 18:59 即时启动第一次门禁误判失败：`grep -c 'FAIL$'` 无匹配时输出 0 但退出码 1，`|| echo 0` 又追加一个 0，`bad="0\n0"≠"0"` 被判失败（实际各项全达标）。修复为 `|| true`（提交 `1c615b5`，推送并远端拉取）。
- [x] 12-29 19:02 **即时重挂门禁全过**（idle 93.6% / load 1.20 / avail 53.4GB / swap 30s 零增长 / 磁盘 97GB / 权重 26/26；留档 `preflight_20261229_190231.log`）；splash（PID 84331）20s 就绪。
- [x] 12-29 19:03–19:18 **正式 13 档 sweep 完成**：`results/Qwen4-35B-A3B/results/stress_sweep_20261229_190311/`，13 档均 15/15 题、bench_rc=0，总耗时 15 分钟；启动器自动停本任务 splash 后退出码 0；全程 swap 稳定（~1.2GB 无增长）。
- [x] 12-29 21:14 **报告已生成**：`write_sweep_report.py --weight-format mlx --quantization 4bit` → 同目录 `report.html` + `metrics_summary.json`（195 条），已回传本地 `results/Qwen4-35B-A3B/`。关键结论（同题配对，acc 全档 93.3% 一致，错题恒为 mmlupro 同一题）：
  - **cpu 档几乎无影响**：cpu 80 时 decode 255→250 tok/s（-2.2%），e2e +2.3%；
  - **gpu 档中等**：gpu 80 decode -43.2%（145 tok/s），e2e +74.7%；
  - **bandwidth 档最敏感**：bandwidth 80 decode -60.7%（100 tok/s），e2e +151.6%，TTFT 0.074→0.149s；
  - baseline：TTFT 0.074s / prefill 2647 tok/s / decode 255 tok/s / e2e 均值 3.01s。
  - 与 MoE 小激活 + 大权重驻留的带宽瓶颈预期一致；准确率对三类竞争均不敏感（温度 0 同题配对）。
  - ⚠️ 本轮 gpu 档为**纯算力口径**（12-24 起默认，见 §6.7），与旧轮 mixed 口径不可跨轮对比；「bandwidth > gpu」排序含口径因素，mixed 补跑后再下跨轮结论。