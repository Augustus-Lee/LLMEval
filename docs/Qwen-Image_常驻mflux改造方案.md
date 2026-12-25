# Qwen-Image 常驻 mflux 改造方案（方案 A：常驻 server + 瘦客户端）

> 状态：**已实现（本地，未跑远端冒烟）**。实现日期：2026-12-25（Asia/Shanghai）。
> 动机与背景见 `docs/生图_4bit_vs_8bit_sweep报告_20261225.md` §4.3 与
> `docs/Wan2.2-T2V-A14B_资源竞争评测报告_20261215.md` §4。

## 1. 为什么改

12-24 两轮生图 sweep（8bit / 4bit）**13 档全部 `swapin_over`**（Δswapins 每档 3.2–6.4M 页），
而生视频线（ComfyUI 常驻服务）干净档只有 2k–30k 页。根因是架构差异：

- 生图线：mflux 进程内模型，**每档新起进程 → 每档冷加载 26–34GB 权重**，系统被迫压缩/换页腾地方；
- 生视频线：ComfyUI 常驻，权重 prewarm 加载一次，13 档只是提交 workflow。

本改造把「模型生命周期」从「档位生命周期」剥出来，对齐生视频线架构。

## 2. 架构

```
stress_sweep_t2i.sh (RUNTIME_MODE=resident)
  ├─ server_start：起 tools/mflux_server.py（一次，加载权重，仅 127.0.0.1:18092）
  ├─ prewarm：1 条完全同参（落 $OUT/prewarm/，不计档位）
  ├─ 13 档循环：stressor + monitor + bench_t2i.py --server-url（瘦客户端）
  │    每档开始 POST /reset_cache（清 prompt_cache）
  └─ server_stop：POST /shutdown 优雅退出（超时按精确 PID TERM；只停自己启动的服务）
```

### 2.1 服务端 `tools/mflux_server.py`（新增）

- 标准库 `http.server`，无新依赖；复用 `bench_t2i.MfluxPipe`（hooks / TimingCallback /
  EXIF 关闭 / 不注册 MemorySaver，语义与进程内完全同源）。
- 生成参数（steps/guidance/scheduler/negative_prompt/resolution/quant/model_path）在 load
  时锁定为**服务指纹**，`/generate` 不接受覆盖。
- 单 worker 串行（batch=1 口径）：busy 时 409，不排队。
- 只允许绑定回环地址（`--host` 非 127.0.0.1/::1/localhost 直接拒绝）。

| 端点 | 语义 |
|---|---|
| `GET /health` | 就绪 + 指纹 + mflux/mlx 版本 + load_s + pid + 计数器 |
| `POST /generate` | `{prompt, seed, image_cleanup?, reset_prompt_cache?}` → `{metrics, png_b64, png_sha256, pixel_sha256, peak_rss_gb, server_wall_s}`；分段计时来自服务端 hooks |
| `POST /reset_cache` | 清 mflux `prompt_cache`（best-effort 多挂载点；找不到返回 `cleared=null`） |
| `POST /interrupt` | toggle：置位后当前张在下一个 in-loop 回调抛 `ServerInterrupted`（粒度=1 步，MLX 单步内核不可打断）；空闲时置位则下一次 /generate 409；再 POST 清除 |
| `POST /shutdown` | 优雅退出 |

### 2.2 客户端 `tools/bench_t2i.py --server-url`（增量）

- 不 import mflux、不加载权重；`GET /health` 逐项校验指纹（model_path/quant/resolution/
  steps/guidance/scheduler/negative_prompt），**不一致拒绝开跑**（rc=1，
  `run_summary.error=server_unavailable`）。
- 预热图、逐条 PNG/JSON、`workload.jsonl`、live-counters、`run_summary.json`、
  `first_image_ratio`/`tier_is_warm` 判据全部留在客户端，输出目录结构不变 →
  `write_t2i_t2v_report.py` 与 sweep 档后逻辑无需改动。
- `pixel_sha256` / `peak_rss_gb` 用服务端值（客户端无 PIL、RSS 测的不是模型进程）；
  逐条记录 `runtime="mflux-resident"`、`server_url`；summary 增 `runtime_mode`、
  `server{pid,load_s,versions,...}`、`model_load_s_server`、`prompt_cache_reset`。
- 客户端 `model_load_s≈0`（不加载权重）；模型加载耗时以 `model_load_s_server` 单列。

### 2.3 sweep `tools/stress_sweep_t2i.sh`（增量，默认行为不变）

- `RUNTIME_MODE=in_process`（默认）＝旧口径，全部现有测试不改动仍通过。
- `RUNTIME_MODE=resident`：
  - preflight 增：`mflux_server.py` 存在、curl 可用、**端口已有服务时只读校验指纹**
    （不一致 = 别的模型占用端口，拒绝开跑；一致则复用，不重启、不停他人服务）；
  - `PREWARM=1`（默认）：sweep 级预热条，与正式档共用 `run_bench`（完全同参）；
  - `GATE_MIN_AVAIL_GIB` 默认 24 → **12**（常驻后权重已在内存，档前 available 天然低；
    显式传值仍以用户为准；冒烟后可再调）；
  - `RESIDENT_WATCHDOG_INTERRUPT=0`（默认只记录，与现口径一致）；=1 时看门狗
    `POST /interrupt` 中止当前张（不杀进程）；
  - `env.json.params` 增 `runtime_mode` / `server_url` / `prewarm`；
  - 服务生命周期：`$OUT/mflux.pid` / `mflux.shell.pid` / `server.log` /
    `server_health.json`；结束（含 STOP_ON_FAIL 中止）都走 `server_stop`。

## 3. 口径变更清单（与历史数据不可混比）

| # | 变更 | 说明 |
|---|---|---|
| 1 | **常驻消除每档冷启动翻腾** | Δswapins / excess 预期系统性下降；与 12-24 两轮（in_process）不可直接拼表，报告单列 |
| 2 | 预热口径 | sweep 级 prewarm 1 条（完全同参）+ 档内 WARMUP=1（保守起步，双判据保留） |
| 3 | **prompt_cache 每档重置** | 缓存键=`prompt\|NEG\|negative`，不含 seed、跨档存活；不清则第 2 档起计分题全命中 → text_encode_s≈0。客户端档前 `POST /reset_cache`，等价旧口径「每档新进程天然空缓存」；`prompt_cache_hit` 字段照记 |
| 4 | `image_cleanup` 待 A/B | 现默认 `gc-cache` 每张后 `mx.clear_cache()`，已知下一张首步 +20–27s；常驻后每档付 6 次，建议冒烟时 `gc` vs `gc-cache` 对照一组再定默认 |
| 5 | 门禁参考线 | resident 默认 avail≥12GiB（in_process 仍 24）；wired≤16GiB 不变 |
| 6 | 常驻 ≠ 不换页 | 64GB 机器常驻 26GB + wired ~16.5GB 底噪，available 长期偏紧；长闲页（如 text_encoder 13GB）仍可能被压缩/换出。档后判据（Δswapins/excess）保留继续验证；可选增强：档间 keep-warm、退出 UURemote 等常驻大户（需用户授权） |

## 4. 运行方式（远端 jiuwen，先过 AGENTS §6.6 资源门禁并留档）

```bash
# 1) 资源门禁体检（R0，结论留档；不通过不得启动）
ssh macmini-m5-jiuwen 'hostname; whoami; date; uptime; top -l 1 -n 0 | egrep "PhysMem|Load Avg"; vm_stat; sysctl vm.swapusage; df -h /System/Volumes/Data'

# 2) 冒烟（4 档：baseline/cpu60/gpu60/bandwidth60 + prewarm）
ssh macmini-m5-jiuwen 'cd ~/LLMEval && RUNTIME_MODE=resident SWEEP_MODE=smoke \
  MODEL_PATH=$HOME/Models/Qwen-Image-4bit QUANT=4bit MODEL_NAME=Qwen-Image-4bit \
  ./tools/stress_sweep_t2i.sh'

# 3) 全量 13 档（冒烟通过、门禁重跑后）
ssh macmini-m5-jiuwen 'cd ~/LLMEval && RUNTIME_MODE=resident \
  MODEL_PATH=$HOME/Models/Qwen-Image-4bit QUANT=4bit MODEL_NAME=Qwen-Image-4bit \
  ./tools/stress_sweep_t2i.sh'
```

冒烟验收项：
- [ ] 服务只启动一次；13 档（或 smoke 4 档）bench 全走 `--server-url`；
- [ ] 同题同 seed `pixel_sha256` 与 12-24 轮跨档一致（确定性保住）；
- [ ] 每档 `prompt_cache_reset.total` 有值、计分题 `prompt_cache_hit=false`；
- [ ] Δswapins / excess 相对 in_process 轮的降幅（预期数量级下降，未必归零）；
- [ ] `tier_is_warm` 13/13 为真；`server_health.json` 指纹与 env.json 一致；
- [ ] sweep 结束服务已退出（`mflux.pid` 进程不存在）、端口释放。

## 5. 测试与验证（本地已跑）

- 新增 `tests/test_mflux_server.py`（25 用例）：协议往返 / busy 409 / interrupt toggle /
  reset_cache / shutdown / 指纹校验 / 客户端全链路（真 HTTP + 假 pipe，不依赖 mflux）/
  中断 hook 保留计时语义 / in_process 回归。
- `tests/test_stress_sweep_scripts.py` 新增 `TestT2iSweepResident`（8 个新用例 + 复用
  in_process 行为用例）：服务只起一次 / shutdown 收尾 / prewarm 同参 / 门禁默认 12 与
  显式覆盖 / env.json 记录 / 看门狗 interrupt 开关。
- `python -m compileall -q tools evaluation generators common tests` ✅
- `python -m unittest`（mflux_server + bench_t2i_t2v + write_t2i_t2v_report + stress_sweep_scripts）✅
- **未验证**：远端真模型冒烟（需 mflux venv + 权重 + 资源门禁），见 §4。

## 6. 已知限制

- `/interrupt` 粒度 = 1 个去噪步（单步 MLX 内核不可打断）；80% 带宽档单步 ~18s，最坏延迟一步。
- `reset_prompt_cache` 是 best-effort（mflux 未公开缓存挂载点，按 `prompt_cache`/`_prompt_cache`
  属性探测）；找不到挂载点返回 null 并继续，靠 `prompt_cache_hit` 字段兜底标注。**冒烟时必须
  确认 total 有值**，否则需要在远端 mflux 0.24.0 源码里核实挂载点并补属性名。
- 服务端 PNG 走临时文件中转（与进程内相同的 save 路径，EXIF 已关），每张一次磁盘往返；
  1024² PNG ~1–2MB，开销可忽略。
- 单 worker：不支持并发提交（409），这是 batch=1 口径的刻意约束。
