# AGENTS.md — LLMEval 跨会话记忆

> 本文件是 LLMEval 在 `/Users/augustus/Desktop/LLMEval` 工作的长期上下文入口。新会话先读这里，再按需读 `docs/` 下的 SOP 与方案。
> 最后核对：2026-12-09（Asia/Shanghai）；§6.6 资源门禁新增于 2026-12-22。状态会变化，涉及远端机器、模型服务、未提交文件时先重新核实。生图/生视频线的最新环境见 §4.1，执行进展见 `docs/生图生视频_资源竞争评测_评审方案.md`（v1.1）。

## 1. 仓库与用户约定

- 用户主要使用中文；默认用中文沟通。
- 所有需要保存到本地的文档默认使用 Markdown（`.md`），放在当前工作目录合适位置（如 `docs/` 或项目根目录）；用户指定其他格式时除外。
- 不记录、回显或提交密码、私钥、API Key、token；配置里只使用环境变量名。
- 本仓库路径：`/Users/augustus/Desktop/LLMEval`
- 远程仓库：`https://github.com/Augustus-Lee/LLMEval.git`（`origin`）
- 当前分支：`main`；单人开发，直接提交并推送到 `origin/main`。
- 提交前先看 `git status`，不擅自删除、覆盖或混入无关未提交内容。

## 2. 项目是什么

本项目评测「CPU / GPU / 带宽 / 内存资源占用竞争」对大模型时延、吞吐与准确率的影响。

- 4 类竞争资源：`cpu`、`gpu`、`bandwidth`、`memory`。
- 当前主口径：**13 档固定 15 题同题配对 sweep**。
  - `baseline 0`：无 stressor 对照；
  - `cpu 20/40/60/80`：整机 CPU used% 闭环；
  - `gpu 20/40/60/80`：GPU duty%。**2026-12-24（`2166ebe`）起默认纯算力内核（compute，MLP FFN）**；此前旧轮为 mixed（访存+算力）。两种口径数据不可跨轮混比，跨轮对比须显式 `--gpu-mode mixed` 补跑；
  - `bandwidth 20/40/60/80`：理论 307 GB/s（M5 Pro）百分比；M4 Pro 为 273 GB/s。
- 核心脚本：
  - `tools/resource_stressor.py`
  - `tools/run_contention_bench.py`
  - `tools/stress_sweep_15min.sh`（Qwen3.8-27B / Splash）
  - `tools/stress_sweep_35b_a3b.sh`（Qwen3.6-35B-A3B / Splash）
  - `tools/stress_sweep_mlx_gemma4.sh`（Gemma-4-26B-A4B / MLX）
  - `tools/bench_accuracy_concurrency.py`
  - `tools/monitor_machine.py`
  - `tools/write_sweep_report.py` / `tools/write_contention_report.py`
  - `tools/sample_195.py` / `tools/make_stress_shards.py`
  - `tools/calibrate_gpu.py` / `tools/gpu_metrics_stream.py`
  - `tools/gpu_stat_sampler.sh` / `tools/plot_gpu_stat_tsv.py`
  - `tools/stress_sweep_t2i.sh` / `tools/bench_t2i.py`（Qwen-Image 生图 / mflux）
  - `tools/stress_sweep_t2v.sh` / `tools/bench_t2v.py`（Wan2.2 生视频 / ComfyUI-GGUF）
  - `tools/write_t2i_t2v_report.py`（生图/生视频 sweep 报告）

## 3. 数据集与固定 15 题口径

本地评测固定使用 6 个数据集：

| dataset_id | 数据文件 | 本仓库数据规模 | 判分方式 |
|---|---|---:|---|
| `gpqa` | `data/GPQA/gpqa_diamond.json` | 198 | 选项匹配 |
| `mmlupro` | `data/MMLUPro/test.json` | 1001 | 选项匹配 |
| `math500` | `data/MATH500/test.json` | 500 | 答案抽取 + 数学判分 |
| `arcc` | `data/arc_c/arc_test.json` | 1172 | 选项匹配 |
| `gsm8k` | `data/GSM8K/test.json` | 100 | 数值匹配 |
| `mmlu` | `data/MMLU/test.json` | 182 | 选项匹配 |

- 固定 15 题清单：`results/stress_shards_fixed15/shard_01.jsonl`，每行 `{"dataset_id": "...", "record_index": N}`。
- 清单只是索引；`bench_accuracy_concurrency.py --query-source manifest` 会用 `data/` 中对应数据把索引还原成 prompt。
- `sample_195.py` 生成 195 题抽样清单，`make_stress_shards.py` 切成 13 份分片；正式 sweep 只用固定的 `shard_01` 15 题，保持同题配对。
- 生图固定 **6 题（2026-12-21 起默认，口径 20 步）**：`results/t2i_fixed6_v2.jsonl`（prompt/seed 内联；官方 v2 分层抽样：GenEval 2 + DPG-Bench 2 + CVTG-2K 2；**ChineseWord 自建非官方，默认丢弃**）。
- 生图 10 题版保留只读：`results/t2i_fixed10_v2.jsonl`（GenEval 4 + DPG-Bench 3 + CVTG-2K 3）；**30 步 / 10 题属旧口径 A，与 20 步 / 6 题数据不可混比**。
- 生视频固定 1 题（**官方 v2 默认**）：`results/t2v_fixed1_v2.jsonl`（VBench `human_action`）；质量线 5 题：`results/t2v_fixed5_v2.jsonl`。
- 生图/生视频清单按 `bench_t2i.py` / `bench_t2v.py --manifest` 直接还原 prompt，不依赖 `data/` 索引。

## 4. 评测机器与模型

端侧评测机器不固定，按任务切换，以用户本次点名或文档指定为准。

| SSH alias | IP | 用户 | 硬件 | 常用工作目录 |
|---|---|---|---|---|
| `macmini-m5-jiuwen` | 192.168.3.5 | jiuwen | M5 Pro，20 核 GPU，64GB | `~/AA` |
| `macmini` | 192.168.3.4 | synco | M5 Pro，20 核 GPU，64GB（18 核 CPU） | `~/AA` |
| `macmini-m4-admin` | 192.168.3.7 | admin | M4 Pro，14 CPU（10P+4E），20 核 GPU，64GB | `/Users/admin/AA` |

> 2026-12-09 更新（jiuwen）：生图/生视频线使用新仓库 `~/LLMEval`（HEAD `6dc13ab`），文本线仍在 `~/AA`（`0301e2f`）；带宽校准曲线只存在于 `~/AA/results/bandwidth_calibration_clean.json`，用 `CALIBRATION_FILE` 绝对路径只读引用（勿复制覆盖）。

当前模型/服务口径：

| 模型 | 推理服务 | 端口 | 目标模型名 |
|---|---|---|---|
| Qwen3.8-27B | Splash | 18080 | `Qwen/Qwen3.8-27B` |
| Qwen3.6-35B-A3B | Splash | 18081 | `Qwen/Qwen3.6-35B-A3B` |
| Gemma-4-26B-A4B | `mlx_lm.server` | 18091 | `/Users/jiuwen/models/gemma-4-26b-a4b-it-4bit` |
| Qwen-Image 20B（生图） | mflux（MLX，`~/mflux-bench-venv`） | —（本地进程） | `~/Models/Qwen-Image-8bit/` |
| Wan2.2 T2V-A14B（生视频） | ComfyUI + ComfyUI-GGUF | 8188 | `~/Models/Wan2.2-T2V-A14B-GGUF/` |

- 远端 Python：`~/AA/.venv-314/bin/python`。
- `sudo powermetrics` 属于提权命令，需要用户启动或明确授权；脚本只读取已授权的 powermetrics 文件。
- 正式评测必须记录模型路径/版本、量化格式、文件大小、引擎版本、上下文/KV cache、并发、预热、采样参数、峰值内存与 swap。

### 4.1 生图 / 生视频环境（2026-12-09 实测，jiuwen）

| 项 | 状态 |
|---|---|
| ComfyUI（生视频） | **已装**：`~/comfyui-bench`（仓库根）+ `venv`（Python 3.14.8 + torch 2.15.0，MPS 可用）；commit `f45d1ff5`；留档 `INSTALL_NOTES.md` / `requirements-lock.txt`；启动 `cd ~/comfyui-bench && ./venv/bin/python main.py --listen 127.0.0.1 --port 8188 --fast-disk`（约 20s 就绪；**视频线统一加 `--fast-disk`**）；停服务只用 `comfy.pid` 精确 PID |
| 自定义节点 | ComfyUI-GGUF `6ea2651e`（gguf 0.19.0）、ComfyUI-VideoHelperSuite `775ae69`（opencv-python 5.1.0.95、imageio-ffmpeg 0.8.2，自带 ffmpeg 二进制）；`/object_info` 实测 1163 节点 |
| ComfyUI 服务 | 未常驻；启动 `cd ~/comfyui-bench && ./venv/bin/python main.py --listen 127.0.0.1 --port 8188`（约 20s 就绪）；停服务只用 `comfy.pid` 精确 PID |
| Wan2.2 权重 | **已完成（4/4 sha256 OK）**：`~/Models/Wan2.2-T2V-A14B-GGUF/{HighNoise,LowNoise,text_encoders,vae}/`（Q4_K_M 双专家 9.65GB×2 + umt5_xxl_fp8 6.74GB + wan_2.1_vae 0.25GB ≈ 26.29GB）；revision / sha256 见 SOP §13 与 `sha256_results.tsv`；ComfyUI `models/` 用**符号链接**引用（不复制） |
| 生图环境 | **未装**：`~/mflux-bench-venv` 与 `~/Models/Qwen-Image-8bit/` 均不存在；`tools/bench_t2i.py` 的 mflux 入口仍是占位 |
| 已知偏差 | `comfyui-workflow-templates` 未装（启动打印 ERROR，仅前端模板库）；Python 3.14 未被 ComfyUI 上游验证；远端 `~/LLMEval` 脚本为已提交旧版（本地路径可配化改动未提交）；workflow 模板已按目标机修正（CLIPLoader/KSamplerAdvanced/enable-disable） |
| 内存红线（实测） | 33帧×10步：默认 Δswap +40.7GB / available 最低 1.8GiB；`--fast-disk` Δswap +4.9GB / available 最低 10.2GiB。81帧×10步 `--fast-disk` 未 OOM 但 **596.6s/步**（40步≈7h/条）→ **81帧不可用，正式口径 33帧**。若后续仍要降内存，走两段/三段式（SaveLatent/LoadLatent + `/free`，见评审方案 §12.6） |
| 网络约束 | 本机无外网；jiuwen 上 HF 直连不稳、hf-mirror 会降速、**ModelScope 最稳且同文件 sha256 与 HF 一致**；GitHub 直连不可达（`gh-proxy.com` / `codeload.github.com` 可用）；pip 全局为清华镜像（滞后最新包，缺包时单包走真 PyPI） |


## 5. 常用命令

### 5.1 本地验证

```bash
python3 -m venv .venv-314
source .venv-314/bin/activate
pip install -r requirements.txt

python -m compileall -q tools evaluation generators common tests
python -m unittest discover -s tests -v
```

### 5.2 远端前置检查（只读）

```bash
ssh macmini-m5-jiuwen 'hostname; whoami; pwd; sw_vers'
ssh macmini-m5-jiuwen 'df -h /; vm_stat; sysctl vm.swapusage'
ssh macmini-m5-jiuwen 'pgrep -afil "splash|mlx_lm.server|resource_stressor|monitor_machine|bench_accuracy_concurrency|stress_sweep"'
ssh macmini-m5-jiuwen 'lsof -nP -iTCP -sTCP:LISTEN'
```

### 5.3 正式 sweep（在远端 `~/AA` 中运行）

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && ./tools/stress_sweep_15min.sh'
# 35B 或 Gemma 分别用对应脚本
```

- sweep 前确认固定清单、校准曲线、模型服务和 powermetrics 就位。
- sweep 结果写入对应模型产物目录，例如 `~/AA/Qwen3.8-27B/results/stress_sweep_<TS>/`。
- GPU 辅助采样：`./tools/gpu_stat_sampler.sh -i 1 -d <秒> -o <输出.tsv>`。
- 本地绘图/报告：`tools/plot_gpu_stat_tsv.py`、`tools/write_sweep_report.py`。

### 5.4 生图/生视频 sweep（在远端 `~/AA` 中运行）

```bash
ssh macmini-m5-jiuwen 'cd ~/AA && ./tools/stress_sweep_t2i.sh'   # 生图 Qwen-Image / mflux
ssh macmini-m5-jiuwen 'cd ~/AA && ./tools/stress_sweep_t2v.sh'   # 生视频 Wan2.2 / ComfyUI(8188)
```

- 报告：`tools/write_t2i_t2v_report.py`；操作 SOP：`docs/生图生视频_资源竞争评测_操作SOP.md`。

## 6. AI 远程操作 Mac mini 规则（本仓库放宽版）

> 相比 `LLMRouterBench/AGENTS.md` 的严格远程规范，本仓库对 AI 操作 Mac mini 放宽，但底线不变：**不删他人/系统/模型/历史资产，不改系统配置，不泄露凭据。**

### 6.1 操作级别

| 级别 | 操作 | 执行要求 |
|---|---|---|
| R0 只读检查 | 主机、系统、进程、端口、磁盘、内存、swap、日志、服务健康、Git 状态、短时采样 | 可直接执行 |
| R1 新建产物 | 在批准工作区内新建脚本、目录、日志、JSON/CSV/Markdown、临时采样结果 | 可直接执行，不得覆盖已有文件 |
| R2 常规评测操作 | 启动/停止**本次任务自己启动的**模型服务、stressor、monitor、bench；在项目专用 venv 内安装/更新依赖；生成评测结果与报告 | **启动前须先通过 §6.6 资源门禁**；可先执行，但必须立即报告并验证；不得扩散到其他主机或他人服务 |
| P 禁止操作 | 删除系统目录/模型权重/历史结果/他人文件、系统级变更、杀他人服务、泄露凭据、开放公网端口 | 任何情况下不得执行 |

### 6.2 放宽容许的 R2 操作

在确认目标主机正确、工作目录属于本项目/评测工作区、且不与现有任务冲突后，以下操作可不必逐次等待批准：

- 启动/停止本次任务自己启动的 `splash`、`mlx_lm.server`、`resource_stressor`、`monitor_machine`、`bench_accuracy_concurrency`、`stress_sweep` 进程；
- 在远端项目目录或批准工作区内创建结果目录、写日志、跑 sweep/绘图/报告脚本；
- 使用远端已有项目专用 venv（如 `~/AA/.venv-314`）安装评测所需 Python 依赖；
- 用 `cp -n`、`rsync`（不带 `--delete`）同步本项目代码或产物，不覆盖已有文件。

### 6.3 仍需谨慎或先问用户的情况

- 删除、移动、重命名任何目录或已有文件；
- 修改 `/etc`、`/Library`、`/System`、`/usr`、系统 LaunchDaemon/LaunchAgent、网络/代理、SSH 服务配置；
- `brew install/uninstall/upgrade`、系统 Python/Homebrew 环境安装、`sudo` 写操作；
- 下载模型权重、大批量 tokenizer/数据集副本，或预计占用大量磁盘的操作；
- 端口暴露到局域网/公网、反向隧道、代理；
- 发现主机/用户/路径与预期不符、端口冲突、内存/swap 接近极限、磁盘不足、其他用户正在跑任务（评测启动前按 §6.6 门禁判定，不满足则不得启动）。

### 6.4 远端任务执行流程（简化版）

1. 先 `hostname; whoami; pwd` 确认目标主机和目录。
2. 只读检查磁盘、内存、swap、相关进程和端口。
3. **若要启动评测/冒烟进程：按 §6.6 做资源门禁体检并留档结论；门禁不通过则停止并报告，不启动。**
4. R0/R1/R2 可直接执行，但执行后立即验证退出码、生成文件、PID、端口健康与资源变化。
5. 停止服务只使用本次任务记录的精确 PID，不按名称批量杀进程。
6. 报告新增文件/目录、进程、端口与下载占用；删除与清理必须明确说明目标路径并优先保留。
7. 同一问题连续失败两次、出现权限/磁盘/文件系统异常、或发现目标路径越界时，停止并报告，不强行重试。

### 6.5 凭据与连接边界

- 使用已配置的 SSH alias 和公钥认证；不在命令、脚本、聊天或仓库中写密码。
- 私钥只保留在本机 `~/.ssh/id_ed25519`，不复制到远端或仓库。
- 不使用 `sshpass`、明文密码、`StrictHostKeyChecking=no`。
- 不开放公网端口；模型服务默认只绑定 `127.0.0.1`。

### 6.6 评测 / 冒烟启动前置资源门禁（强制，先于 R2）

> 对应全局记忆「评测 / 冒烟任务启动前置资源门禁」。本节是本仓库的具体执行口径。
> **门禁未通过，不允许启动任何评测进程。** 门禁未通过而启动评测，视为违反本仓库操作底线。

**适用范围**：冒烟测试、正式 sweep、`bench_accuracy_concurrency.py`、`bench_t2i.py`、`bench_t2v.py`、
`resource_stressor.py`、`monitor_machine.py`，以及为评测启动的模型服务（splash / `mlx_lm.server` / ComfyUI / mflux）。

**第一步：只读体检（R0，可直接执行）**

```bash
ssh <alias> 'hostname; whoami; date; uptime'
ssh <alias> 'top -l 1 -n 0 | egrep "PhysMem|Load Avg|Processes"; vm_stat; sysctl vm.swapusage; memory_pressure | tail -3'
ssh <alias> 'df -h /System/Volumes/Data'
ssh <alias> 'ps -Ao pid,etime,pcpu,rss,command | egrep -i "splash|mlx_lm.server|comfy|mflux|resource_stressor|monitor_machine|bench_|stress_sweep" | grep -v egrep'
ssh <alias> 'who; ps -Ao user,pid,pcpu,command | grep -v "^root" | head -40'
```

**第二步：判定（任一命中「不允许启动」即停止并报告）**

| 检查项 | 允许启动 | 不允许启动（先报告，等用户决定） |
|---|---|---|
| 他人任务 | 无他人评测/训练/重负载进程 | 有他人正在跑的 bench / sweep / 训练 / 推理任务 |
| CPU | idle ≥ 70%，load 明显低于核数 | idle < 70%，或 load ≥ 核数 × 0.5 |
| 内存 | available ≥ 任务需求（见下表） | available 低于任务需求 |
| swap | used 稳定、不增长 | used 持续增长，或 available 逼近 §4.1 内存红线 |
| 磁盘 | 可用 ≥ 产物预估 × 2 | 可用 < 50GB |
| 端口 | 目标端口空闲 | 目标端口已被他人服务占用 |

**任务内存需求参考（实测）**

| 任务 | 内存口径 | 备注 |
|---|---|---|
| 文本 sweep（Qwen3.8-27B / Qwen3.6-35B-A3B） | 服务常驻 30–35GB | 见 §4 服务口径 |
| 生图 20 步 / 6 题（mflux） | 需 available ≥ 20GB | 默认口径见 §3 |
| 生视频 33 帧 × 10 步 `--fast-disk` | Δswap +4.9GB，available 最低 10.2GiB | 正式口径，见 §4.1 |
| 生视频 81 帧 | **不可用**（596.6s/步） | 见 §4.1 |

**第三步：结论留档**

- 门禁通过：把「主机 / 时间 / load / CPU idle / free+available / swap used / 磁盘可用 / 占用进程 / 判定结论」写进本次任务日志或报告。
- 门禁不通过：**停止，不启动**，给出选项（等占用任务结束 / 换机器 / 先停掉与本次无关的常驻服务），等用户决定。
- 门禁结论有效期短（建议 ≤ 10 分钟）；体检到实际启动间隔较久时必须重跑。

**其他约束**

- 不得以「先跑起来看看」「只是冒烟」「很快结束」为由绕过门禁。

## 7. 数据与结果风险

- 固定 15 题清单 `results/stress_shards_fixed15/shard_01.jsonl` 是共享只读输入，不要覆盖。
- 生图/生视频固定清单（v2 为默认）`results/t2i_fixed6_v2.jsonl`（生图默认）、`results/t2i_fixed10_v2.jsonl`（生图 10 题版）、`results/t2v_fixed1_v2.jsonl`、`results/t2v_fixed5_v2.jsonl` 同样只读共享输入，不要覆盖；旧 `results/t2i_fixed10/`、`results/t2v_fixed1/` 保留只读但不再作为默认。
- `datasets/`（生图/生视频原始评测集数据，含嵌套仓库与大体积二进制）已 gitignore 不入库，只提交 prompt 子集清单与下载脚本。
- 带宽校准曲线 `results/bandwidth_calibration_clean.json` 是机器级共享资产，远端生成后保持只读。
- 历史结果（如 `contention_*`）只读引用，不迁移、不清理、不混写进新模型目录。
- 报告中缺失字段保持 `null`/`-1`，不得补 0 或估算。
- 图片与 CSV/HTML 报告应成组更新，避免图与数不一致。

## 8. 验证要求

- 先读相关代码与文档，再改代码；不要只按 README 推断行为。
- 修改后至少跑 `python -m compileall -q tools evaluation generators common tests`。
- 涉及 sweep/评测口径的修改，至少跑 `python -m unittest discover -s tests -v`，并核对固定 15 题清单、样本数与输出路径。
- 结果声明必须可复现：记录命令、模型版本、数据规模、随机种子和输出路径。
- 无法运行验证时说明缺少哪个输入、依赖、凭据或远端服务，不要声称已验证。
