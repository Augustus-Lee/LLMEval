# LLMEval

大模型在资源占用竞争下的表现评测仓库。

本仓库从 `LLMRouterBench` 中拆分出来，专注于 **资源竞争评测**（CPU / GPU / 带宽 / 内存占用对模型时延、吞吐与准确率的影响），不再承载大模型路由相关代码。

## 目录结构

```text
.
├── docs/                    # 资源竞争评测方案、SOP 与结论
├── tools/                   # 压测、编排、监控、评测与报告脚本
├── evaluation/              # 精简后的 6 类评测集 evaluator
├── generators/              # OpenAI 兼容请求生成器
├── common/cache/            # grader 缓存组件
├── data/                    # 6 类评测集数据（GPQA/MMLUPro/MATH500/ARCC/GSM8K/MMLU）
├── results/
│   └── stress_shards_fixed15/
│       └── shard_01.jsonl   # 固定 15 题共享清单（只读输入）
└── tests/                   # 核心脚本与纯逻辑测试
```

## 核心能力

- `tools/resource_stressor.py`：CPU / GPU / 带宽 / 内存合成负载生成器。
- `tools/run_contention_bench.py`：按「资源 × 档位」矩阵串行编排 monitor → stressor → bench → monitor。
- `tools/stress_sweep_15min.sh`：Qwen3.8-27B / Splash 专用 13 档 sweep。
- `tools/stress_sweep_35b_a3b.sh`：Qwen3.6-35B-A3B / Splash 专用 13 档 sweep。
- `tools/stress_sweep_mlx_gemma4.sh`：Gemma-4-26B-A4B / MLX 专用 13 档 sweep。
- `tools/bench_accuracy_concurrency.py`：本地 OpenAI 兼容服务评测（流式计时、判分、档位标签透传）。
- `tools/monitor_machine.py`：macOS 机器监控与单次快照。
- `tools/write_sweep_report.py` / `tools/write_contention_report.py`：生成 HTML/JSON/Markdown 报告。
- `tools/sample_195.py` + `tools/make_stress_shards.py`：生成固定 195 题清单与 13 份分片。
- `tools/calibrate_gpu.py` + `tools/gpu_metrics_stream.py`：GPU duty/频率/功耗校准。
- `tools/gpu_stat_sampler.sh` + `tools/plot_gpu_stat_tsv.py`：GPU 利用率时间线采样与绘图。

## 文档入口

- [大模型资源占用竞争评测_操作SOP.md](docs/大模型资源占用竞争评测_操作SOP.md)
- [大模型资源占用竞争评测_操作SOP_Qwen3.6-35B-A3B.md](docs/大模型资源占用竞争评测_操作SOP_Qwen3.6-35B-A3B.md)
- [大模型资源占用竞争评测_MLX_Gemma-4-26B-A4B_操作SOP.md](docs/大模型资源占用竞争评测_MLX_Gemma-4-26B-A4B_操作SOP.md)
- [端侧精品模型_资源占用竞争评测_设计方案.md](docs/端侧精品模型_资源占用竞争评测_设计方案.md)
- [资源占用竞争评测_最终方案与结论.md](docs/资源占用竞争评测_最终方案与结论.md)

## 安装依赖

```bash
python3 -m venv .venv-314
source .venv-314/bin/activate
pip install -r requirements.txt
```

> GPU 压测需要运行机已安装 MLX；正式 sweep 在远端 `macmini-m5-jiuwen` 的 `~/AA/.venv-314` 中执行。

## 快速验证

```bash
python -m compileall -q tools evaluation generators common tests
python -m unittest discover -s tests -v
```

## 说明

- 固定 15 题清单 `results/stress_shards_fixed15/shard_01.jsonl` 是共享只读输入。
- 带宽校准曲线 `results/bandwidth_calibration_clean.json` 为机器级共享资产，需在远端生成后使用。
- 历史结果不迁移，按 SOP 留在远端对应模型目录。
