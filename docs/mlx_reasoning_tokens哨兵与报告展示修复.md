# MLX reasoning_tokens=-1 哨兵与报告展示修复

> 记录时间：2026-12-04（Asia/Shanghai）
> 影响：Gemma-4-26B-A4B（MLX）报告「模型测试指标统计」中 `reasoning_tokens` 行显示均值/中位/p95/min/max 全为 -1.000、合计 -195。

## 1. 现象

`stress_sweep_20261204_000049`（Gemma，MLX）报告字段统计表：

```
| reasoning_tokens | 195/195 | -1.000 | -1.000 | ... | -195 |
```

`-1` 是 bench 的“未知”哨兵值，被报告当作有效数值参与了统计，展示有误导性。

## 2. 根因（两层）

1. **数据层（MLX 服务端不提供）**：`bench_common.py::_extract_reasoning_tokens` 在服务端不返回 reasoning 拆分时返回 `-1`（注释明确“不使用 0 冒充”）。MLX `mlx_lm.server` 0.32.2 的 `usage` 只有 `prompt_tokens/completion_tokens/total_tokens`（+可选 `cached_tokens`），无 `reasoning_tokens` / `completion_tokens_details.reasoning_tokens`。
2. **内容层（thinking 未分离）**：实测一条 stop 记录（math500:12），`reasoning_content=None`、`response`（content）开头即是推理文本——MLX 0.32.2 把 Gemma 的 thinking 直接混在 `content` 里输出，没有独立 reasoning 字段，因此也没有“从内容里拆分”的干净来源。
3. **展示层（本次修复点）**：`write_sweep_report.py::compute_field_stats` 未过滤哨兵值，把 195 个 -1 当有效数值统计。

## 3. 修复

`tools/write_sweep_report.py::compute_field_stats`：对 `reasoning_tokens` 过滤 `<= 0` 的哨兵值；若全部无效则该字段进入 omitted（按“无值字段隐藏”口径整行隐藏），不再输出 -1.000 统计。

## 4. 验证

- 重跑报告后：`[field_stats] omitted=['reasoning_tokens', 'server_wall_s', 'error', 'fail_reason']`，报告中不再出现 `-1.000` 统计行。
- Qwen（Splash）报告不受影响：其 `reasoning_tokens` 为服务端真实正数（如 GPQA reasoning 均值 ~4900），正常展示。

## 5. 口径说明

- `reasoning_tokens = -1` 含义是“服务端未提供该拆分”，不是 0，也不代表模型没有 thinking——Gemma 的 thinking 文本实际混在 `content` 里（MLX 未分离），且本轮 GPQA 39 条全部因 reasoning 冗长触顶 `length`。
- 后续若 MLX 上游在 `usage` 中提供 reasoning 拆分（或 thinking 可关闭/分离），该字段即可恢复真实统计。

## 6. 其他统计路径评估（2026-12-04 追加）

结论：**当前 MLX(0.32.2)+Gemma 组合下，没有可获得“真实 reasoning_tokens”的方法**，该指标只能保持隐藏。已评估的路径：

| 路径 | 评估 |
|---|---|
| 服务端 usage 细分 | MLX usage 无 reasoning 拆分；patch server 也无济于事——`stream_generate` 内部只有 token 流，没有 reasoning 边界概念（patch 只能透出 `prompt_tps` 等，对 reasoning 无帮助） |
| content 边界解析 | 实测 9 条 stop 记录均无 `<think>` 类边界标记；数学题以 `\boxed{}` 收尾、其余以 `Answer:` 行收尾（边界因数据集而异）。按“答案标记位置”反推 thinking 长度属估算，且答案段常含推理总结，边界主观，不进正式指标 |
| `enable_thinking` 开关差分 | SOP 已实测在 MLX 0.32.2 + 当前 Gemma 模板下不生效；且即使生效，“关 thinking 的另一次输出”是不同推理路径，差分无统计意义 |
| 换推理框架（llama.cpp/vLLM 跑 Gemma） | 若框架分离 thinking 并在 usage 报数（如 Splash 对 Qwen：`usage.reasoning_tokens=4173` 真实值、reasoning 文本不透出、content 仅最终答案），即可得真实值；代价是换服务栈、性能口径与 MLX 不可比 |
| 升级 mlx-lm | 值得跟踪上游 release note；当前 0.32.2 确认无此能力 |

事实佐证（Splash vs MLX 的机制差异）：Qwen3.8(Splash) GPQA 记录 `reasoning_tokens=4173`（真实计数）但 `reasoning_content=None`、`content` 仅 606 字符（答案部分）——Splash 在服务端分离 thinking 并只报计数；MLX 则完全不分离。**reasoning_tokens 是否可得，取决于框架是否在服务端分离/计数 thinking，与模型是否 thinking 无关。**

当前口径维持：Gemma/MLX 的 `reasoning_tokens` 隐藏（-1 哨兵不展示），输出规模用 `completion_tokens`（含 thinking）描述，GPQA 的 reasoning 长度问题用 `finish_reason=length` 触顶定性刻画。
