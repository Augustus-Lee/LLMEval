# -*- coding: utf-8 -*-
"""生成生图 stress_sweep 的「相邻档位增量」统计（Markdown / HTML + SVG，纯 stdlib）。

参考生视频增量脚本 write_t2v_increment_report.py，聚合 / 增量 / SVG / 表格机制全部复用，
口径差异：
  - **不计算 text_encode_s**（量级小，且与 first_step_s 的计时分界存在漂移，单独解读易得出
    错误趋势，详见全量报告）；影响指标行 = e2e / 去噪单步均值 / p50 / p95 / 首步 / VAE 解码 /
    张/小时 / MP/小时。
  - 档位序列 0（基线）→ 20 → 40 → 60 → 80，增量含 0→20（baseline 是否可作参照由数据判定）。
  - 生图没有 bench/runtime.json：机器指标窗口用 run_summary 加载起点 / 逐条 epoch 还原；
    「压测器窗口 effUtil」的首请求时刻用预热首条 started_at_epoch（与 t2v runtime.json 同口径：
    预热/生成之前），无预热时回退首条成功记录。

数据源（<root> = stress_sweep_t2i_<TS>/）：
  <dim>_<tier>/workload.jsonl          影响指标，取成功记录
  <dim>_<tier>/monitor/metrics.jsonl   机器指标，取生成窗口内采样
  <dim>_<tier>/stressor_status.jsonl   压测达成值，取该档全部记录均值
  <dim>_<tier>/bench/run_summary.json  加载起点（窗口回退）

输出与 --exclude / --powermetrics-file 等参数同生视频脚本。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from tools import write_t2v_increment_report as base
except ImportError:  # 直接以脚本方式运行（sys.path[0] = tools/）
    import write_t2v_increment_report as base

# 影响指标行 / 图面板：在生图通用行基础上去掉 text_encode_s
ROWS: Tuple[Tuple[str, str, str, int], ...] = tuple(
    r for r in base.T2I_IMPACT_ROWS if r[1] != "text_encode_s")
PANELS: Tuple[Tuple[str, str, str, int], ...] = tuple(
    p for p in base.T2I_IMPACT_PANELS if p[0] != "text_encode_s")


def _model_label_from_data(root: Path) -> str:
    """从首条成功记录的 quantization 派生模型标签（如 Qwen-Image-4bit）。"""
    names = ["baseline_0"] + [f"{d}_{t}" for d in base.DIMS for t in base.TIERS]
    for name in names:
        for r in base.read_jsonl(root / name / "workload.jsonl"):
            if r.get("error"):
                continue
            q = r.get("quantization")
            return f"Qwen-Image-{q}" if q else "Qwen-Image"
    return "Qwen-Image"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="生图 stress_sweep 相邻档位增量统计（Markdown / HTML + SVG；不计算 text_encode_s）")
    ap.add_argument("--root", required=True, help="stress_sweep_t2i_<TS> 根目录")
    ap.add_argument("--out-md", default=None, help="输出 Markdown 路径（可选）")
    ap.add_argument("--out-html", default=None, help="输出 HTML 路径（可选；增量图内联）")
    ap.add_argument("--exclude", action="append", default=[], metavar="UNIT",
                    help="排除的档位单元目录名（可重复或逗号分隔）")
    ap.add_argument("--powermetrics-file", default=None,
                    help="powermetrics 文本；给出后计算「压测器窗口 effUtil」（启动 → 首请求 窗口）")
    ap.add_argument("--out-svg-machine", default=None, help="重要指标增量图 SVG（默认同目录派生）")
    ap.add_argument("--out-svg-impact", default=None, help="影响指标增量图 SVG（默认同目录派生）")
    ap.add_argument("--model-label", default=None,
                    help="标题用模型标签（默认从 workload quantization 派生，如 Qwen-Image-4bit）")
    args = ap.parse_args(argv)

    if not args.out_md and not args.out_html:
        print("[abort] 必须至少提供 --out-md 或 --out-html", file=sys.stderr)
        return 1

    root = Path(args.root)
    if not root.is_dir():
        print(f"root not found: {root}", file=sys.stderr)
        return 1
    if base.detect_task(root) != "t2i":
        print("[abort] 未检测到生图（t2i）workload 记录；本脚本仅用于生图 sweep", file=sys.stderr)
        return 1

    excluded = sorted({x.strip() for item in (args.exclude or [])
                       for x in str(item).split(",") if x.strip()})
    unknown = [n for n in excluded if not (root / n).is_dir()]
    if unknown:
        print(f"[abort] --exclude 指定的单元在 {root} 下不存在：{', '.join(unknown)}", file=sys.stderr)
        return 1

    label = args.model_label or _model_label_from_data(root)
    data = base.collect(root, excluded)
    missing = [f"{d}_{t}" for d in base.DIMS for t in base.TIERS
               if t not in data[d] and f"{d}_{t}" not in excluded]
    if missing:
        print(f"[warn] 缺档位单元：{', '.join(missing)}（对应均值/增量显示 —）", file=sys.stderr)
    if excluded:
        print(f"[exclude] 跳过 {', '.join(excluded)}")
    if base.BASELINE_TIER not in data["cpu"]:
        print("[warn] 无 baseline_0：0 档与 0→20 显示 —", file=sys.stderr)

    pm_info = base.attach_gpu_effutil(root, data,
                                      Path(args.powermetrics_file) if args.powermetrics_file else None)
    if args.powermetrics_file and pm_info is None:
        print("[warn] powermetrics 解析失败或无采样：压测器窗口 effUtil 显示 —", file=sys.stderr)

    out_md = Path(args.out_md) if args.out_md else None
    out_html = Path(args.out_html) if args.out_html else None
    out_base = out_md or out_html
    svg_machine = Path(args.out_svg_machine) if args.out_svg_machine else \
        out_base.with_name(f"{out_base.stem}_重要指标增量图.svg")
    svg_impact = Path(args.out_svg_impact) if args.out_svg_impact else \
        out_base.with_name(f"{out_base.stem}_影响指标增量图.svg")

    groups = base._groups_of(base.ALL_TIERS)
    legend = [{"name": base.RESOURCE_LABEL[d], "color": base.SERIES_COLOR[d]} for d in base.DIMS]

    # 重要指标面板：无 powermetrics 时 GPU effUtil 无数据源，跳过该面板（不画空图）；
    # GPU 面板标题写明口径：启动→首请求 窗口、逐采样 Σ(f_i×r_i)/f_max（f_max 取本轮实测最高频点）
    important_panels = []
    for dim, key, title, unit, nd in base.IMPORTANT_PANELS:
        if key == "str_gpu_effutil_pct":
            if pm_info is None:
                continue
            title = (f"GPU：压测器窗口 effUtil Σ(f_i×r_i)/{pm_info['f_max']:g} 增量"
                     "（启动→首请求）")
        inc = base.compute_increments(data, key)[dim]
        important_panels.append({
            "title": title, "unit": unit, "nd": nd, "groups": groups,
            "series": [{"name": base.RESOURCE_LABEL[dim], "color": base.SERIES_COLOR[dim],
                        "values": inc}],
        })
    impact_panel_objs = []
    for key, title, unit, nd in PANELS:
        inc = base.compute_increments(data, key)
        impact_panel_objs.append({
            "title": title, "unit": unit, "nd": nd, "groups": groups,
            "series": [{"name": base.RESOURCE_LABEL[d], "color": base.SERIES_COLOR[d],
                        "values": inc[d]} for d in base.DIMS],
        })
    svg_machine_str = base.render_svg(f"{label} 重要指标相邻档位增量（0→80）", important_panels, [])
    svg_impact_str = base.render_svg(f"{label} 影响指标相邻档位增量（0→80）", impact_panel_objs, legend)

    for path, text, explicit in ((svg_machine, svg_machine_str, args.out_svg_machine),
                                 (svg_impact, svg_impact_str, args.out_svg_impact)):
        if out_md is not None or explicit:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(base.build_markdown(root, data, svg_impact, groups, out_md,
                                              excluded, svg_machine, pm_info, task="t2i",
                                              rows_spec=ROWS, model_label=label),
                          encoding="utf-8")
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(base.build_html(root, data, svg_impact_str, groups,
                                            out_html, excluded, svg_machine_str, pm_info,
                                            task="t2i", rows_spec=ROWS, model_label=label),
                            encoding="utf-8")
    print(f"[done] md={out_md} html={out_html} svg_machine={svg_machine} svg_impact={svg_impact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
