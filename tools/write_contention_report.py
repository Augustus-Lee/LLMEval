# -*- coding: utf-8 -*-
"""Generate a four-resource contention report with per-metric chart panels.

Metrics plotted (one figure per metric):
  prefill_tokens (sum), decode_tokens (sum), prefill_tps (mean),
  decode_tps (mean), server_wall_s (mean), client_e2e_s (mean).

Data sources:
  CPU/GPU/BW: <root>/contention_qwen38_20261127_105102/{resource}_{tier}/bench/stage_1_requests.jsonl
  Memory    : <root>/contention_memory_rerun_20261127_150804/memory_{tier}/bench/stage_1_requests.jsonl
"""
from __future__ import annotations

import argparse
import json
import base64
import html
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESOURCES = ["cpu", "gpu", "bandwidth", "memory"]
RESOURCE_LABEL = {
    "cpu": "CPU target used %",
    "gpu": "GPU stressor duty %",
    "bandwidth": "Bandwidth target % of 273 GB/s",
    "memory": "Machine memory used %",
}
METRIC_SPECS = {
    "prefill_tokens": {
        "kind": "sum",
        "request_key": "prefill_tokens",
        "title": "prefill_tokens (sum per tier)",
        "ylabel": "prefill_tokens",
    },
    "decode_tokens": {
        "kind": "sum",
        "request_key": "completion_tokens",
        "title": "decode_tokens (sum per tier)",
        "ylabel": "decode_tokens",
    },
    "prefill_tps": {
        "kind": "mean",
        "request_key": "prefill_tok_per_s",
        "title": "prefill_tps (mean per-tier)",
        "ylabel": "prefill_tps (tok/s)",
    },
    "decode_tps": {
        "kind": "mean",
        "request_key": "decode_tok_per_s",
        "title": "decode_tps (mean per-tier)",
        "ylabel": "decode_tps (tok/s)",
    },
    "server_wall_s": {
        "kind": "mean",
        "request_key": "server_wall_s",
        "title": "server_wall_s (mean per-tier)",
        "ylabel": "server_wall_s (s)",
    },
    "client_e2e_s": {
        "kind": "mean",
        "request_key": "e2e_s",
        "title": "client_e2e_s (mean per-tier)",
        "ylabel": "client_e2e_s (s)",
    },
}


def _valid_float(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def collect_unit(unit_dir: Path) -> Optional[Dict]:
    req_path = unit_dir / "bench" / "stage_1_requests.jsonl"
    if not req_path.exists():
        return None
    rows = []
    with req_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    ok = [r for r in rows if r.get("success") and (r.get("completion_tokens") is not None or r.get("prefill_tokens") is not None)]
    if not ok:
        return None
    out: Dict = {}
    for key, spec in METRIC_SPECS.items():
        vals = []
        for r in ok:
            v = r.get(spec["request_key"])
            if _valid_float(v):
                vals.append(float(v))
        if spec["kind"] == "sum":
            out[key] = float(sum(vals)) if vals else None
        else:
            out[key] = float(sum(vals) / len(vals)) if vals else None
    out["n_requests"] = len(ok)
    return out


def _read_root_summary(root: Path) -> Dict[tuple, Dict]:
    out = {}
    p = root / "summary.json"
    if not p.exists():
        return out
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out
    for r in rows:
        key = (r.get("resource"), float(r.get("tier")))
        out[key] = r
    return out


def _mean_from_vector(unit_summary: Optional[Dict], key: str) -> Optional[float]:
    if not unit_summary:
        return None
    v = ((unit_summary.get("achieved_vector") or {}).get(key) or {}).get("mean")
    return float(v) if _valid_float(v) else None


def discover(root_main: Path, root_memory: Optional[Path]) -> List[Dict]:
    units = []
    pairs = []
    if root_main.exists():
        pairs.append((root_main, RESOURCES[:3]))
    if root_memory is not None and root_memory.exists():
        pairs.append((root_memory, ["memory"]))
    for root, allowed in pairs:
        root_summary = _read_root_summary(root)
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            name = child.name
            parts = name.split("_")
            if len(parts) < 2 or parts[0] not in allowed:
                continue
            resource = parts[0]
            try:
                tier = float(parts[1])
            except ValueError:
                continue
            data = collect_unit(child)
            if data is None:
                continue
            data["resource"] = resource
            data["tier"] = tier
            unit_summary = root_summary.get((resource, tier))
            data["machine_mem_percent"] = _mean_from_vector(unit_summary, "mem_used_percent")
            data["machine_cpu_percent"] = _mean_from_vector(unit_summary, "cpu_percent")
            data["machine_gpu_percent"] = _mean_from_vector(unit_summary, "gpu_usage_percent")
            units.append(data)
    return units


def plot_metric(metric: str, units: List[Dict], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()
    spec = METRIC_SPECS[metric]
    for ax, resource in zip(axes, RESOURCES):
        rows = sorted([r for r in units if r["resource"] == resource], key=lambda r: r["tier"])
        if resource == "memory":
            x = [r.get("machine_mem_percent") for r in rows]
        else:
            x = [r["tier"] for r in rows]
        y = [r[metric] for r in rows]
        valid = [(xx, yy) for xx, yy in zip(x, y) if yy is not None]
        if valid:
            vx, vy = zip(*valid)
            ax.plot(vx, vy, marker="o", linewidth=1.6, color="#1f77b4")
        else:
            ax.text(0.5, 0.5, "no data (all null)", ha="center", va="center",
                    transform=ax.transAxes, color="0.5")
        ax.set_title(resource)
        ax.set_xlabel(RESOURCE_LABEL[resource])
        ax.set_ylabel(spec["ylabel"])
        ax.grid(True, linestyle="--", alpha=0.4)
    fig.suptitle(spec["title"])
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def write_report(units: List[Dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    units_sorted = sorted(units, key=lambda r: (RESOURCES.index(r["resource"]), r["tier"]))
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(units_sorted, f, ensure_ascii=False, indent=2)
    lines = [
        "# 资源竞争 vs 大模型指标报告（基于现有四维竞争结果）",
        "",
        "> 注意：正式的 `run_contention_300.sh`（20/40/60/80%）尚未运行；本报告基于当前已完成的数据：",
        "> CPU/GPU/带宽 = `contention_qwen38_20261127_105102`；内存 = `contention_memory_rerun_20261127_150804`。",
        "",
    ]
    lines.append("| metric | figure |")
    lines.append("|---|---|")
    for metric in METRIC_SPECS:
        lines.append(f"| `{metric}` | `{metric}.png` |")
    lines.append("")
    for resource in RESOURCES:
        lines.append(f"## {resource}")
        lines.append("")
        lines.append("| tier | " + " | ".join(METRIC_SPECS) + " | n_requests |")
        lines.append("|---:" + "|---:" * (len(METRIC_SPECS) + 1))
        for r in [r for r in units_sorted if r["resource"] == resource]:
            parts = []
            for metric in METRIC_SPECS:
                v = r.get(metric)
                parts.append("N/A" if v is None else f"{v:.4f}")
            parts.append(str(r.get("n_requests")))
            lines.append(f"| {r['tier']:g} | " + " | ".join(parts) + " |")
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _b64_image(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def write_html(units: List[Dict], out_dir: Path) -> None:
    units_sorted = sorted(units, key=lambda r: (RESOURCES.index(r["resource"]), r["tier"]))
    metric_sections = []
    for metric, spec in METRIC_SPECS.items():
        img_path = out_dir / f"{metric}.png"
        data_uri = _b64_image(img_path) if img_path.exists() else ""
        metric_sections.append(f"""
<section class="card">
  <h2>{html.escape(spec["title"])}</h2>
  <img class="chart" src="{data_uri}" alt="{html.escape(spec['title'])}" />
</section>""")

    resource_tables = []
    for resource in RESOURCES:
        rows = [r for r in units_sorted if r["resource"] == resource]
        body = []
        for r in rows:
            tier = r["tier"]
            if resource == "memory":
                tier_label = f"{tier:g} GiB"
            else:
                tier_label = f"{tier:g}%"
            cells = [f"<td>{tier_label}</td>"]
            if resource == "memory" and r.get("machine_mem_percent") is not None:
                cells.append(f"<td>{r['machine_mem_percent']:.2f}%</td>")
            for metric in METRIC_SPECS:
                v = r.get(metric)
                cells.append("<td>N/A</td>" if v is None else f"<td>{v:.4f}</td>")
            cells.append(f"<td>{r.get('n_requests', '')}</td>")
            body.append("<tr>" + "".join(cells) + "</tr>")
        header_cells = ["tier"]
        if resource == "memory":
            header_cells.append("machine memory used %")
        header_cells += list(METRIC_SPECS)
        header_cells.append("n_requests")
        resource_tables.append(f"""
<section class="card">
  <h2>{resource}</h2>
  <table>
    <thead><tr>{''.join(f'<th>{html.escape(h)}</th>' for h in header_cells)}</tr></thead>
    <tbody>{''.join(body)}</tbody>
  </table>
</section>""")

    css = """
:root { --bg:#f5f7fb; --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb; --blue:#2563eb; --card:#fff; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }
.wrap { max-width:1180px; margin:0 auto; padding:32px 20px 80px; }
header { background:linear-gradient(135deg,#0f172a,#1e3a8a); color:#fff; border-radius:16px; padding:28px 32px; }
header h1 { margin:0 0 8px; font-size:26px; }
header p { margin:3px 0; color:#cbd5e1; }
.badge { display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); padding:2px 10px; border-radius:999px; margin-right:6px; font-size:12px; }
section { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px 22px; margin:16px 0; }
h2 { font-size:20px; margin:0 0 12px; }
img.chart { width:100%; height:auto; border:1px solid var(--line); border-radius:10px; }
table { border-collapse:collapse; width:100%; font-size:13px; margin:10px 0; }
th,td { border:1px solid var(--line); padding:8px 9px; text-align:left; vertical-align:top; }
th { background:#f8fafc; color:#334155; font-weight:600; }
.muted { color:var(--muted); font-size:12px; }
.footer { color:var(--muted); font-size:12px; margin-top:30px; border-top:1px solid var(--line); padding-top:14px; }
code { background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }
"""
    body = f"""
<div class="wrap">
<header>
  <h1>资源竞争 vs 大模型指标总报告</h1>
  <p>CPU / GPU / 带宽 / 内存四维竞争对照</p>
  <p><span class="badge">Qwen3.8-27B</span><span class="badge">M5 Pro / 64GB</span><span class="badge">concurrency=1</span></p>
</header>
<section class="card">
  <h2>数据与口径</h2>
  <p class="muted">CPU/GPU/带宽来自 <code>contention_qwen38_20261127_105102</code>；内存来自 <code>contention_memory_rerun_20261127_150804</code>。</p>
  <p class="muted">内存面板 X 轴使用机器整体内存已用百分比（<code>achieved_vector.mem_used_percent.mean</code>）；CPU/GPU/带宽面板 X 轴使用脚本目标档位百分比。</p>
  <p class="muted">正式 <code>run_contention_300.sh</code>（20/40/60/80%）尚未运行；本报告基于当前已完成数据。</p>
  <p class="muted">指标口径：prefill_tokens/decode_tokens 为该档求和；prefill_tps/decode_tps/server_wall_s/client_e2e_s 为该档均值。</p>
</section>
{''.join(metric_sections)}
{''.join(resource_tables)}
<div class="footer">
  生成时间：2026-11-28（Asia/Shanghai）｜数据源：<code>contention_qwen38_20261127_105102</code>、<code>contention_memory_rerun_20261127_150804</code>
</div>
</div>
"""
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>资源竞争 vs 大模型指标总报告</title>
<style>{css}</style>
</head>
<body>{body}</body>
</html>"""
    (out_dir / "report.html").write_text(html_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-main", required=True)
    parser.add_argument("--root-memory-rerun", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rm = Path(args.root_memory_rerun) if args.root_memory_rerun else None
    units = discover(Path(args.root_main), rm)
    if not units:
        print("No contention units found", file=sys.stderr)
        return 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in METRIC_SPECS:
        plot_metric(metric, units, out_dir / f"{metric}.png")
    write_report(units, out_dir)
    write_html(units, out_dir)
    print(f"[done] units={len(units)} out={out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
