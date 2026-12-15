# -*- coding: utf-8 -*-
"""生成生视频 stress_sweep 的「相邻档位增量」统计（Markdown + SVG，纯 stdlib）。

口径参考 LLMBenchmark/docs/stress_sweep-四模型增量统计汇总.md：
  每个档位先求该档均值；增量 = 当前档位均值 − 上一档位均值。
本轮只算 20→40 / 40→60 / 60→80，**不含 0→20**：baseline_0 被内存换页污染（excess 513.5s），
不适合做参照（见 docs/Wan2.2-T2V-A14B_资源竞争评测报告_20261215.md §4）。

数据源（<root> = stress_sweep_t2v_<TS>/）：
  <dim>_<tier>/workload.jsonl          影响指标（e2e / 分段 / 逐步耗时），取成功记录
  <dim>_<tier>/monitor/metrics.jsonl   机器指标，取生成窗口（bench/runtime.json:started_at
                                       → +end_to_end_s）内采样
  <dim>_<tier>/stressor_status.jsonl   压测达成值，取该档全部记录均值
  <dim>_<tier>/bench/runtime.json      生成窗口起点

输出：
  --out-md            Markdown 汇总（图用相对路径引用同目录 SVG）
  --out-svg-impact    影响指标增量图（默认 <md 同目录>/<md 名>_影响指标增量图.svg）
  --out-svg-stress    压测达成增量图（默认 <md 同目录>/<md 名>_压测达成增量图.svg）
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DIMS = ("cpu", "gpu", "bandwidth")
TIERS = (20, 40, 60, 80)
RESOURCE_LABEL = {"cpu": "CPU", "gpu": "GPU", "bandwidth": "带宽"}
SECTION_TITLE = {"cpu": "CPU 资源竞争", "gpu": "GPU 资源竞争", "bandwidth": "带宽竞争"}
SERIES_COLOR = {"cpu": "#2563eb", "gpu": "#059669", "bandwidth": "#d97706"}
THEORETICAL_BW_GB_S = 273.0

# (展示名, 指标 key, 单位, 小数位)
IMPACT_ROWS: Tuple[Tuple[str, str, str, int], ...] = (
    ("端到端 e2e", "end_to_end_s", "s", 1),
    ("去噪单步均值 denoise_step_s", "denoise_step_s", "s", 2),
    ("去噪单步 p50", "denoise_step_p50_s", "s", 2),
    ("去噪单步 p95", "denoise_step_p95_s", "s", 2),
    ("首步 first_step_s", "first_step_s", "s", 2),
    ("文本编码 text_encode_s", "text_encode_s", "s", 2),
    ("VAE 解码 vae_decode_s", "vae_decode_s", "s", 2),
    ("视频秒/小时 video_sec_per_hour", "video_sec_per_hour", "s/h", 3),
)
MACHINE_ROWS: Tuple[Tuple[str, str, str, int], ...] = (
    ("整机 CPU used%", "cpu_used_pct", "%", 1),
    ("GPU HW active residency", "gpu_residency_pct", "%", 1),
    ("GPU 频率", "gpu_freq_mhz", "MHz", 0),
    ("GPU 功耗", "gpu_power_mw", "mW", 0),
    ("内存 used", "mem_used_gib", "GiB", 1),
    ("available 最低", "avail_min_gib", "GiB", 1),
    ("compressor 峰值", "comp_max_gib", "GiB", 1),
    ("swap 增量", "swap_delta_mib", "MiB", 0),
)
STRESS_ROWS: Dict[str, Tuple[Tuple[str, str, str, int], ...]] = {
    "cpu": (("stressor 达成 CPU%", "str_cpu_percent", "%", 1),),
    "gpu": (("stressor gpu_duty（门控常量）", "str_gpu_duty", "duty", 2),),
    "bandwidth": (("实测带宽", "str_bw_gb_s", "GB/s", 1),
                  ("带宽占比率(实测/273)", "str_bw_ratio_pct", "%", 1)),
}
# 影响指标增量图的面板（key, 标题, 单位, 小数位）
IMPACT_PANELS: Tuple[Tuple[str, str, str, int], ...] = (
    ("end_to_end_s", "端到端 e2e 增量", "s", 1),
    ("denoise_step_s", "去噪单步均值增量", "s", 2),
    ("denoise_step_p50_s", "去噪单步 p50 增量", "s", 2),
    ("first_step_s", "首步 first_step_s 增量", "s", 2),
    ("text_encode_s", "文本编码 text_encode_s 增量", "s", 2),
    ("video_sec_per_hour", "视频秒/小时增量", "s/h", 3),
)


# ---------------------------------------------------------------------------
# 读取与均值
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _mean(vals: Sequence[Any]) -> Optional[float]:
    vals = [float(v) for v in vals if _finite(v)]
    return sum(vals) / len(vals) if vals else None


def _video_sec_per_hour(row: Dict[str, Any]) -> Optional[float]:
    frames, fps, e2e = row.get("num_frames"), row.get("fps"), row.get("end_to_end_s")
    if not (_finite(frames) and _finite(fps) and _finite(e2e)):
        return None
    if float(fps) <= 0 or float(e2e) <= 0:
        return None
    return float(frames) / float(fps) / float(e2e) * 3600.0


def unit_metrics(unit_dir: Path) -> Dict[str, Any]:
    """单个档位单元的均值指标；字段缺失保持 None，不补 0。"""
    rows = [r for r in read_jsonl(unit_dir / "workload.jsonl") if not r.get("error")]
    m: Dict[str, Any] = {key: _mean([r.get(key) for r in rows])
                         for key in ("end_to_end_s", "denoise_step_s", "denoise_step_p50_s",
                                     "denoise_step_p95_s", "first_step_s", "text_encode_s",
                                     "vae_decode_s")}
    m["video_sec_per_hour"] = _mean([_video_sec_per_hour(r) for r in rows])

    # 机器指标：生成窗口内采样
    rt_path = unit_dir / "bench" / "runtime.json"
    mon = read_jsonl(unit_dir / "monitor" / "metrics.jsonl")
    if rt_path.exists() and mon:
        try:
            t0 = datetime.strptime(json.loads(rt_path.read_text(encoding="utf-8"))["started_at"],
                                   "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except (ValueError, KeyError, OSError):
            t0 = None
        e2e = m.get("end_to_end_s")
        if t0 is not None and _finite(e2e):
            mon = [r for r in mon if t0 <= float(r.get("wall_time", -1)) <= t0 + float(e2e)]
    cpu = [(r.get("cpu") or {}).get("used_percent") for r in mon]
    gpu = [(r.get("gpu") or {}) for r in mon]
    mem = [(r.get("memory") or {}) for r in mon]
    swap = [float((r.get("swap") or {}).get("used_mib")) for r in mon
            if _finite((r.get("swap") or {}).get("used_mib"))]
    avail = [float(x["available_gib_approx"]) for x in mem if _finite(x.get("available_gib_approx"))]
    comp = [float(x["compressor_stored_gib"]) for x in mem if _finite(x.get("compressor_stored_gib"))]
    m.update({
        "cpu_used_pct": _mean(cpu),
        "gpu_residency_pct": _mean([g.get("gpu_usage_percent") for g in gpu]),
        "gpu_freq_mhz": _mean([g.get("gpu_freq_mhz") for g in gpu]),
        "gpu_power_mw": _mean([g.get("gpu_power_mw") for g in gpu]),
        "mem_used_gib": _mean([x.get("used_gib_approx") for x in mem]),
        "avail_min_gib": min(avail) if avail else None,
        "comp_max_gib": max(comp) if comp else None,
        "swap_delta_mib": (swap[-1] - swap[0]) if len(swap) >= 2 else None,
        "n_ok": len(rows), "n_monitor": len(mon),
    })

    ach = [(r.get("achieved") or {}) for r in read_jsonl(unit_dir / "stressor_status.jsonl")]
    bw = _mean([a.get("mixed_total_effective_gbps") for a in ach])
    m.update({
        "str_cpu_percent": _mean([a.get("cpu_percent") for a in ach]),
        "str_gpu_duty": _mean([a.get("gpu_duty") for a in ach]),
        "str_bw_gb_s": bw,
        "str_bw_ratio_pct": (bw / THEORETICAL_BW_GB_S * 100.0) if _finite(bw) else None,
    })
    return m


def collect(root: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """{dim: {tier: metrics}}；只收 20/40/60/80，缺档位则该 tier 不存在。"""
    out: Dict[str, Dict[int, Dict[str, Any]]] = {d: {} for d in DIMS}
    for dim in DIMS:
        for tier in TIERS:
            d = root / f"{dim}_{tier}"
            if d.is_dir():
                out[dim][tier] = unit_metrics(d)
    return out


def compute_increments(data: Dict[str, Dict[int, Dict[str, Any]]], key: str,
                       tiers: Sequence[int] = TIERS) -> Dict[str, List[Optional[float]]]:
    """相邻档位增量（后一档 − 前一档）；任一端缺失则为 None，不补 0。"""
    inc: Dict[str, List[Optional[float]]] = {}
    for dim in DIMS:
        vals: List[Optional[float]] = []
        for a, b in zip(tiers, tiers[1:]):
            va = data.get(dim, {}).get(a, {}).get(key)
            vb = data.get(dim, {}).get(b, {}).get(key)
            vals.append(float(vb) - float(va) if (_finite(va) and _finite(vb)) else None)
        inc[dim] = vals
    return inc


# ---------------------------------------------------------------------------
# SVG（参考文档风格：分面板分组柱状图 + 数值标签）
# ---------------------------------------------------------------------------

def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _fmt_signed(v: Optional[float], nd: int) -> str:
    if v is None:
        return "—"
    sign = "+" if v >= 0 else "−"
    return f"{sign}{abs(v):.{nd}f}"


def _fmt_num(v: float, nd: int) -> str:
    return f"{v:.{nd}f}"


def _nice_ceil(v: float) -> float:
    if v <= 0:
        return 1.0
    exp = math.floor(math.log10(v))
    base = 10.0 ** exp
    for mult in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if v <= mult * base:
            return mult * base
    return 10.0 * base


def _panel(parts: List[str], x0: float, y0: float, w: float, h: float, title: str,
           unit: str, groups: Sequence[str], series: Sequence[Dict[str, Any]], nd: int) -> None:
    vals = [v for s in series for v in s["values"] if _finite(v)]
    ymax = _nice_ceil(max((abs(v) for v in vals), default=1.0) * 1.12)
    all_nonneg = all(v >= 0 for v in vals) if vals else True
    parts.append(f'<text x="{x0 + w / 2:.1f}" y="{y0 - 14:.1f}" text-anchor="middle" '
                 f'font-size="14" font-weight="600" fill="#1e3a8a">{_esc(title)}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#f8fafc" '
                 f'stroke="#e5e7eb" stroke-width="1"/>')
    if all_nonneg:           # 全为非负：零线在底部
        zero_y = y0 + h - 4
        scale = (h - 16) / ymax
        parts.append(f'<text x="{x0 - 8}" y="{y0 + 10}" text-anchor="end" font-size="10" '
                     f'fill="#64748b">{_esc(_fmt_num(ymax, nd))}{_esc(unit)}</text>')
    else:                    # 有负值：对称轴，零线居中
        zero_y = y0 + h / 2
        scale = (h / 2 - 8) / ymax
        parts.append(f'<text x="{x0 - 8}" y="{y0 + 10}" text-anchor="end" font-size="10" '
                     f'fill="#64748b">{_esc(_fmt_num(ymax, nd))}{_esc(unit)}</text>')
        parts.append(f'<text x="{x0 - 8}" y="{y0 + h}" text-anchor="end" font-size="10" '
                     f'fill="#64748b">−{_esc(_fmt_num(ymax, nd))}{_esc(unit)}</text>')
    parts.append(f'<line x1="{x0}" y1="{zero_y:.2f}" x2="{x0 + w}" y2="{zero_y:.2f}" '
                 f'stroke="#64748b" stroke-width="1"/>')
    gw = w / max(len(groups), 1)
    bw, gap = 14.0, 4.0
    cluster = len(series) * bw + (len(series) - 1) * gap
    labels: List[str] = []   # 数值标签最后统一画，避免被后画的柱子盖住
    for gi, g in enumerate(groups):
        cx = x0 + (gi + 0.5) * gw
        start = cx - cluster / 2
        placed: List[Tuple[float, float, float]] = []   # (x, y, 半宽)：同组内做碰撞避让
        for si, s in enumerate(series):
            v = s["values"][gi]
            if not _finite(v):
                continue
            bx = start + si * (bw + gap)
            bh = max(abs(v) * scale, 0.5)
            by = zero_y - bh if v >= 0 else zero_y
            parts.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw}" height="{bh:.2f}" '
                         f'rx="2" fill="{s["color"]}"/>')
            # 14px 柱距下数值标签会互相压住：与同组已放置的标签碰撞时逐级外移 10px
            txt = _fmt_signed(v, nd)
            lx = bx + bw / 2
            half_w = 2.4 * len(txt)
            ly = by - 4 if v >= 0 else by + bh + 10
            step = -10 if v >= 0 else 10
            while any(abs(lx - px) < half_w + phw and abs(ly - py) < 9 for px, py, phw in placed):
                ly += step
            placed.append((lx, ly, half_w))
            labels.append(f'<text x="{lx:.2f}" y="{ly:.2f}" text-anchor="middle" '
                          f'font-size="8.5" fill="#334155">{_esc(txt)}</text>')
        parts.append(f'<text x="{cx:.2f}" y="{y0 + h + 16:.2f}" text-anchor="middle" '
                     f'font-size="10.5" fill="#334155">{_esc(g)}</text>')
    parts.extend(labels)
    parts.append(f'<text x="{x0 + w}" y="{y0 + 12}" text-anchor="end" font-size="10" '
                 f'fill="#64748b">单位：{_esc(unit or "—")}</text>')


def write_svg(path: Path, title: str, panels: Sequence[Dict[str, Any]], legend: Sequence[Dict[str, str]],
              cols: int = 3, panel_w: int = 400, panel_h: int = 236) -> None:
    """panels: [{title, unit, groups, series:[{name,color,values}], nd}]"""
    rows = math.ceil(len(panels) / cols) if panels else 1
    left, top, col_gap, row_gap = 90, 96, 100, 62
    width = left * 2 + cols * panel_w + (cols - 1) * col_gap
    height = top + rows * (panel_h + row_gap) + 16
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="PingFang SC, Arial, sans-serif">',
             f'<rect width="100%" height="100%" fill="#ffffff"/>',
             f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="22" '
             f'font-weight="700" fill="#0f172a">{_esc(title)}</text>']
    if legend:
        total = sum(34 + max(40, len(x["name"]) * 13) for x in legend)
        lx = max(20.0, (width - total) / 2)
        for item in legend:
            parts.append(f'<rect x="{lx:.0f}" y="40" width="14" height="14" rx="2" fill="{item["color"]}"/>')
            parts.append(f'<text x="{lx + 20:.0f}" y="52" font-size="12" fill="#1f2937">{_esc(item["name"])}</text>')
            lx += 34 + max(40, len(item["name"]) * 13)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        x0 = left + c * (panel_w + col_gap)
        y0 = top + r * (panel_h + row_gap)
        _panel(parts, x0, y0, panel_w, panel_h, p["title"], p.get("unit", ""),
               p["groups"], p["series"], int(p.get("nd", 1)))
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _cell(v: Optional[float], nd: int) -> str:
    return "—" if not _finite(v) else f"{float(v):.{nd}f}"


def _inc_cell(v: Optional[float], nd: int) -> str:
    return _fmt_signed(v, nd)


def build_markdown(root: Path, data: Dict[str, Dict[int, Dict[str, Any]]],
                   svg_impact: Path, svg_stress: Path, groups: Sequence[str],
                   out_md: Optional[Path] = None) -> str:
    L: List[str] = []
    A = L.append
    A(f"# Wan2.2-T2V-A14B stress_sweep 增量统计（{root.name.replace('stress_sweep_t2v_', '')}）\n")
    A(f"> 生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）\n")
    A(f"> 数据源：`{root}`\n")
    A("> 口径（参考 LLMBenchmark/docs/stress_sweep-四模型增量统计汇总.md）：每个档位先求该档均值；"
      "增量 = 当前档位均值 − 上一档位均值。**本轮只算 20→40 / 40→60 / 60→80，不含 0→20**——"
      "`baseline_0` 被内存换页污染（excess 513.5s），不适合做参照。\n")
    A("> 影响指标取 `workload.jsonl` 成功记录；机器指标取生成窗口（`bench/runtime.json:started_at` → "
      "`+end_to_end_s`）内 `monitor/metrics.jsonl` 均值（available / compressor 取极值，swap 取窗口内增量）；"
      "压测达成取该档 `stressor_status.jsonl` 全部记录均值。缺失字段显示 `—`，不补 0。\n")

    A("## 影响指标增量图\n")
    A(f"![影响指标增量图]({svg_impact.name})\n")
    A("## 压测达成增量图\n")
    A(f"![压测达成增量图]({svg_stress.name})\n")

    A("## 增量汇总表（后一档 − 前一档）\n")
    for name, key, unit, nd in IMPACT_ROWS:
        inc = compute_increments(data, key)
        A(f"### {name} 增量（{unit}）\n")
        A("| 维度 | " + " | ".join(groups) + " |")
        A("|---|" + "---:|" * len(groups))
        for dim in DIMS:
            A(f"| {RESOURCE_LABEL[dim]} | " + " | ".join(_inc_cell(v, nd) for v in inc[dim]) + " |")
        A("")

    for dim in DIMS:
        A(f"## {SECTION_TITLE[dim]}\n")
        rows = list(IMPACT_ROWS) + list(MACHINE_ROWS) + list(STRESS_ROWS[dim])
        A("### 各档位均值\n")
        A("| 指标 | " + " | ".join(str(t) for t in TIERS) + " | 单位 |")
        A("|---|" + "---:|" * len(TIERS) + "---|")
        for name, key, unit, nd in rows:
            A(f"| {name} | " + " | ".join(_cell(data.get(dim, {}).get(t, {}).get(key), nd)
                                          for t in TIERS) + f" | {unit or '—'} |")
        A("")
        A("### 相邻档位增量（后一档 − 前一档）\n")
        A("| 指标 | " + " | ".join(groups) + " | 单位 |")
        A("|---|" + "---:|" * len(groups) + "---|")
        for name, key, unit, nd in rows:
            inc = compute_increments(data, key)[dim]
            A(f"| {name} | " + " | ".join(_inc_cell(v, nd) for v in inc) + f" | {unit or '—'} |")
        A("")

    A("## 复现\n")
    md_path = out_md if out_md is not None else Path("docs/<本文件名>.md")
    A("```bash")
    A("python3 tools/write_t2v_increment_report.py \\")
    A(f"  --root {root} \\")
    A(f"  --out-md \"{md_path}\"")
    A("```\n")
    A("> 两张 SVG 是生成物：`docs/*.svg` 被 `.gitignore` 忽略、未入库，用上面的命令会在同目录重新生成。\n")

    A("## 备注\n")
    A("- `bandwidth_60` / `bandwidth_80` 的端到端与单步均值含换页停顿（excess 120.1s / 61.7s），"
      "对应增量会被抬高；`去噪单步 p50` 对此不敏感，可对照看。")
    A("- GPU 档的 `stressor gpu_duty` 是门控常量（每档 +0.20），不是实测 GPU 算力占用；"
      "Apple Silicon 没有 ALU 占用率计数器，压测实际占走多少算力本轮无法验证。")
    A("- 带宽档实测只到目标的 50–64%（占 273 GB/s 理论值的 9.9% / 22.4% / 33.7% / 51.1%），"
      "档位标签高估了实际带宽压力。")
    A("- `swap 增量` 是生成窗口内 `swap used` 的末值 − 首值，不是整档的 sysmem 差分。")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="生视频 stress_sweep 相邻档位增量统计（Markdown + SVG）")
    ap.add_argument("--root", required=True, help="stress_sweep_t2v_<TS> 根目录")
    ap.add_argument("--out-md", required=True, help="输出 Markdown 路径")
    ap.add_argument("--out-svg-impact", default=None, help="影响指标增量图 SVG（默认同目录派生）")
    ap.add_argument("--out-svg-stress", default=None, help="压测达成增量图 SVG（默认同目录派生）")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"root not found: {root}", file=sys.stderr)
        return 1
    data = collect(root)
    missing = [f"{d}_{t}" for d in DIMS for t in TIERS if t not in data[d]]
    if missing:
        print(f"[warn] 缺档位单元：{', '.join(missing)}（对应均值/增量显示 —）", file=sys.stderr)

    out_md = Path(args.out_md)
    svg_impact = Path(args.out_svg_impact) if args.out_svg_impact else \
        out_md.with_name(f"{out_md.stem}_影响指标增量图.svg")
    svg_stress = Path(args.out_svg_stress) if args.out_svg_stress else \
        out_md.with_name(f"{out_md.stem}_压测达成增量图.svg")
    groups = [f"{a}→{b}" for a, b in zip(TIERS, TIERS[1:])]
    legend = [{"name": RESOURCE_LABEL[d], "color": SERIES_COLOR[d]} for d in DIMS]

    impact_panels = []
    for key, title, unit, nd in IMPACT_PANELS:
        inc = compute_increments(data, key)
        impact_panels.append({
            "title": title, "unit": unit, "nd": nd, "groups": groups,
            "series": [{"name": RESOURCE_LABEL[d], "color": SERIES_COLOR[d], "values": inc[d]}
                       for d in DIMS],
        })
    write_svg(svg_impact, "Wan2.2-T2V-A14B 影响指标相邻档位增量（20→80）", impact_panels, legend)

    stress_panels = []
    for dim, key, title, unit, nd in (
            ("cpu", "str_cpu_percent", "CPU：stressor 达成 CPU% 增量", "%", 1),
            ("gpu", "str_gpu_duty", "GPU：stressor gpu_duty 增量（门控常量）", "duty", 2),
            ("bandwidth", "str_bw_ratio_pct", "带宽：占比率(实测/273) 增量", "%", 1)):
        inc = compute_increments(data, key)[dim]
        stress_panels.append({
            "title": title, "unit": unit, "nd": nd, "groups": groups,
            "series": [{"name": RESOURCE_LABEL[dim], "color": SERIES_COLOR[dim], "values": inc}],
        })
    write_svg(svg_stress, "Wan2.2-T2V-A14B 压测达成相邻档位增量（20→80）", stress_panels, [])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(build_markdown(root, data, svg_impact, svg_stress, groups, out_md),
                      encoding="utf-8")
    print(f"[done] md={out_md} svg_impact={svg_impact} svg_stress={svg_stress}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
