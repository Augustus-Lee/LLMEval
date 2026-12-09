# -*- coding: utf-8 -*-
"""生成生图/生视频资源竞争评测 HTML 报告（纯 stdlib，无 matplotlib 依赖）。

数据源：stress_sweep_t2i.sh / stress_sweep_t2v.sh 产出的 sweep 根目录，
每个档位单元 ``<dim>_<tier>/`` 下：
  - ``workload.jsonl``  逐条生成记录（end_to_end_s / 加载耗时 / error）
  - ``monitor/``        机器监控（CPU / 内存 / GPU 均值）
  - ``stressor_status.jsonl``  stressor 达成值
  - 上级 ``run.log``    起止时间

指标口径（与文本 write_sweep_report.py 对齐）：
  - 端到端 e2e 为该档全部成功记录的 end_to_end_s 均值；
  - 加载耗时字段：生图 ``model_load_s``、生视频 ``load_s``（两 harness 命名不同，统一读取）；
  - 分段计时（text_encode / denoise step / vae / 专家切换）首版 null，无值字段隐藏，不补 0。
"""
from __future__ import annotations

import argparse
import html
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 允许按 SOP 直接 `python3 tools/write_t2i_t2v_report.py` 调用（无需 PYTHONPATH）
import os as _os  # noqa: E402

_sys_path_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _sys_path_root not in sys.path:
    sys.path.insert(0, _sys_path_root)

# 复用文本报告的折线图 / 读取 / CSS（避免重复实现 SVG + tooltip）
from tools.write_sweep_report import (  # noqa: E402
    CSS,
    TOOLTIP_JS,
    line_chart_svg,
    read_jsonl,
)

RESOURCE_LABEL = {"cpu": "CPU", "gpu": "GPU", "bandwidth": "带宽", "baseline": "基线"}
SERIES_COLOR = {"cpu": "#2563eb", "gpu": "#059669", "bandwidth": "#d97706", "baseline": "#6b7280"}
ORDER = {"baseline": 0, "cpu": 1, "gpu": 2, "bandwidth": 3}


# ---------------------------------------------------------------------------
# 数值 / 读取辅助
# ---------------------------------------------------------------------------

def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _mean(vals: List[float]) -> Optional[float]:
    vals = [float(v) for v in vals if _finite(v)]
    return sum(vals) / len(vals) if vals else None


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _f(v: Optional[float], nd: int = 2) -> str:
    return "N/A" if v is None else f"{v:.{nd}f}"


def _load_s(row: Dict[str, Any]) -> Any:
    # 生图 harness 用 model_load_s，生视频 harness 用 load_s
    return row.get("model_load_s", row.get("load_s"))


def _is_ok(row: Dict[str, Any]) -> bool:
    return not row.get("error")


# ---------------------------------------------------------------------------
# 档位单元收集
# ---------------------------------------------------------------------------

def _monitor_means(mdir: Path) -> Dict[str, Optional[float]]:
    rows = read_jsonl(mdir / "metrics.jsonl")
    cpu, mem_gib, mem_pct, gpu_usage = [], [], [], []
    for r in rows:
        c = r.get("cpu") or {}
        m = r.get("memory") or {}
        g = r.get("gpu") or {}
        if _finite(c.get("used_percent")):
            cpu.append(float(c["used_percent"]))
        if _finite(m.get("used_gib_approx")):
            mem_gib.append(float(m["used_gib_approx"]))
            if _finite(m.get("total_gib")) and float(m["total_gib"]) > 0:
                mem_pct.append(float(m["used_gib_approx"]) / float(m["total_gib"]) * 100.0)
        if _finite(g.get("gpu_usage_percent")):
            gpu_usage.append(float(g["gpu_usage_percent"]))
    return {
        "cpu_used_pct": _mean(cpu),
        "mem_used_gib": _mean(mem_gib),
        "mem_used_pct": _mean(mem_pct),
        "gpu_usage_pct": _mean(gpu_usage),
    }


def _stressor_means(unit_dir: Path) -> Dict[str, Optional[float]]:
    rows = read_jsonl(unit_dir / "stressor_status.jsonl")
    cpu, gpu_duty, bw = [], [], []
    for r in rows:
        a = r.get("achieved") or {}
        if _finite(a.get("cpu_percent")):
            cpu.append(float(a["cpu_percent"]))
        if _finite(a.get("gpu_duty")):
            gpu_duty.append(float(a["gpu_duty"]))
        if _finite(a.get("measured_gb_s")):
            bw.append(float(a["measured_gb_s"]))
    return {"cpu_percent": _mean(cpu), "gpu_duty": _mean(gpu_duty), "bw_measured_gb_s": _mean(bw)}


def collect_unit(unit_dir: Path, meta: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    name = unit_dir.name
    parts = name.split("_")
    if len(parts) < 2 or parts[0] not in ORDER:
        return None
    resource = parts[0]
    try:
        tier = float(parts[1])
    except ValueError:
        return None

    rows = read_jsonl(unit_dir / "workload.jsonl")
    ok = [r for r in rows if _is_ok(r)]
    fail = [r for r in rows if not _is_ok(r)]
    e2e = _mean([r.get("end_to_end_s") for r in ok])
    load = _mean([_load_s(r) for r in ok])
    m = meta.get(name, {})
    return {
        "name": name,
        "resource": resource,
        "tier": tier,
        "task": rows[0].get("task") if rows else None,
        "start": m.get("start"),
        "end": m.get("end"),
        "n_workload": len(rows),
        "n_ok": len(ok),
        "n_fail": len(fail),
        "e2e": e2e,
        "load": load,
        "items_per_min": (60.0 / e2e) if _finite(e2e) and float(e2e) > 0 else None,
        "errors": sorted({str(r.get("error"))[:80] for r in fail})[:5],
        "monitor": _monitor_means(unit_dir / "monitor"),
        "stressor": _stressor_means(unit_dir),
    }


def parse_run_log(root: Path) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    p = root / "run.log"
    if not p.exists():
        return meta
    starts: Dict[str, str] = {}
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("[unit]"):
            continue
        parts = line.split()
        if len(parts) >= 5 and parts[1] in ORDER:
            res, tier = parts[1], parts[2]
            key = f"{res}_{tier}"
            if " start " in line:
                starts[key] = parts[-1]
            elif " end " in line:
                m = meta.setdefault(key, {"resource": res, "tier": tier})
                try:
                    end_i = parts.index("end")
                    m["end"] = parts[end_i + 1]
                except ValueError:
                    m["end"] = ""
                m["start"] = starts.get(key)
    return meta


# ---------------------------------------------------------------------------
# HTML 组装
# ---------------------------------------------------------------------------

def _window(units: List[Dict[str, Any]], run_id: str) -> str:
    starts = [str(u["start"]) for u in units if u.get("start")]
    ends = [str(u["end"]) for u in units if u.get("end")]
    if len(run_id) >= 8 and run_id[:8].isdigit():
        return f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]} {min(starts) if starts else ''}–{max(ends) if ends else ''}"
    return f"{min(starts) if starts else ''}–{max(ends) if ends else ''}"


def build_html(units: List[Dict[str, Any]], task: str, run_id: str, out_html: Path) -> None:
    task_label = "生图" if task == "t2i" else "生视频"
    by_res = {r: sorted([u for u in units if u["resource"] == r], key=lambda u: u["tier"]) for r in ["cpu", "gpu", "bandwidth"]}
    total = sum(u["n_workload"] for u in units)
    total_ok = sum(u["n_ok"] for u in units)
    total_fail = sum(u["n_fail"] for u in units)
    window = _window(units, run_id)

    cards = (
        f'<div class="card"><div class="card-num">{total}</div><div class="card-label">题目数（workload）</div></div>'
        f'<div class="card"><div class="card-num">{len(units)}</div><div class="card-label">档位单元</div></div>'
        f'<div class="card"><div class="card-num">{total_ok}</div><div class="card-label">成功</div></div>'
        f'<div class="card"><div class="card-num">{total_fail}</div><div class="card-label">失败</div></div>'
        f'<div class="card"><div class="card-num">{window}</div><div class="card-label">正式评测窗口</div></div>'
        f'<div class="card"><div class="card-num">batch=1</div><div class="card-label">并发</div></div>'
    )

    baseline_units = [u for u in units if u["resource"] == "baseline"]
    tier_x = ["20%", "40%", "60%", "80%"]
    metric_tier_x = (["0%"] + tier_x) if baseline_units else tier_x

    series = []
    for r in ["cpu", "gpu", "bandwidth"]:
        points = [u["e2e"] for u in by_res[r]]
        if baseline_units:
            points = [baseline_units[0]["e2e"]] + points
        series.append({"name": RESOURCE_LABEL[r], "color": SERIES_COLOR[r], "points": points})
    chart = line_chart_svg(
        "端到端耗时 vs 档位（CPU / GPU / 带宽，0% = 无压测对照）",
        series, metric_tier_x, "端到端耗时 (s)",
        value_fmt=lambda v: f"{v:.2f} s",
    )

    # 档位明细表
    detail_head = ("<tr><th>单元</th><th>资源</th><th>档位</th><th>题目</th><th>成功</th><th>失败</th>"
                   "<th>端到端均值 (s)</th><th>加载均值 (s)</th><th>条/分钟</th><th>错误摘要</th></tr>")
    detail_rows = []
    for u in sorted(units, key=lambda x: (ORDER[x["resource"]], x["tier"])):
        err = "; ".join(u["errors"]) if u["errors"] else "—"
        detail_rows.append(
            f"<tr><td>{u['name']}</td><td>{RESOURCE_LABEL[u['resource']]}</td><td>{u['tier']:g}</td>"
            f"<td>{u['n_workload']}</td><td>{u['n_ok']}</td><td>{u['n_fail']}</td>"
            f"<td><b>{_f(u['e2e'])}</b></td><td>{_f(u['load'])}</td>"
            f"<td>{_f(u['items_per_min'], 3)}</td><td class=\"muted\">{_esc(err)}</td></tr>"
        )

    # 资源监控表
    mon_head = ("<tr><th>单元</th><th>CPU used%</th><th>内存已用 (GiB)</th><th>内存占比</th>"
                "<th>GPU 占用%</th><th>stressor 达成</th></tr>")
    mon_rows = []
    for u in sorted(units, key=lambda x: (ORDER[x["resource"]], x["tier"])):
        mon = u["monitor"]
        st = u["stressor"]
        achieved = "—"
        if u["resource"] == "cpu" and st["cpu_percent"] is not None:
            achieved = f"CPU {st['cpu_percent']:.0f}%"
        elif u["resource"] == "gpu" and st["gpu_duty"] is not None:
            achieved = f"GPU duty {st['gpu_duty']:.0f}%"
        elif u["resource"] == "bandwidth" and st["bw_measured_gb_s"] is not None:
            achieved = f"{st['bw_measured_gb_s']:.0f} GB/s"
        elif u["resource"] == "baseline":
            achieved = "无压测"
        mon_rows.append(
            f"<tr><td>{u['name']}</td><td>{_f(mon['cpu_used_pct'], 1)}</td>"
            f"<td>{_f(mon['mem_used_gib'], 1)}</td><td>{_f(mon['mem_used_pct'], 1)}%</td>"
            f"<td>{_f(mon['gpu_usage_pct'], 1)}</td><td>{_esc(achieved)}</td></tr>"
        )

    body = f"""
<div class="wrap">
<header>
<h1>{task_label}资源竞争评测报告（{run_id}）</h1>
<p>{total} 题 / {len(units)} 档位单元 ｜ 基线 + CPU / GPU / 带宽竞争 ｜ 单并发 batch=1</p>
<p><span class="badge">{task_label}</span><span class="badge">{task}</span><span class="badge">{window}</span></p>
</header>

<section>
<h2>一、评测概览</h2>
<div class="card-grid">{cards}</div>
<div class="callout info"><b>数据口径：</b>端到端耗时 = 该档全部成功记录的 <code>end_to_end_s</code> 均值；加载耗时生图取 <code>model_load_s</code>、生视频取 <code>load_s</code>；条/分钟 = 60 / 端到端均值（单并发，一条 = 一张图 / 一条视频）。分段计时（text_encode / denoise step / vae / 专家切换）首版为 null，无值字段不展示。</div>
</section>

<section>
<h2>二、端到端耗时 vs 档位（核心）</h2>
<p class="muted">同图三条折线 = CPU / GPU / 带宽；X = 目标档位百分比；Y = 该档端到端耗时均值（秒）。<b>0% 点为 baseline 无压测对照</b>，三条折线共用该点。鼠标悬停查看数值。</p>
<div>{chart}</div>
<h3>档位明细表</h3>
<div class="table-wrap"><table>{detail_head}{''.join(detail_rows)}</table></div>
</section>

<section>
<h2>三、资源监控（每档均值）</h2>
<div class="table-wrap"><table>{mon_head}{''.join(mon_rows)}</table></div>
<div class="callout warn"><b>说明：</b>stressor 达成值为该档 stressor_status.jsonl 的均值；GPU/带宽档位表示压测 duty 强度，不是模型实时利用率。内存 / swap 与模型常驻占用的因果拆分需另备模型加载前基线，缺失时保持保守结论。</div>
</section>

<section>
<h2>四、结论与注意事项</h2>
<div class="callout info"><b>样本量限制：</b>本轮共 {total} 题（{len(units)} 档位单元），单并发 batch=1；档位结论以端到端耗时趋势为主，分段计时与质量评分需在 harness 补齐字段后回填。</div>
<div class="callout info"><b>失败样本：</b>共 {total_fail} 条失败，明细见档位表错误摘要列；失败/超时显式记录，不静默丢弃。</div>
</section>

<div class="footer">生成时间：{run_id} ｜ 数据源：{_esc(str(out_html.parent))} ｜ 图表为内联 SVG，悬停查看数值。</div>
</div>
<div id="chart-tip"></div>
<script>{TOOLTIP_JS}</script>
"""
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{task_label}资源竞争评测报告（{run_id}）</title>
<style>{CSS}</style>
</head>
<body>{body}</body>
</html>"""
    out_html.write_text(html_text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="生图/生视频资源竞争评测报告")
    ap.add_argument("--root", required=True, help="stress_sweep_t2i/t2v 根目录")
    ap.add_argument("--out-html", required=True, help="输出 HTML 路径")
    ap.add_argument("--out-metrics", default=None, help="输出汇总 JSON 路径")
    ap.add_argument("--task", default="auto", choices=["auto", "t2i", "t2v"],
                    help="任务类型；auto 从记录 task 字段推断")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"root not found: {root}", file=sys.stderr)
        return 1

    meta = parse_run_log(root)
    units = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        u = collect_unit(child, meta)
        if u:
            units.append(u)
    if not units:
        print("no units found", file=sys.stderr)
        return 1

    task = args.task
    if task == "auto":
        task = "t2i"
        for u in units:
            if u.get("task") == "t2v":
                task = "t2v"
                break
        print(f"[task] inferred={task}")

    units.sort(key=lambda u: (ORDER.get(u["resource"], 99), u["tier"]))
    run_id = root.name.replace("stress_sweep_", "")

    out_html = Path(args.out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    build_html(units, task, run_id, out_html)

    if args.out_metrics:
        mp = Path(args.out_metrics)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps({
            "root": str(root), "task": task, "run_id": run_id,
            "units": units,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] task={task} units={len(units)} out={out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
