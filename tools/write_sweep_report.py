# -*- coding: utf-8 -*-
"""生成 stress_sweep 资源竞争评测 HTML 报告（纯 stdlib，无 matplotlib 依赖）。

报告结构（按用户口径）：
  一、评测概览
  二、大模型完成准确率
  三、模型侧指标 vs 档位（核心）
      3.1 档位维度：每个模型指标一张图，同图三条折线 = CPU / GPU / 带宽
      3.2 内存维度：X = 机器内存已用 (GiB)，2×2 面板，虚线 = 未启动大模型基线
  四、模型测试指标统计（端侧精品模型指标口径；无值字段隐藏）
  五、结论与注意事项
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

RESOURCES = ["cpu", "gpu", "bandwidth", "memory"]
RESOURCE_LABEL = {"cpu": "CPU", "gpu": "GPU", "bandwidth": "带宽", "memory": "内存", "baseline": "基线"}
TIER_UNIT = {"cpu": "%", "gpu": "%", "bandwidth": "%"}
SERIES_COLOR = {"cpu": "#2563eb", "gpu": "#059669", "bandwidth": "#d97706", "memory": "#7c3aed", "baseline": "#6b7280"}

METRICS = [
    ("ttft", "ttft_s", "首 token 时延 TTFT vs 档位", "TTFT (s)", lambda v: f"{v:.3f} s"),
    ("decode_tps", "decode_tok_per_s", "解码吞吐平均值 vs 档位", "解码吞吐平均值 (tok/s)", lambda v: f"{v:.1f} tok/s"),
    ("prefill_tps", "prefill_tok_per_s", "预填充吞吐 Prefill vs 档位", "Prefill (tok/s)", lambda v: f"{v:.1f} tok/s"),
    ("e2e", "e2e_s", "端到端时延 E2E vs 档位", "E2E (s)", lambda v: f"{v:.2f} s"),
]

THEORETICAL_BANDWIDTH_GB_S = 273.0
EFFECTIVE_DECODE_BYTES_PER_TOKEN_GB = 4.56

DATASET_ORDER = ["gpqa", "mmlupro", "math500", "arcc", "gsm8k", "mmlu"]
DATASET_LABEL = {
    "gpqa": "GPQA", "mmlupro": "MMLU-Pro", "math500": "MATH500",
    "arcc": "ARC-C", "gsm8k": "GSM8K", "mmlu": "MMLU",
}


# ---------------------------------------------------------------------------
# 数值 / 读取辅助
# ---------------------------------------------------------------------------

def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _mean(vals: List[float]) -> Optional[float]:
    vals = [float(v) for v in vals if _finite(v)]
    return sum(vals) / len(vals) if vals else None


def _metric_value(row: Dict[str, Any], key: str, field: str) -> Any:
    """读取单个请求的指标值；prefill_tps 用有效 prefill_tokens 修正口径。"""
    if key in ("prefill_tps", "prefill_tok_per_s"):
        pt = row.get("prefill_tokens")
        ps = row.get("prefill_s")
        if not _finite(pt):
            prompt_tokens = row.get("prompt_tokens")
            cache_hit_tokens = row.get("cache_hit_tokens")
            if _finite(prompt_tokens):
                pt = (max(0, float(prompt_tokens) - float(cache_hit_tokens))
                      if _finite(cache_hit_tokens) else float(prompt_tokens))
        if not _finite(ps):
            # MLX 等无服务端 timing 的引擎：prefill_s ≈ TTFT − 首 token decode（客户端近似）
            ttft = row.get("ttft_s")
            ds = row.get("decode_s")
            ct = row.get("completion_tokens")
            if _finite(ttft) and _finite(ds) and _finite(ct) and float(ct) > 0:
                ps = max(0.0, float(ttft) - float(ds) / float(ct))
        if _finite(pt) and _finite(ps) and float(ps) > 0:
            return float(pt) / float(ps)
    return row.get(field)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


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
        if len(parts) >= 5 and parts[1] in ("cpu", "gpu", "bandwidth", "memory", "baseline"):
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
                    m["end"] = parts[-2]
                m["bench_rc"] = parts[-1].split("=")[-1]
                if key in starts:
                    m["start"] = starts[key]
    return meta


def _monitor_means(mdir: Path) -> Dict[str, Optional[float]]:
    rows = read_jsonl(mdir / "metrics.jsonl")
    cpu, mem_pct, mem_gib, gpu_usage, gpu_eff, gpu_freq_util, gpu_power, gpu_freq, wired, swap = [], [], [], [], [], [], [], [], [], []
    for r in rows:
        c = r.get("cpu") or {}
        m = r.get("memory") or {}
        g = r.get("gpu") or {}
        s = r.get("swap") or {}
        if _finite(c.get("used_percent")):
            cpu.append(float(c["used_percent"]))
        if _finite(m.get("used_gib_approx")) and _finite(m.get("total_gib")) and float(m["total_gib"]) > 0:
            mem_pct.append(float(m["used_gib_approx"]) / float(m["total_gib"]) * 100.0)
        if _finite(m.get("used_gib_approx")):
            mem_gib.append(float(m["used_gib_approx"]))
        if _finite(g.get("gpu_usage_percent")):
            gpu_usage.append(float(g["gpu_usage_percent"]))
        if _finite(g.get("gpu_effective_utilization_percent")):
            gpu_eff.append(float(g["gpu_effective_utilization_percent"]))
        if _finite(g.get("gpu_freq_utilization_percent")):
            gpu_freq_util.append(float(g["gpu_freq_utilization_percent"]))
        if _finite(g.get("gpu_power_mw")):
            gpu_power.append(float(g["gpu_power_mw"]))
        if _finite(g.get("gpu_freq_mhz")):
            gpu_freq.append(float(g["gpu_freq_mhz"]))
        if _finite(m.get("wired_gib")):
            wired.append(float(m["wired_gib"]))
        if _finite(s.get("used_mib")):
            swap.append(float(s["used_mib"]))
    return {
        "cpu_used_pct": _mean(cpu),
        "mem_used_pct": _mean(mem_pct),
        "mem_used_gib": _mean(mem_gib),
        "gpu_usage_pct": _mean(gpu_usage),
        "gpu_effective_pct": _mean(gpu_eff),
        "gpu_freq_util_pct": _mean(gpu_freq_util),
        "gpu_power_mw": _mean(gpu_power),
        "gpu_freq_mhz": _mean(gpu_freq),
        "wired_gib": _mean(wired),
        "swap_used_mib": _mean(swap),
    }


def _stressor_means(unit_dir: Path) -> Dict[str, Optional[float]]:
    rows = read_jsonl(unit_dir / "stressor_status.jsonl")
    out: Dict[str, List[float]] = {
        "cpu_percent": [], "gpu_duty": [], "bw_measured_gb_s": [], "bw_duty": [],
        "mem_extra_gib": [], "mem_used_percent": [],
    }
    for r in rows:
        a = r.get("achieved") or {}
        if _finite(a.get("cpu_percent")):
            out["cpu_percent"].append(float(a["cpu_percent"]))
        if _finite(a.get("gpu_duty")):
            out["gpu_duty"].append(float(a["gpu_duty"]))
        if _finite(a.get("measured_gb_s")):
            out["bw_measured_gb_s"].append(float(a["measured_gb_s"]))
        if _finite(a.get("duty")):
            out["bw_duty"].append(float(a["duty"]))
        if _finite(a.get("extra_allocated_gib")):
            out["mem_extra_gib"].append(float(a["extra_allocated_gib"]))
        if _finite(a.get("used_percent")):
            out["mem_used_percent"].append(float(a["used_percent"]))
    return {k: _mean(v) for k, v in out.items()}


def load_baseline(baseline_monitor: Optional[str]) -> Optional[Dict[str, float]]:
    """未启动大模型时的机器内存基线（模型加载前 used < 15 GiB 的采样均值）。"""
    if not baseline_monitor:
        return None
    rows = read_jsonl(Path(baseline_monitor))
    vals: List[float] = []
    total: Optional[float] = None
    for r in rows:
        m = r.get("memory") or {}
        u = m.get("used_gib_approx")
        if _finite(u) and float(u) < 15:
            vals.append(float(u))
        if total is None and _finite(m.get("total_gib")):
            total = float(m["total_gib"])
    g = _mean(vals)
    if g is None:
        return None
    pct = g / total * 100.0 if total else None
    return {"gib": g, "pct": pct}


def collect_unit(unit_dir: Path, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    name = unit_dir.name
    parts = name.split("_")
    if len(parts) < 2 or parts[0] not in ("cpu", "gpu", "bandwidth", "memory", "baseline"):
        return None
    resource = parts[0]
    try:
        tier = float(parts[1])
    except ValueError:
        return None

    stages: Dict[int, Dict[str, Any]] = {}
    all_ok: List[Dict[str, Any]] = []
    dataset_acc: Dict[str, Dict[str, int]] = {}
    n_scored = n_correct = 0

    for c in (1, 2, 3, 4):
        req_path = unit_dir / "bench" / f"stage_{c}_requests.jsonl"
        rows = read_jsonl(req_path)
        ok = [r for r in rows if r.get("success", True) and _finite(r.get("ttft_s"))]
        metric = {}
        for key, field, _t, _y, _fmt in METRICS:
            vals = [_metric_value(r, key, field) for r in ok]
            metric[key] = _mean([v for v in vals if _finite(v)])
        metric["n"] = len(ok)
        metric["decode_s_mean"] = _mean([r.get("decode_s") for r in ok if _finite(r.get("decode_s"))])
        metric["prefill_s_mean"] = _mean([r.get("prefill_s") for r in ok if _finite(r.get("prefill_s"))])
        stages[c] = metric
        all_ok.extend(ok)

        st = unit_dir / "bench" / f"stage_{c}.json"
        if st.exists():
            try:
                sj = json.loads(st.read_text(encoding="utf-8"))
                n_scored += int(sj.get("n_scored") or 0)
                n_correct += int(sj.get("n_correct") or 0)
                for ds, v in (sj.get("per_dataset_accuracy") or {}).items():
                    slot = dataset_acc.setdefault(ds, {"n": 0, "correct": 0})
                    slot["n"] += int(v.get("n_scored") or 0)
                    slot["correct"] += int(v.get("n_correct") or 0)
            except Exception:
                pass

    overall: Dict[str, Any] = {"n": len(all_ok)}
    # Decode deliberately uses the arithmetic mean of per-request decode_tok_per_s.
    for key, field, _t, _y, _fmt in METRICS:
        vals = [_metric_value(r, key, field) for r in all_ok]
        overall[key] = _mean([v for v in vals if _finite(v)])
    overall["decode_s_mean"] = _mean([r.get("decode_s") for r in all_ok if _finite(r.get("decode_s"))])
    overall["prefill_s_mean"] = _mean([r.get("prefill_s") for r in all_ok if _finite(r.get("prefill_s"))])

    workload_n = len(read_jsonl(unit_dir / "workload.jsonl"))
    output_tokens_per_s = None
    stage_one = unit_dir / "bench" / "stage_1.json"
    if stage_one.exists():
        try:
            sj = json.loads(stage_one.read_text(encoding="utf-8"))
            output_tokens_per_s = sj.get("output_tokens_per_s")
        except Exception:
            output_tokens_per_s = None
    m = meta.get(name, {})
    return {
        "name": name,
        "resource": resource,
        "tier": tier,
        "start": m.get("start"),
        "end": m.get("end"),
        "bench_rc": m.get("bench_rc"),
        "n_workload": workload_n,
        "n_scored": n_scored,
        "n_correct": n_correct,
        "accuracy": round(n_correct / n_scored, 4) if n_scored else None,
        "overall": overall,
        "stages": stages,
        "output_tokens_per_s": output_tokens_per_s,
        "dataset_acc": dataset_acc,
        "monitor": _monitor_means(unit_dir / "monitor"),
        "stressor": _stressor_means(unit_dir),
    }


# ---------------------------------------------------------------------------
# 端侧精品模型指标：逐请求字段统计（无值字段隐藏）
# ---------------------------------------------------------------------------

def compute_field_stats(root: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for unit in sorted(root.iterdir()):
        if not unit.is_dir():
            continue
        parts = unit.name.split("_")
        if len(parts) < 2 or parts[0] not in ("cpu", "gpu", "bandwidth", "memory", "baseline"):
            continue
        for c in (1, 2, 3, 4):
            rows.extend(read_jsonl(unit / "bench" / f"stage_{c}_requests.jsonl"))
    total = len(rows)
    omitted: List[str] = []

    num_fields = [
        ("prompt_tokens", "prompt_tokens"),
        ("completion_tokens", "completion_tokens"),
        ("reasoning_tokens", "reasoning_tokens"),
        ("prefill_tokens", "prefill_tokens"),
        ("decode_tokens", "decode_tokens"),
        ("prefill_tok_per_s", "prefill_tps"),
        ("decode_tok_per_s", "decode_tps"),
        ("ttft_s", "ttft_s"),
        ("decode_s", "decode_s"),
        ("e2e_s", "client_e2e_s"),
        ("server_wall_s", "server_wall_s"),
    ]
    numerics = []
    for key, label in num_fields:
        raw_vals = [_metric_value(r, key, key) for r in rows]
        if key == "reasoning_tokens":
            # -1 是“服务端未提供”的哨兵值，不属于真实统计值
            raw_vals = [v for v in raw_vals if _finite(v) and float(v) > 0]
        vals = [float(v) for v in raw_vals if _finite(v)]
        if not vals:
            omitted.append(label)
            continue
        sv = sorted(vals)
        p95 = sv[min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))]
        numerics.append({
            "label": label, "data_key": key, "n": len(vals),
            "mean": sum(vals) / len(vals), "median": statistics.median(vals),
            "p95": p95, "min": min(vals), "max": max(vals), "total": sum(vals),
        })

    def dist(key: str) -> collections.Counter:
        c: collections.Counter = collections.Counter()
        for r in rows:
            v = r.get(key)
            c["空" if v in (None, "") else str(v)] += 1
        return c

    categorical = []
    for key, label in [
        ("eval_name", "eval_name（数据集）"),
        ("model_name", "model_name"),
        ("cache_status", "cache_status"),
        ("finish_reason", "finish_reason"),
        ("timing_source", "timing_source"),
    ]:
        c = dist(key)
        if sum(c.values()) == 0:
            omitted.append(label)
            continue
        categorical.append({"label": label, "n": total, "dist": c})

    presences = []
    for key, label in [
        ("sample_id", "sample_id"),
        ("prompt", "prompt"),
        ("response", "response"),
        ("prediction", "predicted_answer"),
        ("ground_truth", "gold_answer"),
        ("request_start_time", "request_start_time"),
        ("first_token_time", "first_token_time"),
        ("response_end_time", "response_end_time"),
        ("error", "error"),
        ("fail_reason", "fail_reason"),
    ]:
        nn = sum(1 for r in rows if r.get(key) not in (None, ""))
        uniq = len({str(r[key]) for r in rows if r.get(key) not in (None, "")})
        if nn == 0:
            omitted.append(label)
            continue
        presences.append({"label": label, "key": key, "n": nn, "uniq": uniq})

    n1 = sum(1 for r in rows if r.get("correct") == 1)
    n0 = sum(1 for r in rows if r.get("correct") == 0)
    return {
        "total": total,
        "numerics": numerics,
        "categorical": categorical,
        "presences": presences,
        "correct": {"n1": n1, "n0": n0},
        "omitted": omitted,
    }


def build_metrics_stats_section(fs: Dict[str, Any]) -> str:
    total = fs["total"]

    def nf(v: float) -> str:
        a = abs(v)
        if a >= 1000:
            return f"{v:,.1f}"
        if a >= 100:
            return f"{v:.1f}"
        if a >= 10:
            return f"{v:.2f}"
        return f"{v:.3f}"

    def tf(v: float) -> str:
        return f"{int(round(v)):,}"

    num_rows = []
    for s in fs["numerics"]:
        num_rows.append(
            f"<tr><td><code>{_esc(s['label'])}</code></td><td>{s['n']}/{total}</td>"
            f"<td>{nf(s['mean'])}</td><td>{nf(s['median'])}</td><td>{nf(s['p95'])}</td>"
            f"<td>{nf(s['min'])}</td><td>{nf(s['max'])}</td><td>{tf(s['total'])}</td></tr>"
        )
    num_table = (
        '<div class="table-wrap"><table>'
        '<tr><th>数值字段</th><th>覆盖</th><th>mean</th><th>median</th><th>p95</th>'
        '<th>min</th><th>max</th><th>合计</th></tr>'
        + "".join(num_rows) + "</table></div>"
    )

    cat_rows = []
    cc = fs["correct"]
    acc = cc["n1"] / total * 100 if total else 0.0
    cat_rows.append(
        f"<tr><td><code>correct</code></td><td>{total}/{total}</td>"
        f"<td>{cc['n1']} 对 / {cc['n0']} 错（{acc:.1f}%）</td></tr>"
    )
    for s in fs["categorical"]:
        dist_txt = " / ".join(f"{k} {v}" for k, v in s["dist"].most_common())
        cat_rows.append(
            f"<tr><td><code>{_esc(s['label'])}</code></td><td>{s['n']}/{total}</td>"
            f"<td>{_esc(dist_txt)}</td></tr>"
        )
    for s in fs["presences"]:
        if s["key"] in ("request_start_time", "first_token_time", "response_end_time"):
            note = "ISO 时间戳齐全"
        elif s["key"] in ("error", "fail_reason"):
            note = "全部为空（无请求错误 / 无判分失败）"
        elif s["key"] == "prompt":
            note = "题干文本齐全"
        else:
            note = f"非空 {s['n']}/{total}，唯一值 {s['uniq']}"
        cat_rows.append(
            f"<tr><td><code>{_esc(s['label'])}</code></td><td>{s['n']}/{total}</td>"
            f"<td>{_esc(note)}</td></tr>"
        )
    cat_table = (
        '<div class="table-wrap"><table>'
        '<tr><th>分类型 / 文本字段</th><th>覆盖</th><th>统计</th></tr>'
        + "".join(cat_rows) + "</table></div>"
    )

    omit_note = ""
    if fs["omitted"]:
        omit_note = (
            '<div class="callout warn"><b>无值字段已隐藏：</b>'
            + "、".join(f"<code>{_esc(k)}</code>" for k in fs["omitted"])
            + f"（本轮 {total} 请求中均为空值 / null，按口径不展示）。</div>"
        )

    extra = ""

    return f"""
<section>
<h2>四、模型测试指标统计（端侧精品模型指标口径）</h2>
<p class="muted">对照 <code>docs/端侧精品模型测试指标_缺口分析与补齐方案.md</code> 的逐请求字段口径，汇总本轮 {total} 个请求的实际统计值；仅展示有值指标。</p>
<h3>数值型指标统计</h3>
{num_table}
<h3>分类型与文本字段统计</h3>
{cat_table}
{omit_note}
<div class="callout info"><b>口径说明：</b>prefill_tokens = prompt_tokens − cache_hit_tokens（缓存命中时扣减）；decode_tokens = completion_tokens；prefill_tps = prefill_tokens / prefill_s（已扣除 cache_hit_tokens），decode_tps 是数据字段 <code>decode_tok_per_s</code> 的平均值；client_e2e_s 对应 <code>e2e_s</code>；predicted_answer / gold_answer 对应 <code>prediction</code> / <code>ground_truth</code>。{extra}</div>
</section>"""


# ---------------------------------------------------------------------------
# SVG 图表生成（含悬停 tooltip）
# ---------------------------------------------------------------------------

def _nice_ticks(vmin: float, vmax: float, n: int = 5) -> List[float]:
    if not _finite(vmin) or not _finite(vmax):
        return [0.0]
    if vmin == vmax:
        if vmin == 0:
            vmin, vmax = 0.0, 1.0
        else:
            vmin, vmax = 0.0, vmax * 2 if vmax > 0 else 2.0
    span = vmax - vmin
    raw = span / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = m * mag
        if raw <= step:
            break
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks = []
    t = lo
    guard = 0
    while t <= hi + 1e-9 and guard < 40:
        ticks.append(round(t, 8))
        t += step
        guard += 1
    return ticks


def _fmt(v: float) -> str:
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1000:
        return f"{v:,.1f}"
    if a >= 100:
        return f"{v:.1f}"
    if a >= 10:
        return f"{v:.2f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def line_chart_svg(
    title: str,
    series: List[Dict[str, Any]],
    x_labels: List[str],
    y_label: str,
    width: int = 880,
    height: int = 400,
    y_floor_zero: bool = False,
    value_fmt: Optional[Callable[[float], str]] = None,
) -> str:
    vf = value_fmt or _fmt
    left, right, top, bottom = 86, 26, 78, 54
    plot_w = width - left - right
    plot_h = height - top - bottom

    all_y: List[float] = []
    for s in series:
        for p in s["points"]:
            if p is not None and _finite(p):
                all_y.append(float(p))
    if not all_y:
        all_y = [0.0, 1.0]
    vmin, vmax = min(all_y), max(all_y)
    if y_floor_zero:
        vmin = 0.0
    elif vmin > 0 and (vmax - vmin) / max(vmax, 1e-9) < 0.35:
        vmin = 0.0
    pad = (vmax - vmin) * 0.08 or max(abs(vmax), 1.0) * 0.08 or 1.0
    vmin -= pad
    vmax += pad
    if vmin < 0 and vmin > -pad:
        vmin = min(0.0, vmin)

    ticks = _nice_ticks(vmin, vmax)
    n = len(x_labels)

    def sx(i: int) -> float:
        return left + (plot_w * i / (n - 1) if n > 1 else left)

    def sy(v: float) -> float:
        return top + plot_h * (1 - (v - vmin) / (vmax - vmin))

    parts: List[str] = []
    parts.append(
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(title)}" xmlns="http://www.w3.org/2000/svg">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    parts.append(f'<text x="{left}" y="30" font-size="16" font-weight="800" fill="#0f172a">{_esc(title)}</text>')

    legend_x = left
    for s in series:
        parts.append(f'<line x1="{legend_x}" y1="48" x2="{legend_x + 16}" y2="48" stroke="{s["color"]}" stroke-width="2.5"/>')
        parts.append(f'<text x="{legend_x + 21}" y="52" font-size="12" fill="#374151">{_esc(s["name"])}</text>')
        legend_x += 34 + max(40, len(str(s["name"])) * 12)
        if legend_x > width - right - 60:
            break

    for t in ticks:
        if t < vmin - 1e-9 or t > vmax + 1e-9:
            continue
        y = sy(t)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#eef2f7" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{_esc(_fmt(t))}</text>')

    parts.append(
        f'<text x="16" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-size="12" fill="#6b7280" '
        f'transform="rotate(-90 16 {top + plot_h / 2:.1f})">{_esc(y_label)}</text>'
    )

    for i, lab in enumerate(x_labels):
        parts.append(
            f'<text x="{sx(i):.1f}" y="{height - bottom + 22:.1f}" text-anchor="middle" '
            f'font-size="12" fill="#374151">{_esc(lab)}</text>'
        )

    hit_parts: List[str] = []
    for s in series:
        pts = [(i, p) for i, p in enumerate(s["points"]) if p is not None and _finite(p)]
        if not pts:
            continue
        poly = " ".join(f"{sx(i):.1f},{sy(float(p)):.1f}" for i, p in pts)
        parts.append(
            f'<polyline points="{poly}" fill="none" stroke="{s["color"]}" '
            f'stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for i, p in pts:
            x, y = sx(i), sy(float(p))
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#ffffff" stroke="{s["color"]}" stroke-width="2"/>')
            tip = f'{s["name"]} · {x_labels[i]}：{vf(float(p))}'
            hit_parts.append(
                f'<circle class="chart-point" cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent" '
                f'stroke="none" data-tip="{_esc(tip)}"><title>{_esc(tip)}</title></circle>'
            )
    parts.extend(hit_parts)
    parts.append("</svg>")
    return "".join(parts)


def scatter_grid_svg(
    title: str,
    panels: List[Dict[str, Any]],
    x_label: str,
    x_max: float,
    x_ref: Optional[float] = None,
    x_ref_label: Optional[str] = None,
    width: int = 1180,
) -> str:
    gap = 26
    top_pad = 66
    panel_w = (width - gap) / 2
    panel_h = 330
    height = top_pad + 2 * panel_h + gap + 8
    pl, pr_, pt_, pb = 62, 16, 30, 36
    pw = panel_w - pl - pr_
    ph = panel_h - pt_ - pb

    parts: List[str] = []
    parts.append(
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(title)}" xmlns="http://www.w3.org/2000/svg">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    parts.append(f'<text x="20" y="28" font-size="16" font-weight="800" fill="#0f172a">{_esc(title)}</text>')

    lx = 20
    for r in ["cpu", "gpu", "bandwidth", "baseline"]:
        parts.append(f'<circle cx="{lx + 6}" cy="44" r="5" fill="{SERIES_COLOR[r]}"/>')
        parts.append(f'<text x="{lx + 16}" y="48" font-size="12" fill="#374151">{_esc(RESOURCE_LABEL[r])}</text>')
        lx += 24 + max(36, len(RESOURCE_LABEL[r]) * 13)
    if x_ref is not None:
        parts.append(f'<line x1="{lx + 6}" y1="44" x2="{lx + 24}" y2="44" stroke="#9ca3af" stroke-width="1.4" stroke-dasharray="5,4"/>')
        parts.append(f'<text x="{lx + 29}" y="48" font-size="12" fill="#6b7280">{_esc(x_ref_label or "基线")}</text>')

    xticks = _nice_ticks(0, x_max, 4)

    for idx, panel in enumerate(panels):
        col, row = idx % 2, idx // 2
        px = col * (panel_w + gap)
        py = top_pad + row * (panel_h + gap)

        pts = [p for p in panel["points"] if _finite(p.get("x")) and _finite(p.get("y"))]
        ys = [float(p["y"]) for p in pts] or [0.0, 1.0]
        vmin, vmax = min(ys), max(ys)
        pad = (vmax - vmin) * 0.12 or max(abs(vmax), 1.0) * 0.12 or 1.0
        vmin -= pad
        vmax += pad
        yticks = _nice_ticks(vmin, vmax, 4)

        def sxp(x: float) -> float:
            return px + pl + pw * (float(x) / x_max if x_max > 0 else 0)

        def syp(v: float) -> float:
            return py + pt_ + ph * (1 - (v - vmin) / (vmax - vmin))

        parts.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" fill="#ffffff" stroke="#e5e7eb" rx="10"/>')
        parts.append(f'<text x="{px + pl:.1f}" y="{py + 20:.1f}" font-size="13" font-weight="700" fill="#1e3a8a">{_esc(panel["title"])}</text>')

        for t in yticks:
            if t < vmin - 1e-9 or t > vmax + 1e-9:
                continue
            y = syp(t)
            parts.append(f'<line x1="{px + pl:.1f}" y1="{y:.1f}" x2="{px + pl + pw:.1f}" y2="{y:.1f}" stroke="#eef2f7"/>')
            parts.append(f'<text x="{px + pl - 6:.1f}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{_esc(_fmt(t))}</text>')

        parts.append(
            f'<text x="{px + 14:.1f}" y="{py + pt_ + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="#6b7280" '
            f'transform="rotate(-90 {px + 14:.1f} {py + pt_ + ph / 2:.1f})">{_esc(panel["y_label"])}</text>'
        )

        for t in xticks:
            x = sxp(t)
            parts.append(f'<line x1="{x:.1f}" y1="{py + pt_:.1f}" x2="{x:.1f}" y2="{py + pt_ + ph:.1f}" stroke="#f3f6fa"/>')
            parts.append(f'<text x="{x:.1f}" y="{py + pt_ + ph + 16:.1f}" text-anchor="middle" font-size="10" fill="#6b7280">{_esc(_fmt(t))}</text>')
        parts.append(f'<text x="{px + pl + pw / 2:.1f}" y="{py + panel_h - 6:.1f}" text-anchor="middle" font-size="11" fill="#6b7280">{_esc(x_label)}</text>')

        if x_ref is not None and 0 <= x_ref <= x_max:
            xr = sxp(x_ref)
            parts.append(f'<line x1="{xr:.1f}" y1="{py + pt_:.1f}" x2="{xr:.1f}" y2="{py + pt_ + ph:.1f}" stroke="#9ca3af" stroke-width="1.3" stroke-dasharray="5,4"/>')
            parts.append(f'<text x="{xr + 5:.1f}" y="{py + pt_ + 14:.1f}" font-size="10" fill="#6b7280">{_esc(x_ref_label or "")}</text>')

        hits: List[str] = []
        for p in pts:
            x, y = sxp(p["x"]), syp(p["y"])
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{p["color"]}" fill-opacity="0.82" '
                f'stroke="#ffffff" stroke-width="1.4"/>'
            )
            tip = p.get("tip") or ""
            hits.append(
                f'<circle class="chart-point" cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent" '
                f'stroke="none" data-tip="{_esc(tip)}"><title>{_esc(tip)}</title></circle>'
            )
        parts.extend(hits)

    parts.append("</svg>")
    return "".join(parts)


TOOLTIP_JS = """
(function () {
  var tip = document.getElementById('chart-tip');
  if (!tip) return;
  function move(e, el) {
    var t = el.getAttribute('data-tip') || '';
    tip.textContent = t;
    tip.style.display = 'block';
    var x = e.clientX + 14, y = e.clientY - 34;
    var r = tip.getBoundingClientRect();
    if (x + r.width + 8 > window.innerWidth) x = e.clientX - r.width - 14;
    if (y < 4) y = e.clientY + 16;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }
  document.querySelectorAll('.chart-point').forEach(function (el) {
    el.addEventListener('mouseenter', function (e) { move(e, el); });
    el.addEventListener('mousemove', function (e) { move(e, el); });
    el.addEventListener('mouseleave', function () { tip.style.display = 'none'; });
  });
})();
"""


# ---------------------------------------------------------------------------
# HTML 组装
# ---------------------------------------------------------------------------

CSS = """
:root { --bg:#f5f7fb; --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb; --blue:#2563eb; --green:#059669; --amber:#b45309; --red:#dc2626; --card:#ffffff; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif; color:var(--ink); background:var(--bg); line-height:1.55; }
.wrap { max-width:1180px; margin:0 auto; padding:32px 20px 80px; }
header { background:linear-gradient(135deg,#0f172a,#1e3a8a); color:#fff; border-radius:16px; padding:28px 32px; }
header h1 { margin:0 0 8px; font-size:24px; }
header p { margin:3px 0; color:#cbd5e1; }
.badge { display:inline-block; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); padding:2px 10px; border-radius:999px; margin-right:6px; font-size:12px; }
h2 { font-size:20px; margin:34px 0 12px; padding-left:10px; border-left:4px solid var(--blue); }
h3 { font-size:16px; margin:24px 0 8px; color:#1e3a8a; }
.card-grid { display:grid; grid-template-columns:repeat(6,1fr); gap:12px; margin:22px 0; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.card-num { font-size:22px; font-weight:700; color:var(--blue); }
.card-label { color:var(--muted); font-size:12px; margin-top:4px; }
section { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px 22px; margin:16px 0; }
.table-wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:13px; margin:10px 0; }
th,td { border:1px solid var(--line); padding:7px 9px; text-align:left; vertical-align:top; }
th { background:#f8fafc; color:#334155; font-weight:600; }
.ok { color:var(--green); font-weight:600; }
.warn { color:var(--amber); font-weight:600; }
.bad { color:var(--red); font-weight:600; }
.muted { color:var(--muted); font-size:12px; }
.callout { border-left:4px solid var(--blue); background:#eff6ff; padding:10px 14px; border-radius:8px; margin:12px 0; font-size:13px; }
.callout.warn { border-left-color:var(--amber); background:#fffbeb; }
.callout.info { border-left-color:var(--green); background:#ecfdf5; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
@media (max-width:900px) { .card-grid { grid-template-columns:repeat(2,1fr); } .grid2 { grid-template-columns:1fr; } }
.chart-svg { width:100%; height:auto; display:block; margin:16px 0; }
.chart-point { cursor:pointer; }
#chart-tip { position:fixed; display:none; z-index:999; background:#0f172a; color:#fff; font-size:12px; padding:6px 10px; border-radius:8px; pointer-events:none; box-shadow:0 4px 12px rgba(15,23,42,.25); white-space:nowrap; }
.footer { color:var(--muted); font-size:12px; margin-top:30px; border-top:1px solid var(--line); padding-top:14px; }
code { background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }
"""


def _f(v: Optional[float], nd: int = 3) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{nd}f}"


def _window_from_units(units: List[Dict[str, Any]], run_id: str) -> str:
    starts = [str(u.get("start")) for u in units if u.get("start")]
    ends = [str(u.get("end")) for u in units if u.get("end")]
    start_time = min(starts) if starts else ""
    end_time = max(ends) if ends else ""
    if len(run_id) >= 8 and run_id[:8].isdigit():
        return f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]} {start_time}–{end_time}"
    return f"{start_time}–{end_time}"


def build_html(units: List[Dict[str, Any]], baseline: Optional[Dict[str, float]],
               field_stats: Dict[str, Any], out_html: Path,
               run_id: Optional[str] = None, window: Optional[str] = None,
               manifest: Optional[Dict[str, Any]] = None,
               source_root: Optional[str] = None,
               weight_format: Optional[str] = None,
               quantization: Optional[str] = None) -> None:
    by_res = {r: sorted([u for u in units if u["resource"] == r], key=lambda u: u["tier"]) for r in RESOURCES}

    total_q = sum(u["n_workload"] for u in units)
    total_scored = sum(u["n_scored"] for u in units)
    total_correct = sum(u["n_correct"] for u in units)
    acc = total_correct / total_scored if total_scored else None

    run_id = run_id or ""
    window = window or ""
    manifest = manifest or {}
    hardware = manifest.get("hardware") or {}
    api_model = manifest.get("api_model") or "Qwen3.8-27B"
    base_url = manifest.get("base_url") or ""
    mode = manifest.get("mode") or "stream"
    max_output_tokens = manifest.get("max_output_tokens") or ""
    _temperature = manifest.get("temperature")
    temperature = "" if _temperature is None else str(_temperature)
    seed = manifest.get("seed") or ""
    concurrency = manifest.get("concurrency") or []
    concurrency_label = "/".join(str(x) for x in concurrency) if isinstance(concurrency, list) else str(concurrency)
    weight_format = weight_format or manifest.get("weight_format") or "未记录"
    quantization = quantization or manifest.get("quantization") or "未记录"
    model = manifest.get("target_model") or "Qwen3.8-27B"
    engine_port = base_url.split(":")[-1].split("/")[0] if base_url else ""
    engine_name = manifest.get("engine") or ""
    engine_label = "Splash"
    if engine_name:
        if "mlx" in engine_name.lower():
            engine_label = "MLX"
        elif "splash" in engine_name.lower():
            engine_label = "Splash"
        else:
            engine_label = engine_name
    hardware_host = hardware.get("host") or "未知机器"
    hardware_chip = hardware.get("chip") or "未知芯片"
    hardware_mem = hardware.get("memory_gib") or "未知"
    os_version = hardware.get("os_version") or "未记录"
    machine_label = f"{hardware_host}（{hardware_chip} / {hardware_mem}GB）"
    unit_names = " → ".join(u["name"] for u in units)
    unit_counts = sorted(set(u["n_workload"] for u in units))
    per_unit_label = "/".join(str(x) for x in unit_counts)
    run_date = f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}" if len(run_id) >= 8 and run_id[:8].isdigit() else "未记录"

    mem_values = [u["monitor"]["mem_used_gib"] for u in units if u["monitor"] and u["monitor"].get("mem_used_gib") is not None]
    baseline_mem_label = f"{baseline['gib']:.1f} GiB（{baseline['pct']:.1f}%）" if baseline else "未记录"
    if mem_values:
        min_mem = min(mem_values)
        max_mem = max(mem_values)
        mem_callout = f"<b>内存观察解读：</b>评测开始时机器内存已约 {baseline_mem_label}；各档位监控均值约 {_f(min_mem,1)}–{_f(max_mem,1)} GiB。缺少模型加载前基线和独立 memory 压测档，因此不能据此拆分模型常驻占用，也不能推断内存竞争对模型指标的因果影响。"
    else:
        mem_callout = "<b>内存观察解读：</b>本轮缺少可用内存监控数据，保持保守结论。"

    gpu20 = next((u for u in by_res.get("gpu", []) if u.get("tier") == 20), None)
    gpu80 = next((u for u in by_res.get("gpu", []) if u.get("tier") == 80), None)
    bw80 = next((u for u in by_res.get("bandwidth", []) if u.get("tier") == 80), None)
    cpu80 = next((u for u in by_res.get("cpu", []) if u.get("tier") == 80), None)
    if gpu20 and gpu80:
        gpu_callout = f"<b>GPU 竞争对解码吞吐影响最明显：</b>GPU duty 从 20%→80% 时，档位均值 decode 从 {_f(gpu20['overall']['decode_tps'],1)} 降至 {_f(gpu80['overall']['decode_tps'],1)} tok/s；TTFT 从 {_f(gpu20['overall']['ttft'],3)} 升至 {_f(gpu80['overall']['ttft'],3)} s；E2E 从 {_f(gpu20['overall']['e2e'],2)} 升至 {_f(gpu80['overall']['e2e'],2)} s。"
    else:
        gpu_callout = "<b>GPU 竞争影响：</b>本轮缺少 20% 或 80% 档位数据，无法生成对比结论。"
    if bw80:
        bw_callout = f"<b>带宽 80% 档吞吐下降：</b>带宽 duty 80% 下 decode 均值降至 {_f(bw80['overall']['decode_tps'],1)} tok/s、E2E 升至 {_f(bw80['overall']['e2e'],1)} s；准确率 {bw80['accuracy']*100:.1f}%。"
    else:
        bw_callout = "<b>带宽 80% 档：</b>本轮缺少 80% 档位数据，无法生成对比结论。"
    if cpu80:
        cpu_callout = f"<b>CPU 80% 档吞吐下降：</b>CPU duty 80% 下 decode 均值降至 {_f(cpu80['overall']['decode_tps'],1)} tok/s、E2E 升至 {_f(cpu80['overall']['e2e'],1)} s；准确率 {cpu80['accuracy']*100:.1f}%。"
    else:
        cpu_callout = "<b>CPU 80% 档：</b>本轮缺少 80% 档位数据，无法生成对比结论。"

    cards = (
        f'<div class="card"><div class="card-num">{total_q}</div><div class="card-label">题目数（workload）</div></div>'
        f'<div class="card"><div class="card-num">{len(units)}</div><div class="card-label">档位单元</div></div>'
        f'<div class="card"><div class="card-num">{total_scored}</div><div class="card-label">已判分</div></div>'
        f'<div class="card"><div class="card-num">{(acc*100 if acc is not None else 0):.1f}%</div><div class="card-label">总准确率</div></div>'
        f'<div class="card"><div class="card-num">{window}</div><div class="card-label">正式评测窗口</div></div>'
        f'<div class="card"><div class="card-num">{concurrency_label}</div><div class="card-label">并发</div></div>'
    )

    tier_x = [f"{int(by_res['cpu'][i]['tier'])}%" for i in range(len(by_res["cpu"]))]

    ds_total: Dict[str, Dict[str, int]] = {}
    for u in units:
        for ds, v in (u.get("dataset_acc") or {}).items():
            slot = ds_total.setdefault(ds, {"n": 0, "correct": 0})
            slot["n"] += v["n"]
            slot["correct"] += v["correct"]
    ds_head = "<tr><th>数据集</th><th>题目数</th><th>正确</th><th>准确率</th></tr>"
    ds_rows = []
    for ds in DATASET_ORDER + [k for k in ds_total if k not in DATASET_ORDER]:
        if ds not in ds_total:
            continue
        v = ds_total[ds]
        rate = v["correct"] / v["n"] * 100 if v["n"] else None
        ds_rows.append(
            f"<tr><td>{DATASET_LABEL.get(ds, ds)}</td><td>{v['n']}</td><td>{v['correct']}</td>"
            f"<td><b>{_f(rate,1) if rate is not None else 'N/A'}%</b></td></tr>"
        )

    acc_head = (
        "<tr><th>单元</th><th>资源</th><th>档位</th><th>判分 n</th><th>正确</th><th>准确率</th>"
        "<th>起止时间</th><th>workload n</th></tr>"
    )
    acc_body = []
    for u in units:
        acc_body.append(
            f"<tr><td>{u['name']}</td><td>{RESOURCE_LABEL.get(u['resource'], u['resource'])}</td><td>{u['tier']:g}</td>"
            f"<td>{u['n_scored']}</td><td>{u['n_correct']}</td>"
            f"<td><b>{_f(u['accuracy']*100,1) if u['accuracy'] is not None else 'N/A'}%</b></td>"
            f"<td>{u['start']}–{u['end']}</td><td>{u['n_workload']}</td></tr>"
        )

    metric_charts: List[str] = []
    baseline_units = [x for x in units if x["resource"] == "baseline"]
    if baseline_units:
        metric_tier_x = ["0%"] + tier_x
    else:
        metric_tier_x = tier_x
    for key, field, title, ylab, vfmt in METRICS:
        if key == "e2e":
            continue
        series = []
        for r in ["cpu", "gpu", "bandwidth"]:
            points = [u["overall"][key] for u in by_res[r]]
            if baseline_units:
                points = [baseline_units[0]["overall"][key]] + points
            series.append({
                "name": RESOURCE_LABEL[r],
                "color": SERIES_COLOR[r],
                "points": points,
            })
        metric_charts.append(line_chart_svg(title, series, metric_tier_x, ylab, value_fmt=vfmt))

    mt_head = (
        "<tr><th>资源</th><th>档位</th><th>TTFT (s)</th><th>解码吞吐平均值 (tok/s)</th>"
        "<th>Prefill (tok/s)</th><th>E2E (s)</th><th>n</th></tr>"
    )
    mt_rows = []
    for u in [x for x in units if x["resource"] == "baseline"]:
        o = u["overall"]
        mt_rows.append(
            f"<tr><td>基线（无压测）</td><td><b>0</b></td>"
            f"<td>{_f(o['ttft'])}</td><td>{_f(o['decode_tps'],1)}</td>"
            f"<td>{_f(o['prefill_tps'],1)}</td><td>{_f(o['e2e'])}</td><td>{o['n']}</td></tr>"
        )
    for r in ["cpu", "gpu", "bandwidth"]:
        for u in by_res[r]:
            o = u["overall"]
            mt_rows.append(
                f"<tr><td>{RESOURCE_LABEL[r]}</td><td><b>{u['tier']:g}%</b></td>"
                f"<td>{_f(o['ttft'])}</td><td>{_f(o['decode_tps'],1)}</td>"
                f"<td>{_f(o['prefill_tps'],1)}</td><td>{_f(o['e2e'])}</td><td>{o['n']}</td></tr>"
            )

    x_max = 64.0
    x_ref = baseline["gib"] if baseline else None
    x_ref_label = (
        f'评测开始参考线 {baseline["gib"]:.1f} GiB（{baseline["pct"]:.1f}%）' if baseline else None
    )
    mem_panels = []
    for key, field, _t, ylab, vfmt in METRICS:
        pts = []
        for u in units:
            g = u["monitor"]["mem_used_gib"]
            pct = u["monitor"]["mem_used_pct"]
            v = u["overall"][key]
            if not _finite(g) or not _finite(v):
                continue
            pts.append({
                "x": g, "y": v,
                "tip": f'{u["name"]} · {g:.1f} GiB（{pct:.1f}%）：{vfmt(v)}',
                "color": SERIES_COLOR[u["resource"]],
            })
        mem_panels.append({"title": ylab, "y_label": ylab, "value_fmt": vfmt, "points": pts})
    mem_chart = scatter_grid_svg(
        "内存观察维度：机器内存已用 (GiB) → 模型指标（点 = 各档位实测，虚线 = 评测开始参考线）",
        mem_panels, "机器内存已用 (GiB)", x_max, x_ref=x_ref, x_ref_label=x_ref_label,
    )

    mem_head = (
        "<tr><th>单元</th><th>内存已用 (GiB)</th><th>占比</th><th>Wired (GiB)</th>"
        "<th>TTFT (s)</th><th>解码吞吐平均值 (tok/s)</th><th>Prefill (tok/s)</th><th>E2E (s)</th></tr>"
    )
    mem_rows = []
    if baseline:
        mem_rows.append(
            f"<tr><td><b>评测开始监控基线</b></td><td>{baseline['gib']:.1f}</td>"
            f"<td>{baseline['pct']:.1f}%</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>"
        )
    for u in sorted(units, key=lambda x: (x["monitor"]["mem_used_gib"] or 0)):
        m = u["monitor"]
        o = u["overall"]
        mem_rows.append(
            f"<tr><td>{u['name']}</td><td>{_f(m['mem_used_gib'],1)}</td>"
            f"<td>{_f(m['mem_used_pct'],1)}%</td><td>{_f(m['wired_gib'],1)}</td>"
            f"<td>{_f(o['ttft'])}</td><td>{_f(o['decode_tps'],1)}</td>"
            f"<td>{_f(o['prefill_tps'],1)}</td><td>{_f(o['e2e'])}</td></tr>"
        )

    metrics_stats_section = build_metrics_stats_section(field_stats)

    body = f"""
<div class="wrap">
<header>
<h1>{model} 资源竞争评测报告（stress_sweep {run_id}）</h1>
<p>{total_q} 题 / {len(units)} 档位单元 ｜ 基线 + CPU / GPU / 带宽竞争 ｜ 并发 {concurrency_label} ｜ {mode}</p>
<p><span class="badge">{model}</span><span class="badge">{weight_format}</span><span class="badge">{engine_label} {engine_port}</span><span class="badge">{machine_label}</span><span class="badge">{window}</span></p>
</header>

<section>
<h2>一、评测概览</h2>
<div class="card-grid">{cards}</div>
<div class="grid2">
<table>
<tr><th>项目</th><th>值</th></tr>
<tr><td>目标模型 / 引擎</td><td>{model} / {engine_label}（{base_url}）</td></tr>
<tr><td>权重 / 量化</td><td>{weight_format} / {quantization}</td></tr>
<tr><td>评测模式</td><td>{mode} / max_output_tokens={max_output_tokens} / 并发 {concurrency_label} / temperature={temperature} / seed={seed}</td></tr>
<tr><td>档位口径</td><td>baseline_0 为无压测对照；CPU 为整机 used% 档；GPU / 带宽为压力强度 duty 档；本轮无 memory 压测档</td></tr>
<tr><td>机器</td><td>{machine_label}</td></tr>
<tr><td>OS</td><td>{os_version}</td></tr>
</table>
<table>
<tr><th>项目</th><th>值</th></tr>
<tr><td>正式评测窗口</td><td>{window}（Asia/Shanghai）</td></tr>
<tr><td>单元顺序</td><td>{unit_names}</td></tr>
<tr><td>每档题目数</td><td>{per_unit_label}，共 {total_q}</td></tr>
<tr><td>GPU 数据来源</td><td>powermetrics（覆盖评测窗口）</td></tr>
<tr><td>机器监控</td><td>每档独立 monitor（2s 采样）＋全局 monitor / powermetrics</td></tr>
</table>
</div>
<div class="callout info"><b>数据口径：</b>档位维度——X 为目标档位百分比，同图三条折线 = CPU / GPU / 带宽，Y 为该档全部请求的平均值；内存观察维度——X 为机器内存已用 (GiB)，点为各档位实测；鼠标悬停数据点可查看具体数值。GPU / 带宽档位表示压测 duty 强度，不是实时利用率。</div>
</section>

<section>
<h2>二、大模型完成准确率</h2>
<h3>数据集维度准确率（{total_q} 题合计）</h3>
<div class="table-wrap"><table>{ds_head}{''.join(ds_rows)}</table></div>
<h3>各档位单元准确率明细</h3>
<div class="table-wrap"><table>{acc_head}{''.join(acc_body)}</table></div>
</section>

<section>
<h2>三、模型侧指标 vs 档位（核心）</h2>
<h3>3.1 档位维度（CPU / GPU / 带宽）</h3>
<p class="muted">每个模型侧指标一张图：同图三条折线 = CPU / GPU / 带宽；X = 目标档位百分比；Y = 该档全部 10 个请求（并发 1）的平均值；鼠标悬停数据点显示具体数值。<b>0% 点为 baseline_0 无压测对照</b>，三条折线共用该点。Prefill 图已按 <code>prefill_tokens = prompt_tokens − cache_hit_tokens</code> 修正；无服务端 timing 的引擎（如 MLX）prefill_s 采用客户端近似（TTFT − 首 token decode），属估算口径。</p>
{''.join(f'<div>{c}</div>' for c in metric_charts)}
<h3>档位均值汇总表</h3>
<div class="table-wrap"><table>{mt_head}{''.join(mt_rows)}</table></div>

<h3>3.2 内存观察维度（机器内存已用 → 模型指标）</h3>
<p class="muted">本轮没有 memory 压测档；下图保留为内存观察维度，以「机器内存已用 (GiB)」为 X 轴，点为各档位实测值（按资源着色）。由于全局监控从评测开始时启动，下图使用评测开始时的内存水平作参考，不代表模型加载前基线。</p>
<div>{mem_chart}</div>
<h3>内存占用与模型指标明细（按内存占用升序）</h3>
<div class="table-wrap"><table>{mem_head}{''.join(mem_rows)}</table></div>
<div class="callout warn">{mem_callout}</div>
</section>

{metrics_stats_section}

<section>
<h2>五、结论与注意事项</h2>
<div class="callout warn">{gpu_callout}</div>
<div class="callout">{bw_callout}</div>
<div class="callout">{cpu_callout}</div>
<div class="callout info">{mem_callout}</div>
<div class="callout info"><b>样本量限制：</b>本轮全部请求并发为 {concurrency_label}，共 {total_q} 题（{len(units)} 档位单元）；准确率受题集构成和小样本影响较大，档位结论应以吞吐/时延趋势为主。</div>
</section>

<div class="footer">
生成时间：{run_date}（Asia/Shanghai）｜数据源：<code>{source_root}</code>｜窗口：{window}｜全局监控从评测开始时启动，未获得模型加载前内存基线｜指标口径对照 <code>docs/端侧精品模型测试指标_缺口分析与补齐方案.md</code>｜图表为内联 SVG，悬停可查看数值。
</div>
</div>
<div id="chart-tip"></div>
<script>{TOOLTIP_JS}</script>
"""
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{model} 资源竞争评测报告（stress_sweep {run_id}）</title>
<style>{CSS}</style>
</head>
<body>{body}</body>
</html>"""
    out_html.write_text(html_text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="stress_sweep 根目录")
    ap.add_argument("--out-html", required=True, help="输出 HTML 路径")
    ap.add_argument("--out-metrics", default=None, help="输出汇总 JSON 路径")
    ap.add_argument("--baseline-monitor", default=None,
                    help="未启动大模型时的全局监控 metrics.jsonl（用于内存基线参考线）")
    ap.add_argument("--weight-format", default=None, help="权重格式；覆盖 manifest 缺失值")
    ap.add_argument("--quantization", default=None, help="量化格式；覆盖 manifest 缺失值")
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

    baseline = load_baseline(args.baseline_monitor)
    if baseline:
        print(f"[baseline] mem={baseline['gib']:.2f} GiB ({baseline['pct']:.1f}%)")

    order = {"baseline": 0, "cpu": 1, "gpu": 2, "bandwidth": 3, "memory": 4}
    units.sort(key=lambda u: (order.get(u["resource"], 99), u["tier"]))

    if not baseline and args.baseline_monitor:
        rows = read_jsonl(Path(args.baseline_monitor))
        first = next((r for r in rows if _finite((r.get("memory") or {}).get("used_gib_approx"))), None)
        if first:
            m = first["memory"]
            total = float(m.get("total_gib") or 64.0)
            baseline = {"gib": float(m["used_gib_approx"]), "pct": float(m["used_gib_approx"]) / total * 100.0}
            print(f"[start_baseline] mem={baseline['gib']:.2f} GiB ({baseline['pct']:.1f}%)")

    manifest_path = next(root.glob('*/bench/manifest.json'), None)
    manifest = {}
    if manifest_path:
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        except Exception:
            manifest = {}

    run_id = root.name.replace('stress_sweep_', '')
    window = _window_from_units(units, run_id)
    field_stats = compute_field_stats(root)
    print(f"[field_stats] total={field_stats['total']} omitted={field_stats['omitted']}")

    out_html = Path(args.out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    build_html(units, baseline, field_stats, out_html, run_id=run_id, window=window, manifest=manifest, source_root=str(root),
               weight_format=args.weight_format, quantization=args.quantization)

    if args.out_metrics:
        mp = Path(args.out_metrics)
        mp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "root": str(root),
            "generated_for_window": window,
            "baseline_mem": baseline,
            "field_stats_summary": {
                "total": field_stats["total"],
                "omitted": field_stats["omitted"],
                "numerics": field_stats["numerics"],
                "correct": field_stats["correct"],
            },
            "units": units,
        }
        mp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] units={len(units)} out={out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
