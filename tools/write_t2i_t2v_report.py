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
  - 分段计时与逐步耗时来自 bench_t2v 的 /ws 事件（timing_source=ws_events）：load_s / text_encode_s /
    first_step_s / 高噪与低噪 denoise step p50·p95 / expert_switch_s / vae_decode_s / save_s；
    取不到时为 null，报告展示 N/A，不补 0。
  - 热启动校验：is_warm（load_s ≤ --warm-load-threshold 为热态），报告按档统计 热/冷/未知。
  - 资源峰值取 monitor/metrics.jsonl 的极值（内存峰值、available 最低、swap 峰值与增量、compressor 峰值）。
  - 预热条落在 <root>/prewarm/，不是 <dim>_<tier>/ 单元，天然不计入报告。
  - 图表：端到端耗时 + 其它关键指标（text_encode_s / first_step_s / denoise_step_s /
    video_sec_per_hour）各一张「vs 档位」折线图，口径与端到端图一致（三条折线 + 0% baseline 点）；
    指标全为 N/A 时不出图（不补 0）。
  - video_sec_per_hour = (num_frames / fps) / end_to_end_s × 3600，即每小时产出多少秒视频；缺字段为 null。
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
    cpu, gpu_duty, bw, bw_cpu, bw_gpu = [], [], [], [], []
    for r in rows:
        a = r.get("achieved") or {}
        if _finite(a.get("cpu_percent")):
            cpu.append(float(a["cpu_percent"]))
        if _finite(a.get("gpu_duty")):
            gpu_duty.append(float(a["gpu_duty"]))
        # 带宽达成值：旧口径字段 measured_gb_s；mixed 模式 stressor 实际写出的是
        # mixed_total_effective_gbps（CPU+GPU 混合流式自测 GB/s）。两者同时存在时以旧字段为准。
        bw_val = a.get("measured_gb_s")
        if not _finite(bw_val):
            bw_val = a.get("mixed_total_effective_gbps")
        if _finite(bw_val):
            bw.append(float(bw_val))
        if _finite(a.get("mixed_cpu_effective_gbps")):
            bw_cpu.append(float(a["mixed_cpu_effective_gbps"]))
        if _finite(a.get("mixed_gpu_effective_gbps")):
            bw_gpu.append(float(a["mixed_gpu_effective_gbps"]))
    return {"cpu_percent": _mean(cpu), "gpu_duty": _mean(gpu_duty),
            "bw_measured_gb_s": _mean(bw),
            "bw_cpu_gb_s": _mean(bw_cpu), "bw_gpu_gb_s": _mean(bw_gpu)}


_SEG_FIELDS = ("load_s", "text_encode_s", "first_step_s", "denoise_step_s",
               "denoise_high_noise_s", "denoise_low_noise_s", "expert_switch_s",
               "denoise_total_s", "vae_decode_s", "save_s",
               "denoise_high_step_p50_s", "denoise_high_step_p95_s",
               "denoise_low_step_p50_s", "denoise_low_step_p95_s",
               "denoise_step_p50_s", "denoise_step_p95_s", "first_step_ratio")


def _segment_means(ok_rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for k in _SEG_FIELDS:
        vals = [float(r[k]) for r in ok_rows if _finite(r.get(k))]
        out[k] = _mean(vals) if vals else None
    return out


def _video_sec_per_hour(row: Dict[str, Any]) -> Optional[float]:
    """每小时产出多少秒视频：(num_frames / fps) / end_to_end_s × 3600。

    缺 num_frames / fps（生图记录）或 end_to_end_s 非正时返回 None，不补 0。
    """
    frames, fps, e2e = row.get("num_frames"), row.get("fps"), row.get("end_to_end_s")
    if not (_finite(frames) and _finite(fps) and _finite(e2e)):
        return None
    if float(fps) <= 0 or float(e2e) <= 0:
        return None
    return float(frames) / float(fps) / float(e2e) * 3600.0


def _warm_stats(ok_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    warm = sum(1 for r in ok_rows if r.get("is_warm") is True)
    cold = sum(1 for r in ok_rows if r.get("is_warm") is False)
    unknown = len(ok_rows) - warm - cold
    loads = [float(r["load_s"]) for r in ok_rows if _finite(r.get("load_s"))]
    sources = sorted({str(r.get("timing_source")) for r in ok_rows if r.get("timing_source")})
    return {
        "n_warm": warm, "n_cold": cold, "n_unknown": unknown,
        "load_max": max(loads) if loads else None,
        "timing_sources": sources,
    }


def _monitor_peaks(mdir: Path) -> Dict[str, Optional[float]]:
    rows = read_jsonl(mdir / "metrics.jsonl")
    mem_max: List[float] = []
    avail_min: List[float] = []
    comp_max: List[float] = []
    swap_series: List[float] = []
    for r in rows:
        m = r.get("memory") or {}
        sw = r.get("swap") or {}
        if _finite(m.get("used_gib_approx")):
            mem_max.append(float(m["used_gib_approx"]))
        if _finite(m.get("available_gib_approx")):
            avail_min.append(float(m["available_gib_approx"]))
        if _finite(m.get("compressor_stored_gib")):
            comp_max.append(float(m["compressor_stored_gib"]))
        if _finite(sw.get("used_mib")):
            swap_series.append(float(sw["used_mib"]))
    return {
        "mem_used_gib_max": max(mem_max) if mem_max else None,
        "available_gib_min": min(avail_min) if avail_min else None,
        "swap_used_mib_max": max(swap_series) if swap_series else None,
        "swap_delta_mib": (round(max(swap_series) - swap_series[0], 1)
                           if len(swap_series) >= 2 else None),
        "compressor_stored_gib_max": max(comp_max) if comp_max else None,
    }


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
    errors = sorted({str(r.get("error"))[:80] for r in fail})[:5]
    # sweep 档后判据写下的内存污染标记（tools/stress_sweep_t2v.sh）：
    # 看门狗中止 / Δswapins 超阈值 / excess 超阈值。存在即在错误摘要里显式标出。
    mem_verdict = None
    marker = unit_dir / "mem_contaminated.json"
    if marker.exists():
        mem_verdict = "mem_contaminated"
        try:
            mk = json.loads(marker.read_text(encoding="utf-8"))
            mem_verdict = str(mk.get("verdict") or mem_verdict)
            errors = errors + ["内存污染: {} (Δswapins={} 页, excess={}s)".format(
                mem_verdict, mk.get("swapin_pages", "NA"), mk.get("excess_s", "NA"))]
        except (ValueError, OSError):
            errors = errors + ["内存污染: 标记文件解析失败"]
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
        "video_sec_per_hour": _mean([_video_sec_per_hour(r) for r in ok]),
        "errors": errors,
        "mem_verdict": mem_verdict,
        "monitor": _monitor_means(unit_dir / "monitor"),
        "peaks": _monitor_peaks(unit_dir / "monitor"),
        "segments": _segment_means(ok),
        "warm": _warm_stats(ok),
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

    def _series_for(getter):
        """三条折线（CPU / GPU / 带宽）共用 0% baseline 点；缺失值保持 None。"""
        series = []
        for r in ["cpu", "gpu", "bandwidth"]:
            points = [getter(u) for u in by_res[r]]
            if baseline_units:
                points = [getter(baseline_units[0])] + points
            series.append({"name": RESOURCE_LABEL[r], "color": SERIES_COLOR[r], "points": points})
        return series

    def _metric_chart(title, getter, y_label, fmt):
        series = _series_for(getter)
        if not any(_finite(pt) for sr in series for pt in sr["points"]):
            return ""  # 该指标全为 N/A（如生图没有 num_frames/fps）→ 不出图
        return line_chart_svg(title, series, metric_tier_x, y_label, value_fmt=fmt)

    chart = _metric_chart(
        "端到端耗时 vs 档位（CPU / GPU / 带宽，0% = 无压测对照）",
        lambda u: u["e2e"], "端到端耗时 (s)", lambda v: f"{v:.2f} s")

    # 其它关键指标：与端到端图同口径（横轴档位、三条折线、0% = baseline）
    extra_specs = [
        ("文本编码耗时 text_encode_s vs 档位（CPU / GPU / 带宽，0% = 无压测对照）",
         lambda u: u["segments"].get("text_encode_s"), "text_encode_s (s)", lambda v: f"{v:.2f} s"),
        ("首步耗时 first_step_s vs 档位（CPU / GPU / 带宽，0% = 无压测对照）",
         lambda u: u["segments"].get("first_step_s"), "first_step_s (s)", lambda v: f"{v:.2f} s"),
        ("去噪单步均值 denoise_step_s vs 档位（CPU / GPU / 带宽，0% = 无压测对照）",
         lambda u: u["segments"].get("denoise_step_s"), "denoise_step_s (s)", lambda v: f"{v:.2f} s"),
        ("视频产出率 video_sec_per_hour vs 档位（CPU / GPU / 带宽，0% = 无压测对照）",
         lambda u: u.get("video_sec_per_hour"), "video_sec_per_hour (秒视频/小时)", lambda v: f"{v:.3f} s/h"),
    ]
    extra_charts = []
    for title, getter, y_label, fmt in extra_specs:
        svg = _metric_chart(title, getter, y_label, fmt)
        if svg:
            extra_charts.append(f"<div>{svg}</div>")
    extra_charts_html = "".join(extra_charts)

    # 档位明细表
    show_video_rate = task == "t2v"
    detail_head = ("<tr><th>单元</th><th>资源</th><th>档位</th><th>题目</th><th>成功</th><th>失败</th>"
                   "<th>端到端均值 (s)</th><th>加载均值 (s)</th><th>条/分钟</th>"
                   + ("<th>视频秒/小时</th>" if show_video_rate else "")
                   + "<th>错误摘要</th></tr>")
    detail_rows = []
    for u in sorted(units, key=lambda x: (ORDER[x["resource"]], x["tier"])):
        err = "; ".join(u["errors"]) if u["errors"] else "—"
        detail_rows.append(
            f"<tr><td>{u['name']}</td><td>{RESOURCE_LABEL[u['resource']]}</td><td>{u['tier']:g}</td>"
            f"<td>{u['n_workload']}</td><td>{u['n_ok']}</td><td>{u['n_fail']}</td>"
            f"<td><b>{_f(u['e2e'])}</b></td><td>{_f(u['load'])}</td>"
            f"<td>{_f(u['items_per_min'], 3)}</td>"
            + (f"<td>{_f(u.get('video_sec_per_hour'), 3)}</td>" if show_video_rate else "")
            + f"<td class=\"muted\">{_esc(err)}</td></tr>"
        )

    # 资源监控表
    mon_head = ("<tr><th>单元</th><th>CPU used%</th><th>内存已用均值 (GiB)</th><th>内存占比</th>"
                "<th>内存峰值 (GiB)</th><th>available 最低 (GiB)</th><th>swap 峰值 (MiB)</th>"
                "<th>Δswap (MiB)</th><th>compressor 峰值 (GiB)</th>"
                "<th>GPU 占用%</th><th>stressor 达成</th></tr>")
    mon_rows = []
    for u in sorted(units, key=lambda x: (ORDER[x["resource"]], x["tier"])):
        mon = u["monitor"]
        st = u["stressor"]
        achieved = "—"
        if u["resource"] == "cpu" and st["cpu_percent"] is not None:
            achieved = f"CPU {st['cpu_percent']:.0f}%"
        elif u["resource"] == "gpu" and st["gpu_duty"] is not None:
            achieved = f"GPU duty {st['gpu_duty']:.2f}"
        elif u["resource"] == "bandwidth" and st["bw_measured_gb_s"] is not None:
            achieved = f"{st['bw_measured_gb_s']:.0f} GB/s"
            if st.get("bw_cpu_gb_s") is not None and st.get("bw_gpu_gb_s") is not None:
                achieved += (f"（CPU {st['bw_cpu_gb_s']:.0f} + GPU {st['bw_gpu_gb_s']:.0f}）")
        elif u["resource"] == "baseline":
            achieved = "无压测"
        pk = u["peaks"]
        mon_rows.append(
            f"<tr><td>{u['name']}</td><td>{_f(mon['cpu_used_pct'], 1)}</td>"
            f"<td>{_f(mon['mem_used_gib'], 1)}</td><td>{_f(mon['mem_used_pct'], 1)}%</td>"
            f"<td>{_f(pk['mem_used_gib_max'], 1)}</td><td>{_f(pk['available_gib_min'], 1)}</td>"
            f"<td>{_f(pk['swap_used_mib_max'], 0)}</td><td>{_f(pk['swap_delta_mib'], 0)}</td>"
            f"<td>{_f(pk['compressor_stored_gib_max'], 1)}</td>"
            f"<td>{_f(mon['gpu_usage_pct'], 1)}</td><td>{_esc(achieved)}</td></tr>"
        )

    seg_head = ("<tr><th>单元</th><th>load_s</th><th>text_encode_s</th><th>first_step_s</th>"
                "<th>denoise 均值 (s)</th><th>首步/稳态</th>"
                "<th>高噪 step p50/p95 (s)</th><th>低噪 step p50/p95 (s)</th>"
                "<th>专家切换 (s)</th><th>VAE 解码 (s)</th><th>编码落盘 (s)</th>"
                "<th>热启动校验</th><th>计时来源</th></tr>")
    seg_rows = []
    for u in sorted(units, key=lambda x: (ORDER[x["resource"]], x["tier"])):
        sg = u["segments"]
        w = u["warm"]
        warm_txt = f"热 {w['n_warm']} / 冷 {w['n_cold']} / 未知 {w['n_unknown']}"
        src = ", ".join(w["timing_sources"]) if w["timing_sources"] else "—"
        seg_rows.append(
            f"<tr><td>{u['name']}</td><td>{_f(sg['load_s'])}</td><td>{_f(sg['text_encode_s'])}</td>"
            f"<td>{_f(sg['first_step_s'])}</td><td>{_f(sg['denoise_step_s'])}</td>"
            f"<td>{_f(sg['first_step_ratio'])}</td>"
            f"<td>{_f(sg['denoise_high_step_p50_s'])} / {_f(sg['denoise_high_step_p95_s'])}</td>"
            f"<td>{_f(sg['denoise_low_step_p50_s'])} / {_f(sg['denoise_low_step_p95_s'])}</td>"
            f"<td>{_f(sg['expert_switch_s'])}</td><td>{_f(sg['vae_decode_s'])}</td>"
            f"<td>{_f(sg['save_s'])}</td><td>{_esc(warm_txt)}</td><td>{_esc(src)}</td></tr>"
        )
    n_cold_total = sum(u["warm"]["n_cold"] for u in units)
    n_unknown_total = sum(u["warm"]["n_unknown"] for u in units)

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
<div class="callout info"><b>数据口径：</b>端到端耗时 = 该档全部成功记录的 <code>end_to_end_s</code> 均值；加载耗时生图取 <code>model_load_s</code>、生视频取 <code>load_s</code>；条/分钟 = 60 / 端到端均值（单并发，一条 = 一张图 / 一条视频）。分段计时与逐步耗时来自 <code>/ws</code> 事件（<code>timing_source=ws_events</code>），取不到时显示 N/A，不补 0。预热条落在 <code>prewarm/</code>，不计入任何档位。</div>
</section>

<section>
<h2>二、端到端耗时 vs 档位（核心）</h2>
<p class="muted">同图三条折线 = CPU / GPU / 带宽；X = 目标档位百分比；Y = 该档端到端耗时均值（秒）。<b>0% 点为 baseline 无压测对照</b>，三条折线共用该点。鼠标悬停查看数值。</p>
<div>{chart}</div>
<h3>档位明细表</h3>
<div class="table-wrap"><table>{detail_head}{''.join(detail_rows)}</table></div>
</section>

<section>
<h2>三、其它关键指标 vs 档位</h2>
<p class="muted">与上图同口径：三条折线 = CPU / GPU / 带宽；X = 目标档位百分比；<b>0% 点为 baseline 无压测对照</b>，三条折线共用该点。鼠标悬停查看数值；取不到的分段字段保持 N/A，不补 0（缺线）。</p>
<div>{extra_charts_html}</div>
<div class="callout info"><b>口径：</b><code>text_encode_s</code> = UMT5 文本编码耗时；<code>first_step_s</code> = 高噪专家第 1 步耗时（含首步权重载入/调度）；<code>denoise_step_s</code> = 全部去噪步的均值（steps 步）；<code>video_sec_per_hour</code> = (num_frames / fps) ÷ end_to_end_s × 3600，即每小时产出多少秒视频（本轮 33 帧 / 16 fps ≈ 2.06 s 一条）。</div>
</section>

<section>
<h2>四、分段计时与热启动校验（主指标）</h2>
<p class="muted">分段与逐步耗时来自 ComfyUI <code>/ws</code> 的 executing / progress 事件；<code>first_step_s</code> 对应文本线的 prefill 侧，<code>denoise_*_step_p50/p95</code> 对应 decode 侧。</p>
<div class="table-wrap"><table>{seg_head}{''.join(seg_rows)}</table></div>
<div class="callout {'warn' if (n_cold_total or n_unknown_total) else 'info'}"><b>热启动校验（双判据）：</b>loader 节点一定会执行且<b>不含权重真正载入</b>（权重在首个采样步内载入），因此同时看 <code>load_s ≤ --warm-load-threshold</code> 与 <code>first_step_s / 高噪 step p50 ≤ --warm-first-step-ratio</code>（首步/稳态列）。本轮含冷启动代价（非热态）记录 {n_cold_total} 条、未知 {n_unknown_total} 条；非热态档位的 e2e 与吞吐不可与其余档位直接比较，需扣除冷启动代价或重跑。</div>
</section>

<section>
<h2>五、资源监控（均值 + 峰值）</h2>
<div class="table-wrap"><table>{mon_head}{''.join(mon_rows)}</table></div>
<div class="callout warn"><b>说明：</b>stressor 达成值为该档 stressor_status.jsonl 的均值；GPU/带宽档位表示压测 duty 强度，不是模型实时利用率。峰值为 monitor/metrics.jsonl 的极值（内存峰值、available 最低、swap 峰值与增量、compressor 峰值）。内存 / swap 与模型常驻占用的因果拆分需另备模型加载前基线，缺失时保持保守结论。</div>
</section>

<section>
<h2>六、结论与注意事项</h2>
<div class="callout info"><b>样本量限制：</b>本轮共 {total} 题（{len(units)} 档位单元），单并发 batch=1；档位结论以端到端耗时趋势与分段计时为主。</div>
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
