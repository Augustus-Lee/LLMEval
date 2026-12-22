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
  - ``--exclude <单元目录名>``（可重复或逗号分隔）：把指定档位单元（如内存换页严重的
    bandwidth_80）整体排除出 HTML 与 metrics；原始 sweep 数据不动，缺档位的折线断点不补 0。
  - video_sec_per_hour = (num_frames / fps) / end_to_end_s × 3600，即每小时产出多少秒视频；缺字段为 null。
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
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


def _num(v: Any) -> Optional[float]:
    """宽松数值解析：接受 int/float 与纯数字字符串（env.json 里 cpu_count 等是字符串）。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, str):
        try:
            x = float(v.strip())
        except ValueError:
            return None
        return x if math.isfinite(x) else None
    return None


def _pct(vals: List[float], p: float) -> Optional[float]:
    """最近秩分位数（p∈[0,1]）；空列表返回 None，不补 0。"""
    vals = sorted(float(v) for v in vals if _finite(v))
    if not vals:
        return None
    return vals[min(int(len(vals) * p), len(vals) - 1)]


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

GPU_IDLE_RESIDENCY_PCT = 10.0  # active residency 低于该值视为「GPU 空闲窗口」


def _monitor_means(mdir: Path) -> Dict[str, Any]:
    rows = read_jsonl(mdir / "metrics.jsonl")
    cpu, mem_gib, mem_pct, gpu_usage = [], [], [], []
    gpu_freq, gpu_power, gpu_eff, gpu_max_freq = [], [], [], []
    gpu_idle_power: List[float] = []
    gpu_idle_clusters: Dict[str, List[float]] = {}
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
        if _finite(g.get("gpu_freq_mhz")):
            gpu_freq.append(float(g["gpu_freq_mhz"]))
        if _finite(g.get("gpu_power_mw")):
            gpu_power.append(float(g["gpu_power_mw"]))
        if _finite(g.get("gpu_effective_utilization_percent")):
            gpu_eff.append(float(g["gpu_effective_utilization_percent"]))
        if _finite(g.get("gpu_max_freq_mhz")):
            gpu_max_freq.append(float(g["gpu_max_freq_mhz"]))
        # GPU 空闲窗口（文本编码等）：记录此时功耗与各 CPU 簇活跃度，作为「该阶段跑在 CPU」的证据
        if _finite(g.get("gpu_usage_percent")) and float(g["gpu_usage_percent"]) < GPU_IDLE_RESIDENCY_PCT:
            if _finite(g.get("gpu_power_mw")):
                gpu_idle_power.append(float(g["gpu_power_mw"]))
            for cname, cv in (g.get("cpu_clusters") or {}).items():
                if isinstance(cv, dict) and _finite(cv.get("residency_percent")):
                    gpu_idle_clusters.setdefault(str(cname), []).append(float(cv["residency_percent"]))
    return {
        "cpu_used_pct": _mean(cpu),
        "mem_used_gib": _mean(mem_gib),
        "mem_used_pct": _mean(mem_pct),
        "gpu_usage_pct": _mean(gpu_usage),
        # GPU active residency 在 denoise 期恒接近 100%，跨档无区分度；下面三项才有区分度
        "gpu_usage_pct_min": min(gpu_usage) if gpu_usage else None,
        "gpu_freq_mhz": _mean(gpu_freq),
        "gpu_max_freq_mhz": max(gpu_max_freq) if gpu_max_freq else None,
        "gpu_power_mw": _mean(gpu_power),
        "gpu_effective_utilization_pct": _mean(gpu_eff),
        "gpu_idle_power_mw": _mean(gpu_idle_power),
        "gpu_idle_cpu_clusters": {k: _mean(v) for k, v in gpu_idle_clusters.items()},
    }


def _stressor_means(unit_dir: Path) -> Dict[str, Any]:
    rows = read_jsonl(unit_dir / "stressor_status.jsonl")
    cpu, gpu_duty, bw, bw_cpu, bw_gpu = [], [], [], [], []
    targets: List[float] = []
    n_rows = 0
    n_converged = 0
    meta: Dict[str, Any] = {}
    for r in rows:
        n_rows += 1
        if r.get("converged") is True:
            n_converged += 1
        if _finite(r.get("target")):
            targets.append(float(r["target"]))
        a = r.get("achieved") or {}
        e = r.get("extra") or {}
        # 模式 / 内核参数在档内恒定，取第一条有效值即可
        for k in ("gpu_mode", "mem_mat_size", "comp_mat_size", "mem_iters", "comp_iters",
                  "cpu_workers"):
            if k not in meta and a.get(k) is not None:
                meta[k] = a[k]
        for k in ("measurement", "mode", "workers"):
            if k not in meta and e.get(k) is not None:
                meta["extra_" + k] = e[k]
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
            "bw_cpu_gb_s": _mean(bw_cpu), "bw_gpu_gb_s": _mean(bw_gpu),
            # 波动与收敛情况：只给均值会掩盖档内抖动
            "n_rows": n_rows,
            "converged_ratio": (n_converged / n_rows) if n_rows else None,
            "target": _mean(targets),
            "cpu_p5": _pct(cpu, 0.05), "cpu_p95": _pct(cpu, 0.95),
            "bw_p5": _pct(bw, 0.05), "bw_p95": _pct(bw, 0.95),
            "meta": meta}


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


def _read_json_opt(path: Path) -> Optional[Dict[str, Any]]:
    """容错读 JSON：缺文件 / 解析失败返回 None，不抛异常、不补 0。"""
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _res_wh(row: Dict[str, Any]) -> Any:
    """从记录取分辨率：优先 width/height，其次解析 resolution="1024x1024"。"""
    w, h = row.get("width"), row.get("height")
    if _finite(w) and _finite(h):
        return float(w), float(h)
    res = str(row.get("resolution") or "").lower()
    if "x" in res:
        a, b = res.split("x", 1)
        try:
            return float(a), float(b)
        except ValueError:
            return None, None
    return None, None


def _t2i_unit_metrics(unit_dir: Path, ok_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """生图专属的档内指标（只算成功记录；缺字段 → None，不补 0）。

    - 张/小时 = n_ok ÷ Σ end_to_end_s × 3600；MP/小时 = 张/小时 × (w×h ÷ 1e6)
    - step p50 / p95 的**档内中位数**（逐张取 p50/p95 后再取中位数）与**池化分位数**
      （把各张的 denoise_step_s_list 合并后取 p50/p95）
    - first_step_ratio 中位数、excess 均值/最大值、清理策略、像素指纹表
    """
    out: Dict[str, Any] = {
        "images_per_hour": None,
        "megapixels_per_hour": None,
        "step_p50_median_s": None,
        "step_p95_median_s": None,
        "step_p50_pooled_s": None,
        "step_p95_pooled_s": None,
        "first_step_ratio_median": None,
        "excess_mean_s": None,
        "excess_max_s": None,
        "ssim_mean": None,
        "psnr_mean": None,
        "image_cleanup": None,
        "pixel_sha256": {},
    }
    if not ok_rows:
        return out
    e2e = [float(r["end_to_end_s"]) for r in ok_rows if _finite(r.get("end_to_end_s"))]
    if e2e and sum(e2e) > 0:
        out["images_per_hour"] = len(e2e) / sum(e2e) * 3600.0
        wh = _res_wh(ok_rows[0])
        if wh[0] and wh[1]:
            out["megapixels_per_hour"] = out["images_per_hour"] * (wh[0] * wh[1] / 1e6)
    out["step_p50_median_s"] = _pct([r.get("denoise_step_p50_s") for r in ok_rows], 0.5)
    out["step_p95_median_s"] = _pct([r.get("denoise_step_p95_s") for r in ok_rows], 0.5)
    pooled: List[float] = []
    for r in ok_rows:
        lst = r.get("denoise_step_s_list")
        if isinstance(lst, list):
            pooled.extend(x for x in lst if _finite(x))
    if pooled:
        out["step_p50_pooled_s"] = _pct(pooled, 0.5)
        out["step_p95_pooled_s"] = _pct(pooled, 0.95)
    out["first_step_ratio_median"] = _pct([r.get("first_step_ratio") for r in ok_rows], 0.5)
    exc = [float(r["excess_s"]) for r in ok_rows if _finite(r.get("excess_s"))]
    if exc:
        out["excess_mean_s"] = sum(exc) / len(exc)
        out["excess_max_s"] = max(exc)
    out["ssim_mean"] = _mean([r.get("ssim_vs_baseline") for r in ok_rows])
    out["psnr_mean"] = _mean([r.get("psnr_vs_baseline") for r in ok_rows])
    cleanups = sorted({str(r.get("image_cleanup")) for r in ok_rows if r.get("image_cleanup")})
    out["image_cleanup"] = ",".join(cleanups) if cleanups else None
    out["pixel_sha256"] = {
        str(r.get("prompt_id")): str(r.get("pixel_sha256"))
        for r in ok_rows if r.get("prompt_id") and r.get("pixel_sha256")
    }
    return out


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
    run_summary = (_read_json_opt(unit_dir / "bench" / "run_summary.json")
                   or _read_json_opt(unit_dir / "run_summary.json"))
    mem_metrics = _read_json_opt(unit_dir / "mem_metrics.json")
    return {
        "name": name,
        "resource": resource,
        "tier": tier,
        "is_recheck": name.endswith("_recheck"),
        "t2i": _t2i_unit_metrics(unit_dir, ok),
        "run_summary": run_summary,
        "mem_metrics": mem_metrics,
        "task": rows[0].get("task") if rows else None,
        "start": m.get("start"),
        "end": m.get("end"),
        "start_seq": m.get("start_seq"),
        "end_seq": m.get("end_seq"),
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


def load_env(root: Path) -> Dict[str, Any]:
    """读取 sweep 根目录的 env.json（机器 / 引擎 / 权重 / 参数留档）；缺失或损坏返回 {}。"""
    p = root / "env.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def parse_sweep_header(root: Path) -> Dict[str, str]:
    """解析 run.log 的 [sweep] 行（key=value），供报告开头的评测配置说明使用。"""
    out: Dict[str, str] = {}
    p = root / "run.log"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("[sweep]"):
            continue
        for tok in line[len("[sweep]"):].split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


_PM_HEADER_RE = re.compile(
    rb"\*\*\* Sampled system activity \((\w{3} \w{3} +\d+ \d{2}:\d{2}:\d{2} \d{4} [+-]\d{4})\)")


def powermetrics_summary(path: Path) -> Optional[Dict[str, Any]]:
    """统计 powermetrics 文本的采样数与首末时刻（用于「GPU 数据来源」行）。"""
    if not path.exists():
        return None
    n = 0
    first = last = None
    try:
        with open(path, "rb") as f:
            for line in f:
                m = _PM_HEADER_RE.search(line)
                if m:
                    n += 1
                    ts = m.group(1).decode("ascii", "replace")
                    if first is None:
                        first = ts
                    last = ts
    except OSError:
        return None
    if not n or first is None or last is None:
        return None

    def _hms(ts: str) -> str:
        parts = ts.split()
        return parts[3] if len(parts) >= 4 else ts

    return {"n_samples": n, "first": _hms(first), "last": _hms(last),
            "first_full": first, "last_full": last}


def _first_workload_row(unit_dir: Path) -> Dict[str, Any]:
    rows = read_jsonl(unit_dir / "workload.jsonl")
    return rows[0] if rows and isinstance(rows[0], dict) else {}


def _monitor_stats(unit_dir: Path) -> Dict[str, Any]:
    """monitor 采样条数与采样间隔（最近秩中位数，秒）。"""
    rows = read_jsonl(unit_dir / "monitor" / "metrics.jsonl")
    ts = [float(r["timestamp"]) for r in rows if _finite(r.get("timestamp"))]
    deltas = [b - a for a, b in zip(ts, ts[1:]) if b >= a]
    return {"n_samples": len(rows), "interval_s": _pct(deltas, 0.5)}


def _gb(n: Any) -> str:
    v = _num(n)
    return f"{v / 1e9:.2f} GB" if v is not None else "N/A"


def _cfg_row(name: str, value: str) -> str:
    return f"<tr><td>{_esc(name)}</td><td>{value}</td></tr>"


def build_config_html(root: Path, units: List[Dict[str, Any]], run_id: str, task: str,
                      window: str,
                      powermetrics: Optional[Dict[str, Any]] = None) -> str:
    """报告开头的「评测配置」双栏表：模型 / 引擎 / 权重 / 参数 / 机器 / 窗口 / 口径。

    数据来源：root/env.json、run.log 的 [sweep] 行、各档 workload.jsonl 与
    monitor/metrics.jsonl；缺项显示 N/A 或整行省略，不臆测。
    """
    def _num_ok(v: Any) -> bool:
        return _num(v) is not None

    env = load_env(root)
    sweep = parse_sweep_header(root)
    meta = parse_run_log(root)
    wl: Dict[str, Any] = {}
    for u in units:
        wl = _first_workload_row(root / u["name"])
        if wl:
            break
    params = env.get("params") or {}
    comfy = env.get("comfyui") or {}

    left: List[str] = []

    # 目标模型 / 引擎
    model = sweep.get("model") or "N/A"
    engine: List[str] = []
    if comfy.get("comfyui_version"):
        engine.append(f"ComfyUI {_esc(str(comfy['comfyui_version']))}")
    if sweep.get("runtime"):
        engine.append(f"runtime={_esc(sweep['runtime'])}")
    devs = [str(d.get("name")) for d in (comfy.get("devices") or [])
            if isinstance(d, dict) and d.get("name")]
    if devs:
        engine.append("设备 " + _esc("/".join(devs)))
    wf = env.get("workflow") or {}
    if wf.get("path"):
        wf_txt = f"workflow={_esc(Path(str(wf['path'])).name)}"
        if wf.get("sha256"):
            wf_txt += f"（sha256 {_esc(str(wf['sha256'])[:12])}…）"
        engine.append(wf_txt)
    left.append(_cfg_row("目标模型 / 引擎",
                         _esc(model) + (" / " + "；".join(engine) if engine else "")))

    # 权重格式
    weights = [w for w in (env.get("weights") or [])
               if isinstance(w, dict) and w.get("path")]
    experts = [w for w in weights if "HighNoise" in str(w["path"]) or "LowNoise" in str(w["path"])]
    text_enc = [w for w in weights if "text_encoders" in str(w["path"])]
    vaes = [w for w in weights if "/vae/" in str(w["path"])]
    total = sum(float(w["size_bytes"]) for w in weights if _num_ok(w.get("size_bytes")))
    w_parts: List[str] = []
    if experts:
        same = all(_num_ok(w.get("size_bytes")) and float(w["size_bytes"]) == float(experts[0]["size_bytes"])
                   for w in experts)
        size_txt = (f"{_gb(experts[0]['size_bytes'])} × {len(experts)}" if same and len(experts) > 1
                    else " / ".join(_gb(w.get("size_bytes")) for w in experts))
        quant = str(wl.get("quantization") or "")
        w_parts.append(f"GGUF {_esc(quant)}（{'高噪 + 低噪双专家' if len(experts) > 1 else '单专家'}，{size_txt}）")
    if text_enc:
        w_parts.append(f"文本编码器 {_esc(Path(str(text_enc[0]['path'])).name)}（{_gb(text_enc[0].get('size_bytes'))}）")
    if vaes:
        w_parts.append(f"VAE {_esc(Path(str(vaes[0]['path'])).name)}（{_gb(vaes[0].get('size_bytes'))}）")
    if total > 0:
        w_parts.append(f"合计 ≈ {_gb(total)}")
    if w_parts:
        left.append(_cfg_row("权重格式", "；".join(w_parts)))

    # 生成参数
    p_bits: List[str] = []
    if _num_ok(wl.get("num_frames")):
        p_bits.append(f"{int(float(wl['num_frames']))} 帧")
    if _num_ok(wl.get("fps")):
        p_bits.append(f"{int(float(wl['fps']))} fps")
    if _num_ok(wl.get("width")) and _num_ok(wl.get("height")):
        res = f"（{_esc(str(wl['resolution']))}）" if wl.get("resolution") else ""
        p_bits.append(f"{int(float(wl['width']))}×{int(float(wl['height']))}{res}")
    if _num_ok(wl.get("steps")):
        steps = int(float(wl["steps"]))
        st = f"steps={steps}"
        if _num_ok(wl.get("split_step")):
            sp = int(float(wl["split_step"]))
            st += f"（split_step={sp} → 高噪 {sp} + 低噪 {steps - sp}）"
        p_bits.append(st)
    if _num_ok(wl.get("cfg_high")) and _num_ok(wl.get("cfg_low")):
        p_bits.append(f"cfg {float(wl['cfg_high']):g} / {float(wl['cfg_low']):g}")
    if wl.get("sampler") or wl.get("scheduler"):
        p_bits.append(_esc(f"{wl.get('sampler', '?')} + {wl.get('scheduler', '?')}"))
    if _num_ok(wl.get("shift")):
        p_bits.append(f"shift={float(wl['shift']):g}")
    if _num_ok(wl.get("batch_size")):
        p_bits.append(f"batch={int(float(wl['batch_size']))}")
    if _num_ok(wl.get("seed")):
        p_bits.append(f"seed={int(float(wl['seed']))}")
    if _num_ok(params.get("prewarm")):
        p_bits.append(f"预热 {int(float(params['prewarm']))} 条（不计入档位）")
    if p_bits:
        left.append(_cfg_row("生成参数", " / ".join(p_bits)))

    # 档位口径
    gpu_meta = next(((u["stressor"].get("meta") or {}) for u in units
                     if u["resource"] == "gpu" and (u["stressor"].get("meta") or {}).get("gpu_mode")), {})
    gpu_kern = ""
    if gpu_meta.get("mem_mat_size") and gpu_meta.get("comp_mat_size"):
        gpu_kern = (f"（{_esc(str(gpu_meta.get('gpu_mode', 'mixed')))} 双内核："
                    f"访存 matmul {gpu_meta['mem_mat_size']} + 算力 matmul {gpu_meta['comp_mat_size']}）")
    tiers_all = sorted({float(v["tier"]) for v in meta.values()
                        if v.get("resource") != "baseline" and _num_ok(v.get("tier"))})
    tier_txt = "/".join(f"{t:g}" for t in tiers_all) or "20/40/60/80"
    left.append(_cfg_row(
        "档位口径",
        f"baseline_0 为无压测对照；CPU 为整机 used% 目标档；GPU 为压测 duty 档{gpu_kern}；"
        f"带宽为 CPU+GPU 混合流式压测档（目标 {tier_txt}，解释时以实测带宽为准）；本轮无 memory 压测档"))

    # 机器
    m_bits: List[str] = []
    host = _esc(str(env["host"])) if env.get("host") else ""
    hw: List[str] = []
    if env.get("cpu_brand"):
        hw.append(_esc(str(env["cpu_brand"])))
    if _num_ok(env.get("cpu_count")):
        hw.append(f"{int(float(env['cpu_count']))} CPU")
    if _num_ok(env.get("gpu_cores")):
        hw.append(f"{int(float(env['gpu_cores']))} 核 GPU")
    if _num_ok(env.get("mem_bytes")):
        hw.append(f"{float(env['mem_bytes']) / 2 ** 30:.0f} GB")
    hw_txt = " / ".join(hw)
    if host and hw_txt:
        m_bits.append(f"{host}（{hw_txt}）")
    elif host:
        m_bits.append(host)
    elif hw_txt:
        m_bits.append(f"（{hw_txt}）")
    macos = str(env.get("macos") or "")
    mv = re.search(r"ProductVersion:\s*(\S+)", macos)
    mb = re.search(r"BuildVersion:\s*(\S+)", macos)
    if mv:
        m_bits.append("macOS " + _esc(mv.group(1)) + (f"（{_esc(mb.group(1))}）" if mb else ""))
    if env.get("python"):
        m_bits.append("Python " + _esc(str(env["python"])))
    if m_bits:
        left.append(_cfg_row("机器", "｜".join(m_bits)))

    right: List[str] = []

    # 正式评测窗口
    tz = ""
    m_tz = re.search(r"([+-]\d{2})(\d{2})$", str(env.get("captured_at") or ""))
    if m_tz:
        tz = f"UTC{m_tz.group(1)}:{m_tz.group(2)}"
    cross = "（跨日）" in window
    base_win = window.replace("（跨日）", "")
    right.append(_cfg_row(
        "正式评测窗口",
        _esc(base_win).replace("–", " – ")
        + "（" + ("跨日，" if cross else "") + (tz or "本地时区") + "）"))

    # 单元顺序（run.log 行序；被 --exclude 的档位显式标注，不静默消失）
    included = {u["name"] for u in units}
    ordered = sorted(((k, v) for k, v in meta.items() if v.get("start_seq") is not None),
                     key=lambda kv: kv[1]["start_seq"])
    groups: List[List[Any]] = []
    for k, v in ordered:
        res = str(v.get("resource") or k.split("_")[0])
        tier = str(v.get("tier"))
        if groups and groups[-1][0] == res:
            groups[-1][1].append(tier)
            if k in included:
                groups[-1][2].append(tier)
        else:
            groups.append([res, [tier], [tier] if k in included else []])
    order_parts = [f"{res} {'/'.join(inc)}" for res, _all, inc in groups if inc]
    dropped = [f"{res}_{t}" for res, all_t, inc in groups for t in all_t if t not in inc]
    order_txt = " → ".join(order_parts)
    if dropped:
        order_txt += f"（{'、'.join(dropped)} 未纳入本报告）"
    if order_txt:
        right.append(_cfg_row("单元顺序", _esc(order_txt)))

    # 每档题目数
    n_vals = [u["n_workload"] for u in units]
    if n_vals:
        n_txt = (f"固定 {min(n_vals)} 题 × {len(units)} 档位 = {sum(n_vals)} 次生成"
                 if min(n_vals) == max(n_vals)
                 else f"每档 {min(n_vals)}–{max(n_vals)} 题 × {len(units)} 档位 = {sum(n_vals)} 次生成")
        bits: List[str] = []
        if wl.get("benchmark") or wl.get("category"):
            bits.append(_esc(f"{wl.get('benchmark', '')} {wl.get('category', '')}".strip()))
        man = sweep.get("manifest") or (env.get("manifest") or {}).get("path")
        if man:
            bits.append(f"manifest={_esc(Path(str(man)).name)}")
        if wl.get("prompt_id"):
            bits.append(f"prompt_id={_esc(str(wl['prompt_id']))}")
        if _num_ok(wl.get("seed")):
            bits.append(f"seed={int(float(wl['seed']))}")
        if bits:
            n_txt += "（" + "；".join(bits) + "）"
        right.append(_cfg_row("每档题目数", n_txt))

    # GPU 数据来源
    if powermetrics:
        gpu_src = (f"powermetrics（{_esc(str(powermetrics['first']))}–{_esc(str(powermetrics['last']))}，"
                   f"{int(powermetrics['n_samples']):,} 个采样，覆盖评测窗口）")
    else:
        pm = sweep.get("powermetrics") or (env.get("powermetrics_file") or {}).get("path")
        gpu_src = "powermetrics（monitor 跟随解析"
        if pm:
            gpu_src += f"；run.log 记录 {_esc(Path(str(pm)).name)}"
        gpu_src += "）"
    right.append(_cfg_row("GPU 数据来源", gpu_src))

    # 机器监控
    stats = [_monitor_stats(root / u["name"]) for u in units]
    ns = [s["n_samples"] for s in stats if s.get("n_samples")]
    iv = [float(s["interval_s"]) for s in stats if _num_ok(s.get("interval_s"))]
    mon_txt = "每档独立 monitor"
    inner: List[str] = []
    if iv:
        inner.append(f"约 {min(iv):.1f} s 采样" if abs(min(iv) - max(iv)) < 0.05
                     else f"约 {min(iv):.1f}–{max(iv):.1f} s 采样")
    if ns:
        inner.append(f"每档 {min(ns):,}–{max(ns):,} 个样本" if min(ns) != max(ns)
                     else f"每档 {ns[0]:,} 个样本")
    if inner:
        mon_txt += "（" + "，".join(inner) + "）"
    mon_txt += " + powermetrics"
    swap_max = [u["peaks"]["swap_used_mib_max"] for u in units
                if _num_ok(u["peaks"].get("swap_used_mib_max"))]
    dswap = [u["peaks"]["swap_delta_mib"] for u in units
             if _num_ok(u["peaks"].get("swap_delta_mib"))]
    if swap_max:
        mon_txt += f"；swap used 峰值 {min(swap_max):.0f}–{max(swap_max):.0f} MiB"
    if dswap:
        mon_txt += f"，Δswap {min(dswap):.0f}–{max(dswap):.0f} MiB"
    right.append(_cfg_row("机器监控", mon_txt))

    # 未纳入档位说明（--exclude）：档后判据留下 mem_contaminated.json 时按内存换页说明
    excl_note = ""
    if dropped:
        paged: List[str] = []
        for name in dropped:
            marker = root / name / "mem_contaminated.json"
            if not marker.exists():
                continue
            try:
                verdict = json.loads(marker.read_text(encoding="utf-8")).get("verdict")
            except (ValueError, OSError):
                verdict = None
            if verdict in ("mem_swapin", "mem_excess", "mem_abort"):
                paged.append(name)
        if paged:
            bits = [f"{_esc('、'.join(paged))} 未纳入本报告：资源竞争过大导致内存换页，"
                    "该档评测数据失真，故不纳入"]
        else:
            bits = [f"{_esc('、'.join(dropped))} 未纳入本报告"]
        bw_dropped = [d for d in dropped if d.startswith("bandwidth_")]
        bw_kept = sorted(float(u["tier"]) for u in units if u["resource"] == "bandwidth")
        if paged and bw_dropped and bw_kept:
            bits.append(f"再次评测仍可能触发内存换页，故带宽最高档位取到 bandwidth_{bw_kept[-1]:g}")
        excl_note = ('<div class="callout warn"><b>未纳入档位说明：</b>'
                     + "；".join(bits) + "。</div>\n")

    if not left and not right:
        return ""
    return ('<section>\n<h2>一、评测配置（模型 / 引擎 / 机器 / 权重 / 口径）</h2>\n'
            '<div class="grid2">'
            f'<div class="table-wrap"><table><tr><th>项目</th><th>值</th></tr>{"".join(left)}</table></div>'
            f'<div class="table-wrap"><table><tr><th>项目</th><th>值</th></tr>{"".join(right)}</table></div>'
            '</div>\n' + excl_note + '</section>\n')


def parse_run_log(root: Path) -> Dict[str, Dict[str, Any]]:
    """解析 run.log 的 [unit] 行。

    每档记录 start / end 时刻（HH:MM:SS）以及它们在日志中的行序 ``*_seq``，
    供 _window_from_meta 按时间先后取首尾（跨零点时字典序 min/max 会取错）。
    """
    meta: Dict[str, Dict[str, Any]] = {}
    p = root / "run.log"
    if not p.exists():
        return meta
    starts: Dict[str, str] = {}
    start_seqs: Dict[str, int] = {}
    seq = 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("[unit]"):
            continue
        seq += 1
        parts = line.split()
        if len(parts) >= 5 and parts[1] in ORDER:
            res, tier = parts[1], parts[2]
            key = f"{res}_{tier}"
            if " start " in line:
                # 时刻取 start 之后的第一个 token：旧日志 start 在行尾，新日志行尾
                # 还有 attempt=N，取 parts[-1] 会把 "attempt=1" 当成开始时刻。
                try:
                    starts[key] = parts[parts.index("start") + 1]
                except (ValueError, IndexError):
                    continue
                start_seqs[key] = seq
            elif " end " in line:
                m = meta.setdefault(key, {"resource": res, "tier": tier})
                try:
                    end_i = parts.index("end")
                    m["end"] = parts[end_i + 1]
                except ValueError:
                    m["end"] = ""
                m["start"] = starts.get(key)
                m["start_seq"] = start_seqs.get(key)
                m["end_seq"] = seq
    return meta


# ---------------------------------------------------------------------------
# HTML 组装
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}$")


def _fmt_window(first: str, last: str, run_id: str) -> str:
    # 跨零点时 end 的字典序会小于 start，必须显式标注，避免被读成同一天
    cross = "（跨日）" if (_TIME_RE.match(first) and _TIME_RE.match(last) and last < first) else ""
    if len(run_id) >= 8 and run_id[:8].isdigit():
        return f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]} {first}–{last}{cross}"
    return f"{first}–{last}{cross}"


def _window(units: List[Dict[str, Any]], run_id: str) -> str:
    """兜底窗口（无 run.log 行序时）：按时刻字典序取首尾，仅适用不跨零点的小时制。"""
    starts = [str(u["start"]) for u in units if u.get("start")]
    ends = [str(u["end"]) for u in units if u.get("end")]
    return _fmt_window(min(starts) if starts else "", max(ends) if ends else "", run_id)


def _window_from_meta(units: List[Dict[str, Any]], meta: Dict[str, Dict[str, Any]],
                      run_id: str) -> Optional[str]:
    """正式评测窗口 = 纳入报告的单元里最早的 start → 最晚的 end。

    按 run.log 行序（seq）而非时刻字典序取首尾，跨零点（如 22:40 → 次日 08:21）
    不会被字典序误导；被 --exclude 的单元不参与。取不到时返回 None 走 _window 兜底。
    """
    starts: List[tuple] = []
    ends: List[tuple] = []
    for u in units:
        m = meta.get(u["name"], {})
        if m.get("start") and m.get("start_seq") is not None:
            starts.append((int(m["start_seq"]), str(m["start"])))
        if m.get("end") and m.get("end_seq") is not None:
            ends.append((int(m["end_seq"]), str(m["end"])))
    if not starts or not ends:
        return None
    return _fmt_window(min(starts)[1], max(ends)[1], run_id)


def _sorted_units(units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(units, key=lambda x: (ORDER.get(x["resource"], 99), x["tier"], x["name"]))


def _t2i_metrics_table_html(units: List[Dict[str, Any]]) -> str:
    """生图专属指标表：吞吐 / step 分位 / 冷热判据 / 清理策略 / 一致性二级判据。"""
    head = ("<tr><th>单元</th><th>张/小时</th><th>MP/小时</th>"
            "<th>step p50 中位 (s)</th><th>step p95 中位 (s)</th>"
            "<th>池化 p50 (s)</th><th>池化 p95 (s)</th>"
            "<th>first_step_ratio 中位</th><th>excess 均值 (s)</th><th>excess 最大 (s)</th>"
            "<th>first_image_ratio</th><th>tier_is_warm</th><th>model_load_s (s)</th>"
            "<th>清理策略</th><th>SSIM</th><th>PSNR</th></tr>")
    rows = []
    for u in _sorted_units(units):
        m = u.get("t2i") or {}
        rs = u.get("run_summary") or {}
        warm = rs.get("tier_is_warm")
        warm_txt = "是" if warm is True else ("否" if warm is False else "N/A")
        rows.append(
            f"<tr><td>{_esc(u['name'])}</td>"
            f"<td>{_f(m.get('images_per_hour'), 2)}</td>"
            f"<td>{_f(m.get('megapixels_per_hour'), 2)}</td>"
            f"<td>{_f(m.get('step_p50_median_s'), 2)}</td>"
            f"<td>{_f(m.get('step_p95_median_s'), 2)}</td>"
            f"<td>{_f(m.get('step_p50_pooled_s'), 2)}</td>"
            f"<td>{_f(m.get('step_p95_pooled_s'), 2)}</td>"
            f"<td>{_f(m.get('first_step_ratio_median'), 2)}</td>"
            f"<td>{_f(m.get('excess_mean_s'), 2)}</td>"
            f"<td>{_f(m.get('excess_max_s'), 2)}</td>"
            f"<td>{_f(_num(rs.get('first_image_ratio')), 3)}</td>"
            f"<td>{warm_txt}</td>"
            f"<td>{_f(_num(rs.get('model_load_s')), 3)}</td>"
            f"<td>{_esc(m.get('image_cleanup') or 'N/A')}</td>"
            f"<td>{_f(m.get('ssim_mean'), 4)}</td>"
            f"<td>{_f(m.get('psnr_mean'), 2)}</td></tr>")
    return ("<section>\n<h2>生图专属指标（吞吐 / step 分位 / 冷热判据）</h2>\n"
            "<p class=\"muted\">张/小时 = n_ok ÷ Σ end_to_end_s × 3600；MP/小时 = 张/小时 × 分辨率百万像素；"
            "step p50/p95 中位 = 逐张取分位后再取档内中位数；池化 = 合并各张 <code>denoise_step_s_list</code> 后取分位；"
            "<code>first_image_ratio</code> / <code>tier_is_warm</code> / <code>model_load_s</code> 来自 "
            "<code>bench/run_summary.json</code>；SSIM / PSNR 缺字段时为 N/A（不补 0）。</p>\n"
            f"<div class=\"table-wrap\"><table>{head}{''.join(rows)}</table></div>\n"
            "<div class=\"callout warn\"><b>注意：</b><code>model_load_s</code> 是 mmap 惰性加载的构造耗时，"
            "<b>不代表</b> 36 GB 权重的真实换入代价（真实代价摊到首图首步）；逐张 <code>is_warm</code> 与档级 "
            "<code>tier_is_warm</code> 可能互相矛盾（实测 1024²/30 步：档级 true、逐张 0/10），两者都只作标注，不拦截。</div>\n"
            "</section>\n")


def _mem_observe_table_html(units: List[Dict[str, Any]]) -> str:
    """内存观测表（只记录、不拦截）；没有任何 mem_metrics.json 时不出表，老数据不受影响。"""
    if not any(u.get("mem_metrics") for u in units):
        return ""
    head = ("<tr><th>单元</th><th>档前门槛 met</th><th>available (GiB)</th><th>wired (GiB)</th>"
            "<th>Δswapins (页)</th><th>excess 均值 (s)</th><th>excess 最大 (s)</th>"
            "<th>低水位观测</th><th>flags</th></tr>")
    rows = []
    for u in _sorted_units(units):
        mm = u.get("mem_metrics") or {}
        gate = mm.get("gate") or {}
        met = gate.get("met")
        met_txt = "是" if met is True else ("否" if met is False else "N/A")
        wd = mm.get("watchdog_low_mem_observed")
        wd_txt = "是" if wd is True else ("否" if wd is False else "N/A")
        flags = mm.get("flags") or []
        flags_txt = ", ".join(str(x) for x in flags) if flags else "—"
        rows.append(
            f"<tr><td>{_esc(u['name'])}</td><td>{met_txt}</td>"
            f"<td>{_esc(gate.get('avail_gib', 'N/A'))}</td><td>{_esc(gate.get('wired_gib', 'N/A'))}</td>"
            f"<td>{_esc(mm.get('swapin_pages', 'N/A'))}</td>"
            f"<td>{_esc(mm.get('excess_mean_s', 'N/A'))}</td><td>{_esc(mm.get('excess_max_s', 'N/A'))}</td>"
            f"<td>{wd_txt}</td><td>{_esc(flags_txt)}</td></tr>")
    return ("<section>\n<h2>内存观测（只记录、不拦截）</h2>\n"
            "<p class=\"muted\">来自 sweep 写入的 <code>&lt;unit&gt;/mem_metrics.json</code>：档前门槛采样、档内低水位观测、"
            "档后 Δswapins 与 excess 全部<b>只记录</b> —— 不跳档、不杀 bench、不保留 contaminated_ 现场、不重跑、不跳过任何档位。</p>\n"
            f"<div class=\"table-wrap\"><table>{head}{''.join(rows)}</table></div>\n</section>\n")


def _pixel_consistency_html(units: List[Dict[str, Any]]) -> str:
    """跨档画面一致性（一级判据 = pixel_sha256）。没有 baseline 或没有像素指纹时不出表。"""
    base = next((u for u in units if u["resource"] == "baseline"), None)
    base_map = ((base or {}).get("t2i") or {}).get("pixel_sha256") or {}
    if not base_map:
        return ""
    rows = []
    for pid in sorted(base_map):
        same: List[str] = []
        diff: List[str] = []
        for u in _sorted_units(units):
            m = (u.get("t2i") or {}).get("pixel_sha256") or {}
            if pid not in m:
                continue
            if m[pid] == base_map[pid]:
                same.append(u["name"])
            else:
                diff.append(f"{u['name']}({m[pid][:12]})")
        total = len(same) + len(diff)
        rows.append(
            f"<tr><td>{_esc(pid)}</td><td><code>{_esc(base_map[pid][:12])}</code></td>"
            f"<td>{len(same)}/{total}</td>"
            f"<td>{_esc('、'.join(diff)) if diff else '—'}</td></tr>")
    return ("<section>\n<h2>画面一致性（pixel_sha256 跨档）</h2>\n"
            "<p class=\"muted\">一级判据：同 <code>prompt_id</code> 跨档比较像素指纹（PIL <code>tobytes()</code> 的 sha256）。"
            "全一致 → 竞争不改变画面，质量线只需在 baseline 评一次；不一致再看二级判据 SSIM / PSNR（见「生图专属指标」表）。</p>\n"
            "<div class=\"table-wrap\"><table><tr><th>prompt_id</th><th>baseline 指纹</th>"
            f"<th>一致档数</th><th>不一致单元（指纹）</th></tr>{''.join(rows)}</table></div>\n"
            "<div class=\"callout info\"><b>口径：</b>必须关闭 EXIF/元数据嵌入（<code>ImageUtil.embed_metadata_enabled=False</code>），"
            "否则同像素文件的 sha256 也会不同；<code>output_sha256</code> 只是文件字节指纹，<b>不得</b>当画质判据。</div>\n"
            "</section>\n")


def _recheck_table_html(recheck_units: Optional[List[Dict[str, Any]]]) -> str:
    """复测单元（*_recheck）：不进主序列与折线，仅供漂移对照。"""
    if not recheck_units:
        return ""
    head = ("<tr><th>单元</th><th>资源</th><th>档位</th><th>题目</th><th>成功</th>"
            "<th>端到端均值 (s)</th><th>说明</th></tr>")
    rows = []
    for u in _sorted_units(recheck_units):
        rows.append(
            f"<tr><td>{_esc(u['name'])}</td>"
            f"<td>{_esc(RESOURCE_LABEL.get(u['resource'], u['resource']))}</td>"
            f"<td>{u['tier']:g}%</td><td>{u['n_workload']}</td><td>{u['n_ok']}</td>"
            f"<td>{_f(u.get('e2e'), 2)}</td>"
            f"<td>复测单元：不进主序列，仅供漂移对照</td></tr>")
    return ("<section>\n<h2>复测单元（*_recheck）</h2>\n"
            "<p class=\"muted\">复测单元不参与主序列与折线，仅用于对照漂移 / swap 累积。</p>\n"
            f"<div class=\"table-wrap\"><table>{head}{''.join(rows)}</table></div>\n</section>\n")


def build_html(units: List[Dict[str, Any]], task: str, run_id: str, out_html: Path,
               window: Optional[str] = None,
               theoretical_bw_gb_s: Optional[float] = None,
               root: Optional[Path] = None,
               powermetrics: Optional[Dict[str, Any]] = None,
               recheck_units: Optional[List[Dict[str, Any]]] = None) -> None:
    task_label = "生图" if task == "t2i" else "生视频"
    by_res = {r: sorted([u for u in units if u["resource"] == r], key=lambda u: u["tier"]) for r in ["cpu", "gpu", "bandwidth"]}
    total = sum(u["n_workload"] for u in units)
    total_ok = sum(u["n_ok"] for u in units)
    total_fail = sum(u["n_fail"] for u in units)
    if window is None:
        window = _window(units, run_id)
    config_html = (build_config_html(root, units, run_id, task, window, powermetrics)
                   if root is not None else "")

    cards = (
        f'<div class="card"><div class="card-num">{total}</div><div class="card-label">题目数（workload）</div></div>'
        f'<div class="card"><div class="card-num">{len(units)}</div><div class="card-label">档位单元</div></div>'
        f'<div class="card"><div class="card-num">{total_ok}</div><div class="card-label">成功</div></div>'
        f'<div class="card"><div class="card-num">{total_fail}</div><div class="card-label">失败</div></div>'
        f'<div class="card"><div class="card-num">{window}</div><div class="card-label">正式评测窗口</div></div>'
        f'<div class="card"><div class="card-num">batch=1</div><div class="card-label">并发</div></div>'
    )

    baseline_units = [u for u in units if u["resource"] == "baseline"]
    # 横轴取本次纳入报告的档位并集（--exclude 掉某档后不再硬编码 4 档）；
    # 某资源缺某档 → 该点为 None（折线断开，不补 0、不与相邻档串位）。
    tiers = sorted({u["tier"] for u in units if u["resource"] != "baseline"})
    tier_x = [f"{t:g}%" for t in tiers]
    metric_tier_x = (["0%"] + tier_x) if baseline_units else tier_x

    def _series_for(getter):
        """三条折线（CPU / GPU / 带宽）共用 0% baseline 点；缺档位/缺失值保持 None。"""
        series = []
        for r in ["cpu", "gpu", "bandwidth"]:
            by_tier = {u["tier"]: u for u in by_res[r]}
            points = []
            for t in tiers:
                u = by_tier.get(t)
                points.append(getter(u) if u is not None else None)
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
                "<th>GPU 占用%</th><th>GPU 频率均值 (MHz)</th><th>GPU 功耗均值 (W)</th>"
                "<th>GPU 有效利用率</th><th>stressor 达成</th></tr>")
    mon_rows = []
    for u in sorted(units, key=lambda x: (ORDER[x["resource"]], x["tier"])):
        mon = u["monitor"]
        st = u["stressor"]
        smeta = st.get("meta") or {}
        spread_ok = (st.get("n_rows") or 0) >= 20  # 样本太少时 p5–p95 / converged 没有意义
        achieved = "—"
        if u["resource"] == "cpu" and st["cpu_percent"] is not None:
            achieved = f"CPU {st['cpu_percent']:.0f}%"
            bits = []
            if spread_ok and st.get("cpu_p5") is not None and st.get("cpu_p95") is not None:
                bits.append(f"p5–p95 {st['cpu_p5']:.0f}–{st['cpu_p95']:.0f}%")
            if spread_ok and st.get("converged_ratio") is not None:
                bits.append(f"converged {st['converged_ratio'] * 100:.0f}%")
            if bits:
                achieved += "（" + "，".join(bits) + "）"
        elif u["resource"] == "gpu" and st["gpu_duty"] is not None:
            achieved = f"GPU duty {st['gpu_duty']:.2f}"
            if smeta.get("gpu_mode"):
                achieved += f"（{smeta['gpu_mode']}"
                if smeta.get("mem_mat_size") and smeta.get("comp_mat_size"):
                    achieved += f"：访存 {smeta['mem_mat_size']} + 算力 {smeta['comp_mat_size']}"
                achieved += "）"
        elif u["resource"] == "bandwidth" and st["bw_measured_gb_s"] is not None:
            achieved = f"{st['bw_measured_gb_s']:.0f} GB/s"
            if st.get("bw_cpu_gb_s") is not None and st.get("bw_gpu_gb_s") is not None:
                achieved += (f"（CPU {st['bw_cpu_gb_s']:.0f} + GPU {st['bw_gpu_gb_s']:.0f}）")
            bits = []
            if _finite(theoretical_bw_gb_s) and float(theoretical_bw_gb_s) > 0:
                nominal = float(theoretical_bw_gb_s) * float(u["tier"]) / 100.0
                if nominal > 0:
                    bits.append(f"名义 {nominal:.0f} GB/s，达成 "
                                f"{st['bw_measured_gb_s'] / nominal * 100:.0f}%")
            if spread_ok and st.get("bw_p5") is not None and st.get("bw_p95") is not None:
                bits.append(f"p5–p95 {st['bw_p5']:.0f}–{st['bw_p95']:.0f}")
            if bits:
                achieved += "｜" + "，".join(bits)
        elif u["resource"] == "baseline":
            achieved = "无压测"
        pk = u["peaks"]
        gpu_power_w = (float(mon["gpu_power_mw"]) / 1000.0
                       if _finite(mon.get("gpu_power_mw")) else None)
        mon_rows.append(
            f"<tr><td>{u['name']}</td><td>{_f(mon['cpu_used_pct'], 1)}</td>"
            f"<td>{_f(mon['mem_used_gib'], 1)}</td><td>{_f(mon['mem_used_pct'], 1)}%</td>"
            f"<td>{_f(pk['mem_used_gib_max'], 1)}</td><td>{_f(pk['available_gib_min'], 1)}</td>"
            f"<td>{_f(pk['swap_used_mib_max'], 0)}</td><td>{_f(pk['swap_delta_mib'], 0)}</td>"
            f"<td>{_f(pk['compressor_stored_gib_max'], 1)}</td>"
            f"<td>{_f(mon['gpu_usage_pct'], 1)}</td>"
            f"<td>{_f(mon.get('gpu_freq_mhz'), 0)}</td>"
            f"<td>{_f(gpu_power_w, 1)}</td>"
            f"<td>{_f(mon.get('gpu_effective_utilization_pct'), 1)}%</td>"
            f"<td>{_esc(achieved)}</td></tr>"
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

    # —— 机制 / 口径说明：全部由本轮数据聚合，缺数据则整条不写 ——
    base_unit = baseline_units[0] if baseline_units else None
    base_mon = (base_unit or {}).get("monitor") or {}

    def _rng(vals: List[Any], nd: int = 1, unit: str = "") -> Optional[str]:
        vals = [float(v) for v in vals if _finite(v)]
        if not vals:
            return None
        return f"{min(vals):.{nd}f}–{max(vals):.{nd}f}{unit}"

    def _val(v: Any, nd: int = 1, unit: str = "") -> Optional[str]:
        return f"{float(v):.{nd}f}{unit}" if _finite(v) else None

    def _rel_vals(res: str, getter) -> List[float]:
        """该资源各档相对 baseline 的增幅（%）。"""
        if base_unit is None:
            return []
        b = getter(base_unit)
        if not _finite(b) or float(b) == 0:
            return []
        return [(float(getter(u)) / float(b) - 1.0) * 100.0
                for u in by_res[res] if _finite(getter(u))]

    def _rel_txt(getter) -> str:
        parts = []
        for r in ("cpu", "gpu", "bandwidth"):
            txt = _rng(_rel_vals(r, getter), 1, "%")
            if txt:
                parts.append(f"{RESOURCE_LABEL[r]} {txt}")
        return "；".join(parts)

    def _callout(kind: str, title: str, text: str) -> str:
        return f'<div class="callout {kind}"><b>{title}</b>{text}</div>' if text else ""

    # (1) 文本编码实际跑在 CPU 上：编码窗口 GPU 空闲、CPU 簇活跃
    enc_txt = ""
    enc_min = _val(base_mon.get("gpu_usage_pct_min"), 1, "%")
    if base_unit is not None and enc_min:
        bits = [f"baseline 的文本编码窗口（单元起始阶段）GPU active residency 最低仅 {enc_min}、"
                f"GPU 功耗 {_val(base_mon.get('gpu_idle_power_mw'), 0, ' mW') or 'N/A'}（≈ 空闲）"]
        idle_clusters = base_mon.get("gpu_idle_cpu_clusters") or {}
        cluster_txt = "、".join(f"{k} {float(v):.0f}%"
                               for k, v in sorted(idle_clusters.items()) if _finite(v))
        if cluster_txt:
            bits.append(f"同期 CPU 簇活跃度 {cluster_txt}")
        txt = "，".join(bits) + " → <b>UMT5 文本编码实际在 CPU 上执行</b>"
        enc_getter = lambda u: u["segments"].get("text_encode_s")
        enc_rel = _rel_txt(enc_getter)
        if enc_rel:
            txt += f"；<code>text_encode_s</code> 相对 baseline 的增幅：{enc_rel}"
            cpu_max = max(_rel_vals("cpu", enc_getter), default=None)
            gpu_max = max(_rel_vals("gpu", enc_getter), default=None)
            if cpu_max is not None and gpu_max is not None and cpu_max > gpu_max:
                txt += "（CPU 争用比 GPU duty 更敏感）"
        txt += "。GPU / 带宽档该窗口的 GPU 活跃度主要来自 stressor 自身，不代表模型。"
        enc_txt = txt

    # (2) e2e 由 denoise 决定 + denoise 访存受限
    denoise_note = ""
    shares = []
    for u in units:
        dt, e2e = u["segments"].get("denoise_total_s"), u["e2e"]
        if _finite(dt) and _finite(e2e) and float(e2e) > 0:
            shares.append(float(dt) / float(e2e) * 100.0)
    base_share = None
    if base_unit is not None:
        dt, e2e = base_unit["segments"].get("denoise_total_s"), base_unit["e2e"]
        if _finite(dt) and _finite(e2e) and float(e2e) > 0:
            base_share = float(dt) / float(e2e) * 100.0
    res_all = [u["monitor"].get("gpu_usage_pct") for u in units]
    res_rng = _rng(res_all, 1, "%")
    if base_share is not None and res_rng:
        bits = [f"本轮 e2e 中 denoise 合计占 {base_share:.1f}%（各档 {_rng(shares, 1, '%')}）"
                "→ e2e 曲线本质是 denoise 曲线"]
        busy_txt = "（近乎满载）" if max(float(v) for v in res_all if _finite(v)) >= 95.0 else ""
        bits.append(f"denoise 期 GPU active residency 均值 {res_rng}{busy_txt}，但 baseline 的 GPU 频率均值只有 "
                    f"{_val(base_mon.get('gpu_freq_mhz'), 0, ' MHz') or 'N/A'}"
                    f"（最高档 {_val(base_mon.get('gpu_max_freq_mhz'), 0, ' MHz') or 'N/A'}，"
                    f"频率加权有效利用率 {_val(base_mon.get('gpu_effective_utilization_pct'), 1, '%') or 'N/A'}）、"
                    f"功耗 {_val((float(base_mon['gpu_power_mw']) / 1000.0) if _finite(base_mon.get('gpu_power_mw')) else None, 1, ' W') or 'N/A'}"
                    " → GPU 在等内存而非等算力（访存受限）")
        den_getter = lambda u: u["segments"].get("denoise_step_s")
        den_rel = _rel_txt(den_getter)
        if den_rel:
            cpu_v = _rel_vals("cpu", den_getter)
            bw_v = _rel_vals("bandwidth", den_getter)
            gpu_v = _rel_vals("gpu", den_getter)
            lead = ""
            if cpu_v and bw_v and gpu_v and max(cpu_v) < max(bw_v) and max(cpu_v) < max(gpu_v):
                lead = "因此抢内存带宽的 stressor（带宽档、含访存内核的 GPU 档）对 denoise 的影响明显大于 CPU 档："
            bits.append(f"{lead}各档 <code>denoise_step_s</code> 相对 baseline 的增幅：{den_rel}")
        denoise_note = _callout("info", "e2e ≈ denoise，且 denoise 访存受限：", "；".join(bits) + "。")

    # (3) GPU 列口径：active residency 无区分度，看频率 / 功耗 / 有效利用率
    gpu_col_note = ""
    if _rng(res_all, 1, "%"):
        gpu_col_note = _callout(
            "warn", "GPU 列口径：",
            f"「GPU 占用%」取 powermetrics 的 GPU HW active residency，本轮各档 {_rng(res_all, 1, '%')}"
            f"（baseline {_val(base_mon.get('gpu_usage_pct'), 1, '%') or 'N/A'}）→ 跨档几乎无区分度"
            f"{'（denoise 期恒接近 100%）' if max(float(v) for v in res_all if _finite(v)) >= 95.0 else ''}。"
            "有区分度的是新增的三列："
            f"baseline 的 GPU 频率均值 {_val(base_mon.get('gpu_freq_mhz'), 0, ' MHz') or 'N/A'}、"
            f"功耗 {_val((float(base_mon['gpu_power_mw']) / 1000.0) if _finite(base_mon.get('gpu_power_mw')) else None, 1, ' W') or 'N/A'}、"
            f"有效利用率 {_val(base_mon.get('gpu_effective_utilization_pct'), 1, '%') or 'N/A'}。"
            "注意 GPU 档的这三列包含 stressor 自身负载，不能直接当作模型受压程度。")

    # (4) stressor 口径：GPU mixed 双内核 / 带宽开环校准 + 名义 vs 实际 / CPU converged
    sbits: List[str] = []
    gpu_meta = next(((u["stressor"].get("meta") or {}) for u in by_res["gpu"]
                     if (u["stressor"].get("meta") or {}).get("gpu_mode")), {})
    if gpu_meta:
        sbits.append(f"GPU stressor 为 <code>{gpu_meta.get('gpu_mode')}</code> 双内核"
                     f"（访存 matmul {gpu_meta.get('mem_mat_size', '?')}×{gpu_meta.get('mem_iters', '?')}"
                     f" + 算力 matmul {gpu_meta.get('comp_mat_size', '?')}×{gpu_meta.get('comp_iters', '?')}，"
                     "同一 duty 门控）→ 不是纯算力压力，同样抢内存带宽")
    bw_units = by_res["bandwidth"]
    if bw_units:
        meas = next(((u["stressor"].get("meta") or {}).get("extra_measurement") for u in bw_units
                     if (u["stressor"].get("meta") or {}).get("extra_measurement")), None)
        bw_parts = []
        for u in bw_units:
            st = u["stressor"]
            m = st.get("bw_measured_gb_s")
            if not _finite(m):
                continue
            seg = f"{u['tier']:g}% 档 {float(m):.0f} GB/s"
            if _finite(theoretical_bw_gb_s) and float(theoretical_bw_gb_s) > 0:
                nominal = float(theoretical_bw_gb_s) * float(u["tier"]) / 100.0
                seg += f"（名义 {nominal:.0f}，达成 {float(m) / nominal * 100:.0f}%）"
            if (st.get("n_rows") or 0) >= 20 and _finite(st.get("bw_p5")) and _finite(st.get("bw_p95")):
                seg += f"，p5–p95 {float(st['bw_p5']):.0f}–{float(st['bw_p95']):.0f}"
            bw_parts.append(seg)
        if bw_parts:
            sbits.append(f"带宽 stressor 为 CPU+GPU 混合流式（<code>{meas or 'open_loop'}</code>），"
                         "带宽无硬件计数器、名义档位属校准设计目标；本轮实际达成："
                         + "；".join(bw_parts))
    conv = [u["stressor"].get("converged_ratio") for u in by_res["cpu"]
            if _finite(u["stressor"].get("converged_ratio"))]
    if conv:
        sbits.append(f"CPU stressor 闭环达成均值贴合目标，但 converged 比例仅 "
                     f"{_rng([c * 100 for c in conv], 0, '%')}（档内 p5–p95 见 stressor 列）")
    stressor_note = _callout("warn", "stressor 口径：", "；".join(sbits) + "。") if sbits else ""

    # (7) 样本量与指标独立性
    n_ok_vals = [u["n_ok"] for u in units]
    sample_txt = (f"每档仅 {min(n_ok_vals)} 条成功记录（n={min(n_ok_vals)}，无重复、无方差），结论只看趋势；"
                  if max(n_ok_vals) == min(n_ok_vals) == 1
                  else f"每档成功记录 n={min(n_ok_vals)}–{max(n_ok_vals)}，无重复、无方差，结论只看趋势；")
    if any(_finite(u.get("video_sec_per_hour")) for u in units):
        sample_txt += "<code>video_sec_per_hour</code> 与 e2e 完全共线（单调反比），不构成独立证据。"
    sample_note = _callout("info", "样本量与指标独立性：", sample_txt)

    # (8) 跨阶段影响 + 文本编码在 CPU 上执行（进结论节）；三指标敏感度（进「其它关键指标」节末尾）
    cross_stage_note = _callout(
        "warn", "跨阶段影响（Apple Silicon 统一内存）：",
        "<b>带宽竞争不仅影响 GPU 去噪阶段，也可能影响 CPU 执行的文本编码阶段。"
        "对于 Apple Silicon 统一内存架构，CPU 和 GPU 的内存访问竞争具有跨计算阶段的影响。</b>")
    enc_concl_note = _callout("info", "文本编码在 CPU 上执行：", enc_txt)

    sens_metrics = (("text_encode_s", "文本编码"), ("first_step_s", "首步"),
                    ("denoise_step_s", "去噪单步"))

    def _sens_reason(top_key: str, res: str) -> str:
        if top_key == "text_encode_s":
            if res == "bandwidth":
                return ("统一内存架构下，CPU 侧文本编码要流式读取文本编码器权重，"
                        "与 GPU 侧去噪争用同一内存通道 → 跨阶段影响")
            return "文本编码在 CPU 上执行，CPU 争用直接抢占编码线程"
        return ("首步与去噪在 GPU 上执行，stressor 抢 GPU 时间片与内存带宽；"
                "文本编码在 CPU 上执行，受影响小")

    sens_note = ""
    if base_unit is not None:
        cols = []
        for r in ("cpu", "gpu", "bandwidth"):
            us = by_res[r]
            if not us:
                continue
            top = max(us, key=lambda u: u["tier"])
            rels: Dict[str, float] = {}
            for key, _label in sens_metrics:
                b, v = base_unit["segments"].get(key), top["segments"].get(key)
                if _finite(b) and _finite(v) and float(b) != 0:
                    rels[key] = (float(v) / float(b) - 1.0) * 100.0
            if rels:
                cols.append((r, float(top["tier"]), rels))
        if cols:
            head = "".join(f"<th>{RESOURCE_LABEL[r]} {tier:g}%</th>" for r, tier, _ in cols)
            rows = []
            for key, label in sens_metrics:
                tds = "".join("<td>—</td>" if key not in rels else f"<td>{rels[key]:+.1f}%</td>"
                              for _r, _t, rels in cols)
                rows.append(f"<tr><td><code>{key}</code>（{label}）</td>{tds}</tr>")
            table = ('<div class="table-wrap"><table>'
                     f'<tr><th>指标（相对 baseline）</th>{head}</tr>{"".join(rows)}</table></div>')
            mono = True
            for r in ("cpu", "gpu", "bandwidth"):
                us = sorted(by_res[r], key=lambda u: u["tier"])
                for key, _label in sens_metrics:
                    b = base_unit["segments"].get(key)
                    if not _finite(b) or float(b) == 0:
                        continue
                    seq = [(float(u["segments"][key]) / float(b) - 1.0) * 100.0
                           for u in us if _finite(u["segments"].get(key))]
                    if any(x > y + 1e-9 for x, y in zip(seq, seq[1:])):
                        mono = False
            lines = []
            for r, tier, rels in cols:
                ranked = sorted(rels.items(), key=lambda kv: kv[1], reverse=True)
                top_key, top_v = ranked[0]
                rank_txt = " &gt; ".join(f"{k} {v:+.1f}%" for k, v in ranked)
                lines.append(f"{RESOURCE_LABEL[r]} {tier:g}%：{rank_txt} → 最敏感的是 "
                             f"<code>{top_key}</code>（{top_v:+.1f}%），原因：{_sens_reason(top_key, r)}")
            tail = "；".join(lines) + "。"
            if mono:
                tail += "三个指标随档位升高均单调上升。"
            sens_note = _callout("info", "三指标敏感度（各资源最高竞争档）：", table + tail)

    t2i_html = ""
    if task == "t2i":
        t2i_html = (_t2i_metrics_table_html(units) + _mem_observe_table_html(units)
                    + _pixel_consistency_html(units))
    recheck_html = _recheck_table_html(recheck_units)

    if task == "t2i":
        data_note = ('<div class="callout info"><b>数据口径：</b>端到端耗时 = 该档全部成功记录的 '
                     '<code>end_to_end_s</code> 均值；加载耗时取 <code>model_load_s</code>（mmap 惰性，'
                     '不代表真实换入代价）；条/分钟 = 60 / 端到端均值（单并发，一条 = 一张图）。'
                     '分段计时来自 mflux callbacks + 3 个包装 hook（<code>timing_source=mflux_callbacks</code>），'
                     '取不到时显示 N/A，不补 0。预热图落在 <code>&lt;unit&gt;/bench/warmup/</code>，不计入任何档位；'
                     'mflux 每档新进程 → 每档必然冷启动。</div>')
        metric_note = ('<div class="callout info"><b>口径：</b><code>text_encode_s</code> = Qwen2.5-VL 文本编码耗时'
                       '（正 + 负两条 prompt，显式 <code>mx.eval</code> 后停表）；<code>first_step_s</code> = 去噪第 1 步耗时'
                       '（含首步换入/编译）；<code>denoise_step_s</code> = 全部去噪步的均值（steps 步）；'
                       '张/小时与 MP/小时见「生图专属指标」表。</div>')
        seg_note = ('<p class="muted">分段与逐步耗时来自 mflux callbacks（<code>call_before_loop / call_in_loop / '
                    'call_after_loop</code>，in-loop 先 <code>mx.eval</code> 再取时间戳）与 3 个包装 hook；'
                    '<code>first_step_s</code> 对应文本线的 prefill 侧，<code>denoise_step_p50/p95</code> 对应 decode 侧。</p>')
        warm_note = (f'<div class="callout {"warn" if (n_cold_total or n_unknown_total) else "info"}">'
                     '<b>热启动校验（双判据）：</b>mflux 每档新进程 → 必然冷启动，预热图吸收一次性代价后，'
                     '同时看逐张 <code>first_step_s / denoise_step_p50_s ≤ --warm-first-step-ratio</code>（首步/稳态列）'
                     '与档级 <code>first_image_ratio</code>（见「生图专属指标」）。'
                     f'本轮含冷启动代价（非热态）记录 {n_cold_total} 条、未知 {n_unknown_total} 条；'
                     '非热态记录的 e2e 与吞吐不可与热态直接比较（只作标注，不重跑）。</div>')
    else:
        data_note = '{data_note}'
        metric_note = '{metric_note}'
        seg_note = '{seg_note}'
        warm_note = f'<div class="callout {"warn" if (n_cold_total or n_unknown_total) else "info"}"><b>热启动校验（双判据）：</b>loader 节点一定会执行且<b>不含权重真正载入</b>（权重在首个采样步内载入），因此同时看 <code>load_s ≤ --warm-load-threshold</code> 与 <code>first_step_s / 高噪 step p50 ≤ --warm-first-step-ratio</code>（首步/稳态列）。本轮含冷启动代价（非热态）记录 {n_cold_total} 条、未知 {n_unknown_total} 条；非热态档位的 e2e 与吞吐不可与其余档位直接比较，需扣除冷启动代价或重跑。</div>'

    body = f"""
<div class="wrap">
<header>
<h1>{task_label}资源竞争评测报告（{run_id}）</h1>
<p>{total} 题 / {len(units)} 档位单元 ｜ 基线 + CPU / GPU / 带宽竞争 ｜ 单并发 batch=1</p>
<p><span class="badge">{task_label}</span><span class="badge">{task}</span><span class="badge">{window}</span></p>
</header>
{config_html}
<section>
<h2>二、评测概览</h2>
<div class="card-grid">{cards}</div>
<div class="callout info"><b>数据口径：</b>端到端耗时 = 该档全部成功记录的 <code>end_to_end_s</code> 均值；加载耗时生图取 <code>model_load_s</code>、生视频取 <code>load_s</code>；条/分钟 = 60 / 端到端均值（单并发，一条 = 一张图 / 一条视频）。分段计时与逐步耗时来自 <code>/ws</code> 事件（<code>timing_source=ws_events</code>），取不到时显示 N/A，不补 0。预热条落在 <code>prewarm/</code>，不计入任何档位。</div>
</section>

<section>
<h2>三、端到端耗时 vs 档位（核心）</h2>
<p class="muted">同图三条折线 = CPU / GPU / 带宽；X = 目标档位百分比；Y = 该档端到端耗时均值（秒）。<b>0% 点为 baseline 无压测对照</b>，三条折线共用该点。鼠标悬停查看数值。</p>
<div>{chart}</div>
<h3>档位明细表</h3>
<div class="table-wrap"><table>{detail_head}{''.join(detail_rows)}</table></div>
</section>

<section>
<h2>四、其它关键指标 vs 档位</h2>
<p class="muted">与上图同口径：三条折线 = CPU / GPU / 带宽；X = 目标档位百分比；<b>0% 点为 baseline 无压测对照</b>，三条折线共用该点。鼠标悬停查看数值；取不到的分段字段保持 N/A，不补 0（缺线）。</p>
<div>{extra_charts_html}</div>
<div class="callout info"><b>口径：</b><code>text_encode_s</code> = UMT5 文本编码耗时；<code>first_step_s</code> = 高噪专家第 1 步耗时（含首步权重载入/调度）；<code>denoise_step_s</code> = 全部去噪步的均值（steps 步）；<code>video_sec_per_hour</code> = (num_frames / fps) ÷ end_to_end_s × 3600，即每小时产出多少秒视频（本轮 33 帧 / 16 fps ≈ 2.06 s 一条）。</div>
{sens_note}
</section>

<section>
<h2>五、分段计时与热启动校验（主指标）</h2>
<p class="muted">分段与逐步耗时来自 ComfyUI <code>/ws</code> 的 executing / progress 事件；<code>first_step_s</code> 对应文本线的 prefill 侧，<code>denoise_*_step_p50/p95</code> 对应 decode 侧。</p>
<div class="table-wrap"><table>{seg_head}{''.join(seg_rows)}</table></div>
{warm_note}
{denoise_note}
</section>

<section>
<h2>六、资源监控（均值 + 峰值）</h2>
<div class="table-wrap"><table>{mon_head}{''.join(mon_rows)}</table></div>
<div class="callout warn"><b>说明：</b>stressor 达成值为该档 stressor_status.jsonl 的均值；GPU/带宽档位表示压测 duty 强度，不是模型实时利用率。峰值为 monitor/metrics.jsonl 的极值（内存峰值、available 最低、swap 峰值与增量、compressor 峰值）。内存 / swap 与模型常驻占用的因果拆分需另备模型加载前基线，缺失时保持保守结论。</div>
{gpu_col_note}
{stressor_note}
</section>

{t2i_html}{recheck_html}<section>
<h2>七、结论与注意事项</h2>
{cross_stage_note}
{enc_concl_note}
<div class="callout info"><b>样本量限制：</b>本轮共 {total} 题（{len(units)} 档位单元），单并发 batch=1；档位结论以端到端耗时趋势与分段计时为主。</div>
<div class="callout info"><b>失败样本：</b>共 {total_fail} 条失败，明细见档位表错误摘要列；失败/超时显式记录，不静默丢弃。</div>
{sample_note}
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
    ap.add_argument("--powermetrics-file", default=None,
                    help="powermetrics 文本路径；给出后「GPU 数据来源」行显示采样数与首末时刻")
    ap.add_argument("--theoretical-bandwidth-gb-s", type=float, default=None,
                    help="本机理论内存带宽（GB/s，如 M5 Pro 307 / M4 Pro 273）；给出后带宽档显示"
                         "「名义目标 vs 实际达成」百分比，缺省不显示")
    ap.add_argument("--exclude", action="append", default=[], metavar="UNIT",
                    help="排除的档位单元目录名（可重复或逗号分隔，如 bandwidth_80）；"
                         "被排除单元不进入 HTML 与 metrics，原始 sweep 数据不动")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"root not found: {root}", file=sys.stderr)
        return 1

    excluded = sorted({x.strip() for item in (args.exclude or [])
                       for x in str(item).split(",") if x.strip()})
    meta = parse_run_log(root)
    child_dirs = {c.name: c for c in sorted(root.iterdir()) if c.is_dir()}
    missing = [name for name in excluded if name not in child_dirs]
    if missing:
        # 拼错/指错 root 时必须报错，避免静默生成「其实没排除」的完整报告
        print(f"[abort] --exclude 指定的单元在 {root} 下不存在：{', '.join(missing)}", file=sys.stderr)
        return 1

    units = []
    for name, child in child_dirs.items():
        if name in excluded:
            print(f"[exclude] 跳过 {name}")
            continue
        u = collect_unit(child, meta)
        if u:
            units.append(u)
    if not units:
        print("no units found", file=sys.stderr)
        return 1

    # 复测单元（*_recheck）不进主序列与折线，单独成表并写进 metrics
    recheck_units = [u for u in units if u.get("is_recheck")]
    units = [u for u in units if not u.get("is_recheck")]
    if not units:
        print("no units found（除 *_recheck 复测单元外没有档位）", file=sys.stderr)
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
    build_html(units, task, run_id, out_html,
               window=_window_from_meta(units, meta, run_id),
               theoretical_bw_gb_s=args.theoretical_bandwidth_gb_s,
               root=root,
               powermetrics=(powermetrics_summary(Path(args.powermetrics_file))
                            if args.powermetrics_file else None),
               recheck_units=recheck_units)

    if args.out_metrics:
        mp = Path(args.out_metrics)
        mp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "root": str(root), "task": task, "run_id": run_id,
            "units": units,
            "recheck_units": recheck_units,
        }
        if excluded:
            payload["excluded"] = excluded
        mp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] task={task} units={len(units)} out={out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
