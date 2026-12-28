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
  --out-html          HTML 汇总（两张图内联，单文件自包含）
  --exclude           排除的档位单元（如 bandwidth_80：内存换页导致数据失真）
  --out-svg-machine   重要指标增量图（默认 <md 同目录>/<md 名>_重要指标增量图.svg）
  --out-svg-impact    影响指标增量图（默认 <md 同目录>/<md 名>_影响指标增量图.svg）
  --powermetrics-file powermetrics 文本；用于「压测器窗口 effUtil」（启动 → 首请求 窗口）

口径说明与备注均由本轮数据生成（baseline 判据、未纳入档位、excess 超阈值档位、
带宽实测 vs 名义目标），不再写死某一轮的数字。
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DIMS = ("cpu", "gpu", "bandwidth")
TIERS = (20, 40, 60, 80)
ALL_TIERS = (0,) + TIERS          # 0 = baseline_0（各维度共用的无压测对照，用于 0→20 增量）
BASELINE_TIER = 0
RESOURCE_LABEL = {"cpu": "CPU", "gpu": "GPU", "bandwidth": "带宽"}
SECTION_TITLE = {"cpu": "CPU 资源竞争", "gpu": "GPU 资源竞争", "bandwidth": "带宽竞争"}
SERIES_COLOR = {"cpu": "#2563eb", "gpu": "#059669", "bandwidth": "#d97706"}
THEORETICAL_BW_GB_S = 307.0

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
    "gpu": (("压测器窗口 effUtil Σ(f_i×r_i)/f_max（启动→首请求）", "str_gpu_effutil_pct", "%", 1),
            ("stressor gpu_duty（门控常量）", "str_gpu_duty", "duty", 2)),
    "bandwidth": (("实测带宽", "str_bw_gb_s", "GB/s", 1),
                  ("带宽占比率(实测/307)", "str_bw_ratio_pct", "%", 1)),
}
# 重要指标增量图的面板（dim, key, 标题, 单位, 小数位）——对齐文本线的「重要指标增量图」：
# 每个面板对应一个资源维度（面板内只有该维度一条序列）
IMPORTANT_PANELS: Tuple[Tuple[str, str, str, str, int], ...] = (
    ("cpu", "cpu_used_pct", "CPU：整机 CPU used% 增量", "%", 1),
    ("gpu", "str_gpu_effutil_pct", "GPU：压测器窗口 effUtil 增量", "%", 1),
    ("bandwidth", "str_bw_ratio_pct", f"带宽：带宽占比率(实测/{THEORETICAL_BW_GB_S:g}) 增量", "%", 1),
)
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

# 生图（t2i）指标行：去掉视频秒/小时，换成张/小时与 MP/小时
T2I_IMPACT_ROWS: Tuple[Tuple[str, str, str, int], ...] = tuple(
    r for r in IMPACT_ROWS if r[1] != "video_sec_per_hour") + (
    ("张/小时 images_per_hour", "images_per_hour", "张/h", 3),
    ("MP/小时 megapixels_per_hour", "megapixels_per_hour", "MP/h", 3),
)
T2I_IMPACT_PANELS: Tuple[Tuple[str, str, str, int], ...] = tuple(
    p for p in IMPACT_PANELS if p[0] != "video_sec_per_hour") + (
    ("images_per_hour", "张/小时增量", "张/h", 3),
)


def impact_rows(task: str = "t2v") -> Tuple[Tuple[str, str, str, int], ...]:
    """任务相关的影响指标行；默认生视频（保持原行为）。"""
    return T2I_IMPACT_ROWS if task == "t2i" else IMPACT_ROWS


def impact_panels(task: str = "t2v") -> Tuple[Tuple[str, str, str, int], ...]:
    return T2I_IMPACT_PANELS if task == "t2i" else IMPACT_PANELS


def _model_label(task: str) -> str:
    return "Qwen-Image 20B" if task == "t2i" else "Wan2.2-T2V-A14B"


def _run_id(root: Path) -> str:
    return root.name.replace("stress_sweep_t2v_", "").replace("stress_sweep_t2i_", "")


def _read_json_opt(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _res_wh(row: Dict[str, Any]) -> Any:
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


def detect_task(root: Path) -> str:
    """从 workload.jsonl 的 task 字段推断任务；读不到时按生视频处理（保持原行为）。"""
    names = ["baseline_0"] + [f"{d}_{t}" for d in DIMS for t in TIERS]
    for name in names:
        for r in read_jsonl(root / name / "workload.jsonl"):
            t = r.get("task")
            if t in ("t2i", "t2v"):
                return t
    return "t2v"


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
    # 生图吞吐：张/小时 = n_ok ÷ Σ end_to_end_s × 3600；MP/小时 = 张/小时 × 分辨率百万像素
    e2e_vals = [float(r["end_to_end_s"]) for r in rows if _finite(r.get("end_to_end_s"))]
    if e2e_vals and sum(e2e_vals) > 0:
        m["images_per_hour"] = len(e2e_vals) / sum(e2e_vals) * 3600.0
        wh = _res_wh(rows[0])
        m["megapixels_per_hour"] = (m["images_per_hour"] * wh[0] * wh[1] / 1e6
                                    if (wh[0] and wh[1]) else None)
    else:
        m["images_per_hour"] = None
        m["megapixels_per_hour"] = None
    # 生图 sweep 只记录不拦截：读 mem_metrics.json 的标注（不判污染、不跳档）
    mm = _read_json_opt(unit_dir / "mem_metrics.json") or {}
    flags = mm.get("flags")
    m["mem_flags"] = [str(x) for x in flags] if isinstance(flags, list) else None
    # 档后判据同口径：excess = denoise 合计 − steps × p50（sweep 脚本 mem_guard 的算法）
    ex = []
    for r in rows:
        dt, p50, steps = r.get("denoise_total_s"), r.get("denoise_step_p50_s"), r.get("steps")
        if all(_finite(x) for x in (dt, p50, steps)):
            ex.append(float(dt) - float(steps) * float(p50))
    m["excess_s"] = round(_mean(ex), 1) if ex else None
    mk = unit_dir / "mem_contaminated.json"
    m["mem_verdict"] = None
    if mk.exists():
        try:
            m["mem_verdict"] = json.loads(mk.read_text(encoding="utf-8")).get("verdict")
        except (ValueError, OSError):
            m["mem_verdict"] = "unparsed"

    # 机器指标：生成窗口内采样
    rt_path = unit_dir / "bench" / "runtime.json"
    mon = read_jsonl(unit_dir / "monitor" / "metrics.jsonl")
    t0 = t1 = None
    if rt_path.exists():
        try:
            t0 = datetime.strptime(json.loads(rt_path.read_text(encoding="utf-8"))["started_at"],
                                   "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except (ValueError, KeyError, OSError):
            t0 = None
        e2e = m.get("end_to_end_s")
        if t0 is not None and _finite(e2e):
            t1 = t0 + float(e2e)
    else:
        # 生图没有 bench/runtime.json：用 run_summary 的加载起点 + 逐条 epoch 还原生成窗口
        rs = _read_json_opt(unit_dir / "bench" / "run_summary.json") or {}
        if _finite(rs.get("model_load_started_at_epoch")):
            t0 = float(rs["model_load_started_at_epoch"])
        starts = [float(r["started_at_epoch"]) for r in rows if _finite(r.get("started_at_epoch"))]
        ends = [float(r["ended_at_epoch"]) for r in rows if _finite(r.get("ended_at_epoch"))]
        if t0 is None and starts:
            t0 = min(starts)
        if ends:
            t1 = max(ends)
        elif t0 is not None and _finite(m.get("end_to_end_s")):
            t1 = t0 + float(m["end_to_end_s"])
    if mon and t0 is not None and t1 is not None:
        mon = [r for r in mon if t0 <= float(r.get("wall_time", -1)) <= t1]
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


_PM_HEADER_RE = re.compile(
    rb"\*\*\* Sampled system activity \((\w{3} \w{3} +\d+ \d{2}:\d{2}:\d{2} \d{4} [+-]\d{4})\)")
_PM_GPU_RES_RE = re.compile(rb"GPU HW active residency:\s+([\d.]+)% \((.*?)\)")
_PM_FREQ_RE = re.compile(rb"(\d+) MHz:\s+([\d.]+)%")


def parse_powermetrics_gpu(path: Path) -> Optional[Dict[str, Any]]:
    """逐采样解析 powermetrics 的「GPU HW active residency」频点分布。

    返回 {"samples": [(epoch, weighted_sum, active_pct)], "f_max": 最高频点}；
    weighted_sum = Σ(f_i × r_i)（r_i 为百分比数值），effUtil = weighted_sum / f_max。
    """
    if not path.exists():
        return None
    samples: List[List[Any]] = []
    cur: Optional[List[Any]] = None
    f_max = 0
    try:
        with open(path, "rb") as f:
            for line in f:
                m = _PM_HEADER_RE.search(line)
                if m:
                    if cur is not None and cur[1] is not None:
                        samples.append(cur)
                    try:
                        ts = datetime.strptime(m.group(1).decode("ascii"),
                                               "%a %b %d %H:%M:%S %Y %z").timestamp()
                    except ValueError:
                        cur = None
                        continue
                    cur = [ts, None, None]
                    continue
                if cur is None or cur[1] is not None:
                    continue
                m2 = _PM_GPU_RES_RE.search(line)
                if m2:
                    w = 0.0
                    for f_mhz, pct in _PM_FREQ_RE.findall(m2.group(2)):
                        fi, pi = int(f_mhz), float(pct)
                        w += fi * pi
                        f_max = max(f_max, fi)
                    cur[1] = w
                    cur[2] = float(m2.group(1))
            if cur is not None and cur[1] is not None:
                samples.append(cur)
    except OSError:
        return None
    if not samples or f_max <= 0:
        return None
    return {"samples": samples, "f_max": f_max}


def _unit_start_hms(root: Path) -> Dict[str, str]:
    """run.log 里各档位单元的 start 时刻（HH:MM:SS）。"""
    out: Dict[str, str] = {}
    p = root / "run.log"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("[unit]") or " start " not in line:
            continue
        parts = line.split()
        try:
            i = parts.index("start")
        except ValueError:
            continue
        if len(parts) > i + 1 and len(parts) > 2:
            out[f"{parts[1]}_{parts[2]}"] = parts[i + 1]
    return out


def attach_gpu_effutil(root: Path, data: Dict[str, Dict[int, Dict[str, Any]]],
                       pm_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """给各档位补「压测器窗口 effUtil」：启动 → 首请求 窗口内 Σ(f_i×r_i)/f_max 的均值。

    窗口起点 = run.log 该档 start 时刻（与 bench/runtime.json 的 started_at 同日，跨零点回退一天），
    终点 = bench/runtime.json:started_at（首个请求）；生图无 runtime.json 时取预热首条
    started_at_epoch（同口径：预热/生成之前），无预热回退首条成功记录。取不到窗口的档位保持 None（显示 —）。
    """
    if pm_path is None:
        return None
    pm = parse_powermetrics_gpu(pm_path)
    if not pm:
        return None
    f_max = float(pm["f_max"])
    starts = _unit_start_hms(root)
    seen = set()
    win_s: List[float] = []
    n_s: List[int] = []
    for dim in DIMS:
        for tier in data.get(dim, {}):
            name = "baseline_0" if tier == BASELINE_TIER else f"{dim}_{tier}"
            if name in seen:
                continue
            seen.add(name)
            hms = starts.get(name)
            if not hms:
                continue
            rt = root / name / "bench" / "runtime.json"
            tb = None
            if rt.exists():
                try:
                    tb = datetime.strptime(json.loads(rt.read_text(encoding="utf-8"))["started_at"],
                                           "%Y-%m-%dT%H:%M:%S%z")
                except (ValueError, KeyError, OSError):
                    tb = None
            if tb is None:
                # 生图没有 bench/runtime.json：首请求 = 预热首条 started_at_epoch（与 t2v
                # runtime.json 同口径：预热/生成之前）；无预热时回退首条成功记录
                eps = [float(r["started_at_epoch"])
                       for r in read_jsonl(root / name / "workload.jsonl")
                       if not r.get("error") and _finite(r.get("started_at_epoch"))]
                for wp in sorted((root / name / "bench" / "warmup").glob("*.json")):
                    wr = _read_json_opt(wp) or {}
                    if _finite(wr.get("started_at_epoch")):
                        eps.append(float(wr["started_at_epoch"]))
                if eps:
                    tb = datetime.fromtimestamp(min(eps)).astimezone()
            if tb is None:
                continue
            try:
                hh, mm, ss = (int(x) for x in hms.split(":"))
            except ValueError:
                continue
            t0 = tb.replace(hour=hh, minute=mm, second=ss)
            if t0 > tb:
                t0 -= timedelta(days=1)          # 跨零点
            t0e, tbe = t0.timestamp(), tb.timestamp()
            win = [x for x in pm["samples"] if t0e <= x[0] <= tbe]
            if not win:
                continue
            data[dim][tier]["str_gpu_effutil_pct"] = sum(x[1] for x in win) / len(win) / f_max
            win_s.append(tbe - t0e)
            n_s.append(len(win))
    return {"path": str(pm_path), "f_max": f_max,
            "window_s": (min(win_s), max(win_s)) if win_s else None,
            "n_samples": (min(n_s), max(n_s)) if n_s else None}


def collect(root: Path, exclude: Sequence[str] = ()) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """{dim: {tier: metrics}}；tier 0 = baseline_0（各维度共用），其余为 20/40/60/80。

    缺档位或被 exclude 的 tier 不存在；基线缺失时各维度都没有 0 档（0→20 显示 —）。
    """
    out: Dict[str, Dict[int, Dict[str, Any]]] = {d: {} for d in DIMS}
    skip = set(exclude)
    base_dir = root / "baseline_0"
    base = unit_metrics(base_dir) if base_dir.is_dir() else None
    for dim in DIMS:
        if base is not None:
            out[dim][BASELINE_TIER] = base
        for tier in TIERS:
            name = f"{dim}_{tier}"
            if name in skip:
                continue
            d = root / name
            if d.is_dir():
                out[dim][tier] = unit_metrics(d)
    return out


def compute_increments(data: Dict[str, Dict[int, Dict[str, Any]]], key: str,
                       tiers: Sequence[int] = ALL_TIERS) -> Dict[str, List[Optional[float]]]:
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


def render_svg(title: str, panels: Sequence[Dict[str, Any]], legend: Sequence[Dict[str, str]],
               cols: int = 3, panel_w: int = 400, panel_h: int = 236) -> str:
    """panels: [{title, unit, groups, series:[{name,color,values}], nd}]；返回 SVG 字符串。"""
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
    return "\n".join(parts)


def write_svg(path: Path, title: str, panels: Sequence[Dict[str, Any]], legend: Sequence[Dict[str, str]],
              cols: int = 3, panel_w: int = 400, panel_h: int = 236) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_svg(title, panels, legend, cols, panel_w, panel_h), encoding="utf-8")


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _cell(v: Optional[float], nd: int) -> str:
    return "—" if not _finite(v) else f"{float(v):.{nd}f}"


def _inc_cell(v: Optional[float], nd: int) -> str:
    return _fmt_signed(v, nd)


def _dim_tiers(data: Dict[str, Dict[int, Dict[str, Any]]], dim: str) -> List[int]:
    return sorted(data.get(dim, {}))


def _groups_of(tiers: Sequence[int]) -> List[str]:
    return [f"{a}→{b}" for a, b in zip(tiers, tiers[1:])]


def _tier_label(tier: int) -> str:
    return "0（基线）" if tier == BASELINE_TIER else str(tier)


def _tiers_from_groups(groups: Sequence[str]) -> List[int]:
    """由「a→b」分组标签反解档位序列，保证表头列与增量列永远一致。"""
    tiers: List[int] = []
    for g in groups:
        parts = re.split(r"→|->", str(g))
        if len(parts) != 2:
            continue
        try:
            a, b = int(parts[0].strip()), int(parts[1].strip())
        except ValueError:
            continue
        if not tiers:
            tiers.append(a)
        tiers.append(b)
    return tiers or list(ALL_TIERS)


def _md_inline(text: str) -> str:
    """把说明里的 **加粗** 与 `代码` 渲染成 HTML（先转义再替换，避免注入）。"""
    out = html.escape(text, quote=True)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return out


def caliber_lines(root: Path, data: Dict[str, Dict[int, Dict[str, Any]]],
                  excluded: Sequence[str] = (),
                  pm_info: Optional[Dict[str, Any]] = None,
                  task: str = "t2v") -> List[str]:
    """口径说明（含本轮 baseline 是否可作参照、是否排除档位），由数据生成。"""
    reason = "本轮无 baseline_0 单元"
    base = root / "baseline_0"
    if base.is_dir():
        bm = unit_metrics(base)
        ex, verdict = bm.get("excess_s"), bm.get("mem_verdict")
        if verdict not in (None, "ok") or (_finite(ex) and float(ex) > 50.0):
            reason = (f"`baseline_0` 被内存换页污染（excess {float(ex):.1f}s），0→20 仅供参考"
                      if _finite(ex) else "`baseline_0` 档后判据非 ok，0→20 仅供参考")
        elif _finite(ex):
            reason = f"`baseline_0` 本轮档后判据 ok（excess {float(ex):.1f}s），可作 0 档参照"
        else:
            reason = "`baseline_0` 存在但缺 excess 字段，0 档参照请自行核对"
    lines = [
        "口径（参考 LLMBenchmark/docs/stress_sweep-四模型增量统计汇总.md）：每个档位先求该档均值；"
        "增量 = 当前档位均值 − 上一档位均值。**档位序列为 0（基线）→ 20 → 40 → 60 → 80，"
        "增量含 0→20**——" + reason + "。",
        "影响指标取 `workload.jsonl` 成功记录；机器指标取生成窗口（"
        + ("`bench/runtime.json:started_at` → `+end_to_end_s`" if task != "t2i" else
           "`run_summary` 加载起点 / 首条 `started_at_epoch` → 末条 `ended_at_epoch`")
        + "）内 `monitor/metrics.jsonl` 均值（available / compressor 取极值，swap 取窗口内增量）；"
        "压测达成取该档 `stressor_status.jsonl` 全部记录均值。缺失字段显示 `—`，不补 0。",
        "基线档没有压测器，压测达成类指标（stressor 达成 CPU% / gpu_duty / 实测带宽）在 0 档与 0→20 显示 `—`。",
    ]
    if excluded:
        lines.append("未纳入档位：" + "、".join(f"`{n}`" for n in excluded) + "（原因见「备注」）。")
    if pm_info:
        w, n = pm_info.get("window_s"), pm_info.get("n_samples")
        rough = (f"（本轮该窗口仅 {w[0]:.0f}–{w[1]:.0f} s、每档 {n[0]}–{n[1]} 个采样，数值偏粗）"
                 if w and n else "")
        lines.append("GPU 压测器窗口 effUtil 按「启动 → 首请求」窗口、逐采样 Σ(f_i×r_i)/f_max 后窗口内平均"
                     f"（f_max={pm_info['f_max']:g} MHz；来源 `{pm_info['path']}`）{rough}。")
    return lines


def remark_lines(root: Path, data: Dict[str, Dict[int, Dict[str, Any]]],
                 excluded: Sequence[str] = (), task: str = "t2v") -> List[str]:
    """备注条目：未纳入档位、excess 超阈值档位、GPU duty 口径、带宽实测 vs 名义、swap 增量口径。"""
    L: List[str] = []
    if task == "t2i":
        L.append("按口径要求本报告不纳入 `text_encode_s`（量级小，且与 `first_step_s` 的计时分界存在漂移，"
                 "单独解读易得出错误趋势，详见全量报告）；`first_step_s` 增量含少量计时分界漂移成分。")
        L.append("生图「启动 → 首请求」窗口终点取预热首条 `started_at_epoch`（与文本/视频线 "
                 "`runtime.json` 同口径：预热与生成之前），窗口内只有 stressor 负载，effUtil 随 duty "
                 "单调上升、可跨线对比；旧版曾以首条正式记录为终点、窗口含预热生成致 residency 饱和"
                 "失去单调性，已修正。")
        L.append("`effUtil` 是频率加权值（≈ 窗口 residency × 等效频率 / f_max），不是纯 duty 读数："
                 "本轮 GPU stressor 为 compute 纯算力内核（功耗高），等效频率随 duty 上升而下压，"
                 "斜率低于 duty；但 residency 随 duty 单调上升，effUtil 仍逐档递增。")

    if excluded:
        paged = []
        for name in excluded:
            mk = root / name / "mem_contaminated.json"
            verdict = None
            if mk.exists():
                try:
                    verdict = json.loads(mk.read_text(encoding="utf-8")).get("verdict")
                except (ValueError, OSError):
                    verdict = None
            if verdict in ("mem_swapin", "mem_excess", "mem_abort"):
                paged.append(name)
        if paged:
            txt = (f"`{'` / `'.join(paged)}` 未纳入本报告：资源竞争过大导致内存换页，该档评测数据失真，故不纳入")
            bw_dropped = [n for n in paged if n.startswith("bandwidth_")]
            bw_kept = _dim_tiers(data, "bandwidth")
            if bw_dropped and bw_kept:
                txt += f"；再次评测仍可能触发内存换页，故带宽最高档位取到 `bandwidth_{bw_kept[-1]}`"
            L.append(txt + "。")
        else:
            L.append(f"`{'` / `'.join(excluded)}` 未纳入本报告。")

    hot = []
    for dim in DIMS:
        for tier in _dim_tiers(data, dim):
            ex = data[dim][tier].get("excess_s")
            if _finite(ex) and float(ex) > 50.0:
                hot.append((f"{dim}_{tier}", float(ex)))
    if hot:
        L.append("`" + "` / `".join(n for n, _ in hot) + "` 的端到端与单步均值含换页停顿（excess "
                 + " / ".join(f"{v:.1f}s" for _, v in hot)
                 + "），对应增量会被抬高；`去噪单步 p50` 对此不敏感，可对照看。")

    L.append("GPU 档的 `stressor gpu_duty` 是门控常量（每档 +0.20），不是实测 GPU 算力占用；"
             "Apple Silicon 没有 ALU 占用率计数器，压测实际占走多少算力本轮无法验证。")

    bw = data.get("bandwidth", {})
    if bw:
        nom_parts, theo_parts = [], []
        for tier in _dim_tiers(data, "bandwidth"):
            m = bw[tier]
            a = m.get("str_bw_gb_s")
            if not _finite(a):
                continue
            nominal = THEORETICAL_BW_GB_S * tier / 100.0
            if nominal > 0:
                nom_parts.append(f"{float(a) / nominal * 100:.0f}%")
            theo_parts.append(f"{float(m['str_bw_ratio_pct']):.1f}%"
                              if _finite(m.get("str_bw_ratio_pct")) else "—")
        if nom_parts:
            L.append(f"带宽档实测只到名义目标的 {' / '.join(nom_parts)}"
                     f"（占 {THEORETICAL_BW_GB_S:g} GB/s 理论值的 {' / '.join(theo_parts)}），"
                     "档位标签高估了实际带宽压力。")

    L.append("`swap 增量` 是生成窗口内 `swap used` 的末值 − 首值，不是整档的 sysmem 差分。")
    return L


def build_markdown(root: Path, data: Dict[str, Dict[int, Dict[str, Any]]],
                   svg_impact: Path, groups: Sequence[str],
                   out_md: Optional[Path] = None,
                   excluded: Sequence[str] = (),
                   svg_machine: Optional[Path] = None,
                   pm_info: Optional[Dict[str, Any]] = None,
                   task: str = "t2v",
                   rows_spec: Optional[Sequence[Tuple[str, str, str, int]]] = None,
                   model_label: Optional[str] = None) -> str:
    L: List[str] = []
    A = L.append
    rows_spec = tuple(rows_spec) if rows_spec is not None else impact_rows(task)
    label = model_label or _model_label(task)
    A(f"# {label} stress_sweep 增量统计（{_run_id(root)}）\n")
    A(f"> 生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）\n")
    A(f"> 数据源：`{root}`\n")
    for line in caliber_lines(root, data, excluded, pm_info, task=task):
        A(f"> {line}\n")

    if svg_machine is not None:
        A("## 重要指标增量图\n")
        A(f"![重要指标增量图]({svg_machine.name})\n")
    A("## 影响指标增量图\n")
    A(f"![影响指标增量图]({svg_impact.name})\n")

    A("## 增量汇总表（后一档 − 前一档）\n")
    for name, key, unit, nd in rows_spec:
        inc = compute_increments(data, key, _tiers_from_groups(groups))
        A(f"### {name} 增量（{unit}）\n")
        A("| 维度 | " + " | ".join(groups) + " |")
        A("|---|" + "---:|" * len(groups))
        for dim in DIMS:
            A(f"| {RESOURCE_LABEL[dim]} | " + " | ".join(_inc_cell(v, nd) for v in inc[dim]) + " |")
        A("")

    for dim in DIMS:
        A(f"## {SECTION_TITLE[dim]}\n")
        rows = list(rows_spec) + list(MACHINE_ROWS) + list(STRESS_ROWS[dim])
        tiers = _dim_tiers(data, dim)
        dgroups = _groups_of(tiers)
        A("### 各档位均值\n")
        A("| 指标 | " + " | ".join(_tier_label(t) for t in tiers) + " | 单位 |")
        A("|---|" + "---:|" * len(tiers) + "---|")
        for name, key, unit, nd in rows:
            A(f"| {name} | " + " | ".join(_cell(data.get(dim, {}).get(t, {}).get(key), nd)
                                          for t in tiers) + f" | {unit or '—'} |")
        A("")
        A("### 相邻档位增量（后一档 − 前一档）\n")
        A("| 指标 | " + " | ".join(dgroups) + " | 单位 |")
        A("|---|" + "---:|" * len(dgroups) + "---|")
        for name, key, unit, nd in rows:
            inc = compute_increments(data, key, tiers)[dim]
            A(f"| {name} | " + " | ".join(_inc_cell(v, nd) for v in inc) + f" | {unit or '—'} |")
        A("")

    A("## 备注\n")
    for line in remark_lines(root, data, excluded, task=task):
        A(f"- {line}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

HTML_CSS = """
:root { --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb; --blue:#2563eb; --bg:#f5f7fb; --card:#ffffff; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif; color:var(--ink); background:var(--bg); line-height:1.6; }
.wrap { max-width:1240px; margin:0 auto; padding:28px 20px 60px; }
h1 { font-size:24px; margin:0 0 14px; }
h2 { font-size:20px; margin:32px 0 10px; padding-left:10px; border-left:4px solid var(--blue); }
h3 { font-size:15.5px; margin:20px 0 6px; color:#1e3a8a; }
.callout { border-left:4px solid var(--blue); background:#eff6ff; padding:9px 13px; border-radius:8px; margin:10px 0; font-size:13px; }
.table-wrap { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:13px; margin:8px 0 14px; }
th,td { border:1px solid var(--line); padding:6px 9px; text-align:left; vertical-align:top; }
th { background:#f8fafc; color:#334155; font-weight:600; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
code { background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12px; }
ul { margin:8px 0 8px 20px; padding:0; }
li { margin:5px 0; font-size:13.5px; }
figure { margin:12px 0; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; }
figure svg { max-width:100%; height:auto; display:block; }
.footer { color:var(--muted); font-size:12px; margin-top:26px; border-top:1px solid var(--line); padding-top:12px; }
"""


def _table(header: Sequence[str], rows: Sequence[Sequence[str]],
           numeric_from: int = 1, numeric_to: Optional[int] = None) -> str:
    n = len(header)
    numeric_to = n if numeric_to is None else numeric_to

    def cls(i: int) -> str:
        return ' class="num"' if numeric_from <= i < numeric_to else ""

    th = "".join(f"<th{cls(i)}>{_esc(h)}</th>" for i, h in enumerate(header))
    trs = "".join("<tr>" + "".join(f"<td{cls(i)}>{_esc(str(c))}</td>"
                                   for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="table-wrap"><table><tr>{th}</tr>{trs}</table></div>'


def build_html(root: Path, data: Dict[str, Dict[int, Dict[str, Any]]],
               svg_impact: str, groups: Sequence[str],
               out_html: Optional[Path] = None,
               excluded: Sequence[str] = (),
               svg_machine: str = "",
               pm_info: Optional[Dict[str, Any]] = None,
               task: str = "t2v",
               rows_spec: Optional[Sequence[Tuple[str, str, str, int]]] = None,
               model_label: Optional[str] = None) -> str:
    """与 Markdown 同内容的 HTML 版本；增量图内联，单文件自包含。"""
    rows_spec = tuple(rows_spec) if rows_spec is not None else impact_rows(task)
    run_id = _run_id(root)
    title = f"{model_label or _model_label(task)} stress_sweep 增量统计（{run_id}）"
    P: List[str] = []
    A = P.append

    A(f"<h1>{_esc(title)}</h1>")
    A(f'<div class="callout"><b>生成时间：</b>{datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")}'
      "（Asia/Shanghai）</div>")
    A(f'<div class="callout"><b>数据源：</b><code>{_esc(str(root))}</code></div>')
    for line in caliber_lines(root, data, excluded, pm_info, task=task):
        A(f'<div class="callout">{_md_inline(line)}</div>')

    if svg_machine:
        A("<h2>重要指标增量图</h2>")
        A(f"<figure>{svg_machine}</figure>")
    A("<h2>影响指标增量图</h2>")
    A(f"<figure>{svg_impact}</figure>")

    A("<h2>增量汇总表（后一档 − 前一档）</h2>")
    for name, key, unit, nd in rows_spec:
        inc = compute_increments(data, key, _tiers_from_groups(groups))
        A(f"<h3>{_esc(name)} 增量（{_esc(unit)}）</h3>")
        A(_table(["维度"] + list(groups),
                 [[RESOURCE_LABEL[dim]] + [_inc_cell(v, nd) for v in inc[dim]] for dim in DIMS]))

    for dim in DIMS:
        rows = list(rows_spec) + list(MACHINE_ROWS) + list(STRESS_ROWS[dim])
        tiers = _dim_tiers(data, dim)
        dgroups = _groups_of(tiers)
        A(f"<h2>{_esc(SECTION_TITLE[dim])}</h2>")
        A("<h3>各档位均值</h3>")
        A(_table(["指标"] + [_tier_label(t) for t in tiers] + ["单位"],
                 [[name] + [_cell(data.get(dim, {}).get(t, {}).get(key), nd) for t in tiers]
                  + [unit or "—"] for name, key, unit, nd in rows],
                 numeric_from=1, numeric_to=len(tiers)))
        A("<h3>相邻档位增量（后一档 − 前一档）</h3>")
        A(_table(["指标"] + dgroups + ["单位"],
                 [[name] + [_inc_cell(v, nd) for v in compute_increments(data, key, tiers)[dim]]
                  + [unit or "—"] for name, key, unit, nd in rows],
                 numeric_from=1, numeric_to=len(dgroups)))

    A("<h2>备注</h2>")
    A("<ul>" + "".join(f"<li>{_md_inline(x)}</li>"
                       for x in remark_lines(root, data, excluded, task=task)) + "</ul>")

    A(f'<div class="footer">数据源：{_esc(str(root))} ｜ 图表为内联 SVG。</div>')

    return ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"UTF-8\">\n"
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
            f"<title>{_esc(title)}</title>\n<style>{HTML_CSS}</style>\n</head>\n"
            f'<body><div class="wrap">{"".join(P)}</div></body>\n</html>\n')


def main() -> int:
    ap = argparse.ArgumentParser(description="生视频 stress_sweep 相邻档位增量统计（Markdown / HTML + SVG）")
    ap.add_argument("--root", required=True, help="stress_sweep_t2v_<TS> 根目录")
    ap.add_argument("--out-md", default=None, help="输出 Markdown 路径（可选）")
    ap.add_argument("--out-html", default=None, help="输出 HTML 路径（可选；三张增量图内联）")
    ap.add_argument("--exclude", action="append", default=[], metavar="UNIT",
                    help="排除的档位单元目录名（可重复或逗号分隔，如 bandwidth_80）")
    ap.add_argument("--powermetrics-file", default=None,
                    help="powermetrics 文本；给出后计算「压测器窗口 effUtil」（启动 → 首请求 窗口）")
    ap.add_argument("--out-svg-machine", default=None, help="重要指标增量图 SVG（默认同目录派生）")
    ap.add_argument("--out-svg-impact", default=None, help="影响指标增量图 SVG（默认同目录派生）")
    ap.add_argument("--task", default="auto", choices=["auto", "t2i", "t2v"],
                    help="任务类型；auto 从 workload.jsonl 的 task 字段推断（缺省按 t2v）")
    args = ap.parse_args()

    if not args.out_md and not args.out_html:
        print("[abort] 必须至少提供 --out-md 或 --out-html", file=sys.stderr)
        return 1

    root = Path(args.root)
    if not root.is_dir():
        print(f"root not found: {root}", file=sys.stderr)
        return 1

    excluded = sorted({x.strip() for item in (args.exclude or [])
                       for x in str(item).split(",") if x.strip()})
    unknown = [n for n in excluded if not (root / n).is_dir()]
    if unknown:
        # 拼错/指错 root 时必须报错，避免静默生成「其实没排除」的完整统计
        print(f"[abort] --exclude 指定的单元在 {root} 下不存在：{', '.join(unknown)}", file=sys.stderr)
        return 1

    task = detect_task(root) if args.task == "auto" else args.task
    print(f"[task] {task}")
    data = collect(root, excluded)
    missing = [f"{d}_{t}" for d in DIMS for t in TIERS
               if t not in data[d] and f"{d}_{t}" not in excluded]
    if missing:
        print(f"[warn] 缺档位单元：{', '.join(missing)}（对应均值/增量显示 —）", file=sys.stderr)
    if excluded:
        print(f"[exclude] 跳过 {', '.join(excluded)}")
    if BASELINE_TIER not in data["cpu"]:
        print("[warn] 无 baseline_0：0 档与 0→20 显示 —", file=sys.stderr)

    pm_info = attach_gpu_effutil(root, data,
                                 Path(args.powermetrics_file) if args.powermetrics_file else None)
    if args.powermetrics_file and pm_info is None:
        print("[warn] powermetrics 解析失败或无采样：压测器窗口 effUtil 显示 —", file=sys.stderr)

    out_md = Path(args.out_md) if args.out_md else None
    out_html = Path(args.out_html) if args.out_html else None
    base = out_md or out_html
    svg_machine = Path(args.out_svg_machine) if args.out_svg_machine else \
        base.with_name(f"{base.stem}_重要指标增量图.svg")
    svg_impact = Path(args.out_svg_impact) if args.out_svg_impact else \
        base.with_name(f"{base.stem}_影响指标增量图.svg")

    groups = _groups_of(ALL_TIERS)
    legend = [{"name": RESOURCE_LABEL[d], "color": SERIES_COLOR[d]} for d in DIMS]

    def _panels(spec) -> List[Dict[str, Any]]:
        out = []
        for key, title, unit, nd in spec:
            inc = compute_increments(data, key)
            out.append({
                "title": title, "unit": unit, "nd": nd, "groups": groups,
                "series": [{"name": RESOURCE_LABEL[d], "color": SERIES_COLOR[d], "values": inc[d]}
                           for d in DIMS],
            })
        return out

    important_panels = []
    for dim, key, title, unit, nd in IMPORTANT_PANELS:
        inc = compute_increments(data, key)[dim]
        important_panels.append({
            "title": title, "unit": unit, "nd": nd, "groups": groups,
            "series": [{"name": RESOURCE_LABEL[dim], "color": SERIES_COLOR[dim], "values": inc}],
        })
    impact_panel_objs = _panels(impact_panels(task))
    svg_machine_str = render_svg(f"{_model_label(task)} 重要指标相邻档位增量（0→80）",
                                 important_panels, [])
    svg_impact_str = render_svg(f"{_model_label(task)} 影响指标相邻档位增量（0→80）",
                                impact_panel_objs, legend)

    # SVG 落盘：Markdown 引用同目录文件；HTML 默认内联，仅在显式指定时落盘
    for path, text, explicit in ((svg_machine, svg_machine_str, args.out_svg_machine),
                                 (svg_impact, svg_impact_str, args.out_svg_impact)):
        if out_md is not None or explicit:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(build_markdown(root, data, svg_impact, groups, out_md,
                                         excluded, svg_machine, pm_info, task=task),
                          encoding="utf-8")
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(build_html(root, data, svg_impact_str, groups,
                                       out_html, excluded, svg_machine_str, pm_info,
                                       task=task),
                            encoding="utf-8")
    print(f"[done] md={out_md} html={out_html} svg_machine={svg_machine} svg_impact={svg_impact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
