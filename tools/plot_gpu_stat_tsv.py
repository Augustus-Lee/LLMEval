# -*- coding: utf-8 -*-
"""绘制 gpu_stat_sampler.sh 产出的 GPU 有效负载图（时间线 + 按档位）。

输入: --tsv  gpu_stat_sampler.sh 的 TSV 输出
      --run-log  (可选) stress sweep 的 run.log，用于划分档位边界与时间窗
      --out-png  输出图片路径
      --run-label 图表标题标签

上联图: X=时间, Y=GPU 有效负载(%)，档位边界画竖线并标注；
下联图: X=档位(按 run.log 顺序), Y=同阶段 GPU 有效负载分布(箱线+均值标注)。
无 run.log 时只画时间线。
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
from datetime import datetime
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# macOS 中文字体，避免标签乱码
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS",
                                   "Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_tsv(path: str) -> List[Tuple[datetime, float]]:
    rows: List[Tuple[datetime, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or not p[2]:
                continue
            try:
                ts = datetime.fromisoformat(p[0])
                # matplotlib 会把带时区的时间转 UTC 渲染，去 tzinfo 保持本地时刻
                rows.append((ts.replace(tzinfo=None), float(p[2])))
            except ValueError:
                continue
    return rows


def parse_run_log(path: str) -> List[Tuple[str, datetime, datetime]]:
    """从 run.log 解析档位名与起止时间，按出现顺序返回。"""
    units: List[Tuple[str, str, Optional[str]]] = []
    cur = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\[unit\] (.+?) shard=\d+ start (\S+)$", line)
            if m:
                cur = [m.group(1), m.group(2), None]
                continue
            m = re.match(r"\[unit\] (.+?) end (\S+)", line)
            if m and cur and cur[0] == m.group(1):
                cur[2] = m.group(2)
                units.append((cur[0], cur[1], cur[2]))
                cur = None
    out = []
    for name, s, e in units:
        if not e:
            continue
        out.append((name, s, e))
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", required=True, help="gpu_stat_sampler.sh 的 TSV")
    p.add_argument("--run-log", default=None, help="stress sweep run.log（可选）")
    p.add_argument("--out-png", required=True)
    p.add_argument("--run-label", default="")
    args = p.parse_args()

    rows = load_tsv(args.tsv)
    if not rows:
        print("no usable gpu samples in tsv")
        return 2
    sample_day = rows[0][0].strftime("%Y-%m-%d")

    # 档位边界
    phases: List[Tuple[str, datetime, datetime]] = []
    if args.run_log and os.path.exists(args.run_log):
        raw = parse_run_log(args.run_log)
        for name, s, e in raw:
            try:
                st = datetime.fromisoformat(f"{sample_day}T{s}+08:00").replace(tzinfo=None)
                en = datetime.fromisoformat(f"{sample_day}T{e}+08:00").replace(tzinfo=None)
            except ValueError:
                continue
            phases.append((name.replace(" ", ""), st, en))

    # 有档位信息时把时间线裁剪到评测窗口
    plot_rows = rows
    if phases:
        lo, hi = phases[0][1], phases[-1][2]
        plot_rows = [r for r in rows if lo <= r[0] <= hi]
    if not plot_rows:
        print("no samples inside eval window")
        return 2

    ys_all = [v for _, v in plot_rows]
    mean_all = statistics.fmean(ys_all)
    median_all = statistics.median(ys_all)
    p95_all = sorted(ys_all)[int(len(ys_all) * 0.95)]

    n_panels = 2 if phases else 1
    fig, axes = plt.subplots(n_panels, 1,
                             figsize=(15, 5.2 * n_panels),
                             gridspec_kw={"hspace": 0.42})
    ax = axes[0] if n_panels > 1 else axes
    label = f"{args.run_label} | " if args.run_label else ""

    # 上联: 时间线
    xs = [t for t, _ in plot_rows]
    ax.plot(xs, ys_all, linewidth=0.7, alpha=0.85, color="tab:blue")
    ax.axhline(median_all, color="tab:orange", linestyle="--", linewidth=1.0,
               label=f"中位数={median_all:.1f}%")
    ax.axhline(mean_all, color="tab:green", linestyle=":", linewidth=1.0,
               label=f"均值={mean_all:.1f}%")
    ax.axhline(p95_all, color="tab:red", linestyle=":", linewidth=0.8, alpha=0.7,
               label=f"P95={p95_all:.1f}%")
    for i, (name, st, en) in enumerate(phases):
        if i:
            ax.axvline(st, color="gray", linewidth=0.6, alpha=0.5)
        ax.text(st + (en - st) / 2, 106, name, ha="center", va="bottom",
                fontsize=8, rotation=0, color="dimgray")
    if phases:
        ax.set_xlim(phases[0][1], phases[-1][2])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("时间")
    ax.set_ylabel("GPU 有效负载 (%)")
    ax.set_title(f"{label}GPU 有效负载时间线（gpu_stat_sampler, n={len(plot_rows)}）")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)

    # 下联: 按档位分布
    if phases:
        ax2 = axes[1]
        data, labels, means = [], [], []
        for name, st, en in phases:
            seg = [v for t, v in plot_rows if st <= t <= en]
            if not seg:
                continue
            data.append(seg)
            labels.append(name)
            means.append(statistics.fmean(seg))
        bp = ax2.boxplot(data, tick_labels=labels, showmeans=True,
                         meanline=False, widths=0.55, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor("#aec7e8")
            box.set_alpha(0.6)
        for i, m in enumerate(means, start=1):
            ax2.annotate(f"{m:.1f}", xy=(i, m), xytext=(0, 6),
                         textcoords="offset points", ha="center",
                         fontsize=8, color="tab:red")
        ax2.set_ylim(0, 112)
        ax2.set_xlabel("评测档位（stress sweep，按时间顺序）")
        ax2.set_ylabel("GPU 有效负载 (%)")
        ax2.set_title("各档位 GPU 有效负载分布（箱线=样本分布，红字=均值）")
        ax2.grid(True, axis="y", alpha=0.25)
        plt.setp(ax2.get_xticklabels(), rotation=30, ha="right", fontsize=9)

    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    plt.close(fig)
    print(f"[done] samples={len(plot_rows)} phases={len(phases)} "
          f"mean={mean_all:.2f}% median={median_all:.2f}% P95={p95_all:.2f}% "
          f"png={args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
