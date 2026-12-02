# -*- coding: utf-8 -*-
"""截断 powermetrics 日志到指定时刻（含该时刻之前的全部采样）。

用途：正式 sweep 于 2026-11-30 20:43:59 结束，powermetrics 一直在跑、日志持续增长；
     保留 20:45 之前的采样，丢弃之后的，使日志与评测窗口对齐。

用法（需 sudo，文件属 root）：
    sudo python3 tools/truncate_powermetrics.py            # 截断到 2026-11-30 20:45:00
    sudo python3 tools/truncate_powermetrics.py --dry-run  # 只统计不写盘

保护：
    1. 若 powermetrics 进程仍在运行则拒绝执行（先停进程再截断）。
    2. 只做头部截断（丢弃截断点之后内容），不移动/重命名/删除文件。
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

DEFAULT_PATH = os.path.expanduser("~/AA/Qwen3.8-27B/powermetrics_qwen38.txt")
# 与实测样本头一致：*** Sampled system activity (Mon Nov 30 18:49:03 2026 +0800) (2020.70ms elapsed) ***
HEADER_RE = re.compile(
    rb"\*\*\* Sampled system activity \((\w{3} \w{3} +\d+ \d{2}:\d{2}:\d{2} \d{4} [+-]\d{4})\)")


def powermetrics_running() -> bool:
    try:
        out = subprocess.run(["pgrep", "-x", "powermetrics"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and out.stdout.strip() != ""
    except Exception:
        return True  # 无法确认时按在运行处理，拒绝截断


def main() -> int:
    ap = argparse.ArgumentParser(description="截断 powermetrics 日志到指定时刻")
    ap.add_argument("--path", default=DEFAULT_PATH)
    ap.add_argument("--cutoff", default="2026-11-30 20:45:00 +0800",
                    help="保留截止时刻（该时刻之前的采样保留），默认 sweep 结束后 1 分钟")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    args = ap.parse_args()

    if powermetrics_running():
        print("[abort] powermetrics 仍在运行，先停进程再截断：sudo kill <PID>")
        return 1

    p = Path(args.path)
    if not p.exists():
        print(f"[abort] 文件不存在：{p}")
        return 1

    cutoff = datetime.strptime(args.cutoff, "%Y-%m-%d %H:%M:%S %z")
    data = p.read_bytes()
    size_before = len(data)

    kept = 0
    discarded = 0
    first_discard = None
    last_kept = None
    cut_offset = size_before
    for m in HEADER_RE.finditer(data):
        try:
            ts = datetime.strptime(m.group(1).decode("ascii"), "%a %b %d %H:%M:%S %Y %z")
        except (UnicodeDecodeError, ValueError):
            continue
        if ts > cutoff:
            discarded += 1
            if first_discard is None:
                first_discard = ts
                cut_offset = m.start()  # 字节偏移，与 data 一致
        else:
            kept += 1
            last_kept = ts

    if first_discard is None:
        print(f"[ok] 无晚于 {cutoff.isoformat()} 的采样，文件未改动（{size_before} 字节）")
        return 0

    print(f"统计：保留 {kept} 个采样（最后 {last_kept}），丢弃 {discarded} 个（首个 {first_discard}）")
    print(f"大小：{size_before} -> {cut_offset} 字节")
    if args.dry_run:
        print("[dry-run] 未写盘")
        return 0

    with open(p, "r+b") as f:
        f.truncate(cut_offset)
    print(f"[done] 已截断 {p} -> {cut_offset} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
