# -*- coding: utf-8 -*-
"""截断 powermetrics 日志到指定时间窗口（可截头 + 截尾）。

用途示例：
    # 只保留 [start, cutoff] 之间（截头 + 截尾）
    sudo python3 tools/truncate_powermetrics.py \
        --path ~/AA/Gemma-4-26B-A4B/powermetrics_gemma4.txt \
        --start  "2026-12-04 00:00:00 +0800" \
        --cutoff "2026-12-04 05:38:00 +0800"

    # 仅截尾（保留 cutoff 之前全部）
    sudo python3 tools/truncate_powermetrics.py \
        --path <file> --cutoff "2026-12-04 05:38:00 +0800"

    # 仅截头（保留 start 之后全部）
    sudo python3 tools/truncate_powermetrics.py \
        --path <file> --start "2026-12-04 00:00:00 +0800"

保护：
    1. 若 powermetrics 进程仍在运行则拒绝执行（先停进程再截断）。
    2. 保留文件开头的 system profiler 头部，仅裁剪采样区间；不移动/重命名/删除文件。
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

DEFAULT_PATH = os.path.expanduser("~/AA/Qwen3.8-27B/powermetrics_qwen38.txt")
HEADER_RE = re.compile(
    rb"\*\*\* Sampled system activity \((\w{3} \w{3} +\d+ \d{2}:\d{2}:\d{2} \d{4} [+-]\d{4})\)")
TS_FMT = "%a %b %d %H:%M:%S %Y %z"


def powermetrics_running() -> bool:
    try:
        out = subprocess.run(["pgrep", "-x", "powermetrics"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and out.stdout.strip() != ""
    except Exception:
        return True  # 无法确认时按在运行处理，拒绝截断


def parse_ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z")


def iter_samples(data: bytes):
    """返回 (first_offset, [(ts, offset), ...])；无采样头时 first_offset 为 None。"""
    first_offset = None
    samples = []
    for m in HEADER_RE.finditer(data):
        if first_offset is None:
            first_offset = m.start()
        try:
            ts = datetime.strptime(m.group(1).decode("ascii"), TS_FMT)
        except (UnicodeDecodeError, ValueError):
            continue
        samples.append((ts, m.start()))
    return first_offset, samples


def main() -> int:
    ap = argparse.ArgumentParser(description="截断 powermetrics 日志到指定时间窗口")
    ap.add_argument("--path", default=DEFAULT_PATH)
    ap.add_argument("--start", default=None,
                    help="开始时刻（保留 >= start 的采样；省略则不截头），格式 'YYYY-MM-DD HH:MM:SS +0800'")
    ap.add_argument("--cutoff", default=None,
                    help="截止时刻（保留 <= cutoff 的采样；省略则不截尾），格式 'YYYY-MM-DD HH:MM:SS +0800'")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    args = ap.parse_args()

    start_ts = parse_ts(args.start) if args.start else None
    cutoff_ts = parse_ts(args.cutoff) if args.cutoff else None
    if start_ts is None and cutoff_ts is None:
        print("[abort] 必须至少提供 --start 或 --cutoff")
        return 1
    if start_ts is not None and cutoff_ts is not None and start_ts > cutoff_ts:
        print("[abort] --start 晚于 --cutoff")
        return 1

    if powermetrics_running():
        print("[abort] powermetrics 仍在运行，先停进程再截断：sudo kill <PID>")
        return 1

    p = Path(args.path)
    if not p.exists():
        print(f"[abort] 文件不存在：{p}")
        return 1

    data = p.read_bytes()
    size_before = len(data)
    first_offset, samples = iter_samples(data)
    if first_offset is None:
        print("[abort] 未在文件中找到任何 powermetrics 采样头")
        return 1

    total = len(samples)

    # 截头：保留第一个 ts >= start 的采样；之前的采样丢弃。
    kept_start_off = first_offset  # 默认不截头，从第一个采样头开始
    head_discard = 0
    if start_ts is not None:
        kept_start_off = None
        for ts, off in samples:
            if ts >= start_ts:
                kept_start_off = off
                break
        if kept_start_off is None:
            kept_start_off = len(data)  # 无采样落在窗口内
        head_discard = sum(1 for ts, _ in samples if ts < start_ts)

    # 截尾：保留到第一个 ts > cutoff 的采样之前。
    kept_end_off = len(data)  # 默认不截尾，留到文件末尾
    tail_discard = 0
    if cutoff_ts is not None:
        for ts, off in samples:
            if ts > cutoff_ts:
                kept_end_off = off
                break
        tail_discard = sum(1 for ts, _ in samples if ts > cutoff_ts)

    header = data[:first_offset]
    new_data = header + data[kept_start_off:kept_end_off]
    new_size = len(new_data)
    kept = total - head_discard - tail_discard

    print(f"采样统计：总 {total}，截头丢弃 {head_discard}，截尾丢弃 {tail_discard}，保留 {kept}")
    if args.start:
        print(f"  --start: 保留 ts >= {start_ts.isoformat()}")
    if args.cutoff:
        print(f"  --cutoff: 保留 ts <= {cutoff_ts.isoformat()}")
    print(f"大小：{size_before} -> {new_size} 字节")
    if args.dry_run:
        print("[dry-run] 未写盘")
        return 0

    with open(p, "r+b") as f:
        f.seek(0)
        f.write(new_data)
        f.truncate(new_size)
    print(f"[done] 已重写 {p} -> {new_size} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
