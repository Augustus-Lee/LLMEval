# -*- coding: utf-8 -*-
"""回填 stage_*_requests.jsonl 中缺失的 prefill_s / prefill_tok_per_s（TTFT 近似口径）。

适用场景：MLX 等无服务端 timing 的引擎，逐请求数据里 prefill_s/prefill_tok_per_s 为 null。
口径（与 write_sweep_report.py 的报告回退一致）：
    prefill_s        = ttft_s − (decode_s / completion_tokens)      # 扣除首 token decode
    prefill_tok_per_s = prefill_tokens / prefill_s
    prefill_tokens   = 原值（缺失时 prompt_tokens − cache_hit_tokens）
仅填充 null/缺失值，已有数值不覆盖；成功回填的记录追加 prefill_s_source="ttft_approx"。

用法：
    python3 tools/backfill_prefill_approx.py --root <stress_sweep 根目录> --dry-run   # 只统计
    python3 tools/backfill_prefill_approx.py --root <stress_sweep 根目录>             # 备份原文件后写盘
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def backfill_record(r: Dict[str, Any]) -> bool:
    if _finite(r.get("prefill_tok_per_s")):
        return False  # 已有值，不覆盖
    ttft = r.get("ttft_s")
    ds = r.get("decode_s")
    ct = r.get("completion_tokens")
    pt = r.get("prefill_tokens")
    if not _finite(pt):
        prompt = r.get("prompt_tokens")
        ch = r.get("cache_hit_tokens")
        if _finite(prompt):
            pt = (max(0, float(prompt) - float(ch)) if _finite(ch) else float(prompt))
    if not (_finite(ttft) and _finite(ds) and _finite(ct) and float(ct) > 0
            and _finite(pt) and float(pt) > 0):
        return False
    approx = float(ttft) - float(ds) / float(ct)
    if approx <= 0:
        return False
    r["prefill_s"] = approx
    r["prefill_tok_per_s"] = float(pt) / approx
    r["prefill_s_source"] = "ttft_approx"
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="回填 prefill_s / prefill_tok_per_s（TTFT 近似口径）")
    ap.add_argument("--root", required=True, help="stress_sweep 根目录")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[abort] 目录不存在：{root}")
        return 1

    backup_dir = None
    if not args.dry_run:
        import time
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_dir = root / f"prefill_backfill_backup_{ts}"
        backup_dir.mkdir(exist_ok=False)
        print(f"[backup] 原文件将备份到：{backup_dir}")

    total_files = total_rows = filled = already = 0
    per_unit: Dict[str, int] = {}
    for unit in sorted(root.iterdir()):
        if not unit.is_dir():
            continue
        for c in (1, 2, 3, 4):
            p = unit / "bench" / f"stage_{c}_requests.jsonl"
            if not p.exists():
                continue
            total_files += 1
            lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            out_lines: List[str] = []
            file_filled = 0
            for line in lines:
                r = json.loads(line)
                total_rows += 1
                if _finite(r.get("prefill_tok_per_s")):
                    already += 1
                elif backfill_record(r):
                    file_filled += 1
                    filled += 1
                out_lines.append(json.dumps(r, ensure_ascii=False))
            if file_filled and not args.dry_run:
                dst = backup_dir / p.relative_to(root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(p.read_bytes())
                p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            if file_filled:
                per_unit[unit.name] = per_unit.get(unit.name, 0) + file_filled

    print(f"文件 {total_files} 个 / 记录 {total_rows} 条：已有值 {already}，本次回填 {filled}")
    for name, n in per_unit.items():
        print(f"  {name}: 回填 {n}")
    if args.dry_run:
        print("[dry-run] 未写盘")
    else:
        print(f"[done] 已写盘，原文件备份于 {backup_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
