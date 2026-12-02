# -*- coding: utf-8 -*-
"""把 195 题评测清单切成 13 份分片，供 stress_sweep_15min.sh 的题数驱动模式使用。

分片口径：
    13 份分片（shard_01=baseline 无资源竞争；shard_02~13=cpu/gpu/bandwidth × 20/40/60/80），
    每档 15 题，合计 13*15 = 195 题。

硬约束：每个分片都必须包含全部 6 个数据集（每集 >= 1 题），保证单档内各评测集题目交错，
避免某一档题目来源单一导致指标不可比。

产出：
    results/stress_shards/shard_01.jsonl ~ shard_13.jsonl
    每行 {"dataset_id": "...", "record_index": N}，与 bench_accuracy_concurrency 的
    --manifest 输入格式一致。

可复现性：输入清单由 sample_195.py 以 seed=42 确定性生成；本脚本的分片分配也是确定性
（贪心轮换，不依赖随机数），同一输入清单输出完全一致。

用法：
    python tools/make_stress_shards.py --manifest results/sample_195_seed42.jsonl \
        --out-dir results/stress_shards
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent

DS_ORDER = ["gpqa", "mmlupro", "math500", "arcc", "gsm8k", "mmlu"]

# 13 档分片题数：每档（含 baseline）15 题
SHARD_SIZES: List[int] = [15] * 13


def load_manifest(path: Path) -> "OrderedDict[str, List[int]]":
    """读取抽样清单，按 dataset_id 分组（保持文件内顺序）。"""
    groups: "OrderedDict[str, List[int]]" = OrderedDict((ds, []) for ds in DS_ORDER)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            ds = e["dataset_id"]
            if ds not in groups:
                groups[ds] = []
            groups[ds].append(int(e["record_index"]))
    return groups


def build_allocation(groups: "OrderedDict[str, List[int]]") -> List[List[int]]:
    """构造 13×6 配额矩阵 M，M[i][j] = shard_i 中 dataset_j 的题数。

    保证：
      - 每行和 == SHARD_SIZES[i]
      - 每列和 == 该数据集题数 groups[ds]
      - 每 cell >= 1（每个分片都覆盖 6 个数据集）
    """
    n_shards = len(SHARD_SIZES)
    n_ds = len(DS_ORDER)
    group_count = [len(groups[ds]) for ds in DS_ORDER]

    if sum(SHARD_SIZES) != sum(group_count):
        raise SystemExit(
            f"分片题数合计 {sum(SHARD_SIZES)} != 清单题数 {sum(group_count)}，检查输入清单")

    # 每 cell 先保底 1 题，剩余题数再轮换填充
    M = [[1] * n_ds for _ in range(n_shards)]
    row_extra = [SHARD_SIZES[i] - n_ds for i in range(n_shards)]
    col_extra = [group_count[j] - n_shards for j in range(n_ds)]

    if min(row_extra) < 0 or min(col_extra) < 0:
        raise SystemExit("某数据集题数少于 13，无法保证每档都覆盖 6 个数据集")

    d = 0
    for i in range(n_shards):
        while row_extra[i] > 0:
            j = d % n_ds
            if col_extra[j] > 0:
                M[i][j] += 1
                col_extra[j] -= 1
                row_extra[i] -= 1
            d += 1

    # 校验约束
    for i in range(n_shards):
        assert sum(M[i]) == SHARD_SIZES[i], f"shard {i} 行和不匹配"
    for j in range(n_ds):
        col_sum = sum(M[i][j] for i in range(n_shards))
        assert col_sum == group_count[j], f"{DS_ORDER[j]} 列和不匹配 {col_sum} != {group_count[j]}"
    return M


def write_shards(groups: "OrderedDict[str, List[int]]", M: List[List[int]],
                 out_dir: Path) -> None:
    """按配额矩阵从各组取题，交错写入 13 个分片文件。

    游标跨分片全局递进：每个数据集的题目按清单顺序依次分给各分片，
    保证 (dataset_id, record_index) 在全部分片中恰好出现一次（无重叠、无遗漏）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ds = len(DS_ORDER)
    idx = [0] * n_ds  # 各数据集的全局取题游标（跨分片递增，不重置）
    for i, row in enumerate(M):
        remain = list(row)
        entries: List[tuple] = []  # (dataset_id, record_index)
        total = SHARD_SIZES[i]
        while len(entries) < total:
            for j in range(n_ds):
                if remain[j] <= 0:
                    continue
                ds = DS_ORDER[j]
                entries.append((ds, groups[ds][idx[j]]))
                idx[j] += 1
                remain[j] -= 1
                if len(entries) == total:
                    break

        shard_path = out_dir / f"shard_{i + 1:02d}.jsonl"
        with open(shard_path, "w", encoding="utf-8") as f:
            for ds, rec in entries:
                f.write(json.dumps({"dataset_id": ds, "record_index": rec},
                                   ensure_ascii=False) + "\n")

        dist = OrderedDict((ds, 0) for ds in DS_ORDER)
        for ds, _ in entries:
            dist[ds] += 1
        print(f"  shard_{i + 1:02d} n={total:2d} "
              + " ".join(f"{ds.split('_')[0][:8]}={c}" for ds, c in dist.items()))

    # 防回归校验：全部 (dataset_id, record_index) 必须全局唯一且总数 == 清单题数
    seen: set = set()
    for ds in DS_ORDER:
        for rec in groups[ds]:
            key = (ds, rec)
            if key in seen:
                raise SystemExit(f"[shards] 校验失败：{key} 重复出现")
            seen.add(key)
    n_manifest = sum(len(v) for v in groups.values())
    if len(seen) != n_manifest:
        raise SystemExit(f"[shards] 校验失败：唯一题数 {len(seen)} != 清单题数 {n_manifest}")
    print(f"[shards] 唯一性校验通过：{len(seen)} 题无重叠、无遗漏")
    return


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make_stress_shards",
        description="把 195 题清单切成 13 份分片（每档 15 题，每份覆盖 6 数据集）")
    parser.add_argument("--manifest", default="results/sample_195_seed42.jsonl")
    parser.add_argument("--out-dir", default="results/stress_shards")
    args = parser.parse_args(argv)

    manifest = ROOT / args.manifest
    if not manifest.exists():
        raise SystemExit(f"清单不存在：{manifest}（先运行 python tools/sample_195.py）")
    out_dir = ROOT / args.out_dir

    groups = load_manifest(manifest)
    total = sum(len(v) for v in groups.values())
    print(f"[shards] 读取清单 {manifest.name}，共 {total} 题")
    for ds in DS_ORDER:
        print(f"  {ds:8s} {len(groups[ds]):4d} 题")

    M = build_allocation(groups)
    write_shards(groups, M, out_dir)
    print(f"[shards] 已生成 {len(SHARD_SIZES)} 份分片 -> {out_dir}")
    print(f"[shards] 合计 {sum(SHARD_SIZES)} 题")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())