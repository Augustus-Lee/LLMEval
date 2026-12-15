# -*- coding: utf-8 -*-
"""write_t2v_increment_report：相邻档位增量口径（后一档 − 前一档，只算 20→80）与 SVG 输出。"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import write_t2v_increment_report as w  # noqa: E402


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


class IncrementTest(unittest.TestCase):
    def _root(self, td: str) -> Path:
        root = Path(td)
        for dim in w.DIMS:
            for tier, e2e in zip(w.TIERS, (100.0, 110.0, 130.0, 170.0)):
                _write_jsonl(root / f"{dim}_{tier}" / "workload.jsonl", [{
                    "end_to_end_s": e2e, "denoise_step_s": e2e / 10,
                    "denoise_step_p50_s": e2e / 10, "denoise_step_p95_s": e2e / 10,
                    "first_step_s": e2e / 8, "text_encode_s": 1.0, "vae_decode_s": 1.0,
                    "num_frames": 33, "fps": 16, "error": None}])
        return root

    def test_increments_are_next_minus_prev(self):
        with tempfile.TemporaryDirectory() as td:
            data = w.collect(self._root(td))
            for dim in w.DIMS:
                self.assertEqual(w.compute_increments(data, "end_to_end_s")[dim],
                                 [10.0, 20.0, 40.0])
            # 只算 20→40 / 40→60 / 60→80 三个增量
            self.assertEqual(len(w.compute_increments(data, "end_to_end_s")["cpu"]), 3)
            self.assertAlmostEqual(data["cpu"][20]["video_sec_per_hour"],
                                   33 / 16 / 100 * 3600, places=6)

    def test_missing_tier_yields_none(self):
        data = {"cpu": {20: {"end_to_end_s": 1.0}, 40: {"end_to_end_s": 2.0}},
                "gpu": {}, "bandwidth": {}}
        inc = w.compute_increments(data, "end_to_end_s")
        self.assertEqual(inc["cpu"], [1.0, None, None])
        self.assertEqual(inc["gpu"], [None, None, None])

    def test_markdown_columns_and_sections(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            data = w.collect(root)
            groups = [f"{a}→{b}" for a, b in zip(w.TIERS, w.TIERS[1:])]
            md = w.build_markdown(root, data, Path("a.svg"), Path("b.svg"), groups)
            self.assertIn("| 维度 | 20→40 | 40→60 | 60→80 |", md)
            self.assertIn("| 指标 | 20→40 | 40→60 | 60→80 | 单位 |", md)
            self.assertIn("## CPU 资源竞争", md)
            self.assertIn("## GPU 资源竞争", md)
            self.assertIn("## 带宽竞争", md)
            self.assertIn("不含 0→20", md)   # 口径说明里显式排除 0→20
            self.assertIn("![影响指标增量图](a.svg)", md)

    def test_svg_panel_bars_and_labels(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "x.svg"
            w.write_svg(out, "t", [{
                "title": "p", "unit": "s", "nd": 1, "groups": ["20→40", "40→60"],
                "series": [{"name": "CPU", "color": "#2563eb", "values": [1.5, -2.0]},
                           {"name": "GPU", "color": "#059669", "values": [None, 3.0]}],
            }], [])
            svg = out.read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg"))
            self.assertIn("+1.5", svg)
            self.assertIn("−2.0", svg)
            self.assertIn("+3.0", svg)
            self.assertEqual(svg.count('width="14.0"'), 3)   # None 不画柱
            self.assertIn("20→40", svg)


if __name__ == "__main__":
    unittest.main()
