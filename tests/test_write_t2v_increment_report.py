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
                # 无 baseline_0 → 0→20 为 None，其余为后一档 − 前一档
                self.assertEqual(w.compute_increments(data, "end_to_end_s")[dim],
                                 [None, 10.0, 20.0, 40.0])
            # 档位序列 0→20 / 20→40 / 40→60 / 60→80 共四个增量
            self.assertEqual(len(w.compute_increments(data, "end_to_end_s")["cpu"]), 4)
            self.assertAlmostEqual(data["cpu"][20]["video_sec_per_hour"],
                                   33 / 16 / 100 * 3600, places=6)

    def test_baseline_becomes_tier_zero(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            _write_jsonl(root / "baseline_0" / "workload.jsonl", [{
                "end_to_end_s": 90.0, "denoise_step_s": 9.0, "denoise_step_p50_s": 9.0,
                "denoise_step_p95_s": 9.0, "first_step_s": 11.0, "text_encode_s": 1.0,
                "vae_decode_s": 1.0, "num_frames": 33, "fps": 16, "error": None}])
            data = w.collect(root)
            for dim in w.DIMS:
                self.assertEqual(data[dim][0]["end_to_end_s"], 90.0)   # 各维度共用基线
            inc = w.compute_increments(data, "end_to_end_s")["cpu"]
            self.assertAlmostEqual(inc[0], 10.0)                        # 0→20
            self.assertEqual(w._tier_label(0), "0（基线）")
            self.assertEqual(w._groups_of(w.ALL_TIERS), ["0→20", "20→40", "40→60", "60→80"])
            self.assertEqual(w._tiers_from_groups(["0→20", "20→40"]), [0, 20, 40])

    def test_missing_tier_yields_none(self):
        data = {"cpu": {20: {"end_to_end_s": 1.0}, 40: {"end_to_end_s": 2.0}},
                "gpu": {}, "bandwidth": {}}
        inc = w.compute_increments(data, "end_to_end_s")
        self.assertEqual(inc["cpu"], [None, 1.0, None, None])
        self.assertEqual(inc["gpu"], [None, None, None, None])

    def test_markdown_columns_and_sections(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            data = w.collect(root)
            groups = [f"{a}→{b}" for a, b in zip(w.TIERS, w.TIERS[1:])]
            md = w.build_markdown(root, data, Path("a.svg"), groups)
            self.assertIn("| 维度 | 20→40 | 40→60 | 60→80 |", md)
            self.assertIn("| 指标 | 20→40 | 40→60 | 60→80 | 单位 |", md)
            self.assertIn("## CPU 资源竞争", md)
            self.assertIn("## GPU 资源竞争", md)
            self.assertIn("## 带宽竞争", md)
            self.assertIn("增量含 0→20", md)   # 口径说明里显式排除 0→20
            self.assertIn("![影响指标增量图](a.svg)", md)
            self.assertNotIn("## 复现", md)     # 复现段落已按要求删除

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


class HtmlAndExcludeTest(unittest.TestCase):
    """HTML 输出、--exclude 排除档位、口径 / 备注按本轮数据生成。"""

    def _root(self, td: str) -> Path:
        root = Path(td)
        for dim in w.DIMS:
            for tier, e2e in zip(w.TIERS, (100.0, 110.0, 130.0, 170.0)):
                _write_jsonl(root / f"{dim}_{tier}" / "workload.jsonl", [{
                    "end_to_end_s": e2e, "denoise_step_s": e2e / 10,
                    "denoise_step_p50_s": e2e / 10, "denoise_step_p95_s": e2e / 10,
                    "denoise_total_s": e2e / 10 * 20, "steps": 20,
                    "first_step_s": e2e / 8, "text_encode_s": 1.0, "vae_decode_s": 1.0,
                    "num_frames": 33, "fps": 16, "error": None}])
        return root

    def test_html_sections_and_inline_svg(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            data = w.collect(root)
            groups = [f"{a}→{b}" for a, b in zip(w.TIERS, w.TIERS[1:])]
            html = w.build_html(root, data, "<svg id=\'a\'></svg>", groups)
            self.assertTrue(html.startswith("<!DOCTYPE html>"))
            for key in ("影响指标增量图", "增量汇总表（后一档 − 前一档）",
                        "CPU 资源竞争", "GPU 资源竞争", "带宽竞争", "备注"):
                self.assertIn(key, html)
            self.assertIn("<svg id=\'a\'></svg>", html)      # 图内联，单文件自包含
            self.assertIn("增量含 0→20", html)
            self.assertIn("<table>", html)
            self.assertIn("本轮无 baseline_0 单元", html)
            self.assertNotIn("复现", html)                  # 复现段落已按要求删除
            self.assertNotIn("压测达成增量图", html)        # 压测达成增量图已按要求删除
            # 传入机器指标图时多一节
            html2 = w.build_html(root, data, "", groups, svg_machine="<svg id='m'></svg>")
            self.assertIn("重要指标增量图", html2)
            self.assertIn("<svg id='m'></svg>", html2)

    def test_exclude_drops_tier_and_explains_reason(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            (root / "bandwidth_80" / "mem_contaminated.json").write_text(
                json.dumps({"verdict": "mem_swapin"}), encoding="utf-8")
            data = w.collect(root, ["bandwidth_80"])
            self.assertNotIn(80, data["bandwidth"])
            self.assertIn(60, data["bandwidth"])
            groups = [f"{a}→{b}" for a, b in zip(w.TIERS, w.TIERS[1:])]
            html = w.build_html(root, data, "", groups, excluded=["bandwidth_80"])
            self.assertIn("bandwidth_80", html)
            self.assertIn("资源竞争过大导致内存换页", html)
            self.assertIn("该档评测数据失真，故不纳入", html)
            self.assertIn("带宽最高档位取到 <code>bandwidth_60</code>", html)
            md = w.build_markdown(root, data, Path("a.svg"), groups,
                                  excluded=["bandwidth_80"])
            self.assertIn("未纳入本报告", md)
            # 带宽档的各档位均值表不再出现 80 列
            self.assertIn("| 指标 | 20 | 40 | 60 | 单位 |", md)

    def test_caliber_follows_this_run_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            _write_jsonl(root / "baseline_0" / "workload.jsonl", [{
                "end_to_end_s": 2400.0, "denoise_total_s": 2360.0, "steps": 20,
                "denoise_step_p50_s": 117.9, "error": None}])
            lines = w.caliber_lines(root, w.collect(root))
            self.assertIn("增量含 0→20", lines[0])
            self.assertIn("baseline_0` 本轮档后判据 ok（excess 2.0s）", lines[0])
            (root / "baseline_0" / "mem_contaminated.json").write_text(
                json.dumps({"verdict": "mem_excess"}), encoding="utf-8")
            lines = w.caliber_lines(root, w.collect(root))
            self.assertIn("被内存换页污染", lines[0])

    def test_gpu_effutil_window_from_powermetrics(self):
        """压测器窗口 effUtil = 启动→首请求 窗口内 Σ(f_i×r_i)/f_max 的均值。"""
        from datetime import datetime, timedelta, timezone
        tz = timezone(timedelta(hours=8))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, e2e in (("baseline_0", 2400.0), ("gpu_20", 2650.0)):
                _write_jsonl(root / name / "workload.jsonl", [{
                    "end_to_end_s": e2e, "denoise_step_s": e2e / 20, "error": None}])
            (root / "run.log").write_text("\n".join([
                "[unit] baseline 0 manifest=t2v_fixed1 start 22:40:31 attempt=1",
                "[unit] baseline 0 manifest=t2v_fixed1 end 23:20:19 workload=1 status=ok attempt=1",
                "[unit] gpu 20 manifest=t2v_fixed1 start 02:19:43 attempt=1",
                "[unit] gpu 20 manifest=t2v_fixed1 end 03:04:01 workload=1 status=ok attempt=1",
            ]) + "\n", encoding="utf-8")
            (root / "baseline_0" / "bench").mkdir(parents=True, exist_ok=True)
            (root / "gpu_20" / "bench").mkdir(parents=True, exist_ok=True)
            (root / "baseline_0" / "bench" / "runtime.json").write_text(
                json.dumps({"started_at": "2026-12-16T22:40:36+0800"}), encoding="utf-8")
            (root / "gpu_20" / "bench" / "runtime.json").write_text(
                json.dumps({"started_at": "2026-12-17T02:19:48+0800"}), encoding="utf-8")

            def block(ts, active, freqs):
                head = ts.strftime("%a %b %d %H:%M:%S %Y %z")
                dist = " ".join(f"{f} MHz: {p}%" for f, p in freqs)
                return [f"*** Sampled system activity ({head}) (2000.00ms elapsed) ***",
                        f"GPU HW active residency: {active:.2f}% ({dist})"]

            lines = []
            # 基线窗口 22:40:31→22:40:36：GPU 空闲 2.8% @338 MHz
            for i in range(6):
                lines += block(datetime(2026, 12, 16, 22, 40, 30, tzinfo=tz) + timedelta(seconds=2 * i),
                               2.8, [(338, 2.8), (1620, 0.0)])
            # gpu_20 窗口 02:19:43→02:19:48：15% @1620 MHz（窗口外放一条干扰采样）
            for i in range(6):
                lines += block(datetime(2026, 12, 17, 2, 19, 40, tzinfo=tz) + timedelta(seconds=2 * i),
                               15.0, [(338, 0.0), (1620, 15.0)])
            lines += block(datetime(2026, 12, 17, 2, 20, 10, tzinfo=tz), 99.0, [(1620, 99.0)])
            pm = root / "pm.txt"
            pm.write_text("\n".join(lines) + "\n", encoding="utf-8")

            data = w.collect(root)
            info = w.attach_gpu_effutil(root, data, pm)
            self.assertIsNotNone(info)
            self.assertEqual(info["f_max"], 1620)
            # gpu_20：15% @1620 → effUtil 15.0（窗口外的 99% 采样不参与）
            self.assertAlmostEqual(data["gpu"][20]["str_gpu_effutil_pct"], 15.0, places=3)
            # 基线：2.8% @338 MHz → 2.8×338/1620
            self.assertAlmostEqual(data["gpu"][0]["str_gpu_effutil_pct"], 2.8 * 338 / 1620, places=3)
            self.assertIn("压测器窗口 effUtil", "\n".join(w.caliber_lines(root, data, (), info)))

    def test_remark_flags_hot_tiers_and_bandwidth_ratio(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            # bandwidth_60：excess 超阈值（denoise 合计远大于 steps×p50）
            _write_jsonl(root / "bandwidth_60" / "workload.jsonl", [{
                "end_to_end_s": 130.0, "denoise_step_s": 13.0, "denoise_step_p50_s": 13.0,
                "denoise_step_p95_s": 13.0, "denoise_total_s": 400.0, "steps": 20,
                "first_step_s": 16.0, "text_encode_s": 1.0, "vae_decode_s": 1.0,
                "num_frames": 33, "fps": 16, "error": None}])
            for tier, gbps in zip(w.TIERS, (25.0, 57.0, 106.0, 140.0)):
                _write_jsonl(root / f"bandwidth_{tier}" / "stressor_status.jsonl",
                             [{"achieved": {"mixed_total_effective_gbps": gbps},
                               "converged": True, "kind": "bandwidth", "target": float(tier)}])
            data = w.collect(root)
            remarks = w.remark_lines(root, data)
            joined = "\n".join(remarks)
            self.assertIn("bandwidth_60", joined)
            self.assertIn("含换页停顿", joined)
            self.assertIn("gpu_duty", joined)
            self.assertIn("带宽档实测只到名义目标的", joined)
            self.assertIn("swap 增量", joined)




class T2iIncrementTest(unittest.TestCase):
    """生图泛化：吞吐指标 / 任务相关指标行 / 生成窗口回退。"""

    def _t2i_root(self, td: str) -> Path:
        root = Path(td)
        for dim in w.DIMS:
            for tier, e2e in zip(w.TIERS, (100.0, 110.0, 130.0, 170.0)):
                _write_jsonl(root / f"{dim}_{tier}" / "workload.jsonl", [{
                    "task": "t2i", "end_to_end_s": e2e, "denoise_step_s": e2e / 10,
                    "denoise_step_p50_s": e2e / 10, "denoise_step_p95_s": e2e / 10,
                    "first_step_s": e2e / 8, "text_encode_s": 1.0, "vae_decode_s": 1.0,
                    "width": 1024, "height": 1024, "steps": 30,
                    "denoise_total_s": e2e, "error": None}])
        return root

    def test_t2i_unit_metrics_throughput(self):
        with tempfile.TemporaryDirectory() as td:
            data = w.collect(self._t2i_root(td))
            m = data["cpu"][20]
            self.assertAlmostEqual(m["images_per_hour"], 3600.0 / 100.0, places=6)
            self.assertAlmostEqual(m["megapixels_per_hour"], 36.0 * (1024 * 1024 / 1e6), places=6)
            self.assertIsNone(m["video_sec_per_hour"])

    def test_impact_rows_are_task_aware(self):
        keys_t2v = [k for _, k, _, _ in w.impact_rows("t2v")]
        keys_t2i = [k for _, k, _, _ in w.impact_rows("t2i")]
        self.assertIn("video_sec_per_hour", keys_t2v)
        self.assertNotIn("video_sec_per_hour", keys_t2i)
        self.assertIn("images_per_hour", keys_t2i)
        self.assertIn("megapixels_per_hour", keys_t2i)
        panel_keys = [p[0] for p in w.impact_panels("t2i")]
        self.assertNotIn("video_sec_per_hour", panel_keys)
        self.assertIn("images_per_hour", panel_keys)

    def test_detect_task_from_rows(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(w.detect_task(self._t2i_root(td)), "t2i")
            t2v_root = Path(td) / "v"
            _write_jsonl(t2v_root / "cpu_20" / "workload.jsonl",
                         [{"task": "t2v", "end_to_end_s": 1.0, "error": None}])
            self.assertEqual(w.detect_task(t2v_root), "t2v")
            self.assertEqual(w.detect_task(Path(td) / "empty"), "t2v")

    def test_t2i_markdown_uses_t2i_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._t2i_root(td)
            data = w.collect(root)
            groups = w._groups_of(w.ALL_TIERS)
            md = w.build_markdown(root, data, Path("a.svg"), groups, task="t2i")
            self.assertIn("张/小时", md)
            self.assertNotIn("视频秒/小时", md)
            md_t2v = w.build_markdown(root, data, Path("a.svg"), groups)
            self.assertIn("视频秒/小时", md_t2v)

    def test_window_falls_back_to_record_epochs(self):
        """生图没有 bench/runtime.json → 用逐条 epoch 还原生成窗口切 monitor 样本。"""
        with tempfile.TemporaryDirectory() as td:
            unit = Path(td) / "cpu_20"
            _write_jsonl(unit / "workload.jsonl", [{
                "task": "t2i", "end_to_end_s": 100.0, "denoise_step_s": 10.0,
                "denoise_step_p50_s": 10.0, "denoise_step_p95_s": 10.0,
                "first_step_s": 12.0, "text_encode_s": 1.0, "vae_decode_s": 1.0,
                "width": 1024, "height": 1024, "steps": 30, "denoise_total_s": 300.0,
                "started_at_epoch": 1000.0, "ended_at_epoch": 1100.0, "error": None}])
            _write_jsonl(unit / "monitor" / "metrics.jsonl", [
                {"wall_time": 900.0, "cpu": {"used_percent": 99.0}},      # 窗口外
                {"wall_time": 1050.0, "cpu": {"used_percent": 20.0}},     # 窗口内
            ])
            m = w.unit_metrics(unit)
            self.assertEqual(m["n_monitor"], 1)
            self.assertAlmostEqual(m["cpu_used_pct"], 20.0, places=6)

if __name__ == "__main__":
    unittest.main()
