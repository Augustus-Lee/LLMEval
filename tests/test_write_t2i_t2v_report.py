# -*- coding: utf-8 -*-
"""write_t2i_t2v_report：stressor 达成值读取口径与 HTML「stressor 达成」列展示。

覆盖：
  - 带宽 mixed 模式 stressor 实际写出的 mixed_*_effective_gbps（报告曾只读旧字段
    measured_gb_s，导致带宽档达成值显示为「—」）；
  - 旧口径 measured_gb_s 仍可解析（向后兼容）；
  - GPU duty 以 0~1 原值展示（报告曾按百分比取整，显示成 0% / 1%）。
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.write_t2i_t2v_report import (  # noqa: E402
    _stressor_means,
    build_html,
    collect_unit,
)


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def _bandwidth_row(cpu: float, gpu: float) -> dict:
    return {"achieved": {"mixed_cpu_effective_gbps": cpu,
                         "mixed_gpu_effective_gbps": gpu,
                         "mixed_total_effective_gbps": round(cpu + gpu, 2),
                         "cpu_workers": 1, "duty": 0.2},
            "converged": True, "kind": "bandwidth", "target": 20.0}


class StressorMeansTest(unittest.TestCase):
    def test_bandwidth_mixed_fields(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_jsonl(d / "stressor_status.jsonl",
                         [_bandwidth_row(10.0, 20.0), _bandwidth_row(20.0, 30.0)])
            m = _stressor_means(d)
            self.assertAlmostEqual(m["bw_measured_gb_s"], 40.0)
            self.assertAlmostEqual(m["bw_cpu_gb_s"], 15.0)
            self.assertAlmostEqual(m["bw_gpu_gb_s"], 25.0)

    def test_bandwidth_legacy_measured_gb_s(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_jsonl(d / "stressor_status.jsonl", [
                {"achieved": {"measured_gb_s": 50.0}, "converged": True,
                 "kind": "bandwidth", "target": 20.0},
                {"achieved": {"measured_gb_s": 70.0}, "converged": True,
                 "kind": "bandwidth", "target": 20.0},
            ])
            m = _stressor_means(d)
            self.assertAlmostEqual(m["bw_measured_gb_s"], 60.0)
            self.assertIsNone(m["bw_cpu_gb_s"])
            self.assertIsNone(m["bw_gpu_gb_s"])

    def test_measured_gb_s_takes_precedence_over_mixed(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            row = _bandwidth_row(10.0, 20.0)
            row["achieved"]["measured_gb_s"] = 99.0
            _write_jsonl(d / "stressor_status.jsonl", [row])
            self.assertAlmostEqual(_stressor_means(d)["bw_measured_gb_s"], 99.0)

    def test_cpu_percent_and_gpu_duty(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_jsonl(d / "stressor_status.jsonl", [
                {"achieved": {"cpu_percent": 20.0}, "converged": False,
                 "kind": "cpu", "target": 20.0},
                {"achieved": {"cpu_percent": 22.0}, "converged": True,
                 "kind": "cpu", "target": 20.0},
                {"achieved": {"gpu_duty": 0.2, "gpu_mode": "mixed"}, "converged": True,
                 "kind": "gpu", "target": 20.0},
            ])
            m = _stressor_means(d)
            self.assertAlmostEqual(m["cpu_percent"], 21.0)
            self.assertAlmostEqual(m["gpu_duty"], 0.2)
            self.assertIsNone(m["bw_measured_gb_s"])


class HtmlAchievedCellTest(unittest.TestCase):
    def _unit(self, root: Path, name: str, status_rows) -> dict:
        d = root / name
        _write_jsonl(d / "workload.jsonl", [{
            "task": "t2v", "end_to_end_s": 100.0, "load_s": 1.5, "error": None,
            "is_warm": True, "timing_source": "ws_events",
        }])
        _write_jsonl(d / "monitor" / "metrics.jsonl", [{
            "cpu": {"used_percent": 10.0},
            "memory": {"used_gib_approx": 50.0, "total_gib": 64.0,
                       "available_gib_approx": 8.0, "compressor_stored_gib": 1.0},
            "gpu": {"gpu_usage_percent": 99.0},
            "swap": {"used_mib": 1000.0},
        }])
        _write_jsonl(d / "stressor_status.jsonl", status_rows)
        return collect_unit(d, {})

    def test_gpu_duty_and_bandwidth_cells(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            units = [
                self._unit(root, "gpu_20", [
                    {"achieved": {"gpu_duty": 0.2, "gpu_mode": "mixed"},
                     "converged": True, "kind": "gpu", "target": 20.0}]),
                self._unit(root, "bandwidth_20", [_bandwidth_row(8.0, 20.0)]),
            ]
            out = root / "report.html"
            build_html(units, "t2v", "t2v_20261215_000007", out)
            html = out.read_text(encoding="utf-8")
            self.assertIn("GPU duty 0.20", html)
            self.assertNotIn("GPU duty 0%", html)
            self.assertIn("28 GB/s", html)

class MemContaminatedTest(unittest.TestCase):
    def test_contaminated_attempt_dir_is_skipped(self):
        """sweep 重跑前保留的 contaminated_<dim>_<tier>_<TS> 现场不能进报告。"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "contaminated_bandwidth_60_094512"
            _write_jsonl(d / "workload.jsonl",
                         [{"task": "t2v", "end_to_end_s": 3409.3, "load_s": 1.8, "error": None}])
            self.assertIsNone(collect_unit(d, {}))

    def test_mem_contaminated_marker_surfaces_in_errors(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "bandwidth_60"
            _write_jsonl(d / "workload.jsonl",
                         [{"task": "t2v", "end_to_end_s": 3409.3, "load_s": 1.8, "error": None}])
            (d / "mem_contaminated.json").write_text(json.dumps(
                {"verdict": "mem_swapin", "swapin_pages": "516988",
                 "excess_s": "120.1", "attempt": 1}), encoding="utf-8")
            u = collect_unit(d, {})
            self.assertEqual(u["mem_verdict"], "mem_swapin")
            self.assertTrue(any("内存污染" in e for e in u["errors"]), u["errors"])

    def test_no_marker_means_no_verdict(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "cpu_20"
            _write_jsonl(d / "workload.jsonl",
                         [{"task": "t2v", "end_to_end_s": 2519.7, "load_s": 1.5, "error": None}])
            u = collect_unit(d, {})
            self.assertIsNone(u["mem_verdict"])
            self.assertEqual(u["errors"], [])

class ExtraChartsTest(unittest.TestCase):
    """其它关键指标（text_encode_s / first_step_s / denoise_step_s / video_sec_per_hour）图表。"""

    def _units(self, root: Path, task: str = "t2v"):
        def unit(name, e2e, text_enc, first, step):
            d = root / name
            row = {"task": task, "end_to_end_s": e2e, "load_s": 1.5, "error": None,
                   "is_warm": True, "timing_source": "ws_events",
                   "text_encode_s": text_enc, "first_step_s": first, "denoise_step_s": step}
            if task == "t2v":
                row.update({"num_frames": 33, "fps": 16})
            _write_jsonl(d / "workload.jsonl", [row])
            return collect_unit(d, {})

        return [unit("baseline_0", 3000.0, 12.0, 190.0, 150.0),
                unit("cpu_20", 2500.0, 11.0, 130.0, 125.0),
                unit("gpu_20", 2650.0, 11.5, 135.0, 131.0),
                unit("bandwidth_20", 2580.0, 13.0, 133.0, 127.0)]

    def test_four_extra_charts_present(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "report.html"
            build_html(self._units(root), "t2v", "t2v_20261215_000007", out)
            html = out.read_text(encoding="utf-8")
            for key in ("text_encode_s vs 档位", "first_step_s vs 档位",
                        "denoise_step_s vs 档位", "video_sec_per_hour vs 档位"):
                self.assertIn(key, html)
            # 端到端 1 张 + 其它 4 张
            self.assertEqual(html.count('<svg class="chart-svg"'), 5)
            self.assertIn("三、其它关键指标 vs 档位", html)
            self.assertIn("视频秒/小时", html)

    def test_video_sec_per_hour_value(self):
        with tempfile.TemporaryDirectory() as td:
            u = self._units(Path(td))[0]  # baseline：e2e 3000s，33 帧 / 16 fps
            self.assertAlmostEqual(u["video_sec_per_hour"], 33 / 16 / 3000 * 3600, places=6)
            self.assertAlmostEqual(u["segments"]["denoise_step_s"], 150.0, places=6)

    def test_no_video_chart_without_frames(self):
        """生图记录没有 num_frames / fps：不出视频产出率图，也不出「视频秒/小时」列。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            units = []
            for name in ("baseline_0", "cpu_20"):
                d = root / name
                _write_jsonl(d / "workload.jsonl", [{
                    "task": "t2i", "end_to_end_s": 10.0, "model_load_s": 1.0, "error": None}])
                units.append(collect_unit(d, {}))
            out = root / "report.html"
            build_html(units, "t2i", "t2i_20261215_000007", out)
            html = out.read_text(encoding="utf-8")
            self.assertIsNone(units[0]["video_sec_per_hour"])
            self.assertNotIn("video_sec_per_hour vs 档位", html)
            self.assertNotIn("视频秒/小时", html)
            # 分段字段全缺 → 其它图也不出，只剩端到端图
            self.assertEqual(html.count('<svg class="chart-svg"'), 1)


if __name__ == "__main__":
    unittest.main()
