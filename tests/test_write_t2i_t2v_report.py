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
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.write_t2i_t2v_report import (  # noqa: E402
    _stressor_means,
    build_config_html,
    build_html,
    collect_unit,
    main,
    parse_run_log,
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
    """其它关键指标（text_encode_plus_first_step_s / denoise_step_s / video_sec_per_hour）图表。"""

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

    def test_three_extra_charts_without_component_charts(self):
        """text_encode_plus_first_step_s 为主图；text_encode_s / first_step_s 组成项图已删除。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "report.html"
            build_html(self._units(root), "t2v", "t2v_20261215_000007", out)
            html = out.read_text(encoding="utf-8")
            # 主图：text_encode_plus_first_step_s 必须在
            self.assertIn("text_encode_plus_first_step_s vs 档位", html)
            # 组成项单独图已删除
            self.assertNotIn("〔组成项〕", html)
            self.assertNotIn("text_encode_s vs 档位", html.replace("text_encode_plus_first_step_s vs 档位", ""))
            self.assertNotIn("首步耗时 first_step_s vs 档位", html)
            self.assertIn("denoise_step_s vs 档位", html)
            self.assertIn("video_sec_per_hour vs 档位", html)
            # 端到端 1 张 + 其它 3 张（合计 / denoise / video）
            self.assertEqual(html.count('<svg class="chart-svg"'), 4)
            self.assertIn("四、其它关键指标 vs 档位", html)
            self.assertIn("视频秒/小时", html)

    def test_t2i_component_charts_present_with_marker(self):
        """生图：组成项 te/first 单独图以〔组成项〕标记展示（2026-12-28 应用户要求加回）。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "report.html"
            build_html(self._units(root, task="t2i"), "t2i", "t2i_20261228_000001", out)
            html = out.read_text(encoding="utf-8")
            self.assertIn("〔组成项〕文本编码 text_encode_s vs 档位", html)
            self.assertIn("〔组成项〕首步耗时 first_step_s vs 档位", html)
            self.assertIn("text_encode_plus_first_step_s vs 档位", html)
            # 端到端 1 + 合计 1 + 组成项 2 + 去噪 1 + 单张生成 1 = 6（video N/A 不出）
            self.assertEqual(html.count('<svg class="chart-svg"'), 6)

    def test_prefill_total_is_per_row_sum_not_sum_of_means(self):
        """text_encode_plus_first_step_s 必须逐张相加再取均值，不能用两个均值相加。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = root / "baseline_0"
            # 张 A：te=10 fs=100（和 110）；张 B：te=30 fs=200（和 230）
            # 逐张求和后平均 = 170；两个均值相加 = (10+30)/2 + (100+200)/2 = 170（巧合相等）
            # 再加一张只有 te 的记录，使两种算法分叉：
            #   逐张求和（仅齐全的两张）= (110+230)/2 = 170
            #   均值相加（含缺 fs 的第三张）= 20 + 150 = 170 → 仍巧合，故用 te 缺失的组合验证
            rows = [
                {"task": "t2i", "end_to_end_s": 300.0, "error": None,
                 "text_encode_s": 10.0, "first_step_s": 100.0, "denoise_step_s": 5.0},
                {"task": "t2i", "end_to_end_s": 300.0, "error": None,
                 "text_encode_s": 30.0, "first_step_s": 200.0, "denoise_step_s": 5.0},
                # 缺 first_step_s：不计入 prefill_total，避免与前两张错误配对
                {"task": "t2i", "end_to_end_s": 300.0, "error": None,
                 "text_encode_s": 999.0, "denoise_step_s": 5.0},
            ]
            _write_jsonl(d / "workload.jsonl", rows)
            u = collect_unit(d, {})
            # 只用齐全的两张：(10+100 + 30+200) / 2 = 170
            self.assertAlmostEqual(u["segments"]["text_encode_plus_first_step_s"], 170.0, places=6)
            # 组成项均值仍按各自可用记录算（te 含第三张）
            self.assertAlmostEqual(u["segments"]["text_encode_s"], (10.0 + 30.0 + 999.0) / 3, places=6)
            self.assertAlmostEqual(u["segments"]["first_step_s"], 150.0, places=6)

    def test_prefill_total_none_when_components_missing(self):
        """两个组成项都缺时 text_encode_plus_first_step_s 为 None，不补 0。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d = root / "baseline_0"
            _write_jsonl(d / "workload.jsonl", [
                {"task": "t2i", "end_to_end_s": 300.0, "error": None, "denoise_step_s": 5.0},
            ])
            u = collect_unit(d, {})
            self.assertIsNone(u["segments"]["text_encode_plus_first_step_s"])

    def test_video_sec_per_hour_value(self):
        with tempfile.TemporaryDirectory() as td:
            u = self._units(Path(td))[0]  # baseline：e2e 3000s，33 帧 / 16 fps
            self.assertAlmostEqual(u["video_sec_per_hour"], 33 / 16 / 3000 * 3600, places=6)
            self.assertAlmostEqual(u["segments"]["denoise_step_s"], 150.0, places=6)

    def test_no_video_chart_without_frames(self):
        """生图记录没有 num_frames / fps：不出视频产出率图，改出「单张生成耗时」图。"""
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
            # 生图专属：单张生成耗时图（= e2e 均值）；口径说明不得残留 UMT5/视频文案
            self.assertIn("单张生成耗时 seconds_per_image vs 档位", html)
            self.assertIn("生成一张图耗时 (s)", html)
            self.assertNotIn("UMT5", html)
            # 分段字段全缺 → 合计/去噪图不出；端到端 1 + 单张生成耗时 1 = 2 张
            self.assertEqual(html.count('<svg class="chart-svg"'), 2)


class ExcludeUnitsTest(unittest.TestCase):
    """--exclude：把指定档位单元整体排除出 HTML 与 metrics（原始 sweep 数据不动）。"""

    E2E = (("baseline_0", 2380.0), ("cpu_20", 2511.0), ("cpu_40", 2591.0),
           ("cpu_60", 2621.0), ("cpu_80", 2706.0), ("gpu_20", 2649.0),
           ("gpu_40", 2913.0), ("gpu_60", 3341.0), ("gpu_80", 3499.0),
           ("bandwidth_20", 2549.0), ("bandwidth_40", 2860.0),
           ("bandwidth_60", 3495.0), ("bandwidth_80", 4749.0))

    def _root(self, td: str, names=None) -> Path:
        root = Path(td) / "stress_sweep_t2v_20261216_220018"
        for name, e2e in self.E2E:
            if names is not None and name not in names:
                continue
            _write_jsonl(root / name / "workload.jsonl", [{
                "task": "t2v", "end_to_end_s": e2e, "load_s": 1.5, "error": None,
                "is_warm": True, "timing_source": "ws_events",
                "num_frames": 33, "fps": 16,
            }])
        return root

    def _run(self, root: Path, out_dir: Path, *extra: str) -> int:
        argv = ["write_t2i_t2v_report.py", "--root", str(root),
                "--out-html", str(out_dir / "report.html"),
                "--out-metrics", str(out_dir / "report_metrics.json"), *extra]
        with mock.patch.object(sys, "argv", argv):
            return main()

    def test_excluded_unit_absent_from_html_and_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "out"
            out.mkdir()
            self.assertEqual(self._run(root, out, "--exclude", "bandwidth_80"), 0)
            html = (out / "report.html").read_text(encoding="utf-8")
            metrics = json.loads((out / "report_metrics.json").read_text(encoding="utf-8"))
            self.assertNotIn("bandwidth_80", html)
            self.assertNotIn("带宽 · 80%", html)          # 折线不画该点
            self.assertIn("带宽 · 60%", html)
            self.assertIn("CPU · 80%", html)              # 其余资源 80% 档仍在
            self.assertEqual(len(metrics["units"]), 12)
            self.assertNotIn("bandwidth_80", [u["name"] for u in metrics["units"]])
            self.assertEqual(metrics["excluded"], ["bandwidth_80"])
            self.assertTrue((root / "bandwidth_80" / "workload.jsonl").exists())  # 原始数据未动

    def test_exclude_comma_separated_and_repeated(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "out"
            out.mkdir()
            rc = self._run(root, out, "--exclude", "bandwidth_80,cpu_20",
                           "--exclude", " gpu_20 ")
            self.assertEqual(rc, 0)
            metrics = json.loads((out / "report_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["excluded"], ["bandwidth_80", "cpu_20", "gpu_20"])
            self.assertEqual(len(metrics["units"]), 10)

    def test_no_exclude_keeps_metrics_shape(self):
        """不带 --exclude 时行为不变：metrics 不出现 excluded 键。"""
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "out"
            out.mkdir()
            self.assertEqual(self._run(root, out), 0)
            metrics = json.loads((out / "report_metrics.json").read_text(encoding="utf-8"))
            self.assertNotIn("excluded", metrics)
            self.assertEqual(len(metrics["units"]), 13)

    def test_unknown_exclude_unit_aborts(self):
        """拼错单元名必须报错，不能静默生成「其实没排除」的完整报告。"""
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "out"
            out.mkdir()
            self.assertEqual(self._run(root, out, "--exclude", "bandwidth_90"), 1)
            self.assertFalse((out / "report.html").exists())

    def test_missing_middle_tier_does_not_shift_points(self):
        """缺中间档时折线点不能与相邻档串位（带宽缺 40% → 60% 仍标在 60%）。"""
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td, names=[n for n, _ in self.E2E if n != "bandwidth_40"])
            units = [collect_unit(root / n, {}) for n, _ in self.E2E if n != "bandwidth_40"]
            out = Path(td) / "report.html"
            build_html(units, "t2v", "t2v_20261216_220018", out)
            html = out.read_text(encoding="utf-8")
            self.assertIn("带宽 · 20%", html)
            self.assertIn("带宽 · 60%", html)
            self.assertNotIn("带宽 · 40%", html)
            self.assertIn("GPU · 40%", html)



class RunLogWindowTest(unittest.TestCase):
    """run.log 新格式（start 行尾带 attempt=N）+ 跨零点「正式评测窗口」。"""

    LOG = "\n".join([
        "[sweep] out=/x start=22:00:18 mode=题数驱动 sweep_mode=full",
        "[prewarm] start 22:00:19 frames=33 steps=20（不计入任何档位）",
        "[prewarm] end 22:39:31 rc=0 workload=1",
        "[unit] baseline 0 manifest=t2v_fixed1 start 22:40:31 attempt=1",
        "[unit] baseline 0 manifest=t2v_fixed1 end 23:20:19 workload=1 bench_rc=0 status=ok mem_verdict=ok swapin_pages=880 excess_s=27.9 attempt=1",
        "[unit] cpu 20 manifest=t2v_fixed1 start 23:21:19 attempt=1",
        "[unit] cpu 20 manifest=t2v_fixed1 end 00:03:19 workload=1 bench_rc=0 status=ok mem_verdict=ok swapin_pages=3946 excess_s=2.7 attempt=1",
        "[unit] bandwidth 80 manifest=t2v_fixed1 start 08:22:48 attempt=1",
        "[unit] bandwidth 80 manifest=t2v_fixed1 end 09:42:06 workload=1 bench_rc=0 status=ok mem_verdict=mem_swapin swapin_pages=1942494 excess_s=499.3 attempt=1",
        "[done] /x 09:43:06 units_ok=12 units_fail=1",
    ]) + "\n"

    UNITS = (("baseline_0", 2380.0), ("cpu_20", 2511.0), ("bandwidth_80", 4749.0))

    def _root(self, td: str) -> Path:
        root = Path(td) / "stress_sweep_t2v_20261216_220018"
        for name, e2e in self.UNITS:
            _write_jsonl(root / name / "workload.jsonl", [{
                "task": "t2v", "end_to_end_s": e2e, "load_s": 1.5, "error": None,
                "is_warm": True, "timing_source": "ws_events",
                "num_frames": 33, "fps": 16,
            }])
        (root / "run.log").write_text(self.LOG, encoding="utf-8")
        return root

    def _run(self, root: Path, out_dir: Path, *extra: str) -> int:
        argv = ["write_t2i_t2v_report.py", "--root", str(root),
                "--out-html", str(out_dir / "report.html"), *extra]
        with mock.patch.object(sys, "argv", argv):
            return main()

    def test_start_time_not_swallowed_by_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            meta = parse_run_log(self._root(td))
            self.assertEqual(meta["baseline_0"]["start"], "22:40:31")
            self.assertEqual(meta["baseline_0"]["end"], "23:20:19")
            self.assertEqual(meta["cpu_20"]["start"], "23:21:19")
            self.assertEqual(meta["bandwidth_80"]["end"], "09:42:06")

    def test_window_follows_log_order_across_midnight(self):
        """跨零点：不能按字典序取成 00:03:19–23:20:19。"""
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "out"
            out.mkdir()
            self.assertEqual(self._run(root, out), 0)
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn('card-num">22:40:31–09:42:06（跨日）</div>', html)

    def test_window_ignores_excluded_unit(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "out"
            out.mkdir()
            self.assertEqual(self._run(root, out, "--exclude", "bandwidth_80"), 0)
            html = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn('card-num">22:40:31–00:03:19（跨日）</div>', html)



class MechanismNotesTest(unittest.TestCase):
    """报告新增的机制 / 口径说明与 GPU 三列、带宽「名义 vs 实际」列。"""

    SPEC = (("baseline_0", 2380.0, 11.0, 118.0),
            ("cpu_20", 2511.0, 11.1, 124.5),
            ("gpu_20", 2650.0, 11.4, 131.3),
            ("bandwidth_20", 2550.0, 12.8, 126.2))

    LOG = "\n".join([
        "[unit] baseline 0 manifest=t2v_fixed1 start 22:40:31 attempt=1",
        "[unit] baseline 0 manifest=t2v_fixed1 end 23:20:19 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] cpu 20 manifest=t2v_fixed1 start 23:21:19 attempt=1",
        "[unit] cpu 20 manifest=t2v_fixed1 end 00:03:19 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] gpu 20 manifest=t2v_fixed1 start 02:19:43 attempt=1",
        "[unit] gpu 20 manifest=t2v_fixed1 end 03:04:01 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] bandwidth 20 manifest=t2v_fixed1 start 05:50:58 attempt=1",
        "[unit] bandwidth 20 manifest=t2v_fixed1 end 06:33:36 workload=1 bench_rc=0 status=ok attempt=1",
    ]) + "\n"

    def _root(self, td: str) -> Path:
        root = Path(td) / "stress_sweep_t2v_20261216_220018"
        for name, e2e, text_enc, step in self.SPEC:
            d = root / name
            _write_jsonl(d / "workload.jsonl", [{
                "task": "t2v", "end_to_end_s": e2e, "load_s": 1.5, "error": None,
                "is_warm": True, "timing_source": "ws_events",
                "text_encode_s": text_enc, "first_step_s": step + 3.0,
                "denoise_step_s": step, "denoise_total_s": step * 20,
                "num_frames": 33, "fps": 16,
            }])
            # 两条 monitor 样本：一条 GPU 空闲（文本编码窗口），一条 denoise 期满载
            idle = {"cpu": {"used_percent": 20.0},
                    "memory": {"used_gib_approx": 60.0, "total_gib": 64.0,
                               "available_gib_approx": 10.0, "compressor_stored_gib": 2.0},
                    "gpu": {"gpu_usage_percent": 2.8, "gpu_freq_mhz": 338.0,
                            "gpu_power_mw": 30.0, "gpu_max_freq_mhz": 1620.0,
                            "gpu_effective_utilization_percent": 0.6,
                            "cpu_clusters": {"P0-Cluster": {"residency_percent": 30.0},
                                             "P1-Cluster": {"residency_percent": 2.0}}},
                    "swap": {"used_mib": 1500.0}}
            busy = {"cpu": {"used_percent": 25.0},
                    "memory": {"used_gib_approx": 61.0, "total_gib": 64.0,
                               "available_gib_approx": 9.0, "compressor_stored_gib": 3.0},
                    "gpu": {"gpu_usage_percent": 99.9, "gpu_freq_mhz": 1441.0,
                            "gpu_power_mw": 20646.0, "gpu_max_freq_mhz": 1620.0,
                            "gpu_effective_utilization_percent": 88.5,
                            "cpu_clusters": {"P0-Cluster": {"residency_percent": 0.0},
                                             "P1-Cluster": {"residency_percent": 99.9}}},
                    "swap": {"used_mib": 1500.0}}
            _write_jsonl(d / "monitor" / "metrics.jsonl", [idle, busy])
        _write_jsonl(root / "cpu_20" / "stressor_status.jsonl",
                     [{"achieved": {"cpu_percent": v}, "converged": bool(i % 2),
                       "kind": "cpu", "target": 20.0} for i, v in enumerate(
                         [15.0, 19.0, 21.0, 24.0] * 6)])
        _write_jsonl(root / "gpu_20" / "stressor_status.jsonl",
                     [{"achieved": {"gpu_duty": 0.2, "gpu_mode": "mixed",
                                   "mem_mat_size": 2048, "mem_iters": 1,
                                   "comp_mat_size": 256, "comp_iters": 32},
                       "converged": True, "kind": "gpu", "target": 20.0} for _ in range(4)])
        _write_jsonl(root / "bandwidth_20" / "stressor_status.jsonl",
                     [{"achieved": {"mixed_cpu_effective_gbps": 8.0,
                                   "mixed_gpu_effective_gbps": 17.4,
                                   "mixed_total_effective_gbps": 25.4, "cpu_workers": 1},
                       "extra": {"measurement": "mixed_open_loop", "mode": "mixed"},
                       "converged": True, "kind": "bandwidth", "target": 20.0}
                      for _ in range(30)])
        (root / "run.log").write_text(self.LOG, encoding="utf-8")
        return root

    def _units(self, root: Path):
        meta = parse_run_log(root)
        return [collect_unit(root / n, meta) for n, _, _, _ in self.SPEC]

    def test_monitor_and_stressor_new_fields(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            u = {x["name"]: x for x in self._units(root)}
            mon = u["baseline_0"]["monitor"]
            self.assertAlmostEqual(mon["gpu_freq_mhz"], (338.0 + 1441.0) / 2)
            self.assertAlmostEqual(mon["gpu_power_mw"], (30.0 + 20646.0) / 2)
            self.assertAlmostEqual(mon["gpu_effective_utilization_pct"], (0.6 + 88.5) / 2)
            self.assertAlmostEqual(mon["gpu_max_freq_mhz"], 1620.0)
            self.assertAlmostEqual(mon["gpu_usage_pct_min"], 2.8)
            self.assertAlmostEqual(mon["gpu_idle_power_mw"], 30.0)
            self.assertAlmostEqual(mon["gpu_idle_cpu_clusters"]["P0-Cluster"], 30.0)
            st_cpu = u["cpu_20"]["stressor"]
            self.assertEqual(st_cpu["n_rows"], 24)
            self.assertAlmostEqual(st_cpu["converged_ratio"], 0.5)
            self.assertAlmostEqual(st_cpu["cpu_p5"], 15.0)
            self.assertAlmostEqual(st_cpu["cpu_p95"], 24.0)
            st_bw = u["bandwidth_20"]["stressor"]
            self.assertAlmostEqual(st_bw["bw_p5"], 25.4)
            self.assertEqual(st_bw["meta"]["extra_measurement"], "mixed_open_loop")
            self.assertEqual(u["gpu_20"]["stressor"]["meta"]["gpu_mode"], "mixed")
            self.assertEqual(u["gpu_20"]["stressor"]["meta"]["mem_mat_size"], 2048)

    def test_html_new_columns_and_notes(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "report.html"
            build_html(self._units(root), "t2v", "t2v_20261216_220018", out,
                       window="22:40:31–06:33:36（跨日）", theoretical_bw_gb_s=307.0)
            html = out.read_text(encoding="utf-8")
            # 新增三列
            for th in ("GPU 频率均值 (MHz)", "GPU 功耗均值 (W)", "GPU 有效利用率"):
                self.assertIn(th, html)
            # 带宽「名义 vs 实际」
            self.assertIn("名义 61 GB/s，达成 41%", html)
            self.assertIn("p5–p95 25–25", html)
            # GPU stressor 内核口径
            self.assertIn("mixed", html)
            self.assertIn("访存 2048 + 算力 256", html)
            # 机制 / 口径说明
            for title in ("GPU 列口径：", "stressor 口径：", "样本量与指标独立性："):
                self.assertIn(title, html)
            # 用户要求删除的两条结论
            self.assertNotIn("执行顺序与漂移：", html)
            self.assertNotIn("baseline 内存起点最干净：", html)
            # 2026-12-28 修正：撤回「编码在 CPU 上执行」的错误推断；
            # 用户要求删除「文本编码执行设备（未直接测量）」整段结论
            self.assertNotIn("实际在 CPU 上执行", html)
            self.assertNotIn("文本编码执行设备", html)
            self.assertIn("mixed_open_loop", html)
            self.assertIn("converged 比例仅", html)
            # 结论节新增：跨阶段影响 + 文本编码段落复用 + 两指标敏感度
            self.assertIn("跨阶段影响（Apple Silicon 统一内存）：", html)
            self.assertIn("带宽竞争不仅影响去噪阶段，也影响文本编码与首步阶段", html)
            self.assertIn("对于 Apple Silicon 统一内存架构，内存访问竞争具有跨计算阶段的影响。", html)
            self.assertIn("两指标敏感度（各资源最高竞争档）：", html)
            # 敏感度说明放在「四、其它关键指标 vs 档位」末尾，不在结论节
            self.assertLess(html.index("四、其它关键指标 vs 档位"),
                            html.index("两指标敏感度（各资源最高竞争档）："))
            self.assertLess(html.index("两指标敏感度（各资源最高竞争档）："),
                            html.index("五、资源监控（均值 + 峰值）"))
            self.assertLess(html.index("六、结论与注意事项"),
                            html.index("跨阶段影响（Apple Silicon 统一内存）："))

    def test_sensitivity_ranking_and_reason(self):
        """敏感度：text_encode_plus_first_step_s 为主判据，组成项行已删除，原因按主判据给。"""
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "report.html"
            build_html(self._units(root), "t2v", "t2v_20261216_220018", out)
            html = out.read_text(encoding="utf-8")
            self.assertIn("指标（相对 baseline）", html)
            # 主判据 + 去噪；组成项行不再出现
            self.assertIn("text_encode_plus_first_step_s</code>（文本编码+首步总量（主判据））", html)
            self.assertNotIn("〔组成〕", html)
            self.assertIn("denoise_step_s</code>（去噪单步）", html)
            # 合成数据：baseline te=11 fs=121 → prefill=132；denoise=118
            #   cpu_20  te=11.1 fs=127.5 → prefill=138.6 (+5.0%)；denoise 124.5 (+5.5%)
            #   gpu_20  te=11.4 fs=134.3 → prefill=145.7 (+10.4%)；denoise 131.3 (+11.3%)
            #   bw_20   te=12.8 fs=129.2 → prefill=142.0 (+7.6%)；denoise 126.2 (+6.9%)
            # 主判据之间比较 → 三档最敏感的都是 denoise_step_s（GPU 侧原因）
            self.assertIn("带宽 20%：", html)
            self.assertIn("最敏感的是 <code>denoise_step_s</code>", html)
            self.assertIn("首步与去噪在 GPU 上执行", html)
            # 排名只在主判据之间；组成项行已删除，不再出现拆解括号
            self.assertIn("主判据", html)
            self.assertNotIn("仅供拆解，不参与排名", html)
            # 单调性判定只看主判据（合计 + denoise）
            self.assertIn("随档位升高均单调上升。", html)

    def test_prefill_total_reason_when_it_is_most_sensitive(self):
        """text_encode_plus_first_step_s 成为最敏感指标时，原因走跨阶段口径。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "stress_sweep_t2v_prefill"
            # 构造：denoise 几乎不变，prefill（te+fs）大幅上升 → prefill_total 最敏感
            for name, te, fs, step in (("baseline_0", 10.0, 100.0, 120.0),
                                       ("cpu_20", 30.0, 300.0, 120.5),
                                       ("gpu_20", 31.0, 305.0, 121.0),
                                       ("bandwidth_20", 33.0, 320.0, 120.8)):
                d = root / name
                _write_jsonl(d / "workload.jsonl", [{
                    "task": "t2v", "end_to_end_s": 2000.0, "load_s": 1.5, "error": None,
                    "is_warm": True, "timing_source": "ws_events",
                    "text_encode_s": te, "first_step_s": fs,
                    "denoise_step_s": step, "denoise_total_s": step * 20,
                    "num_frames": 33, "fps": 16,
                }])
            out = Path(td) / "report.html"
            build_html([collect_unit(root / n, {}) for n in
                        ("baseline_0", "cpu_20", "gpu_20", "bandwidth_20")],
                       "t2v", "t2v_prefill_top", out)
            html = out.read_text(encoding="utf-8")
            # 三档主判据里 text_encode_plus_first_step_s 都远超 denoise_step_s
            self.assertIn("最敏感的是 <code>text_encode_plus_first_step_s</code>", html)
            # 带宽档走跨阶段口径
            self.assertIn("与 stressor 争用同一内存通道", html)
            # CPU / GPU 档走预填充两阶段口径；旧「内存换页共同影响」结论已删除
            self.assertIn("受资源争用影响", html)
            self.assertNotIn("内存换页共同影响", html)
            # 关键：组成项 text_encode_s 增幅更大，但不得抢走「最敏感」结论
            self.assertNotIn("最敏感的是 <code>text_encode_s</code>", html)

    def test_no_theoretical_bandwidth_keeps_cell_simple(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "report.html"
            build_html(self._units(root), "t2v", "t2v_20261216_220018", out)
            html = out.read_text(encoding="utf-8")
            self.assertNotIn("名义 61 GB/s", html)



class ConfigSectionTest(unittest.TestCase):
    """报告开头的「评测配置」双栏表（模型 / 引擎 / 权重 / 参数 / 机器 / 窗口 / 口径）。"""

    ENV = {
        "captured_at": "2026-12-16T22:00:18+0800",
        "host": "Jiuwen-MacMini",
        "cpu_brand": "Apple M5 Pro", "cpu_count": "18",
        "mem_bytes": "68719476736", "gpu_cores": "20",
        "macos": "ProductName:\t\tmacOS\nProductVersion:\t27.2\nBuildVersion:\t26B123",
        "python": "3.14.8",
        "comfyui": {"comfyui_version": "0.47.0", "devices": [{"name": "mps"}]},
        "workflow": {"path": "/x/tools/workflows/wan22_t2v_a14b_gguf_api.json",
                     "sha256": "8196d9d65646be6befb4b0613f5e7a91c294e2914dc2640876ce4a094c15cd15"},
        "manifest": {"path": "/x/results/t2v_fixed1_v2.jsonl"},
        "powermetrics_file": {"path": "/x/powermetrics_wan22_t2v.txt"},
        "weights": [
            {"path": "/m/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "size_bytes": 6735906897},
            {"path": "/m/HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", "size_bytes": 9650090496},
            {"path": "/m/LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", "size_bytes": 9650090496},
            {"path": "/m/vae/wan_2.1_vae.safetensors", "size_bytes": 253815318},
        ],
        "params": {"prewarm": 1},
    }

    LOG = "\n".join([
        "[sweep] out=/x start=22:00:18 mode=题数驱动 sweep_mode=full model=Wan2.2-T2V-A14B runtime=comfyui-gguf",
        "[sweep] manifest=/x/results/t2v_fixed1_v2.jsonl",
        "[sweep] powermetrics=/x/powermetrics_wan22_t2v.txt",
        "[unit] baseline 0 manifest=t2v_fixed1 start 22:40:31 attempt=1",
        "[unit] baseline 0 manifest=t2v_fixed1 end 23:20:19 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] cpu 20 manifest=t2v_fixed1 start 23:21:19 attempt=1",
        "[unit] cpu 20 manifest=t2v_fixed1 end 00:03:19 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] gpu 20 manifest=t2v_fixed1 start 02:19:43 attempt=1",
        "[unit] gpu 20 manifest=t2v_fixed1 end 03:04:01 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] bandwidth 20 manifest=t2v_fixed1 start 05:50:58 attempt=1",
        "[unit] bandwidth 20 manifest=t2v_fixed1 end 06:33:36 workload=1 bench_rc=0 status=ok attempt=1",
        "[unit] bandwidth 80 manifest=t2v_fixed1 start 08:22:48 attempt=1",
        "[unit] bandwidth 80 manifest=t2v_fixed1 end 09:42:06 workload=1 bench_rc=0 status=ok attempt=1",
    ]) + "\n"

    def _root(self, td: str) -> Path:
        root = Path(td) / "stress_sweep_t2v_20261216_220018"
        for name in ("baseline_0", "cpu_20", "gpu_20", "bandwidth_20", "bandwidth_80"):
            _write_jsonl(root / name / "workload.jsonl", [{
                "task": "t2v", "end_to_end_s": 2400.0, "load_s": 1.5, "error": None,
                "is_warm": True, "timing_source": "ws_events",
                "prompt_id": "vbench_04", "seed": 42, "steps": 20, "split_step": 18,
                "num_frames": 33, "fps": 16, "width": 832, "height": 480,
                "resolution": "480p", "cfg_high": 4.0, "cfg_low": 3.0,
                "sampler": "uni_pc", "scheduler": "simple", "shift": 12.0,
                "batch_size": 1, "quantization": "Q4_K_M",
                "benchmark": "VBench", "category": "human_action",
            }])
            _write_jsonl(root / name / "monitor" / "metrics.jsonl", [
                {"timestamp": 0.0, "cpu": {"used_percent": 10.0},
                 "memory": {"used_gib_approx": 60.0, "total_gib": 64.0,
                            "available_gib_approx": 10.0, "compressor_stored_gib": 2.0},
                 "gpu": {"gpu_usage_percent": 99.0}, "swap": {"used_mib": 1500.0}},
                {"timestamp": 2.2, "cpu": {"used_percent": 10.0},
                 "memory": {"used_gib_approx": 60.0, "total_gib": 64.0,
                            "available_gib_approx": 10.0, "compressor_stored_gib": 2.0},
                 "gpu": {"gpu_usage_percent": 99.0}, "swap": {"used_mib": 1500.0}},
            ])
        _write_jsonl(root / "gpu_20" / "stressor_status.jsonl", [
            {"achieved": {"gpu_duty": 0.2, "gpu_mode": "mixed", "mem_mat_size": 2048,
                          "comp_mat_size": 256}, "converged": True, "kind": "gpu", "target": 20.0}])
        (root / "bandwidth_80" / "mem_contaminated.json").write_text(
            json.dumps({"verdict": "mem_swapin", "swapin_pages": "1942494",
                        "excess_s": "499.3", "attempt": 1}), encoding="utf-8")
        (root / "run.log").write_text(self.LOG, encoding="utf-8")
        (root / "env.json").write_text(json.dumps(self.ENV, ensure_ascii=False), encoding="utf-8")
        return root

    def _units(self, root: Path, names):
        meta = parse_run_log(root)
        return [collect_unit(root / n, meta) for n in names]

    def test_config_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            names = ("baseline_0", "cpu_20", "gpu_20", "bandwidth_20")  # bandwidth_80 被排除
            html = build_config_html(root, self._units(root, names),
                                     "t2v_20261216_220018", "t2v",
                                     "22:40:31–06:33:36（跨日）")
            self.assertIn("一、评测配置（模型 / 引擎 / 机器 / 权重 / 口径）", html)
            self.assertIn('<div class="grid2">', html)
            for key in ("目标模型 / 引擎", "权重格式", "生成参数", "档位口径", "机器",
                        "正式评测窗口", "单元顺序", "每档题目数", "GPU 数据来源", "机器监控"):
                self.assertIn(key, html)
            self.assertIn("Wan2.2-T2V-A14B", html)
            self.assertIn("ComfyUI 0.47.0", html)
            self.assertIn("runtime=comfyui-gguf", html)
            self.assertIn("GGUF Q4_K_M（高噪 + 低噪双专家，9.65 GB × 2）", html)
            self.assertIn("合计 ≈ 26.29 GB", html)
            self.assertIn("33 帧 / 16 fps / 832×480（480p）", html)
            self.assertIn("steps=20（split_step=18 → 高噪 18 + 低噪 2）", html)
            self.assertIn("Jiuwen-MacMini（Apple M5 Pro / 18 CPU / 20 核 GPU / 64 GB）", html)
            self.assertIn("macOS 27.2（26B123）", html)
            self.assertIn("22:40:31 – 06:33:36（跨日，UTC+08:00）", html)
            self.assertIn("baseline 0 → cpu 20 → gpu 20 → bandwidth 20", html)
            self.assertIn("bandwidth_80 未纳入本报告", html)
            self.assertIn("固定 1 题 × 4 档位 = 4 次生成", html)
            self.assertIn("manifest=t2v_fixed1_v2.jsonl", html)
            self.assertIn("约 2.2 s 采样", html)
            # 未纳入档位说明：内存换页 → 数据失真不纳入；再次评测仍可能换页 → 最高档位下调
            self.assertIn("未纳入档位说明：", html)
            self.assertIn("bandwidth_80 未纳入本报告：资源竞争过大导致内存换页", html)
            self.assertIn("该档评测数据失真，故不纳入", html)
            self.assertIn("再次评测仍可能触发内存换页，故带宽最高档位取到 bandwidth_20", html)

    def test_config_section_inserted_by_build_html(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            units = self._units(root, ("baseline_0", "cpu_20"))
            out = Path(td) / "report.html"
            build_html(units, "t2v", "t2v_20261216_220018", out, root=root,
                       powermetrics={"n_samples": 20762, "first": "22:00:00", "last": "09:43:59"})
            html = out.read_text(encoding="utf-8")
            self.assertIn("一、评测配置", html)
            self.assertIn("二、评测概览", html)
            self.assertIn("六、结论与注意事项", html)
            self.assertIn("20,762 个采样", html)
            self.assertLess(html.index("一、评测配置"), html.index("二、评测概览"))

    def test_config_absent_without_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._root(td)
            out = Path(td) / "report.html"
            build_html(self._units(root, ("baseline_0",)), "t2v", "t2v_20261216_220018", out)
            html = out.read_text(encoding="utf-8")
            self.assertNotIn("评测配置", html)




def _t2i_row(pid, e2e, p50, p95, ratio, excess, *, w=1024, h=1024, pixel=None,
             text_enc=2.0, vae=6.5, **extra):
    row = {
        "task": "t2i", "prompt_id": pid, "error": None,
        "end_to_end_s": e2e, "generate_s": e2e - 0.05, "save_s": 0.05,
        "steps": 30, "width": w, "height": h, "resolution": f"{w}x{h}",
        "denoise_step_s": p50, "denoise_step_s_list": [p50] * 29,
        "denoise_step_p50_s": p50, "denoise_step_p95_s": p95,
        "denoise_total_s": p50 * 30 + excess, "excess_s": excess,
        "first_step_s": p50 * ratio, "first_step_ratio": ratio,
        "is_warm": ratio <= 1.5,
        "text_encode_s": text_enc, "vae_decode_s": vae,
        "model_load_s": 0.9, "timing_source": "mflux_callbacks",
        "pixel_sha256": pixel or f"px-{pid}", "output_sha256": f"out-{pid}",
        "image_cleanup": "gc-cache",
    }
    row.update(extra)
    return row


class T2iReportTest(unittest.TestCase):
    """生图专属指标 / run_summary / mem_metrics / 像素一致性 / 复测单元。"""

    def _unit(self, root: Path, name: str, rows, *, run_summary=None, mem_metrics=None):
        d = root / name
        _write_jsonl(d / "workload.jsonl", rows)
        if run_summary is not None:
            p = d / "bench" / "run_summary.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(run_summary, ensure_ascii=False), encoding="utf-8")
        if mem_metrics is not None:
            (d / "mem_metrics.json").write_text(json.dumps(mem_metrics, ensure_ascii=False),
                                               encoding="utf-8")
        return collect_unit(d, {})

    def test_t2i_unit_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u = self._unit(root, "cpu_20", [
                _t2i_row("a", 100.0, 10.0, 12.0, 1.0, 1.0),
                _t2i_row("b", 200.0, 11.0, 13.0, 2.0, 2.0),
                _t2i_row("c", 300.0, 12.0, 14.0, 3.0, 3.0),
            ])
            m = u["t2i"]
            self.assertAlmostEqual(m["images_per_hour"], 3 / 600.0 * 3600.0, places=6)
            self.assertAlmostEqual(m["megapixels_per_hour"], 18.0 * (1024 * 1024 / 1e6), places=6)
            self.assertAlmostEqual(m["step_p50_median_s"], 11.0, places=6)
            self.assertAlmostEqual(m["step_p95_median_s"], 13.0, places=6)
            self.assertAlmostEqual(m["step_p95_pooled_s"], 12.0, places=6)
            self.assertAlmostEqual(m["first_step_ratio_median"], 2.0, places=6)
            self.assertAlmostEqual(m["excess_mean_s"], 2.0, places=6)
            self.assertAlmostEqual(m["excess_max_s"], 3.0, places=6)
            self.assertEqual(m["image_cleanup"], "gc-cache")
            self.assertEqual(set(m["pixel_sha256"]), {"a", "b", "c"})

    def test_run_summary_and_mem_metrics_are_read_without_marking_contaminated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u = self._unit(
                root, "baseline_0", [_t2i_row("a", 100.0, 10.0, 12.0, 1.2, 0.5)],
                run_summary={"first_image_ratio": 0.92, "tier_is_warm": True,
                             "model_load_s": 0.9, "warmup_end_to_end_s": 358.9,
                             "scored_e2e_median_s": 390.4, "image_cleanup": "gc-cache"},
                mem_metrics={"mode": "record_only", "flags": ["gate_unmet"],
                             "gate": {"avail_gib": "18.8", "wired_gib": "14.7",
                                      "min_avail_gib": 24, "max_wired_gib": 16, "met": False},
                             "swapin_pages": "0", "excess_mean_s": "22.9",
                             "excess_max_s": "28.5", "watchdog_low_mem_observed": False})
            self.assertAlmostEqual(u["run_summary"]["first_image_ratio"], 0.92)
            self.assertIs(u["run_summary"]["tier_is_warm"], True)
            self.assertEqual(u["mem_metrics"]["flags"], ["gate_unmet"])
            # 只记录不拦截：不得打「内存污染」标记，也不得进错误摘要
            self.assertIsNone(u["mem_verdict"])
            self.assertEqual(u["errors"], [])

    def test_recheck_unit_is_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u = self._unit(root, "baseline_0_recheck", [_t2i_row("a", 100.0, 10.0, 12.0, 1.2, 0.5)])
            self.assertIs(u["is_recheck"], True)
            self.assertEqual(u["resource"], "baseline")
            self.assertEqual(u["tier"], 0.0)

    def test_recheck_kept_out_of_main_series_but_in_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "stress_sweep_t2i_20261221_000000"
            root.mkdir(parents=True)
            self._unit(root, "baseline_0", [_t2i_row("a", 100.0, 10.0, 12.0, 1.2, 0.5)])
            self._unit(root, "baseline_0_recheck", [_t2i_row("a", 101.0, 10.1, 12.1, 1.2, 0.5)])
            out_dir = Path(td) / "out"
            argv = ["write_t2i_t2v_report.py", "--root", str(root),
                    "--out-html", str(out_dir / "report.html"),
                    "--out-metrics", str(out_dir / "metrics.json")]
            with mock.patch.object(sys, "argv", argv):
                rc = main()
            self.assertEqual(rc, 0)
            payload = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual([u["name"] for u in payload["units"]], ["baseline_0"])
            self.assertEqual([u["name"] for u in payload["recheck_units"]], ["baseline_0_recheck"])
            html = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("复测单元", html)

    def test_t2i_html_omits_mem_observe_and_pixel_consistency(self):
        """内存观测（只记录、不拦截）与画面一致性（pixel_sha256 跨档）两节已从报告移除。

        数据层仍保留 mem_metrics / pixel_sha256（collect_unit 照常读取），只是不再渲染成章节；
        生图专属指标表照常渲染，但 SSIM / PSNR 两列已移除（数据层 ssim_mean/psnr_mean 保留）。
        """
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._unit(root, "baseline_0", [
                _t2i_row("a", 100.0, 10.0, 12.0, 1.2, 0.5, pixel="px-a"),
                _t2i_row("b", 120.0, 10.5, 12.5, 1.3, 0.6, pixel="px-b"),
            ], mem_metrics={"mode": "record_only", "flags": ["gate_unmet"],
                           "gate": {"avail_gib": "18.8", "wired_gib": "14.7",
                                    "min_avail_gib": 24, "max_wired_gib": 16, "met": False},
                           "swapin_pages": "0", "excess_mean_s": "22.9",
                           "excess_max_s": "28.5", "watchdog_low_mem_observed": False})
            cpu = self._unit(root, "cpu_20", [
                _t2i_row("a", 200.0, 20.0, 24.0, 2.0, 9.0, pixel="px-a"),
                _t2i_row("b", 240.0, 21.0, 25.0, 2.1, 9.5, pixel="px-b-changed"),
            ])
            out = root / "report.html"
            build_html([base, cpu], "t2i", "t2i_20261221_000000", out, root=root)
            html = out.read_text(encoding="utf-8")
            # 生图专属指标表照常出；SSIM / PSNR 列已删除
            self.assertIn("生图专属指标", html)
            self.assertNotIn("<th>SSIM</th>", html)
            self.assertNotIn("<th>PSNR</th>", html)
            # 注意 callout 不得残留旧轮硬编码（36 GB / 1024²/30 步 / 0/10）
            self.assertNotIn("36 GB", html)
            self.assertNotIn("1024²/30 步", html)
            self.assertNotIn("0/10", html)
            # tier_is_warm 列已删除（数据层 run_summary 保留）
            self.assertNotIn("<th>tier_is_warm</th>", html)
            self.assertIn("baseline_0", html)
            self.assertIn("cpu_20", html)
            # 两节已删除：标题与像素指纹都不再出现在 HTML
            self.assertNotIn("内存观测", html)
            self.assertNotIn("画面一致性", html)
            self.assertNotIn("px-b-changed"[:12], html)
            # 数据层不受影响：mem_metrics / pixel_sha256 仍被 collect_unit 读出
            self.assertEqual(base["mem_metrics"]["flags"], ["gate_unmet"])
            self.assertEqual(set(base["t2i"]["pixel_sha256"]), {"a", "b"})
            # 只加表格，不加图：生图章节里不得出现 SVG（原有图表数量不受影响）
            t2i_block = html[html.index("生图专属指标"):].split("六、结论与注意事项")[0]
            self.assertNotIn("<svg", t2i_block)
            self.assertGreaterEqual(html.count('<svg class="chart-svg"'), 1)

    def test_t2i_bottleneck_ranking_note(self):
        """t2i 结论节输出瓶颈排序（数据驱动）；t2v 不输出。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._unit(root, "baseline_0", [_t2i_row("a", 300.0, 10.0, 12.0, 1.2, 0.5)])
            cpu = self._unit(root, "cpu_80", [_t2i_row("a", 324.0, 10.8, 13.0, 1.2, 0.5)])
            gpu = self._unit(root, "gpu_80", [_t2i_row("a", 375.0, 12.5, 15.0, 1.2, 0.5)])
            bw = self._unit(root, "bandwidth_80", [_t2i_row("a", 450.0, 15.0, 18.0, 1.2, 0.5)])
            out = root / "report.html"
            build_html([base, cpu, gpu, bw], "t2i", "t2i_test", out)
            html = out.read_text(encoding="utf-8")
            self.assertIn("瓶颈排序（按最高档去噪步 p50 相对 baseline）：", html)
            self.assertIn("带宽（80% 档步耗时 +50%） &gt; GPU（80% 档步耗时 +25%） &gt; CPU（80% 档步耗时 +8%）", html)
            self.assertIn("瓶颈在统一内存带宽而非算力", html)
            # 旧「换页 I/O 同走内存通道，带宽档劣化应视为上界」结论已删除
            self.assertNotIn("应视为上界", html)
            self.assertNotIn("换页 I/O 同走内存通道", html)
            self.assertLess(html.index("六、结论与注意事项"), html.index("瓶颈排序"))
            # t2v 无此结论
            out2 = root / "report_t2v.html"
            build_html([base, cpu, gpu, bw], "t2v", "t2v_test", out2)
            self.assertNotIn("瓶颈排序", out2.read_text(encoding="utf-8"))

    def test_mem_metrics_absent_keeps_old_reports_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = self._unit(root, "baseline_0", [_t2i_row("a", 100.0, 10.0, 12.0, 1.2, 0.5)])
            out = root / "report.html"
            build_html([base], "t2i", "t2i_20261221_000000", out, root=root)
            html = out.read_text(encoding="utf-8")
            self.assertIn("生图专属指标", html)          # 生图表照常出
            self.assertNotIn("内存观测", html)           # 该节已整体移除

if __name__ == "__main__":
    unittest.main()
