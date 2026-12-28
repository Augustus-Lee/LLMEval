# -*- coding: utf-8 -*-
"""write_t2i_increment_report：生图增量口径（不计算 text_encode_s，含 0→20）与 CLI 冒烟。"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import write_t2i_increment_report as t  # noqa: E402
from tools import write_t2v_increment_report as w  # noqa: E402

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "write_t2i_increment_report.py"


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def _t2i_row(e2e: float, **kw):
    row = {"task": "t2i", "quantization": "4bit", "end_to_end_s": e2e,
           "denoise_step_s": e2e / 10, "denoise_step_p50_s": e2e / 10,
           "denoise_step_p95_s": e2e / 10, "first_step_s": e2e / 8,
           "text_encode_s": 0.2, "vae_decode_s": 1.0,
           "width": 1024, "height": 1024, "steps": 20,
           "denoise_total_s": e2e, "error": None}
    row.update(kw)
    return row


def _root(td: str) -> Path:
    root = Path(td)
    _write_jsonl(root / "baseline_0" / "workload.jsonl", [_t2i_row(90.0)])
    for dim in w.DIMS:
        for tier, e2e in zip(w.TIERS, (100.0, 110.0, 130.0, 170.0)):
            _write_jsonl(root / f"{dim}_{tier}" / "workload.jsonl", [_t2i_row(e2e)])
    return root


class T2iRowsTest(unittest.TestCase):
    def test_rows_exclude_text_encode(self):
        keys = [k for _, k, _, _ in t.ROWS]
        self.assertNotIn("text_encode_s", keys)
        self.assertNotIn("video_sec_per_hour", keys)
        for k in ("end_to_end_s", "denoise_step_s", "denoise_step_p50_s",
                  "denoise_step_p95_s", "first_step_s", "vae_decode_s",
                  "images_per_hour", "megapixels_per_hour"):
            self.assertIn(k, keys)
        panel_keys = [p[0] for p in t.PANELS]
        self.assertNotIn("text_encode_s", panel_keys)
        self.assertIn("images_per_hour", panel_keys)

    def test_model_label_from_quantization(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(t._model_label_from_data(_root(td)), "Qwen-Image-4bit")
            self.assertEqual(t._model_label_from_data(Path(td) / "empty"), "Qwen-Image")

    def test_increments_include_zero_to_twenty(self):
        with tempfile.TemporaryDirectory() as td:
            data = w.collect(_root(td))
            self.assertEqual(w.compute_increments(data, "end_to_end_s")["cpu"],
                             [10.0, 10.0, 20.0, 40.0])
            self.assertAlmostEqual(data["cpu"][20]["images_per_hour"], 36.0, places=6)


class T2iReportTest(unittest.TestCase):
    def test_markdown_no_text_encode_and_t2i_caliber(self):
        with tempfile.TemporaryDirectory() as td:
            root = _root(td)
            data = w.collect(root)
            groups = w._groups_of(w.ALL_TIERS)
            md = w.build_markdown(root, data, Path("a.svg"), groups, task="t2i",
                                  rows_spec=t.ROWS, model_label="Qwen-Image-4bit")
            body = md.split("## 备注")[0]
            self.assertNotIn("text_encode_s", body)   # 正文无文本编码行（备注说明排除原因）
            self.assertNotIn("文本编码", body)
            self.assertIn("Qwen-Image-4bit stress_sweep 增量统计", md)
            self.assertIn("张/小时", md)
            self.assertIn("MP/小时", md)
            self.assertIn("VAE 解码", md)
            self.assertIn("0→20", md)
            self.assertIn("started_at_epoch", md)          # t2i 窗口口径
            self.assertIn("不纳入 `text_encode_s`", md)     # 备注说明排除原因
            self.assertIn("可作 0 档参照", md)              # baseline 干净（excess≈0）

    def test_html_no_text_encode_self_contained(self):
        with tempfile.TemporaryDirectory() as td:
            root = _root(td)
            data = w.collect(root)
            groups = w._groups_of(w.ALL_TIERS)
            html = w.build_html(root, data, "<svg></svg>", groups, task="t2i",
                                rows_spec=t.ROWS, model_label="Qwen-Image-4bit")
            self.assertNotIn("text_encode_s", html.split("<h2>备注</h2>")[0])
            self.assertIn("张/小时", html)
            self.assertIn("<svg></svg>", html)

    def test_exclude_bandwidth_80(self):
        with tempfile.TemporaryDirectory() as td:
            root = _root(td)
            data = w.collect(root, ["bandwidth_80"])
            self.assertNotIn(80, data["bandwidth"])
            md = w.build_markdown(root, data, Path("a.svg"), w._groups_of(w.ALL_TIERS),
                                  excluded=["bandwidth_80"], task="t2i", rows_spec=t.ROWS)
            self.assertIn("未纳入档位", md)

    def test_effutil_fallback_to_record_epoch(self):
        """生图无 bench/runtime.json：首请求时刻用首条成功记录 started_at_epoch。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first_req = datetime.now().astimezone().replace(microsecond=0)
            start = first_req - timedelta(seconds=10)
            _write_jsonl(root / "gpu_20" / "workload.jsonl",
                         [_t2i_row(100.0, started_at_epoch=first_req.timestamp(),
                                   ended_at_epoch=first_req.timestamp() + 100)])
            (root / "run.log").write_text(
                f"[unit] gpu 20 manifest=t2i_fixed6 start {start.strftime('%H:%M:%S')}\n",
                encoding="utf-8")
            mid = start + timedelta(seconds=5)
            head = mid.strftime("%a %b %d %H:%M:%S %Y %z")
            pm = root / "pm.txt"
            pm.write_text(
                f"*** Sampled system activity ({head}) (2000.00ms elapsed) ***\n"
                "GPU HW active residency: 15.00% (338 MHz: 0.0% 1620 MHz: 15.0%)\n",
                encoding="utf-8")
            data = w.collect(root)
            info = w.attach_gpu_effutil(root, data, pm)
            self.assertIsNotNone(info)
            self.assertAlmostEqual(data["gpu"][20]["str_gpu_effutil_pct"], 15.0, places=3)


class T2iCliTest(unittest.TestCase):
    def test_main_smoke_md_html_svg(self):
        with tempfile.TemporaryDirectory() as td:
            root = _root(td)
            out_md = Path(td) / "out" / "inc.md"
            out_html = Path(td) / "out" / "inc.html"
            r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root),
                                "--out-md", str(out_md), "--out-html", str(out_html)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            md = out_md.read_text(encoding="utf-8")
            self.assertNotIn("text_encode_s", md.split("## 备注")[0])
            self.assertIn("Qwen-Image-4bit", md)
            self.assertTrue(out_md.with_name(out_md.stem + "_影响指标增量图.svg").exists())
            self.assertTrue(out_md.with_name(out_md.stem + "_重要指标增量图.svg").exists())
            html = out_html.read_text(encoding="utf-8")
            self.assertNotIn("text_encode_s", html.split("<h2>备注</h2>")[0])
            self.assertIn("<svg", html)

    def test_effutil_window_ends_at_warmup_start(self):
        """首请求 = 预热首条 started_at_epoch：预热期采样不得进入 effUtil 窗口。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            start = datetime.now().astimezone().replace(microsecond=0)
            warmup_start = start + timedelta(seconds=10)
            scored_start = warmup_start + timedelta(seconds=250)
            _write_jsonl(root / "gpu_20" / "workload.jsonl",
                         [_t2i_row(100.0, started_at_epoch=scored_start.timestamp(),
                                   ended_at_epoch=scored_start.timestamp() + 100)])
            _write_jsonl(root / "gpu_20" / "bench" / "warmup" / "warmup_01.json",
                         [{"is_warmup": True, "started_at_epoch": warmup_start.timestamp(),
                           "ended_at_epoch": scored_start.timestamp()}])
            (root / "run.log").write_text(
                f"[unit] gpu 20 manifest=t2i_fixed6 start {start.strftime('%H:%M:%S')}\n",
                encoding="utf-8")

            def block(ts, active, freqs):
                head = ts.strftime("%a %b %d %H:%M:%S %Y %z")
                dist = " ".join(f"{f} MHz: {p}%" for f, p in freqs)
                return (f"*** Sampled system activity ({head}) (2000.00ms elapsed) ***\n"
                        f"GPU HW active residency: {active:.2f}% ({dist})\n")

            pm = root / "pm.txt"
            pm.write_text(
                block(start + timedelta(seconds=5), 15.0, [(338, 0.0), (1620, 15.0)])
                + block(warmup_start + timedelta(seconds=60), 99.0, [(1620, 99.0)]),
                encoding="utf-8")
            data = w.collect(root)
            info = w.attach_gpu_effutil(root, data, pm)
            self.assertIsNotNone(info)
            # 窗口 = start→warmup_start：只含 15% 采样；预热期 99% 采样被排除
            self.assertAlmostEqual(data["gpu"][20]["str_gpu_effutil_pct"], 15.0, places=3)

    def test_machine_svg_gpu_title_carries_formula(self):
        """重要指标图 GPU 面板标题写明 Σ(f_i×r_i)/f_max 与启动→首请求窗口。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first_req = datetime.now().astimezone().replace(microsecond=0)
            start = first_req - timedelta(seconds=10)
            _write_jsonl(root / "gpu_20" / "workload.jsonl",
                         [_t2i_row(100.0, started_at_epoch=first_req.timestamp(),
                                   ended_at_epoch=first_req.timestamp() + 100)])
            (root / "run.log").write_text(
                f"[unit] gpu 20 manifest=t2i_fixed6 start {start.strftime('%H:%M:%S')}\n",
                encoding="utf-8")
            mid = start + timedelta(seconds=5)
            pm = root / "pm.txt"
            pm.write_text(
                f"*** Sampled system activity ({mid.strftime('%a %b %d %H:%M:%S %Y %z')})"
                " (2000.00ms elapsed) ***\n"
                "GPU HW active residency: 15.00% (338 MHz: 0.0% 1620 MHz: 15.0%)\n",
                encoding="utf-8")
            out_md = Path(td) / "inc.md"
            r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root),
                                "--out-md", str(out_md), "--powermetrics-file", str(pm)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            svg = out_md.with_name(out_md.stem + "_重要指标增量图.svg").read_text(encoding="utf-8")
            self.assertIn("Σ(f_i×r_i)/1620", svg)
            self.assertIn("启动→首请求", svg)

    def test_main_rejects_t2v_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / "cpu_20" / "workload.jsonl",
                         [{"task": "t2v", "end_to_end_s": 1.0, "error": None}])
            r = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root),
                                "--out-md", str(Path(td) / "x.md")],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 1)
            self.assertIn("仅用于生图", r.stderr)


if __name__ == "__main__":
    unittest.main()
