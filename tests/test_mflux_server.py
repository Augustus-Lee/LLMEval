# -*- coding: utf-8 -*-
"""常驻 mflux 服务（tools/mflux_server.py）+ 瘦客户端（bench_t2i --server-url）测试。

全部用假 pipe / 真 HTTP（127.0.0.1 随机端口），不依赖 mflux / MLX：
  * 协议：/health 指纹、/generate 往返（PNG/metrics/pixel_sha256）、busy 409、
    /reset_cache、/interrupt toggle、/shutdown；
  * 客户端：指纹不一致拒绝开跑、常驻模式不 import mflux、档前清缓存、
    pixel_sha256/peak_rss_gb 用服务端值、run_summary.server 记录；
  * 中断：in-loop 包装在置位后抛 ServerInterrupted，且保留原回调计时语义。
"""
import argparse
import base64
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import bench_t2i as bt  # noqa: E402
from tools import mflux_server as ms  # noqa: E402


def _args(**over):
    d = dict(model_path="/models/qwen-image-4bit", quant="4bit", resolution="1024x1024",
             steps=20, guidance=4.0, scheduler="linear", negative_prompt=" ",
             host="127.0.0.1", port=0, pid_file=None)
    d.update(over)
    return argparse.Namespace(**d)


class _FakePil:
    def tobytes(self):
        return b"\x01\x02\x03"


class _FakeImage:
    def __init__(self, payload=b"PNG-BYTES-RESIDENT"):
        self.image = _FakePil()
        self._payload = payload

    def save(self, path, overwrite=False):
        with open(path, "wb") as f:
            f.write(self._payload)


class _FakePipe:
    """接口对齐 MfluxPipe 的假 pipe。"""

    def __init__(self, fail=False, busy_sleep=0.0):
        self.bits = 4
        self.missing_hooks = []
        self.timing_source = "mflux_callbacks"
        self.last_metrics = {"text_encode_s": 1.25, "denoise_step_p50_s": 11.5,
                             "excess_s": 0.5, "prompt_cache_hit": False}
        self.calls = []
        self.cleanup_calls = []
        self.fail = fail
        self.busy_sleep = busy_sleep
        self._model = None

    def load(self):
        return 2.5

    def generate(self, prompt, seed):
        self.calls.append((prompt, seed))
        if self.busy_sleep:
            time.sleep(self.busy_sleep)
        if self.fail:
            raise RuntimeError("boom")
        return _FakeImage()

    def cleanup(self, mode="gc-cache"):
        self.cleanup_calls.append(mode)


def _client_args(server_url, out, manifest, **over):
    argv = ["--manifest", manifest, "--out", out, "--server-url", server_url,
            "--model-path", "/models/qwen-image-4bit", "--quant", "4bit",
            "--resolution", "1024x1024", "--steps", "20", "--guidance", "4.0",
            "--scheduler", "linear", "--warmup", "0"]
    for k, v in over.items():
        argv += [k, str(v)]
    return argv


def _write_manifest(n=2):
    d = tempfile.mkdtemp(prefix="mflux_resident_test_")
    path = os.path.join(d, "manifest.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"prompt_id": f"t2i_{i:02d}", "prompt": f"thing {i}",
                                "seed": 42 + i}) + "\n")
    return d, path


class _ServerFixture:
    """真 HTTP server + 假 pipe，随机端口。"""

    def __init__(self, pipe=None, args=None):
        self.pipe = pipe or _FakePipe()
        self.service = ms.ResidentService(args or _args(), pipe=self.pipe)
        self.service.load()
        box = {}
        handler = ms.make_handler(self.service, shutdown_cb=lambda: box["httpd"].shutdown())
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        box["httpd"] = self.httpd
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode())


def _post(url, payload=None):
    req = urllib.request.Request(url, data=json.dumps(payload or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


class TestServerProtocol(unittest.TestCase):
    def setUp(self):
        self.fx = _ServerFixture()

    def tearDown(self):
        self.fx.close()

    def test_health_fingerprint_and_versions(self):
        h = _get(self.fx.url + "/health")
        self.assertTrue(h["ok"])
        self.assertEqual(h["protocol"], ms.SERVER_PROTOCOL)
        self.assertEqual(h["params"]["model_path"], "/models/qwen-image-4bit")
        self.assertEqual(h["params"]["quant"], "4bit")
        self.assertEqual(h["params"]["steps"], 20)
        self.assertEqual(h["params"]["negative_prompt"], " ")
        self.assertEqual(h["quantization_bits"], 4)
        self.assertEqual(h["model_load_s"], 2.5)
        self.assertEqual(h["pid"], os.getpid())

    def test_generate_roundtrip_png_metrics_hashes(self):
        resp = _post(self.fx.url + "/generate", {"prompt": "a cat", "seed": 7})
        self.assertEqual(self.fx.pipe.calls, [("a cat", 7)])
        self.assertEqual(base64.b64decode(resp["png_b64"]), b"PNG-BYTES-RESIDENT")
        self.assertEqual(resp["metrics"]["text_encode_s"], 1.25)
        import hashlib
        self.assertEqual(resp["pixel_sha256"],
                         hashlib.sha256(b"\x01\x02\x03").hexdigest())
        self.assertEqual(resp["png_sha256"],
                         hashlib.sha256(b"PNG-BYTES-RESIDENT").hexdigest())
        self.assertFalse(resp["interrupted"])
        # cleanup 在服务端 finally 执行
        self.assertEqual(self.fx.pipe.cleanup_calls, ["gc-cache"])

    def test_generate_bad_request_400(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            _post(self.fx.url + "/generate", {"prompt": "", "seed": 1})
        self.assertEqual(cm.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            _post(self.fx.url + "/generate", {"prompt": "x", "seed": "abc"})
        self.assertEqual(cm.exception.code, 400)

    def test_generate_failure_500_and_cleanup_still_runs(self):
        self.fx.pipe.fail = True
        with self.assertRaises(urllib.error.HTTPError) as cm:
            _post(self.fx.url + "/generate", {"prompt": "x", "seed": 1})
        self.assertEqual(cm.exception.code, 500)
        self.assertEqual(self.fx.pipe.cleanup_calls, ["gc-cache"])
        self.assertEqual(self.fx.service.n_failed, 1)

    def test_busy_returns_409_without_queueing(self):
        self.fx.pipe.busy_sleep = 0.5
        results = {}

        def slow():
            results["slow"] = _post(self.fx.url + "/generate", {"prompt": "s", "seed": 1})

        t = threading.Thread(target=slow)
        t.start()
        time.sleep(0.1)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            _post(self.fx.url + "/generate", {"prompt": "fast", "seed": 2})
        self.assertEqual(cm.exception.code, 409)
        t.join(timeout=10)
        self.assertIn("slow", results)
        self.assertEqual(len(self.fx.pipe.calls), 1)  # 第二个请求没有排队执行

    def test_interrupt_toggle_and_rejects_next_generate(self):
        r = _post(self.fx.url + "/interrupt")
        self.assertTrue(r["interrupted"])
        with self.assertRaises(urllib.error.HTTPError) as cm:
            _post(self.fx.url + "/generate", {"prompt": "x", "seed": 1})
        self.assertEqual(cm.exception.code, 409)
        self.assertTrue(json.loads(cm.exception.read().decode())["interrupted"])
        self.assertEqual(self.fx.service.n_interrupted, 1)
        r = _post(self.fx.url + "/interrupt")
        self.assertFalse(r["interrupted"])
        _post(self.fx.url + "/generate", {"prompt": "x", "seed": 1})  # 恢复后可跑

    def test_reset_cache_clears_mounted_dicts(self):
        class _M:
            prompt_cache = {"a|NEG| ": 1, "b|NEG| ": 2}
        self.fx.pipe._model = _M()
        r = _post(self.fx.url + "/reset_cache")
        self.assertEqual(r["total"], 2)
        self.assertEqual(_M.prompt_cache, {})

    def test_reset_cache_no_mount_returns_null(self):
        r = _post(self.fx.url + "/reset_cache")
        self.assertIsNone(r["cleared"])
        self.assertIsNone(r["total"])

    def test_generate_with_reset_flag_clears_before_encoding(self):
        class _M:
            prompt_cache = {"k": 1}
        self.fx.pipe._model = _M()
        _post(self.fx.url + "/generate",
              {"prompt": "x", "seed": 1, "reset_prompt_cache": True})
        self.assertEqual(_M.prompt_cache, {})

    def test_shutdown_stops_server(self):
        r = _post(self.fx.url + "/shutdown")
        self.assertTrue(r["shutting_down"])
        self.fx.thread.join(timeout=5)
        self.assertFalse(self.fx.thread.is_alive())
        self.fx.httpd.server_close()

    def test_unknown_path_404(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            _get(self.fx.url + "/nope")
        self.assertEqual(cm.exception.code, 404)


class TestInterruptHook(unittest.TestCase):
    def test_in_loop_wrapper_raises_after_flag_and_keeps_timing(self):
        calls = []

        class _Cb:
            def call_in_loop(self, t, **kw):
                calls.append(t)

        class _Reg:
            def __init__(self):
                self.callbacks = [_Cb()]

        class _M:
            callbacks = _Reg()

        pipe = _FakePipe()
        pipe._model = _M()
        svc = ms.ResidentService(_args(), pipe=pipe)
        svc.load()
        cb = _M.callbacks.callbacks[0]
        cb.call_in_loop(0)
        self.assertEqual(calls, [0])          # 原回调语义保留
        svc.interrupted = True
        with self.assertRaises(ms.ServerInterrupted):
            cb.call_in_loop(1)
        self.assertEqual(calls, [0, 1])       # 先走原回调（计时）再抛


class TestWorkerThreadAffinity(unittest.TestCase):
    """MLX Stream 是 thread-local：load / generate / reset_cache 必须同一线程。"""

    def test_load_generate_reset_all_on_same_worker_thread(self):
        seen = {}

        class _ThreadRecordingPipe(_FakePipe):
            def load(self):
                seen["load"] = threading.current_thread().name
                return super().load()

            def generate(self, prompt, seed):
                seen.setdefault("generate", []).append(threading.current_thread().name)
                return super().generate(prompt, seed)

        fx = _ServerFixture(pipe=_ThreadRecordingPipe())
        try:
            class _M:
                prompt_cache = {"k": 1}
            fx.pipe._model = _M()
            _post(fx.url + "/generate", {"prompt": "a", "seed": 1})
            _post(fx.url + "/generate", {"prompt": "b", "seed": 2})
            _post(fx.url + "/reset_cache")
            self.assertEqual(seen["load"], "mflux-mlx-worker")
            self.assertEqual(seen["generate"], ["mflux-mlx-worker", "mflux-mlx-worker"])
            self.assertNotEqual(seen["load"], threading.current_thread().name)
            self.assertEqual(_M.prompt_cache, {})
        finally:
            fx.close()


class TestClientFingerprint(unittest.TestCase):
    def _client_args_ns(self, **over):
        d = dict(model_path="/models/qwen-image-4bit", quant="4bit",
                 resolution="1024x1024", steps=20, guidance=4.0,
                 scheduler="linear", negative_prompt=" ")
        d.update(over)
        return argparse.Namespace(**d)

    def test_matching_fingerprint_passes(self):
        h = {"params": {"model_path": "/models/qwen-image-4bit", "quant": "4bit",
                        "resolution": "1024x1024", "steps": 20, "guidance": 4.0,
                        "scheduler": "linear", "negative_prompt": " "}}
        self.assertEqual(bt.check_server_fingerprint(h, self._client_args_ns()), [])

    def test_mismatch_detected_per_field(self):
        h = {"params": {"model_path": "/models/OTHER", "quant": "8bit",
                        "resolution": "1024x1024", "steps": 30, "guidance": 4.0,
                        "scheduler": "linear", "negative_prompt": " "}}
        bad = bt.check_server_fingerprint(h, self._client_args_ns())
        self.assertEqual(len(bad), 3)
        self.assertTrue(any("model_path" in b for b in bad))
        self.assertTrue(any("quant" in b for b in bad))
        self.assertTrue(any("steps" in b for b in bad))

    def test_missing_health_params_is_mismatch(self):
        self.assertTrue(bt.check_server_fingerprint({}, self._client_args_ns()))


class TestResidentClientEndToEnd(unittest.TestCase):
    """真 HTTP + 假 pipe：main() 走 --server-url 全链路（不 import mflux）。"""

    def setUp(self):
        self.fx = _ServerFixture()

    def tearDown(self):
        self.fx.close()

    def test_full_run_writes_records_summary_and_hashes(self):
        d, manifest = _write_manifest(2)
        out = os.path.join(d, "bench")
        live = os.path.join(d, "workload.jsonl")
        argv = _client_args(self.fx.url, out, manifest) + ["--live-counters-file", live]
        with mock.patch("tools.bench_t2i._import_mflux",
                        side_effect=AssertionError("resident 模式不得 import mflux")):
            rc = bt.main(argv)
        self.assertEqual(rc, 0)
        rows = [json.loads(x) for x in open(live, encoding="utf-8") if x.strip()]
        self.assertEqual(len(rows), 2)
        import hashlib
        for r in rows:
            self.assertIsNone(r["error"])
            self.assertEqual(r["runtime"], "mflux-resident")
            self.assertEqual(r["server_url"], self.fx.url)
            self.assertEqual(r["pixel_sha256"], hashlib.sha256(b"\x01\x02\x03").hexdigest())
            self.assertEqual(r["text_encode_s"], 1.25)
            self.assertTrue(os.path.isfile(r["output_path"]))
            self.assertEqual(r["output_sha256"],
                             hashlib.sha256(b"PNG-BYTES-RESIDENT").hexdigest())
        summary = json.load(open(os.path.join(out, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["runtime_mode"], "resident")
        self.assertEqual(summary["model_load_s"], 0.0)
        self.assertEqual(summary["model_load_s_server"], 2.5)
        self.assertEqual(summary["server"]["url"], self.fx.url)
        self.assertEqual(summary["n_ok"], 2)
        self.assertIsNotNone(summary["prompt_cache_reset"])

    def test_fingerprint_mismatch_refuses_and_writes_error_summary(self):
        d, manifest = _write_manifest(1)
        out = os.path.join(d, "bench")
        argv = _client_args(self.fx.url, out, manifest, **{"--quant": "8bit"})
        rc = bt.main(argv)
        self.assertEqual(rc, 1)
        summary = json.load(open(os.path.join(out, "run_summary.json"), encoding="utf-8"))
        self.assertIn("server_unavailable", summary["error"])
        self.assertIn("quant", summary["error"])
        self.assertEqual(self.fx.pipe.calls, [])   # 没有发起任何生成

    def test_server_down_fails_fast(self):
        d, manifest = _write_manifest(1)
        out = os.path.join(d, "bench")
        argv = _client_args("http://127.0.0.1:1", out, manifest)  # 保留端口，无服务
        rc = bt.main(argv)
        self.assertEqual(rc, 1)
        summary = json.load(open(os.path.join(out, "run_summary.json"), encoding="utf-8"))
        self.assertIn("server_unavailable", summary["error"])

    def test_reset_cache_called_once_before_tier(self):
        class _M:
            prompt_cache = {"stale|NEG| ": 1}
        self.fx.pipe._model = _M()
        d, manifest = _write_manifest(2)
        out = os.path.join(d, "bench")
        rc = bt.main(_client_args(self.fx.url, out, manifest))
        self.assertEqual(rc, 0)
        self.assertEqual(_M.prompt_cache, {})   # 档前清了
        summary = json.load(open(os.path.join(out, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["prompt_cache_reset"]["total"], 1)

    def test_reset_never_skips_reset(self):
        class _M:
            prompt_cache = {"stale|NEG| ": 1}
        self.fx.pipe._model = _M()
        d, manifest = _write_manifest(1)
        out = os.path.join(d, "bench")
        rc = bt.main(_client_args(self.fx.url, out, manifest)
                     + ["--reset-prompt-cache", "never"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(_M.prompt_cache), 1)

    def test_warmup_still_runs_via_server(self):
        d, manifest = _write_manifest(1)
        out = os.path.join(d, "bench")
        rc = bt.main(_client_args(self.fx.url, out, manifest, **{"--warmup": "1"}))
        self.assertEqual(rc, 0)
        # 预热 1 + 计分 1 = 2 次生成；预热不进 workload
        self.assertEqual(len(self.fx.pipe.calls), 2)
        self.assertTrue(os.path.isdir(os.path.join(out, "warmup")))
        summary = json.load(open(os.path.join(out, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["warmup_runs"], 1)
        self.assertIsNotNone(summary["warmup_end_to_end_s"])

    def test_in_process_mode_unchanged_no_server_fields(self):
        # 回归：不带 --server-url 时走原进程内路径（假 MfluxPipe）
        d, manifest = _write_manifest(1)
        out = os.path.join(d, "bench")
        argv = ["--manifest", manifest, "--out", out,
                "--model-path", "/models/qwen-image-4bit", "--quant", "4bit",
                "--warmup", "0"]

        class _P(_FakePipe):
            def __init__(self, *a, **kw):
                super().__init__()

        with mock.patch("tools.bench_t2i._import_mflux", return_value=object()), \
                mock.patch("tools.bench_t2i.MfluxPipe", _P):
            rc = bt.main(argv)
        self.assertEqual(rc, 0)
        summary = json.load(open(os.path.join(out, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["runtime_mode"], "in_process")
        self.assertNotIn("server", summary)


class TestServerMainGuards(unittest.TestCase):
    def test_non_loopback_host_rejected(self):
        rc = ms.main(["--model-path", "/tmp", "--host", "0.0.0.0"])
        self.assertEqual(rc, 1)

    def test_bad_resolution_rejected(self):
        rc = ms.main(["--model-path", "/tmp", "--resolution", "1023x1024"])
        self.assertEqual(rc, 1)

    def test_missing_model_dir_rejected(self):
        rc = ms.main(["--model-path", "/nonexistent-weights-dir-xyz"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
