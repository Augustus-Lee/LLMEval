# -*- coding: utf-8 -*-
"""bench_t2i / bench_t2v 纯逻辑单元测试。

覆盖不依赖 mflux / ComfyUI 运行时的部分：manifest 加载、分辨率解析、sha256、
workflow 占位符填充（含转义/单趟替换）、workflow 校验、history 输出遍历与视频过滤、
逐节点分段计时还原、预热/重试/队列前置检查、--dry-run 路径。
"""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.bench_t2i import (  # noqa: E402
    MfluxPipe as t2i_MfluxPipe,
    TimingCallback as t2i_TimingCallback,
    TimingCollector as t2i_TimingCollector,
    _denoise_metrics as t2i_denoise_metrics,
    _dtype_name as t2i_dtype_name,
    _first_step_ratio as t2i_first_step_ratio,
    _parse_resolution as t2i_parse_resolution,
    _pct as t2i_pct,
    _sha256_file as t2i_sha256_file,
    load_manifest as t2i_load_manifest,
    main as t2i_main,
)
from tools.bench_t2v import (  # noqa: E402
    ComfyClient,
    MiniWebSocket,
    _iter_output_files,
    build_mapping,
    fill_workflow,
    load_manifest as t2v_load_manifest,
    main as t2v_main,
    node_timings,
    segments_from_events,
    segments_from_timings,
    step_timings_from_events,
    timings_from_events,
    validate_workflow,
)

# 覆盖全部口径锁定占位符的最小模板（两个 KSampler = 双专家）
MINI_TPL = {
    "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "wan-high-{quant}.gguf"}},
    "3": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5.gguf", "type": "wan"}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "{prompt}", "clip": ["3", 0]}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "{negative_prompt}", "clip": ["3", 0]}},
    "7": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {
        "width": "{width}", "height": "{height}", "length": "{frames}", "batch_size": "{batch_size}"}},
    "8": {"class_type": "KSampler", "inputs": {
        "seed": "{seed}", "steps": "{steps}", "cfg": "{cfg_high}", "sampler_name": "{sampler}",
        "scheduler": "{scheduler}", "denoise": 1.0, "model": ["1", 0], "positive": ["5", 0],
        "negative": ["6", 0], "latent_image": ["7", 0], "end_at_step": "{high_end_step}"}},
    "9": {"class_type": "KSampler", "inputs": {
        "seed": "{seed}", "steps": "{steps}", "cfg": "{cfg_low}", "sampler_name": "{sampler}",
        "scheduler": "{scheduler}", "denoise": 1.0, "model": ["1", 0], "positive": ["5", 0],
        "negative": ["6", 0], "latent_image": ["8", 0], "start_at_step": "{low_start_step}"}},
    "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
    "11": {"class_type": "VHS_VideoCombine", "inputs": {
        "frame_rate": "{fps}", "loop_count": 0, "filename_prefix": "t2v",
        "format": "video/h264-mp4", "save_output": True, "images": ["10", 0]}},
}

# 模拟 /object_info：注意 KSampler 的 start_at_step / end_at_step 是**可选**输入
OBJ_INFO = {
    "UnetLoaderGGUF": {"input": {"required": {
        "unet_name": [["wan-high-Q4_K_M.gguf", "wan-low-Q4_K_M.gguf"], {}]}}},
    "CLIPLoaderGGUF": {"input": {"required": {
        "clip_name": [["umt5.gguf", "umt5-xxl-encoder-Q8_0.gguf"], {}],
        "type": [["wan", "sd3"], {}]}}},
    "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {}], "clip": ["CLIP", {}]}}},
    "EmptyHunyuanLatentVideo": {"input": {"required": {
        "width": ["INT", {}], "height": ["INT", {}],
        "length": ["INT", {}], "batch_size": ["INT", {}]}}},
    "KSampler": {"input": {"required": {
        "seed": ["INT", {}], "steps": ["INT", {}], "cfg": ["FLOAT", {}],
        "sampler_name": [["uni_pc", "euler"], {}], "scheduler": [["simple"], {}],
        "denoise": ["FLOAT", {}], "model": ["MODEL", {}], "positive": ["CONDITIONING", {}],
        "negative": ["CONDITIONING", {}], "latent_image": ["LATENT", {}]},
        "optional": {"start_at_step": ["INT", {}], "end_at_step": ["INT", {}]}}},
    "VAEDecode": {"input": {"required": {"samples": ["LATENT", {}], "vae": ["VAE", {}]}}},
    "VHS_VideoCombine": {"input": {"required": {
        "frame_rate": ["FLOAT", {}], "loop_count": ["INT", {}],
        "filename_prefix": ["STRING", {}], "format": [["video/h264-mp4"], {}],
        "save_output": ["BOOLEAN", {}], "images": ["IMAGE", {}]}}},
}

MINI_PARAMS = {
    "steps": 40, "frames": 81, "fps": 16, "width": 832, "height": 480, "batch_size": 1,
    "cfg_high": 4.0, "cfg_low": 3.0, "shift": 12.0, "boundary": 0.875,
    "sampler": "uni_pc", "scheduler": "simple", "negative_prompt": "blurry",
    "lora": "", "quant": "Q4_K_M", "timeout_s": 10.0, "poll_s": 0.01,
}


def _count_seed(tpl):
    n = 0
    for node in tpl.values():
        for v in (node.get("inputs") or {}).values():
            if isinstance(v, str):
                n += v.count("{seed}")
    return n


def _write_manifest(lines):
    d = tempfile.mkdtemp(prefix="t2i_t2v_test_")
    path = os.path.join(d, "manifest.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")
    return d, path


def _write_workflow(tpl):
    d = tempfile.mkdtemp(prefix="t2v_wf_")
    path = os.path.join(d, "wf.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tpl, f, ensure_ascii=False)
    return path


class TestT2iPure(unittest.TestCase):
    def test_parse_resolution(self):
        self.assertEqual(t2i_parse_resolution("1024x1024"), (1024, 1024))
        self.assertEqual(t2i_parse_resolution("768x512"), (768, 512))

    def test_load_manifest_skips_blank_lines(self):
        _d, path = _write_manifest([
            '{"prompt_id": "a", "prompt": "x", "seed": 1}',
            "",
            '{"prompt_id": "b", "prompt": "y", "seed": 2}',
        ])
        items = t2i_load_manifest(path)
        self.assertEqual([it["prompt_id"] for it in items], ["a", "b"])

    def test_sha256_file_known_content(self):
        d = tempfile.mkdtemp(prefix="sha_")
        path = os.path.join(d, "f.txt")
        with open(path, "wb") as f:
            f.write(b"hello")
        self.assertEqual(t2i_sha256_file(path),
                         hashlib.sha256(b"hello").hexdigest())

    def test_dry_run_lists_items(self):
        # dry-run 不需要权重：不得因为缺 --model-path 而失败。
        d, path = _write_manifest([
            '{"prompt_id": "t2i_01", "prompt": "a red apple", "seed": 42}',
        ])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = t2i_main(["--manifest", path, "--out", os.path.join(d, "bench"), "--dry-run"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("dry-run", text)
        self.assertIn("t2i_01", text)

    def test_main_without_mflux_returns_1(self):
        # 无 mflux 环境时 _import_mflux 返回 None，main 应返回 1 而非抛异常。
        d, path = _write_manifest([
            '{"prompt_id": "t2i_01", "prompt": "a red apple", "seed": 42}',
        ])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = t2i_main(["--manifest", path, "--out", os.path.join(d, "bench"),
                           "--model-path", "/models/qwen-image-8bit"])
        self.assertEqual(rc, 1)
        self.assertIn("mflux", err.getvalue())


# ---------------------------------------------------------------------------
# 生图 harness（bench_t2i v2）：口径守卫 / 计时 hook / 预热 / 记录字段
# ---------------------------------------------------------------------------

_T2I_METRICS_FULL = {
    "text_encode_s": 0.5,
    "first_step_s": 6.0,
    "denoise_step_s_list": [5.0, 5.1, 4.9],
    "denoise_step_s": 5.0,
    "denoise_step_p50_s": 5.0,
    "denoise_step_p95_s": 5.1,
    "denoise_total_s": 156.0,
    "excess_s": 6.0,
    "vae_decode_s": 2.0,
    "postprocess_s": 0.4,
    "mlx_peak_memory_gb": 41.5,
    "mlx_active_memory_gb": 38.0,
    "timing_source": "mflux_callbacks",
    "missing_hooks": [],
}

_T2I_WARMUP_PROMPT = "a photo of a red apple on a wooden table"


class _FakePil:
    def __init__(self, payload=b"\x00\x01\x02"):
        self._payload = payload

    def tobytes(self):
        return self._payload


class _FakeImage:
    """模拟 mflux GeneratedImage：``.image`` 是 PIL，save(path, overwrite=...) 写文件。"""

    def __init__(self, pixel_bytes=b"\x00\x01\x02", file_bytes=b"PNG-BYTES"):
        self.image = _FakePil(pixel_bytes)
        self._file_bytes = file_bytes
        self.save_calls = []

    def save(self, path, overwrite=False):
        self.save_calls.append({"path": path, "overwrite": overwrite})
        with open(path, "wb") as f:
            f.write(self._file_bytes)


class _ScriptedPipe:
    """main() 用的假 pipe：可脚本化每张耗时 / 失败 / last_metrics。"""

    instances = []
    sleeps = []
    metrics = dict(_T2I_METRICS_FULL)
    fail_prompts = ()
    bits = 8
    timing_source = "mflux_callbacks"
    missing_hooks = ()

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.calls = []
        self.images = []
        self.cleanup_calls = []
        self._sleeps = list(_ScriptedPipe.sleeps)
        self._metrics = dict(_ScriptedPipe.metrics)
        _ScriptedPipe.instances.append(self)

    def cleanup(self, mode="gc-cache"):
        self.cleanup_calls.append(mode)

    def load(self):
        return 1.5

    def generate(self, prompt, seed):
        self.calls.append({"prompt": prompt, "seed": seed})
        if self._sleeps:
            time.sleep(self._sleeps.pop(0))
        if prompt in _ScriptedPipe.fail_prompts:
            raise RuntimeError("boom: " + prompt)
        image = _FakeImage()
        self.images.append(image)
        return image

    @property
    def last_metrics(self):
        return dict(self._metrics)


class _FakeMx:
    def __init__(self):
        self.evals = []
        self.reset_peak_calls = 0
        self.clear_cache_calls = 0

    def eval(self, *args):
        self.evals.append(args)

    def reset_peak_memory(self):
        self.reset_peak_calls += 1

    def get_peak_memory(self):
        return 3 * 1024 ** 3

    def get_active_memory(self):
        return 2 * 1024 ** 3

    def clear_cache(self):
        self.clear_cache_calls += 1


class _FakeRegistry:
    """按 mflux CallbackRegistry 的规则分派（按 hasattr 归类 + 关键字调用）。"""

    def __init__(self):
        self.registered = []

    def register(self, callback):
        self.registered.append(callback)

    def start(self, seed, prompt, config):
        return _FakeGenerationContext(self, seed, prompt, config)


class _FakeGenerationContext:
    def __init__(self, registry, seed, prompt, config):
        self._r = registry
        self._seed = seed
        self._prompt = prompt
        self._config = config

    def before_loop(self, latents):
        for cb in self._r.registered:
            if hasattr(cb, "call_before_loop"):
                cb.call_before_loop(seed=self._seed, prompt=self._prompt, latents=latents,
                                    config=self._config, canny_image=None, depth_image=None,
                                    control_images=None)

    def in_loop(self, t, latents, time_steps=None):
        for cb in self._r.registered:
            if hasattr(cb, "call_in_loop"):
                cb.call_in_loop(t=t, seed=self._seed, prompt=self._prompt, latents=latents,
                                config=self._config, time_steps=time_steps)

    def after_loop(self, latents):
        for cb in self._r.registered:
            if hasattr(cb, "call_after_loop"):
                cb.call_after_loop(seed=self._seed, prompt=self._prompt, latents=latents,
                                   config=self._config)


class _FakePromptEncoder:
    @staticmethod
    def encode_prompt(prompt, negative_prompt, prompt_cache, qwen_tokenizer, qwen_text_encoder):
        return ("pe", "pm", "ne", "nm")


class _FakeVAEUtil:
    @staticmethod
    def decode(vae, latent, tiling_config=None):
        return "decoded"


class _FakeImageUtil:
    embed_metadata_enabled = True

    @staticmethod
    def to_image(decoded_latents, config, seed, prompt, quantization, generation_time, **kw):
        return _FakeImage()


class _FakeModelConfig:
    @staticmethod
    def qwen_image():
        return "cfg-qwen-image"


class _FakeQwenModel:
    """按 mflux QwenImage.generate_image 的调用顺序驱动 hook 与回调。"""

    instances = []

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.bits = 8
        self.callbacks = _FakeRegistry()
        self.generate_calls = []
        _FakeQwenModel.instances.append(self)

    def generate_image(self, seed, prompt, num_inference_steps, height, width,
                       guidance, scheduler, negative_prompt):
        self.generate_calls.append({
            "seed": seed, "prompt": prompt, "num_inference_steps": num_inference_steps,
            "height": height, "width": width, "guidance": guidance,
            "scheduler": scheduler, "negative_prompt": negative_prompt,
        })
        latents = "latents"
        _FakePromptEncoder.encode_prompt(
            prompt=prompt, negative_prompt=negative_prompt, prompt_cache={},
            qwen_tokenizer=None, qwen_text_encoder=None)
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config="cfg")
        ctx.before_loop(latents)
        for t in range(num_inference_steps):
            ctx.in_loop(t, latents)          # mflux：in_loop 在 mx.eval 之前
        ctx.after_loop(latents)
        decoded = _FakeVAEUtil.decode(vae="vae", latent=latents, tiling_config=None)
        return _FakeImageUtil.to_image(decoded_latents=decoded, config="cfg", seed=seed,
                                       prompt=prompt, quantization=self.bits, generation_time=1.0)


class _StrictMx(_FakeMx):
    """mlx 不会接受非数组对象：eval 到 GeneratedImage 必须抛错。"""

    def eval(self, *args):
        for a in args:
            if isinstance(a, _FakeImage):
                raise TypeError("mx.eval: expected array, got GeneratedImage")
        super().eval(*args)


def _fake_api(vae_util=_FakeVAEUtil, mx_cls=_FakeMx):
    mx = mx_cls()
    return {
        "QwenImage": _FakeQwenModel,
        "ModelConfig": _FakeModelConfig,
        "ImageUtil": _FakeImageUtil,
        "QwenPromptEncoder": _FakePromptEncoder,
        "VAEUtil": vae_util,
        "mx": mx,
    }, mx


class TestT2iHarness(unittest.TestCase):
    def setUp(self):
        _ScriptedPipe.instances = []
        _ScriptedPipe.sleeps = []
        _ScriptedPipe.metrics = dict(_T2I_METRICS_FULL)
        _ScriptedPipe.fail_prompts = ()
        _FakeQwenModel.instances = []
        _FakeImageUtil.embed_metadata_enabled = True

    def _manifest(self, n=3):
        return _write_manifest([
            json.dumps({"prompt_id": f"t2i_{i:02d}", "benchmark": "GenEval",
                        "category": "single_object", "prompt": f"a photo of thing {i}",
                        "seed": 42 + i})
            for i in range(n)
        ])

    def _run_main(self, extra, n=3, out=None):
        d, path = self._manifest(n)
        out_dir = out or os.path.join(d, "bench")
        live = os.path.join(d, "workload.jsonl")
        argv = ["--manifest", path, "--out", out_dir, "--model-path", "/models/qwen-image-8bit",
                "--live-counters-file", live] + extra
        with mock.patch("tools.bench_t2i._import_mflux", return_value=object()), \
                mock.patch("tools.bench_t2i.MfluxPipe", _ScriptedPipe):
            rc = t2i_main(argv)
        return rc, out_dir, live

    def _read_jsonl(self, path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    # ---- 口径守卫 --------------------------------------------------------

    def test_missing_model_path_fails_without_touching_mflux(self):
        # 缺 --model-path 必须直接失败：不得回退 mflux 的 qwen-image 别名（= Qwen-Image-2512）。
        d, path = self._manifest(1)
        err = io.StringIO()
        with mock.patch("tools.bench_t2i._import_mflux") as imp:
            with contextlib.redirect_stderr(err):
                rc = t2i_main(["--manifest", path, "--out", os.path.join(d, "bench")])
        self.assertEqual(rc, 1)
        self.assertIn("--model-path", err.getvalue())
        imp.assert_not_called()

    def test_unknown_quant_is_rejected(self):
        d, path = self._manifest(1)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = t2i_main(["--manifest", path, "--out", os.path.join(d, "bench"),
                           "--model-path", "/m", "--quant", "3bit"])
        self.assertEqual(rc, 1)
        self.assertIn("3bit", err.getvalue())

    def test_batch_size_must_be_one(self):
        d, path = self._manifest(1)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = t2i_main(["--manifest", path, "--out", os.path.join(d, "bench"),
                           "--model-path", "/m", "--batch-size", "2"])
        self.assertEqual(rc, 1)
        self.assertIn("batch", err.getvalue().lower())

    # ---- 记录字段 --------------------------------------------------------

    def test_scored_record_fields_and_names(self):
        rc, out_dir, _live = self._run_main(["--warmup", "0"], n=1)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "t2i_00.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual(rec["task"], "t2i")
        self.assertFalse(rec["is_warmup"])
        self.assertEqual(rec["index_in_tier"], 0)
        self.assertEqual(rec["model_path"], "/models/qwen-image-8bit")
        self.assertEqual(rec["quantization"], "8bit")
        self.assertEqual(rec["quantization_bits"], 8)
        self.assertEqual(rec["resolution"], "1024x1024")
        self.assertEqual(rec["steps"], 20)
        self.assertEqual(rec["guidance"], 4.0)
        self.assertEqual(rec["scheduler"], "linear")
        self.assertEqual(rec["negative_prompt"], " ")
        self.assertEqual(rec["batch_size"], 1)
        self.assertEqual(rec["model_load_s"], 1.5)
        # 分段字段名必须与 write_t2i_t2v_report.py 的 _SEG_FIELDS 对齐
        self.assertEqual(rec["text_encode_s"], 0.5)
        self.assertEqual(rec["first_step_s"], 6.0)
        self.assertEqual(rec["denoise_step_s"], 5.0)
        self.assertEqual(rec["denoise_step_p50_s"], 5.0)
        self.assertEqual(rec["denoise_step_p95_s"], 5.1)
        self.assertEqual(rec["denoise_total_s"], 156.0)
        self.assertEqual(rec["excess_s"], 6.0)
        self.assertEqual(rec["vae_decode_s"], 2.0)
        self.assertEqual(rec["postprocess_s"], 0.4)
        self.assertEqual(rec["mlx_peak_memory_gb"], 41.5)
        self.assertEqual(rec["first_step_ratio"], 1.2)          # 6.0 / 5.0
        self.assertTrue(rec["is_warm"])
        self.assertEqual(rec["timing_source"], "mflux_callbacks")
        self.assertNotIn("denoise_step_s_p50", rec)             # 旧字段名已废弃
        self.assertNotIn("denoise_step_s_p95", rec)
        # 逐条墙钟窗口（用于把 monitor 样本切窗到「加载 / 预热 / 计分」）
        self.assertLessEqual(rec["started_at_epoch"], rec["ended_at_epoch"])
        self.assertIsNotNone(rec["end_to_end_s"])
        self.assertIsNotNone(rec["generate_s"])
        self.assertIsNotNone(rec["save_s"])
        self.assertIsNone(rec["error"])

    def test_pixel_and_file_hashes_are_different_fingerprints(self):
        # pixel_sha256 必须取像素字节，不得退化成文件字节（EXIF 会让文件 hash 每次都不同）。
        rc, out_dir, _live = self._run_main(["--warmup", "0"], n=1)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "t2i_00.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual(rec["pixel_sha256"], hashlib.sha256(b"\x00\x01\x02").hexdigest())
        self.assertEqual(rec["output_sha256"], hashlib.sha256(b"PNG-BYTES").hexdigest())
        self.assertNotEqual(rec["pixel_sha256"], rec["output_sha256"])

    def test_save_uses_overwrite(self):
        # mflux 默认 overwrite=False 会给重名文件加 _1 后缀 → 跨档产物对不上，必须显式 True。
        rc, out_dir, _live = self._run_main(["--warmup", "0"], n=1)
        self.assertEqual(rc, 0)
        image = _ScriptedPipe.instances[-1].images[-1]
        self.assertEqual(image.save_calls, [{
            "path": os.path.join(out_dir, "t2i_00.png"), "overwrite": True,
        }])

    def test_missing_hooks_stay_null_without_estimation(self):
        _ScriptedPipe.metrics = dict(_T2I_METRICS_FULL,
                                     vae_decode_s=None, timing_source="partial:vae_decode",
                                     missing_hooks=["vae_decode"])
        rc, out_dir, _live = self._run_main(["--warmup", "0"], n=1)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "t2i_00.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertIsNone(rec["vae_decode_s"])
        self.assertEqual(rec["timing_source"], "partial:vae_decode")
        self.assertEqual(rec["missing_hooks"], ["vae_decode"])
        self.assertEqual(rec["text_encode_s"], 0.5)     # 其余 hook 仍有效

    def test_failed_image_is_recorded_and_rc_nonzero(self):
        _ScriptedPipe.fail_prompts = ("a photo of thing 1",)
        rc, out_dir, live = self._run_main(["--warmup", "0"], n=3)
        self.assertEqual(rc, 1)
        rows = self._read_jsonl(live)
        self.assertEqual([r["prompt_id"] for r in rows], ["t2i_00", "t2i_01", "t2i_02"])
        bad = rows[1]
        self.assertIsNotNone(bad["error"])
        self.assertIsNone(bad["end_to_end_s"])
        self.assertIsNone(bad["output_path"])
        self.assertIsNone(bad["pixel_sha256"])
        self.assertFalse(os.path.exists(os.path.join(out_dir, "t2i_01.png")))
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["n_scored"], 3)
        self.assertEqual(summary["n_ok"], 2)

    # ---- 预热与档级判据 --------------------------------------------------

    def test_warmup_not_in_workload_and_summary_written(self):
        rc, out_dir, live = self._run_main(["--warmup", "1"], n=3)
        self.assertEqual(rc, 0)
        rows = self._read_jsonl(live)
        self.assertEqual([r["prompt_id"] for r in rows], ["t2i_00", "t2i_01", "t2i_02"])
        self.assertTrue(all(r["is_warmup"] is False for r in rows))
        warm_png = os.path.join(out_dir, "warmup", "warmup_01.png")
        warm_json = os.path.join(out_dir, "warmup", "warmup_01.json")
        self.assertTrue(os.path.exists(warm_png))
        self.assertTrue(os.path.exists(warm_json))
        with open(warm_json, encoding="utf-8") as f:
            warm = json.load(f)
        self.assertTrue(warm["is_warmup"])
        self.assertEqual(warm["prompt_text"], _T2I_WARMUP_PROMPT)
        self.assertEqual(warm["seed"], 1000)
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["warmup_runs"], 1)
        self.assertEqual(summary["warmup_end_to_end_s"], warm["end_to_end_s"])
        self.assertEqual(summary["n_scored"], 3)
        self.assertEqual(summary["n_ok"], 3)
        self.assertIsNotNone(summary["scored_e2e_median_s"])
        self.assertIsNotNone(summary["model_load_s"])
        self.assertIsNotNone(summary["model_load_started_at_epoch"])
        self.assertIsNotNone(summary["model_load_ended_at_epoch"])
        # 预热图 prompt 不得与计分题重叠（否则命中 prompt_cache）
        self.assertNotIn(_T2I_WARMUP_PROMPT, [r["prompt_text"] for r in rows])

    # ---- 多张预热图 / prompt_cache 防护 ----------------------------------

    def test_two_warmups_use_distinct_prompts(self):
        """WARMUP=2 时两张预热图 prompt 必须不同（否则第 2 张命中 prompt_cache）。"""
        rc, out_dir, _live = self._run_main(["--warmup", "2"], n=2)
        self.assertEqual(rc, 0)
        w1 = json.load(open(os.path.join(out_dir, "warmup", "warmup_01.json"), encoding="utf-8"))
        w2 = json.load(open(os.path.join(out_dir, "warmup", "warmup_02.json"), encoding="utf-8"))
        self.assertNotEqual(w1["prompt_text"], w2["prompt_text"])
        # seed 仍逐张递增（口径不变）
        self.assertEqual(w1["seed"], 1000)
        self.assertEqual(w2["seed"], 1001)
        # run_summary 记录实际用的两条 prompt
        summary = json.load(open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8"))
        self.assertEqual(summary["warmup_runs"], 2)
        self.assertEqual(len(summary["warmup_prompts"]), 2)
        self.assertEqual(len(set(summary["warmup_prompts"])), 2)

    def test_warmup_prompts_explicit_list(self):
        """--warmup-prompts 显式传入时逐张按序使用。"""
        a = "a red bicycle leaning on a brick wall"
        b = "a wooden chair beside a window with rain"
        rc, out_dir, _live = self._run_main(
            ["--warmup", "2", "--warmup-prompts", f"{a},{b}"], n=2)
        self.assertEqual(rc, 0)
        w1 = json.load(open(os.path.join(out_dir, "warmup", "warmup_01.json"), encoding="utf-8"))
        w2 = json.load(open(os.path.join(out_dir, "warmup", "warmup_02.json"), encoding="utf-8"))
        self.assertEqual(w1["prompt_text"], a)
        self.assertEqual(w2["prompt_text"], b)

    def test_duplicate_warmup_prompts_rejected(self):
        """重复预热 prompt → fail fast（不加载权重）。"""
        same = "a red bicycle leaning on a brick wall"
        rc, out_dir, _live = self._run_main(
            ["--warmup", "2", "--warmup-prompts", f"{same},{same}"], n=2)
        self.assertEqual(rc, 1)
        self.assertFalse(os.path.isdir(os.path.join(out_dir, "warmup")))

    def test_warmup_prompt_overlapping_manifest_rejected(self):
        """预热 prompt 与计分题重叠 → fail fast（计分题会命中缓存）。"""
        rc, out_dir, live = self._run_main([], n=2)
        self.assertEqual(rc, 0)
        rows = self._read_jsonl(live)
        scored = rows[0]["prompt_text"]
        rc2, out2, _live2 = self._run_main(["--warmup-prompts", scored], n=2)
        self.assertEqual(rc2, 1)
        self.assertFalse(os.path.isdir(os.path.join(out2, "warmup")))

    def test_prompt_cache_hit_marks_text_encode_null(self):
        """prompt_cache_hit=True → text_encode_s 置 null，不伪装成 0.00。"""
        rc, out_dir, live = self._run_main(["--warmup", "0"], n=2)
        self.assertEqual(rc, 0)
        rows = self._read_jsonl(live)
        # 假 pipe 无 cache 探测能力 → prompt_cache_hit 为 None，text_encode_s 保持原值
        self.assertIsNone(rows[0]["prompt_cache_hit"])
        self.assertIsNotNone(rows[0]["text_encode_s"])

    def test_probe_prompt_cache_hit_key_format(self):
        """探测函数按 mflux 的 f"{prompt}|NEG|{negative}" 键格式判断。"""
        from tools.bench_t2i import _probe_prompt_cache_hit
        cache = {"a bench|NEG| ": object()}
        self.assertTrue(_probe_prompt_cache_hit(
            (), {"prompt": "a bench", "negative_prompt": " ", "prompt_cache": cache}))
        # 空 negative 会被 mflux 规整成单个空格
        self.assertTrue(_probe_prompt_cache_hit(
            (), {"prompt": "a bench", "negative_prompt": "", "prompt_cache": cache}))
        self.assertFalse(_probe_prompt_cache_hit(
            (), {"prompt": "a cow", "negative_prompt": " ", "prompt_cache": cache}))
        # 探测不出（缺 cache / 非 dict）→ None，不臆断
        self.assertIsNone(_probe_prompt_cache_hit((), {"prompt": "a bench"}))
        self.assertIsNone(_probe_prompt_cache_hit(
            (), {"prompt": "a bench", "prompt_cache": None}))

    def test_first_image_ratio_null_without_warmup(self):
        rc, out_dir, _live = self._run_main(["--warmup", "0"], n=2)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["warmup_runs"], 0)
        self.assertIsNone(summary["warmup_end_to_end_s"])
        self.assertIsNone(summary["first_image_ratio"])
        self.assertIsNone(summary["tier_is_warm"])
        self.assertFalse(os.path.isdir(os.path.join(out_dir, "warmup")))

    def test_tier_flagged_cold_when_warmup_much_slower(self):
        # 预热 0.10s vs 计分 [0.02, 0.02, 0.20]：中位数 ≈0.02 → ratio ≈5（用均值会 ≈1.25）
        _ScriptedPipe.sleeps = [0.10, 0.02, 0.02, 0.20]
        rc, out_dir, _live = self._run_main(["--warmup", "1"], n=3)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        self.assertGreater(summary["first_image_ratio"], 3.0)
        self.assertFalse(summary["tier_is_warm"])

    def test_tier_warm_when_warmup_matches_steady_state(self):
        _ScriptedPipe.sleeps = [0.02, 0.02, 0.02, 0.02]
        rc, out_dir, _live = self._run_main(["--warmup", "1"], n=3)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        self.assertGreater(summary["first_image_ratio"], 0.5)
        self.assertLess(summary["first_image_ratio"], 2.0)
        self.assertTrue(summary["tier_is_warm"])

    # ---- 纯函数：分位数 / 去噪分段 ---------------------------------------

    def test_pct_uses_nearest_rank(self):
        self.assertEqual(t2i_pct([4, 1, 3, 2], 0.5), 3)     # sorted[min(int(4*0.5), 3)] = [1,2,3,4][2]
        self.assertEqual(t2i_pct([4, 1, 3, 2], 0.95), 4)    # [1,2,3,4][min(int(3.8), 3)] = [3]
        self.assertIsNone(t2i_pct([], 0.5))

    def test_denoise_metrics_excludes_first_step(self):
        m = t2i_denoise_metrics(loop_start=0.0, step_ts=[1.0, 2.0, 3.0, 4.0],
                                loop_end=4.5, steps=4)
        self.assertEqual(m["first_step_s"], 1.0)
        self.assertEqual(m["denoise_step_s_list"], [1.0, 1.0, 1.0])   # 排除首步
        self.assertEqual(m["denoise_step_s"], 1.0)
        self.assertEqual(m["denoise_step_p50_s"], 1.0)
        self.assertEqual(m["denoise_step_p95_s"], 1.0)
        self.assertEqual(m["denoise_total_s"], 4.5)
        self.assertEqual(m["excess_s"], 0.5)                          # 4.5 − 4 × 1.0

    def test_denoise_metrics_null_without_callbacks(self):
        m = t2i_denoise_metrics(loop_start=None, step_ts=[], loop_end=None, steps=30)
        for key in ("first_step_s", "denoise_step_s_list", "denoise_step_s",
                    "denoise_step_p50_s", "denoise_step_p95_s", "denoise_total_s", "excess_s"):
            self.assertIsNone(m[key], key)

    def test_dtype_name_strips_module_prefix(self):
        # mflux 权重定义里 text_encoder.precision 是 mlx.core.bfloat16 → 记录里只留 bfloat16
        class _Dtype:
            def __str__(self):
                return "mlx.core.bfloat16"

        self.assertEqual(t2i_dtype_name(_Dtype()), "bfloat16")
        self.assertEqual(t2i_dtype_name("bfloat16"), "bfloat16")
        self.assertIsNone(t2i_dtype_name(None))

    def test_first_step_ratio_null_when_p50_missing(self):
        self.assertIsNone(t2i_first_step_ratio(6.0, None))
        self.assertIsNone(t2i_first_step_ratio(None, 5.0))
        self.assertIsNone(t2i_first_step_ratio(6.0, 0.0))
        self.assertEqual(t2i_first_step_ratio(6.0, 5.0), 1.2)

    def test_timing_callback_evals_before_timestamp(self):
        # mflux 在 ctx.in_loop 之后才 mx.eval；hook 必须自己先 eval 再取时间戳。
        order = []
        ticks = iter([10.0, 11.0, 12.0, 13.0])

        def clock():
            order.append("ts")
            return next(ticks)

        def eval_fn(*args):
            order.append("eval")

        collector = t2i_TimingCollector()
        cb = t2i_TimingCallback(collector, eval_fn, clock)
        cb.call_before_loop(seed=1, prompt="p", latents="L", config="cfg",
                            canny_image=None, depth_image=None, control_images=None)
        cb.call_in_loop(t=0, seed=1, prompt="p", latents="L", config="cfg", time_steps=None)
        cb.call_in_loop(t=1, seed=1, prompt="p", latents="L", config="cfg", time_steps=None)
        cb.call_after_loop(seed=1, prompt="p", latents="L", config="cfg")
        self.assertEqual(order, ["ts", "eval", "ts", "eval", "ts", "ts"])
        self.assertEqual(collector.loop_start, 10.0)
        self.assertEqual(collector.step_ts, [11.0, 12.0])
        self.assertEqual(collector.loop_end, 13.0)

    # ---- 真实入口装配（假 mflux API）------------------------------------

    def test_load_disables_exif_and_uses_explicit_model_path(self):
        api, _mx = _fake_api()
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 30,
                                 model_path="/models/qwen-image-8bit")
            pipe.load()
        self.assertIs(_FakeImageUtil.embed_metadata_enabled, False)
        model = _FakeQwenModel.instances[-1]
        self.assertEqual(model.init_kwargs["model_path"], "/models/qwen-image-8bit")
        self.assertEqual(model.init_kwargs["quantize"], 8)
        self.assertEqual(model.init_kwargs["model_config"], "cfg-qwen-image")
        self.assertEqual(len(model.callbacks.registered), 1)     # 只有计时回调，不注册 MemorySaver
        cb = model.callbacks.registered[0]
        for name in ("call_before_loop", "call_in_loop", "call_after_loop"):
            self.assertTrue(hasattr(cb, name), name)
        self.assertEqual(pipe.missing_hooks, [])
        self.assertEqual(pipe.timing_source, "mflux_callbacks")
        self.assertEqual(pipe.bits, 8)

    def test_generate_passes_explicit_params_and_records_segments(self):
        api, mx = _fake_api()
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 4,
                                 model_path="/models/qwen-image-8bit",
                                 guidance=4.0, scheduler="linear", negative_prompt=" ")
            pipe.load()
            image = pipe.generate("a cat", 42)
        self.assertIsInstance(image, _FakeImage)
        model = _FakeQwenModel.instances[-1]
        self.assertEqual(model.generate_calls[-1], {
            "seed": 42, "prompt": "a cat", "num_inference_steps": 4,
            "height": 1024, "width": 1024, "guidance": 4.0,
            "scheduler": "linear", "negative_prompt": " ",
        })
        m = pipe.last_metrics
        self.assertEqual(m["timing_source"], "mflux_callbacks")
        self.assertIsNotNone(m["text_encode_s"])
        self.assertIsNotNone(m["first_step_s"])
        self.assertEqual(len(m["denoise_step_s_list"]), 3)        # 4 步 → 排除首步后 3 段
        self.assertIsNotNone(m["denoise_total_s"])
        self.assertIsNotNone(m["vae_decode_s"])
        self.assertIsNotNone(m["postprocess_s"])
        self.assertEqual(m["mlx_peak_memory_gb"], 3.0)
        self.assertEqual(m["mlx_active_memory_gb"], 2.0)
        self.assertEqual(mx.reset_peak_calls, 1)
        # 文本编码与 VAE 解码都必须显式 mx.eval 后才停表
        self.assertIn(("pe", "pm", "ne", "nm"), mx.evals)
        self.assertIn(("decoded",), mx.evals)

    # ---- 每张后的清理策略（A/B 用）--------------------------------------

    def test_cleanup_gc_cache_clears_mlx_cache(self):
        api, mx = _fake_api()
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 4, model_path="/m")
            pipe.load()
            pipe.cleanup("gc-cache")
        self.assertEqual(mx.clear_cache_calls, 1)

    def test_cleanup_gc_only_skips_clear_cache(self):
        # 假设：每张后 mx.clear_cache() 会让下一张首步重新换页 → 只 gc 不清缓存
        api, mx = _fake_api()
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 4, model_path="/m")
            pipe.load()
            pipe.cleanup("gc")
        self.assertEqual(mx.clear_cache_calls, 0)

    def test_cleanup_none_does_nothing(self):
        api, mx = _fake_api()
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 4, model_path="/m")
            pipe.load()
            pipe.cleanup("none")
        self.assertEqual(mx.clear_cache_calls, 0)

    def test_default_image_cleanup_is_gc_cache_and_recorded(self):
        rc, out_dir, _live = self._run_main(["--warmup", "0"], n=1)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "t2i_00.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual(rec["image_cleanup"], "gc-cache")
        self.assertEqual(_ScriptedPipe.instances[-1].cleanup_calls, ["gc-cache"])
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["image_cleanup"], "gc-cache")

    def test_image_cleanup_gc_is_passed_through(self):
        rc, out_dir, _live = self._run_main(["--warmup", "0", "--image-cleanup", "gc"], n=2)
        self.assertEqual(rc, 0)
        self.assertEqual(_ScriptedPipe.instances[-1].cleanup_calls, ["gc", "gc"])
        with open(os.path.join(out_dir, "t2i_00.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["image_cleanup"], "gc")

    def test_unknown_image_cleanup_is_rejected(self):
        d, path = self._manifest(1)
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                t2i_main(["--manifest", path, "--out", os.path.join(d, "bench"),
                          "--model-path", "/m", "--image-cleanup", "bogus"])

    def test_postprocess_hook_does_not_eval_generated_image(self):
        # to_image 返回 GeneratedImage（不是 mx 数组）→ 绝不能对它 mx.eval，否则整张图直接报错。
        api, mx = _fake_api(mx_cls=_StrictMx)
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 4, model_path="/m")
            pipe.load()
            image = pipe.generate("a cat", 1)
        self.assertIsInstance(image, _FakeImage)
        self.assertIsNotNone(pipe.last_metrics["postprocess_s"])
        self.assertIn(("pe", "pm", "ne", "nm"), mx.evals)
        self.assertIn(("decoded",), mx.evals)
        self.assertTrue(all(not any(isinstance(a, _FakeImage) for a in e) for e in mx.evals))

    def test_negative_warmup_is_treated_as_zero(self):
        rc, out_dir, _live = self._run_main(["--warmup", "-1"], n=2)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "run_summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["warmup_runs"], 0)
        self.assertIsNone(summary["first_image_ratio"])
        self.assertFalse(os.path.isdir(os.path.join(out_dir, "warmup")))

    def test_resolution_must_be_multiple_of_16(self):
        # mflux 对非 16 倍数会静默向下取整 → 口径漂移，必须 fail fast。
        d, path = self._manifest(1)
        err = io.StringIO()
        with mock.patch("tools.bench_t2i._import_mflux") as imp:
            with contextlib.redirect_stderr(err):
                rc = t2i_main(["--manifest", path, "--out", os.path.join(d, "bench"),
                               "--model-path", "/m", "--resolution", "1000x1000"])
        self.assertEqual(rc, 1)
        self.assertIn("16", err.getvalue())
        imp.assert_not_called()

    def test_missing_hook_is_reported_and_field_stays_null(self):
        class _NoDecode:
            pass

        api, _mx = _fake_api(vae_util=_NoDecode)
        with mock.patch("tools.bench_t2i._resolve_mflux_api", return_value=api):
            pipe = t2i_MfluxPipe(object(), 8, 1024, 1024, 4, model_path="/m")
            pipe.load()
            pipe.generate("a cat", 7)
        self.assertIn("vae_decode", pipe.missing_hooks)
        self.assertTrue(pipe.timing_source.startswith("partial:"))
        self.assertIsNone(pipe.last_metrics["vae_decode_s"])
        self.assertIsNotNone(pipe.last_metrics["text_encode_s"])


class TestT2vFill(unittest.TestCase):
    def test_load_manifest(self):
        _d, path = _write_manifest([
            '{"prompt_id": "t2v_01", "prompt": "a car", "seed": 42}',
            "",
        ])
        items = t2v_load_manifest(path)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["prompt_id"], "t2v_01")

    def test_build_mapping_split_step(self):
        m = build_mapping(MINI_PARAMS, "a car", 42)
        self.assertEqual(m["{high_end_step}"], 35)  # round(40 * 0.875)
        self.assertEqual(m["{low_start_step}"], 35)
        self.assertEqual(m["{seed}"], 42)
        self.assertIsInstance(m["{steps}"], int)

    def test_build_mapping_split_clamped(self):
        p = dict(MINI_PARAMS, steps=4, boundary=0.875)
        m = build_mapping(p, "x", 1)
        self.assertEqual(m["{high_end_step}"], 3)
        p = dict(MINI_PARAMS, steps=1, boundary=0.875)
        m = build_mapping(p, "x", 1)
        self.assertEqual(m["{high_end_step}"], 1)

    def test_fill_types_and_prompt_escaping(self):
        client = ComfyClient("http://127.0.0.1:8188", MINI_TPL)
        tricky = 'a "red" car \\ path with {seed} and {steps} inside'
        wf = client._fill(tricky, 7, MINI_PARAMS)
        self.assertEqual(wf["5"]["inputs"]["text"], tricky)  # 引号/反斜杠/占位符字面量都不被破坏
        self.assertEqual(wf["6"]["inputs"]["text"], "blurry")
        self.assertEqual(wf["8"]["inputs"]["seed"], 7)          # 数值占位符转 int
        self.assertEqual(wf["9"]["inputs"]["seed"], 7)          # 两个 KSampler 都填
        self.assertEqual(wf["8"]["inputs"]["steps"], 40)
        self.assertEqual(wf["8"]["inputs"]["end_at_step"], 35)
        self.assertEqual(wf["9"]["inputs"]["start_at_step"], 35)
        self.assertEqual(wf["7"]["inputs"]["length"], 81)
        self.assertEqual(wf["11"]["inputs"]["frame_rate"], 16)
        self.assertEqual(wf["1"]["inputs"]["unet_name"], "wan-high-Q4_K_M.gguf")
        json.dumps(wf)  # 填充结果必须是合法 JSON

    def test_fill_reports_used_and_unknown_tokens(self):
        tpl = {"1": {"class_type": "X", "inputs": {"text": "{prompt}", "weird": "{nope}"}}}
        wf, used, unknown = fill_workflow(tpl, build_mapping(MINI_PARAMS, "p", 1))
        self.assertIn("{prompt}", used)
        self.assertEqual(unknown, {"{nope}"})
        self.assertEqual(wf["1"]["inputs"]["weird"], "{nope}")

    def test_fill_does_not_mutate_template(self):
        tpl = {"1": {"class_type": "X", "inputs": {"text": "{prompt}"}}}
        fill_workflow(tpl, build_mapping(MINI_PARAMS, "p", 1))
        self.assertEqual(tpl["1"]["inputs"]["text"], "{prompt}")


class TestT2vValidate(unittest.TestCase):
    def _mapping(self):
        return build_mapping(MINI_PARAMS, "a car", 42)

    def test_mini_template_has_no_structural_errors(self):
        rep = validate_workflow(MINI_TPL, self._mapping(), None, "Q4_K_M")
        self.assertEqual(rep["errors"], [])
        self.assertTrue(any("object_info" in w for w in rep["warnings"]))

    def test_missing_required_token_is_error(self):
        tpl = {"1": {"class_type": "X", "inputs": {"text": "{prompt}", "seed": "{seed}"}}}
        rep = validate_workflow(tpl, self._mapping(), None, None)
        self.assertTrue(any("{steps}" in e for e in rep["errors"]))

    def test_unknown_placeholder_is_error(self):
        tpl = dict(MINI_TPL)
        tpl["12"] = {"class_type": "X", "inputs": {"text": "{not_a_token}"}}
        rep = validate_workflow(tpl, self._mapping(), None, None)
        self.assertTrue(any("未知占位符" in e for e in rep["errors"]))

    def test_quant_mismatch_is_error(self):
        rep = validate_workflow(MINI_TPL, self._mapping(), None, "Q8_0")
        self.assertTrue(any("--quant=Q8_0" in e for e in rep["errors"]))

    def test_seed_count_warning(self):
        tpl = json.loads(json.dumps(MINI_TPL))
        tpl["9"]["inputs"]["seed"] = 12345  # 低噪专家不随 {seed} 变
        rep = validate_workflow(tpl, self._mapping(), None, None, expect_seed_count=2)
        self.assertTrue(any("{seed}" in w for w in rep["warnings"]))

    def test_object_info_type_and_enum_checks(self):
        rep = validate_workflow(MINI_TPL, self._mapping(), OBJ_INFO, "Q4_K_M")
        self.assertEqual(rep["errors"], [], rep["errors"])

        # 故意破坏：未知 class_type / 枚举不在列表 / 链接到不存在节点 / 缺必填输入
        bad = json.loads(json.dumps(MINI_TPL))
        bad["1"]["class_type"] = "NotInstalledNode"
        bad["8"]["inputs"]["sampler_name"] = "nope_sampler"
        bad["8"]["inputs"]["model"] = ["99", 0]
        del bad["7"]["inputs"]["batch_size"]
        rep2 = validate_workflow(bad, self._mapping(), OBJ_INFO, "Q4_K_M")
        joined = "\n".join(rep2["errors"])
        self.assertIn("NotInstalledNode", joined)
        self.assertIn("不在可选列表", joined)
        self.assertIn("应为 [节点id, 输出口] 形式的链接，实际 ['99', 0]", joined)
        self.assertIn("缺少必填输入 batch_size", joined)
        self.assertTrue(rep2["hints"])  # 给出可选 .gguf 列表便于修模板

    def test_combo_enum_rejects_boolean(self):
        # 回归：枚举/combo 传布尔值曾被漏检（静态校验放过，ComfyUI 运行时 400 拒绝）。
        bad = json.loads(json.dumps(MINI_TPL))
        bad["8"]["inputs"]["sampler_name"] = True
        rep = validate_workflow(bad, self._mapping(), OBJ_INFO, "Q4_K_M")
        self.assertIn("应为可选列表中的字符串", "\n".join(rep["errors"]))

    def test_unknown_input_name_is_error(self):
        bad = json.loads(json.dumps(MINI_TPL))
        bad["8"]["inputs"]["typo_input"] = 1
        rep = validate_workflow(bad, self._mapping(), OBJ_INFO, None)
        self.assertTrue(any("未知输入名 typo_input" in e for e in rep["errors"]))

    def test_numeric_placeholder_satisfies_int_input(self):
        # 模板里 {seed}/{steps} 是字符串，填充后必须是 int，否则 ComfyUI 校验会失败
        rep = validate_workflow(MINI_TPL, self._mapping(), OBJ_INFO, None)
        self.assertEqual(rep["errors"], [], rep["errors"])

    def test_text_encoder_gguf_not_bound_to_quant(self):
        # 文本编码器 gguf 不受 --quant 约束；只有 unet_name 参与一致性检查
        tpl = json.loads(json.dumps(MINI_TPL))
        tpl["3"]["inputs"]["clip_name"] = "umt5-xxl-encoder-Q8_0.gguf"
        rep = validate_workflow(tpl, self._mapping(), OBJ_INFO, "Q4_K_M")
        self.assertEqual(rep["errors"], [], rep["errors"])

    def test_lora_requested_but_unused_is_error(self):
        params = dict(MINI_PARAMS, lora="lightning-4step")
        rep = validate_workflow(MINI_TPL, build_mapping(params, "a car", 42), None, None)
        self.assertTrue(any("--lora" in e for e in rep["errors"]))

    def test_shipped_template_passes_structural_validation(self):
        # 仓库自带脚手架模板：结构/占位符层面必须干净（class_type 与权重名仍需远端核对）
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "tools", "workflows", "wan22_t2v_a14b_gguf_api.json")
        with open(path, encoding="utf-8") as f:
            tpl = json.load(f)
        rep = validate_workflow(tpl, self._mapping(), None, "Q4_K_M")
        self.assertEqual(rep["errors"], [], rep["errors"])
        self.assertEqual(_count_seed(tpl), 2)  # 双专家两个 noise_seed


class TestT2vOutputsAndTimings(unittest.TestCase):
    def test_iter_output_files_filters_non_video(self):
        hist = {"outputs": {"9": {"images": [{"filename": "preview.png", "subfolder": "", "type": "output"}],
                                  "videos": [{"filename": "x.mp4", "subfolder": "", "type": "output"}]}}}
        self.assertEqual(list(_iter_output_files(hist)), [("x.mp4", "", "output")])

    def test_iter_output_files_can_keep_all(self):
        hist = {"outputs": {"9": {"images": [{"filename": "preview.png"}]}}}
        self.assertEqual(len(list(_iter_output_files(hist, video_only=False))), 1)

    def test_iter_output_files_ignores_non_list(self):
        hist = {"outputs": {"9": {"videos": "not-a-list"}}}
        self.assertEqual(list(_iter_output_files(hist)), [])

    def test_node_timings_and_segments(self):
        hist = {"status": {"messages": [
            [100.0, "execution_start", {"prompt_id": "p"}],
            [100.5, "executing", {"node": "1", "prompt_id": "p"}],   # loader 0.5
            [101.0, "executing", {"node": "5", "prompt_id": "p"}],   # text encode 1.0
            [102.0, "executing", {"node": "8", "prompt_id": "p"}],   # high noise 10.0
            [112.0, "executing", {"node": "9", "prompt_id": "p"}],   # low noise 5.0（切换 0.0）
            [117.0, "executing", {"node": "10", "prompt_id": "p"}],  # vae 2.0
            [119.0, "executing", {"node": "11", "prompt_id": "p"}],  # save 1.0
            [120.0, "execution_success", {"prompt_id": "p"}],
        ]}}
        t = node_timings(hist, submit_epoch=100.0)
        self.assertEqual([x["node"] for x in t], ["1", "5", "8", "9", "10", "11"])
        self.assertAlmostEqual(t[2]["dur_s"], 10.0)
        self.assertAlmostEqual(t[2]["start_offset_s"], 2.0)

        wf = fill_workflow(MINI_TPL, build_mapping(MINI_PARAMS, "a car", 42))[0]
        segs = segments_from_timings(t, wf, MINI_PARAMS)
        self.assertEqual(segs["segment_source"], "history_status_messages")
        self.assertAlmostEqual(segs["load_s"], 0.5)
        self.assertAlmostEqual(segs["text_encode_s"], 1.0)
        self.assertAlmostEqual(segs["denoise_high_noise_s"], 10.0)
        self.assertAlmostEqual(segs["denoise_low_noise_s"], 5.0)
        self.assertAlmostEqual(segs["expert_switch_s"], 0.0)
        self.assertAlmostEqual(segs["denoise_total_s"], 15.0)
        self.assertAlmostEqual(segs["denoise_step_s"], 15.0 / 40)
        self.assertAlmostEqual(segs["vae_decode_s"], 2.0)
        self.assertAlmostEqual(segs["save_s"], 1.0)

    def test_segments_null_when_no_messages(self):
        segs = segments_from_timings([], MINI_TPL, MINI_PARAMS)
        self.assertIsNone(segs["segment_source"])
        self.assertIsNone(segs["load_s"])
        self.assertIsNone(segs["denoise_high_noise_s"])


class _FakeClient:
    """替代 ComfyClient：不联网，按脚本返回结果。"""

    def __init__(self, host, tpl, poll_s=2.0, timeout_s=7200.0, queue_check_every=5):
        self.host = host
        self.tpl = tpl
        self.client_id = "fake"
        self.calls = []
        self.queue = {"running": 0, "pending": 0, "ids": set()}
        self.fail_times = 0
        self.cleared = False
        self.freed = False

    def ping(self):
        return True

    def system_stats(self):
        return {"system": {"comfyui_version": "0.3.0-fake"}, "devices": [{"name": "mps", "type": "mps"}]}

    def object_info(self):
        return {}

    def queue_state(self):
        return self.queue

    def clear_queue(self):
        self.cleared = True
        self.queue = {"running": 0, "pending": 0, "ids": set()}

    def free_memory(self):
        self.freed = True

    def generate(self, prompt, seed, params, out_dir, prompt_id):
        self.calls.append((prompt_id, seed))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("boom")
        path = os.path.join(out_dir, f"{prompt_id}.mp4")
        with open(path, "wb") as f:
            f.write(b"video")
        return {"e2e_s": 12.5, "output_path": path, "output_sha256": "deadbeef",
                "comfy_prompt_id": "cid", "node_timings": [], "segment_source": None,
                "load_s": None, "text_encode_s": None, "denoise_high_noise_s": None,
                "denoise_low_noise_s": None, "expert_switch_s": None, "denoise_total_s": None,
                "denoise_step_s": None, "vae_decode_s": None, "save_s": None}


class TestT2vMain(unittest.TestCase):
    def test_dry_run(self):
        d, path = _write_manifest([
            '{"prompt_id": "t2v_01", "prompt": "a car", "seed": 42}',
        ])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = t2v_main(["--manifest", path, "--out", os.path.join(d, "bench"), "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("t2v_01", out.getvalue())
        self.assertIn("split_step=18", out.getvalue())

    def test_main_missing_workflow_returns_1(self):
        # 未提供 --workflow 时（非 dry-run）应返回 1，不访问 ComfyUI。
        d, path = _write_manifest([
            '{"prompt_id": "t2v_01", "prompt": "a car", "seed": 42}',
        ])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = t2v_main(["--manifest", path, "--out", os.path.join(d, "bench")])
        self.assertEqual(rc, 1)
        self.assertIn("workflow", err.getvalue())

    def _run(self, extra, client=None):
        d, mpath = _write_manifest(['{"prompt_id": "t2v_01", "prompt": "a car", "seed": 42}'])
        wf = _write_workflow(MINI_TPL)
        out_dir = os.path.join(d, "bench")
        live = os.path.join(d, "workload.jsonl")
        fake = client or _FakeClient("http://x", MINI_TPL)
        argv = ["--manifest", mpath, "--out", out_dir, "--workflow", wf,
                "--live-counters-file", live, "--no-validate", "--retry-sleep", "0"] + extra
        with mock.patch("tools.bench_t2v.ComfyClient", return_value=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = t2v_main(argv)
        rec = None
        rp = os.path.join(out_dir, "t2v_01.json")
        if os.path.exists(rp):
            with open(rp, encoding="utf-8") as f:
                rec = json.load(f)
        return rc, fake, out_dir, live, rec

    def test_warmup_not_in_workload_and_batch_recorded(self):
        rc, fake, out_dir, live, rec = self._run(["--warmup", "1", "--batch-size", "2"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(fake.calls), 2)  # 1 预热 + 1 正式
        self.assertEqual(fake.calls[0][0], "warmup_01")
        self.assertEqual(fake.calls[0][1], 1042)  # seed + warmup-seed-offset
        with open(live, encoding="utf-8") as f:
            self.assertEqual(len(f.read().strip().splitlines()), 1)
        self.assertTrue(os.path.exists(os.path.join(out_dir, "warmup", "warmup.jsonl")))
        self.assertEqual(rec["batch_size"], 2)     # 不再硬编码 1
        self.assertEqual(rec["end_to_end_s"], 12.5)
        self.assertEqual(rec["warmup_e2e_s"], 12.5)
        self.assertEqual(rec["cold_minus_warm_s"], 0.0)
        self.assertEqual(rec["split_step"], 18)
        self.assertEqual(rec["quantization"], "Q4_K_M")
        with open(os.path.join(out_dir, "runtime.json"), encoding="utf-8") as f:
            rt = json.load(f)
        self.assertEqual(rt["comfyui_version"], "0.3.0-fake")
        self.assertEqual(rt["params"]["batch_size"], 2)
        self.assertIn("workflow_sha256", rt)

    def test_retry_count_recorded(self):
        fake = _FakeClient("http://x", MINI_TPL)
        fake.fail_times = 1
        rc, fake, _o, _l, rec = self._run(["--warmup", "0", "--retries", "1"], client=fake)
        self.assertEqual(rc, 0)
        self.assertEqual(rec["retry_count"], 1)
        self.assertIsNone(rec["error"])

    def test_failure_without_retries_returns_1(self):
        fake = _FakeClient("http://x", MINI_TPL)
        fake.fail_times = 5
        rc, _f, _o, live, rec = self._run(["--warmup", "0"], client=fake)
        self.assertEqual(rc, 1)
        self.assertIn("boom", rec["error"])
        self.assertIsNone(rec["end_to_end_s"])
        with open(live, encoding="utf-8") as f:
            self.assertEqual(len(f.read().strip().splitlines()), 1)  # 失败也落盘，不静默丢弃

    def test_non_empty_queue_blocks_unless_clear(self):
        fake = _FakeClient("http://x", MINI_TPL)
        fake.queue = {"running": 1, "pending": 0, "ids": {"other"}}
        err = io.StringIO()
        d, mpath = _write_manifest(['{"prompt_id": "t2v_01", "prompt": "a car", "seed": 42}'])
        wf = _write_workflow(MINI_TPL)
        argv = ["--manifest", mpath, "--out", os.path.join(d, "bench"), "--workflow", wf,
                "--no-validate", "--warmup", "0"]
        with mock.patch("tools.bench_t2v.ComfyClient", return_value=fake), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = t2v_main(argv)
        self.assertEqual(rc, 1)
        self.assertIn("队列非空", err.getvalue())
        self.assertFalse(fake.cleared)

        with mock.patch("tools.bench_t2v.ComfyClient", return_value=fake), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc2 = t2v_main(argv + ["--clear-queue"])
        self.assertEqual(rc2, 0)
        self.assertTrue(fake.cleared)

    def test_free_after_calls_free(self):
        rc, fake, _o, _l, _rec = self._run(["--warmup", "0", "--free-after"])
        self.assertEqual(rc, 0)
        self.assertTrue(fake.freed)


class TestSweepScripts(unittest.TestCase):
    """sweep 脚本回归：路径必须可配、不得硬编码到别的仓库。"""

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    T2V = os.path.join(ROOT, "tools", "stress_sweep_t2v.sh")
    T2I = os.path.join(ROOT, "tools", "stress_sweep_t2i.sh")

    def _read(self, path):
        with open(path, encoding="utf-8") as f:
            return f.read()

    def test_bash_syntax_ok(self):
        for path in (self.T2V, self.T2I):
            r = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{path}: {r.stderr}")

    def test_t2v_paths_are_configurable(self):
        s = self._read(self.T2V)
        # 仓库根从脚本位置推导，不硬编码 ~/AA
        self.assertIn('SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"', s)
        self.assertIn('REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"', s)
        self.assertNotIn('cd "$HOME/AA"', s)
        for var in ("PY", "MANIFEST", "WORKFLOW", "CALIBRATION_FILE", "ARTIFACT_ROOT", "PM_FILE"):
            self.assertIn(f'{var}="${{{var}:-', s, f"{var} 未做成可覆盖")
        # 校准曲线走可配绝对路径，不再用相对 results/...
        self.assertIn('--calibration-file "$CALIBRATION_FILE"', s)
        self.assertNotIn("--calibration-file results/bandwidth_calibration_clean.json", s)
        # 清单行数用 awk（清单末尾无换行时 wc -l 会算成 0）
        self.assertIn("awk 'NF{c++} END{print c+0}' \"$MANIFEST\"", s)

    def test_t2i_paths_are_configurable(self):
        s = self._read(self.T2I)
        self.assertIn('REPO="${REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"', s)
        self.assertIn('--calibration-file "$CALIBRATION_FILE"', s)
        self.assertNotIn("--calibration-file results/bandwidth_calibration_clean.json", s)
        self.assertNotIn('MANIFEST="$HOME/AA/results/t2i_fixed10/manifest.jsonl"', s)

    def test_no_var_followed_by_non_ascii(self):
        # bash 多字节 locale 下 $PY缺 会被当成变量名 PY缺，set -u 直接 unbound variable
        for path in (self.T2V, self.T2I):
            s = self._read(path)
            hits = re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*[^\x00-\x7F]", s)
            self.assertEqual(hits, [], f"{os.path.basename(path)} 存在未加花括号的变量: {hits}")

    def test_snapshot_records_calibration_file(self):
        d = tempfile.mkdtemp(prefix="snap_")
        cal = os.path.join(d, "cal.json")
        with open(cal, "w", encoding="utf-8") as f:
            f.write('{"x": 1}')
        out = os.path.join(d, "env.json")
        r = subprocess.run(
            [sys.executable, os.path.join(self.ROOT, "tools", "snapshot_t2v_env.py"),
             "--out", out, "--repo", self.ROOT, "--calibration-file", cal,
             "--comfyui-url", "http://127.0.0.1:1"],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(out, encoding="utf-8") as f:
            env = json.load(f)
        self.assertTrue(env["calibration_file"]["exists"])
        self.assertEqual(env["calibration_file"]["path"], cal)
        self.assertTrue(env["calibration_file"]["sha256"])
        self.assertFalse(env["comfyui"]["reachable"])


if __name__ == "__main__":
    unittest.main()


def _ev(recv, typ, data):
    return {"recv": recv, "type": typ, "data": data}


def _server_frame(opcode, payload=b""):
    """服务端 → 客户端帧（不掩码）。"""
    header = bytearray([0x80 | opcode])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack(">H", n))
    else:
        header.append(127)
        header.extend(struct.pack(">Q", n))
    return bytes(header) + payload


class _FakeWSServer(threading.Thread):
    """最小 WebSocket 服务端：握手后按序发送给定帧。"""

    def __init__(self, frames):
        super().__init__(daemon=True)
        self.frames = frames
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.received = bytearray()

    def run(self):
        conn, _ = self.sock.accept()
        self.sock.close()                     # 监听套接字用完即关，避免 ResourceWarning
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                return
            buf += chunk
        m = re.search(rb"Sec-WebSocket-Key: (.+)\r\n", buf)
        key = m.group(1).decode("ascii")
        accept = base64.b64encode(hashlib.sha1(
            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()).decode("ascii")
        conn.sendall(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                      "Connection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode("ascii"))
        for opcode, payload in self.frames:
            conn.sendall(_server_frame(opcode, payload))
        conn.settimeout(2.0)
        try:
            self.received = bytearray(conn.recv(4096))
        except OSError:
            pass
        conn.close()


class TestT2vWebSocket(unittest.TestCase):
    def test_ws_collects_text_events_and_pongs(self):
        import struct as _struct  # noqa: F401  (仅确保模块可用)
        frames = [
            (0x1, json.dumps({"type": "executing", "data": {"node": "1", "prompt_id": "p"}}).encode()),
            (0x9, b"ping-payload"),
            (0x2, b"\x00\x00\x00\x01binary-preview"),
            (0x1, json.dumps({"type": "progress",
                              "data": {"node": "8", "value": 1, "max": 3, "prompt_id": "p"}}).encode()),
            (0x1, json.dumps({"type": "execution_success", "data": {"prompt_id": "p"}}).encode()),
        ]
        srv = _FakeWSServer(frames)
        srv.start()
        ws = MiniWebSocket(f"http://127.0.0.1:{srv.port}", "cid").start()
        try:
            deadline = time.time() + 5.0
            while time.time() < deadline and len(ws.snapshot()) < 3:
                time.sleep(0.05)
            events = ws.snapshot()
        finally:
            ws.close()
            srv.join(timeout=3.0)
        self.assertEqual([e["type"] for e in events], ["executing", "progress", "execution_success"])
        self.assertEqual(events[0]["data"]["node"], "1")
        self.assertIsNone(ws.error)
        # 客户端必须对 ping 回 pong（opcode 0xA）
        self.assertTrue(srv.received, "未收到客户端帧（应为 pong）")
        self.assertEqual(srv.received[0] & 0x0F, 0xA)


class TestT2vEventTimings(unittest.TestCase):
    def _events(self, base=1000.0):
        return [
            _ev(base + 0.0, "execution_start", {"prompt_id": "p"}),
            _ev(base + 0.1, "executing", {"node": "1", "prompt_id": "p"}),      # loader 0.5
            _ev(base + 0.6, "executing", {"node": "5", "prompt_id": "p"}),      # text encode 1.0
            _ev(base + 1.6, "executing", {"node": "8", "prompt_id": "p"}),      # high noise 5.0
            _ev(base + 2.6, "progress", {"node": "8", "value": 1, "max": 3, "prompt_id": "p"}),
            _ev(base + 4.6, "progress", {"node": "8", "value": 2, "max": 3, "prompt_id": "p"}),
            _ev(base + 6.6, "progress", {"node": "8", "value": 3, "max": 3, "prompt_id": "p"}),
            _ev(base + 6.6, "executing", {"node": "9", "prompt_id": "p"}),      # low noise 3.0
            _ev(base + 7.6, "progress", {"node": "9", "value": 1, "max": 2, "prompt_id": "p"}),
            _ev(base + 9.6, "progress", {"node": "9", "value": 2, "max": 2, "prompt_id": "p"}),
            _ev(base + 9.6, "executing", {"node": "10", "prompt_id": "p"}),     # vae 2.0
            _ev(base + 11.6, "executing", {"node": "11", "prompt_id": "p"}),    # save 1.0
            _ev(base + 12.6, "execution_success", {"prompt_id": "p"}),
            _ev(base + 3.0, "executing", {"node": "99", "prompt_id": "other"}),  # 必须被过滤
        ]

    def test_timings_from_events_filters_other_prompt(self):
        t = timings_from_events(self._events(), "p", submit_epoch=1000.0)
        self.assertEqual([x["node"] for x in t], ["1", "5", "8", "9", "10", "11"])
        self.assertAlmostEqual(t[0]["dur_s"], 0.5)
        self.assertAlmostEqual(t[2]["dur_s"], 5.0)
        self.assertAlmostEqual(t[2]["start_offset_s"], 1.6)
        self.assertEqual(timings_from_events([], "p", 1000.0), [])

    def test_step_timings_from_events(self):
        evs = self._events()
        t = timings_from_events(evs, "p", 1000.0)
        starts = {x["node"]: 1000.0 + x["start_offset_s"] for x in t}
        steps = step_timings_from_events(evs, "p", starts)
        self.assertEqual(steps["8"], [1.0, 2.0, 2.0])
        self.assertEqual(steps["9"], [1.0, 2.0])
        self.assertNotIn("99", steps)

    def test_segments_from_events(self):
        wf = fill_workflow(MINI_TPL, build_mapping(MINI_PARAMS, "a car", 42))[0]
        evs = self._events()
        segs = segments_from_events(evs, "p", 1000.0, wf, MINI_PARAMS,
                                    warm_load_threshold_s=5.0)
        self.assertEqual(segs["segment_source"], "ws_events")
        self.assertEqual(segs["timing_source"], "ws_events")
        self.assertAlmostEqual(segs["load_s"], 0.5)
        self.assertAlmostEqual(segs["text_encode_s"], 1.0)
        self.assertAlmostEqual(segs["denoise_high_noise_s"], 5.0)
        self.assertAlmostEqual(segs["denoise_low_noise_s"], 3.0)
        self.assertAlmostEqual(segs["expert_switch_s"], 0.0)
        self.assertAlmostEqual(segs["denoise_total_s"], 8.0)
        self.assertAlmostEqual(segs["vae_decode_s"], 2.0)
        self.assertAlmostEqual(segs["save_s"], 1.0)
        # 逐步耗时（prefill 侧 first_step_s + decode 侧 p50/p95）
        self.assertAlmostEqual(segs["first_step_s"], 1.0)
        self.assertAlmostEqual(segs["denoise_high_step_p50_s"], 2.0)
        self.assertAlmostEqual(segs["denoise_low_step_p50_s"], 1.5)
        self.assertAlmostEqual(segs["denoise_step_p50_s"], 2.0)
        self.assertAlmostEqual(segs["denoise_step_p95_s"], 2.0)
        # 热启动校验：loader 节点存在但耗时 0.5s < 阈值 → 热态
        self.assertEqual(segs["loader_node_count"], 1)
        self.assertTrue(segs["is_warm"])
        self.assertEqual(segs["warm_load_threshold_s"], 5.0)
        self.assertEqual(segs["warm_first_step_ratio"], 1.5)
        self.assertAlmostEqual(segs["first_step_ratio"], 0.5)   # 首步 1.0 / 高噪 p50 2.0
        self.assertEqual(segs["ws_event_count"], len(evs))

    def test_is_warm_false_when_load_exceeds_threshold(self):
        wf = fill_workflow(MINI_TPL, build_mapping(MINI_PARAMS, "a car", 42))[0]
        segs = segments_from_events(self._events(), "p", 1000.0, wf, MINI_PARAMS,
                                    warm_load_threshold_s=0.1)
        self.assertFalse(segs["is_warm"])

    def test_is_warm_false_when_first_step_inflated(self):
        """loader 耗时正常但首步明显膨胀（冷启动/权重载入）→ 判为非热态。"""
        wf = fill_workflow(MINI_TPL, build_mapping(MINI_PARAMS, "a car", 42))[0]
        base = 1000.0
        evs = [
            _ev(base + 0.1, "executing", {"node": "1", "prompt_id": "p"}),      # loader 0.5
            _ev(base + 0.6, "executing", {"node": "5", "prompt_id": "p"}),
            _ev(base + 1.6, "executing", {"node": "8", "prompt_id": "p"}),      # high noise
            _ev(base + 7.6, "progress", {"node": "8", "value": 1, "max": 3, "prompt_id": "p"}),   # 首步 6.0
            _ev(base + 8.6, "progress", {"node": "8", "value": 2, "max": 3, "prompt_id": "p"}),   # 1.0
            _ev(base + 9.6, "progress", {"node": "8", "value": 3, "max": 3, "prompt_id": "p"}),   # 1.0
            _ev(base + 9.6, "executing", {"node": "9", "prompt_id": "p"}),
            _ev(base + 10.6, "execution_success", {"prompt_id": "p"}),
        ]
        segs = segments_from_events(evs, "p", base, wf, MINI_PARAMS,
                                    warm_load_threshold_s=5.0, warm_first_step_ratio=1.5)
        self.assertAlmostEqual(segs["first_step_s"], 6.0)
        self.assertAlmostEqual(segs["first_step_ratio"], 6.0)     # 6.0 / p50(1.0)
        self.assertFalse(segs["is_warm"])

    def test_segments_from_events_empty(self):
        wf = fill_workflow(MINI_TPL, build_mapping(MINI_PARAMS, "a car", 42))[0]
        segs = segments_from_events([], "p", 1000.0, wf, MINI_PARAMS)
        self.assertIsNone(segs["timing_source"])
        self.assertIsNone(segs["load_s"])
        self.assertIsNone(segs["first_step_s"])
        self.assertIsNone(segs["first_step_ratio"])
        self.assertIsNone(segs["is_warm"])
        self.assertEqual(segs["loader_node_count"], 0)

    def test_node_timings_accepts_two_tuple_messages(self):
        hist = {"status": {"messages": [
            ("execution_start", {"prompt_id": "p", "timestamp": 100000}),
            ("executing", {"node": "1", "prompt_id": "p", "timestamp": 100500}),
            ("executing", {"node": "5", "prompt_id": "p", "timestamp": 101000}),
            ("execution_success", {"prompt_id": "p", "timestamp": 102000}),
        ]}}
        t = node_timings(hist, submit_epoch=100.0)
        self.assertEqual([x["node"] for x in t], ["1", "5"])
        self.assertAlmostEqual(t[0]["dur_s"], 0.5)
        self.assertAlmostEqual(t[1]["dur_s"], 1.0)

    def test_node_timings_empty_when_no_executing_events(self):
        hist = {"status": {"messages": [
            ("execution_start", {"prompt_id": "p", "timestamp": 100000}),
            ("execution_success", {"prompt_id": "p", "timestamp": 102000}),
        ]}}
        self.assertEqual(node_timings(hist, submit_epoch=100.0), [])
