#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生图 harness v2：驱动 mflux（Qwen-Image 20B 原版）按固定清单逐条生成，记录分段计时 + 元数据。

编排：tools/stress_sweep_t2i.sh 每档起一次本脚本，单并发（batch=1）跑完固定清单后退出。

输入  --manifest JSONL           prompt_id / benchmark / category / prompt / seed（seed 内联，同题配对）
输出  --out DIR                  每张图 + 同名 <prompt_id>.json 元数据 + run_summary.json
      --live-counters-file JSONL 每完成一条**计分图**追加一行（预热图不进）
      <out>/warmup/              预热图 PNG + JSON（不计入任何统计）

口径（docs/Qwen-Image-20B_生图评测方案.md v1.0）：
  * 权重必须显式 --model-path：mflux 0.24.0 的 ``qwen-image`` 别名默认指向 ``Qwen/Qwen-Image-2512``。
  * 默认 1024x1024 / **20 步** / guidance 4.0 / scheduler linear / negative prompt " " / batch=1
    （2026-12-21 定：性能口径 20 步；30 步数据属旧口径，不可混比）。
  * 每档新进程 → 必冷启动：``model_load_s`` 单列（不进 e2e）；1 张预热图吸收一次性代价；
    逐张 ``first_step_ratio`` + 档级 ``first_image_ratio`` 双判据验证「预热后是否稳态」。
  * 分段计时 = 3 个 hook（encode_prompt / VAEUtil.decode / ImageUtil.to_image）+ 自定义回调；
    MLX 惰性求值 → 必须显式 ``mx.eval`` 后才停表。任一 hook 装不上 → 对应字段 null，不估算。
  * 关 EXIF/元数据（``ImageUtil.embed_metadata_enabled = False``），同时记 ``output_sha256``（文件字节）
    与 ``pixel_sha256``（像素字节）。
  * 缺失字段保持 null，不补 0、不估算。
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
import urllib.error
import urllib.request

_QUANT_MAP = {"4bit": 4, "8bit": 8, "none": None}
_BYTES_PER_GIB = 1024 ** 3
_DEFAULT_WARMUP_PROMPT = "a photo of a red apple on a wooden table"
# 第二张预热图 prompt：必须与第一张不同 —— mflux 的 prompt_cache 键是
# f"{prompt}|NEG|{negative_prompt}"（seed 不参与），两张预热图 prompt 相同会让第 2 张
# 直接命中缓存、text_encode_s 变成 0.00（实测 WARMUP=2 踩到）。长度取 100–200 字符，
# 接近 CVTG 档口径；且不得与 t2i_fixed6_v2.jsonl 的 6 题重叠。
_DEFAULT_WARMUP_PROMPT_2 = ("a cozy library corner with a tall wooden bookshelf, a green reading lamp "
                            "on a small desk, and a cup of tea beside an open notebook")

# 每个 (类, 方法) 只记一次「原始函数」：之后每次 load 都从原始函数重新包一层，
# 闭包绑定当前 pipe 的收集器 —— 不叠加包装、不留全局可变状态。
_HOOK_ORIGINALS = {}


def _parse_resolution(s: str):
    w, h = s.lower().split("x")
    return int(w), int(h)


def load_manifest(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_mflux():
    try:
        import mflux  # noqa: WPS433
        return mflux
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 纯函数：分位数 / 去噪分段 / 判据
# ---------------------------------------------------------------------------

def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _pct(values, p: float):
    """最近秩分位数（p∈[0,1]），与 write_t2i_t2v_report.py 的 _pct 同口径；空列表返回 None。"""
    vals = sorted(float(v) for v in (values or []) if _finite(v))
    if not vals:
        return None
    return vals[min(int(len(vals) * p), len(vals) - 1)]


def _median(values):
    vals = sorted(float(v) for v in (values or []) if _finite(v))
    if not vals:
        return None
    n = len(vals)
    mid = n // 2
    return vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def _denoise_metrics(loop_start, step_ts, loop_end, steps: int) -> dict:
    """由回调时间戳还原去噪分段。

    ``first_step_s`` = 循环起点 → 第 1 个 in-loop 时间戳；``denoise_step_s_list`` = 相邻时间戳差
    （**排除首步**）；``excess_s = denoise_total_s − steps × step_p50``。缺回调 → 全 null。
    """
    out = {
        "first_step_s": None,
        "denoise_step_s_list": None,
        "denoise_step_s": None,
        "denoise_step_p50_s": None,
        "denoise_step_p95_s": None,
        "denoise_total_s": None,
        "excess_s": None,
    }
    if loop_start is None or not step_ts:
        return out
    out["first_step_s"] = round(float(step_ts[0]) - float(loop_start), 6)
    between = [float(b) - float(a) for a, b in zip(step_ts, step_ts[1:])]
    if between:
        out["denoise_step_s_list"] = [round(x, 6) for x in between]
        out["denoise_step_s"] = round(sum(between) / len(between), 6)
        p50 = _pct(between, 0.5)
        p95 = _pct(between, 0.95)
        out["denoise_step_p50_s"] = None if p50 is None else round(p50, 6)
        out["denoise_step_p95_s"] = None if p95 is None else round(p95, 6)
    if loop_end is not None:
        out["denoise_total_s"] = round(float(loop_end) - float(loop_start), 6)
        p50 = out["denoise_step_p50_s"]
        if p50 is not None:
            out["excess_s"] = round(out["denoise_total_s"] - float(steps) * p50, 6)
    return out


def _first_step_ratio(first_step_s, p50):
    if not _finite(first_step_s) or not _finite(p50):
        return None
    p50 = float(p50)
    if p50 <= 0:
        return None
    return round(float(first_step_s) / p50, 6)


def _pixel_sha256(image_obj):
    """像素指纹：PIL ``tobytes()`` 的 sha256（mflux GeneratedImage 的 PIL 图在 ``.image``）。"""
    pil = getattr(image_obj, "image", None)
    if pil is None:
        pil = image_obj
    tobytes = getattr(pil, "tobytes", None)
    if tobytes is None:
        return None
    try:
        data = tobytes()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, (bytes, bytearray)):
        return None
    return hashlib.sha256(bytes(data)).hexdigest()


def _peak_rss_gb():
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # noqa: BLE001
        return None
    # macOS: ru_maxrss 是字节；Linux: KB
    if sys.platform == "darwin":
        return round(ru / _BYTES_PER_GIB, 3)
    return round(ru / (1024.0 * 1024.0), 3)


def _pkg_version(name: str):
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def _dtype_name(value):
    """把精度对象规范成短名（``mlx.core.bfloat16`` → ``bfloat16``）；None 保持 None。"""
    if value is None:
        return None
    return str(value).split(".")[-1]


def _text_encoder_precision():
    """从 mflux 权重定义读文本编码器精度（QwenWeightDefinition 里 text_encoder 不量化）。"""
    try:
        from mflux.models.qwen.weights.qwen_weight_definition import QwenWeightDefinition
        for comp in QwenWeightDefinition.get_components():
            if getattr(comp, "name", None) == "text_encoder":
                return _dtype_name(getattr(comp, "precision", None))
    except Exception:  # noqa: BLE001
        return None
    return None


# ---------------------------------------------------------------------------
# 计时 hook（MLX 惰性求值 → 显式 eval 后才停表）
# ---------------------------------------------------------------------------

class TimingCollector:
    """单张图的分段计时状态；每张开始 ``reset()``。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.text_encode_s = None
        self.loop_start = None
        self.step_ts = []
        self.loop_end = None
        self.vae_decode_s = None
        self.postprocess_s = None
        self.prompt_cache_hit = None


class TimingCallback:
    """mflux 回调（duck-typing，mflux 用关键字传参）。

    ``call_in_loop`` 必须在取时间戳**之前** ``mx.eval(latents)``：mflux 的 ``ctx.in_loop`` 是在
    ``mx.eval(latents)`` **之前**调用的，不 eval 就会把上一步的实际计算算进下一步。
    """

    def __init__(self, collector: TimingCollector, eval_fn, clock):
        self._c = collector
        self._eval = eval_fn
        self._clock = clock

    def call_before_loop(self, seed, prompt, latents, config,
                         canny_image=None, depth_image=None, control_images=None):
        self._c.loop_start = self._clock()
        self._c.step_ts = []
        self._c.loop_end = None

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps=None):
        self._eval(latents)
        self._c.step_ts.append(self._clock())

    def call_after_loop(self, seed, prompt, latents, config):
        self._c.loop_end = self._clock()


def _eval_result(eval_fn, result):
    if isinstance(result, (tuple, list)):
        eval_fn(*result)
    else:
        eval_fn(result)


def _probe_prompt_cache_hit(args, kwargs):
    """按 mflux 的键格式探测 prompt_cache 是否已含本次编码请求；探测不出返回 None。

    ``QwenPromptEncoder.encode_prompt(prompt=..., negative_prompt=..., prompt_cache=..., ...)``
    键为 ``f"{prompt}|NEG|{negative_prompt}"``；空 negative 会先被规整成单个空格。
    """
    def _get(name, idx):
        if name in kwargs:
            return kwargs[name]
        return args[idx] if len(args) > idx else None

    prompt = _get("prompt", 0)
    negative = _get("negative_prompt", 1)
    cache = _get("prompt_cache", 2)
    if not isinstance(cache, dict) or not isinstance(prompt, str):
        return None
    if not negative or not str(negative).strip():
        negative = " "
    return f"{prompt}|NEG|{negative}" in cache


def _install_hook(cls, name: str, kind: str, collector, eval_fn, eval_result: bool = True) -> bool:
    """把 ``cls.<name>``（mflux 里都是 staticmethod）包一层计时 + 显式 eval。

    每次都从**原始函数**重新包（原始函数记在 ``_HOOK_ORIGINALS``），闭包绑定本 pipe 的收集器；
    装不上（属性缺失 / 不可调用 / setattr 失败）返回 False，由调用方记进 ``missing_hooks``。

    ``eval_result=False`` 用于返回值**不是** mx 数组的 hook（``ImageUtil.to_image`` 返回
    ``GeneratedImage``）：对它 ``mx.eval`` 会直接抛错；其输入已在 VAE decode hook 里 eval 过。
    """
    key = (cls, name)
    orig = _HOOK_ORIGINALS.get(key)
    if orig is None:
        try:
            orig = getattr(cls, name)
        except AttributeError:
            return False
        if not callable(orig):
            return False
        _HOOK_ORIGINALS[key] = orig

    def wrapper(*args, **kwargs):
        # text_encode 命中 prompt_cache 时 mflux 直接 return 缓存值、不重新编码 → elapsed≈0。
        # 调用前先探测缓存键，命中则标记，让上层把 text_encode_s 置 null 而非伪装成 0.00。
        cache_hit = None
        if kind == "text_encode":
            try:
                cache_hit = _probe_prompt_cache_hit(args, kwargs)
            except Exception:  # noqa: BLE001
                cache_hit = None
        t0 = time.monotonic()
        result = orig(*args, **kwargs)
        if eval_result and eval_fn is not None:
            _eval_result(eval_fn, result)
        elapsed = time.monotonic() - t0
        if kind == "text_encode":
            collector.text_encode_s = elapsed
            collector.prompt_cache_hit = cache_hit
        elif kind == "vae_decode":
            collector.vae_decode_s = elapsed
        elif kind == "postprocess":
            collector.postprocess_s = elapsed
        return result

    try:
        setattr(cls, name, staticmethod(wrapper))
    except Exception:  # noqa: BLE001
        return False
    return True


def _resolve_mflux_api(mflux):
    """解析 mflux 0.24.0 的 Qwen-Image 入口与 hook 目标（缺项直接抛 ImportError）。"""
    import mlx.core as mx  # noqa: WPS433
    from mflux.models.common.config import ModelConfig  # noqa: WPS433
    from mflux.models.common.vae.vae_util import VAEUtil  # noqa: WPS433
    from mflux.models.qwen.model.qwen_text_encoder.qwen_prompt_encoder import (  # noqa: WPS433
        QwenPromptEncoder,
    )
    from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage  # noqa: WPS433
    from mflux.utils.image_util import ImageUtil  # noqa: WPS433
    return {
        "QwenImage": QwenImage,
        "ModelConfig": ModelConfig,
        "ImageUtil": ImageUtil,
        "QwenPromptEncoder": QwenPromptEncoder,
        "VAEUtil": VAEUtil,
        "mx": mx,
    }


class MfluxPipe:
    """mflux Qwen-Image 生成封装（进程内，无服务端口）。

    ``load()`` 建模型 + 装 hook + 注册计时回调（**不注册 MemorySaver**：它会在首图前删掉文本
    编码器，多 prompt 的 harness 第 2 条就崩）；``generate()`` 出图并把分段写进 ``last_metrics``。
    """

    def __init__(self, mflux, quantize, width, height, steps, model_path=None,
                 guidance=4.0, scheduler="linear", negative_prompt=" "):
        self._mflux = mflux
        self.quantize = quantize
        self.width = width
        self.height = height
        self.steps = steps
        self.model_path = model_path
        self.guidance = guidance
        self.scheduler = scheduler
        self.negative_prompt = negative_prompt
        self._model = None
        self._api = None
        self.collector = TimingCollector()
        self.last_metrics = {}
        self.bits = None
        self.missing_hooks = []
        self.timing_source = "none"

    def load(self) -> float:
        t0 = time.monotonic()
        api = _resolve_mflux_api(self._mflux)
        self._api = api
        # 关 EXIF/元数据：PNG 字节只由像素决定，跨档 sha256 才可比
        api["ImageUtil"].embed_metadata_enabled = False
        model = api["QwenImage"](
            quantize=self.quantize,
            model_path=self.model_path,
            model_config=api["ModelConfig"].qwen_image(),
        )
        self._model = model
        self.bits = getattr(model, "bits", None)

        missing = []
        eval_fn = getattr(api["mx"], "eval", None)
        for kind, cls, attr in (
            ("text_encode", api["QwenPromptEncoder"], "encode_prompt"),
            ("vae_decode", api["VAEUtil"], "decode"),
            ("postprocess", api["ImageUtil"], "to_image"),
        ):
            if not _install_hook(cls, attr, kind, self.collector, eval_fn,
                                 eval_result=(kind != "postprocess")):
                missing.append(kind)
        try:
            model.callbacks.register(
                TimingCallback(self.collector, api["mx"].eval, time.monotonic))
        except Exception:  # noqa: BLE001
            missing.append("callbacks")
        self.missing_hooks = missing
        self.timing_source = ("mflux_callbacks" if not missing
                              else "partial:" + ",".join(missing))
        return time.monotonic() - t0

    def generate(self, prompt: str, seed: int):
        mx = self._api["mx"]
        self.collector.reset()
        try:
            mx.reset_peak_memory()
        except Exception:  # noqa: BLE001
            pass
        image = self._model.generate_image(
            seed=int(seed),
            prompt=str(prompt),
            num_inference_steps=self.steps,
            height=self.height,
            width=self.width,
            guidance=self.guidance,
            scheduler=self.scheduler,
            negative_prompt=self.negative_prompt,
        )
        peak = active = None
        try:
            peak = mx.get_peak_memory()
            active = mx.get_active_memory()
        except Exception:  # noqa: BLE001
            pass
        c = self.collector
        metrics = _denoise_metrics(c.loop_start, c.step_ts, c.loop_end, self.steps)
        metrics.update({
            "prompt_cache_hit": c.prompt_cache_hit,
            "text_encode_s": None if c.text_encode_s is None else round(c.text_encode_s, 6),
            "vae_decode_s": None if c.vae_decode_s is None else round(c.vae_decode_s, 6),
            "postprocess_s": None if c.postprocess_s is None else round(c.postprocess_s, 6),
            "mlx_peak_memory_gb": None if peak is None else round(peak / _BYTES_PER_GIB, 3),
            "mlx_active_memory_gb": None if active is None else round(active / _BYTES_PER_GIB, 3),
            "timing_source": self.timing_source,
            "missing_hooks": list(self.missing_hooks),
        })
        self.last_metrics = metrics
        return image

    def cleanup(self, mode: str = "gc-cache"):
        """每张图结束后的清理策略。

        ``gc-cache``（默认，现口径）= ``gc.collect()`` + ``mx.clear_cache()``；
        ``gc`` = 只 ``gc.collect()``；``none`` = 什么都不做。
        2026-12-21 冒烟显示：每张后清 MLX 缓存会让下一张首步多出 20–27 s（excess 档均值 22.9 s），
        该开关用于 A/B 验证这个假设。
        """
        if mode == "none":
            return
        gc.collect()
        if mode == "gc-cache":
            mx = self._api["mx"] if self._api else None
            if mx is not None:
                try:
                    mx.clear_cache()
                except Exception:  # noqa: BLE001
                    pass


# ---------------------------------------------------------------------------
# 逐条记录
# ---------------------------------------------------------------------------

def _dump(rec) -> str:
    return json.dumps(rec, ensure_ascii=False, sort_keys=True)


def _write_record(path: str, rec) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(_dump(rec) + "\n")


def _append_jsonl(path: str, rec) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(_dump(rec) + "\n")
        f.flush()


def _write_json(path: str, payload) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def run_one(pipe, item, out_dir: str, width: int, height: int, steps: int, spec=None) -> dict:
    """跑一条 prompt，返回逐条记录（失败显式写 ``error``，不静默丢弃）。"""
    spec = spec or {}
    prompt_id = item["prompt_id"]
    img_path = os.path.join(out_dir, f"{prompt_id}.png")
    rec = {
        "task": "t2i",
        "prompt_id": prompt_id,
        "benchmark": item.get("benchmark"),
        "category": item.get("category"),
        "prompt_text": item.get("prompt"),
        "seed": item.get("seed"),
        "is_warmup": bool(spec.get("is_warmup", False)),
        "index_in_tier": spec.get("index_in_tier"),
        "model_path": spec.get("model_path"),
        "model_repo": spec.get("model_repo"),
        "model_revision": spec.get("model_revision"),
        "quantization": spec.get("quantization"),
        "quantization_bits": getattr(pipe, "bits", None),
        "text_encoder_precision": spec.get("text_encoder_precision"),
        "runtime": "mflux",
        "runtime_version": spec.get("runtime_version"),
        "mlx_version": spec.get("mlx_version"),
        "machine": spec.get("machine"),
        "macos_version": spec.get("macos_version"),
        "resolution": f"{width}x{height}",
        "width": width,
        "height": height,
        "steps": steps,
        "guidance": spec.get("guidance"),
        "scheduler": spec.get("scheduler"),
        "negative_prompt": spec.get("negative_prompt"),
        "batch_size": spec.get("batch_size", 1),
        "image_cleanup": spec.get("image_cleanup", "gc-cache"),
        "model_load_s": spec.get("model_load_s"),
        "prompt_cache_hit": None,
        "text_encode_s": None,
        "first_step_s": None,
        "denoise_step_s": None,
        "denoise_step_s_list": None,
        "denoise_step_p50_s": None,
        "denoise_step_p95_s": None,
        "denoise_total_s": None,
        "excess_s": None,
        "vae_decode_s": None,
        "postprocess_s": None,
        "generate_s": None,
        "save_s": None,
        "end_to_end_s": None,
        "first_step_ratio": None,
        "is_warm": None,
        "timing_source": None,
        "missing_hooks": None,
        "mlx_peak_memory_gb": None,
        "mlx_active_memory_gb": None,
        "peak_rss_gb": None,
        "started_at_epoch": None,
        "ended_at_epoch": None,
        "output_path": None,
        "output_sha256": None,
        "pixel_sha256": None,
        "error": None,
        "retry_count": 0,
    }
    try:
        rec["started_at_epoch"] = round(time.time(), 3)
        t_e2e = time.monotonic()
        t0 = time.monotonic()
        image = pipe.generate(str(item["prompt"]), int(item["seed"]))
        rec["generate_s"] = round(time.monotonic() - t0, 3)
        t1 = time.monotonic()
        image.save(path=img_path, overwrite=True)
        rec["save_s"] = round(time.monotonic() - t1, 3)
        rec["end_to_end_s"] = round(time.monotonic() - t_e2e, 3)
        rec["ended_at_epoch"] = round(time.time(), 3)
        rec["output_path"] = img_path
        rec["output_sha256"] = _sha256_file(img_path)
        rec["pixel_sha256"] = _pixel_sha256(image)
        # 常驻服务模式：像素指纹 / 峰值 RSS 在服务端进程测（客户端算不了 / 测的不是模型进程）
        if getattr(pipe, "last_pixel_sha256", None):
            rec["pixel_sha256"] = pipe.last_pixel_sha256
        if getattr(pipe, "last_peak_rss_gb", None) is not None:
            rec["peak_rss_gb"] = pipe.last_peak_rss_gb
        if getattr(pipe, "server_url", None):
            rec["runtime"] = "mflux-resident"
            rec["server_url"] = pipe.server_url

        metrics = dict(getattr(pipe, "last_metrics", None) or {})
        for key in ("text_encode_s", "first_step_s", "denoise_step_s", "denoise_step_s_list",
                    "denoise_step_p50_s", "denoise_step_p95_s", "denoise_total_s", "excess_s",
                    "vae_decode_s", "postprocess_s", "mlx_peak_memory_gb",
                    "mlx_active_memory_gb", "prompt_cache_hit"):
            if key in metrics:
                rec[key] = metrics[key]
        # 命中 prompt_cache → 这次编码没有真正执行，text_encode_s 不可用，标 null 不补 0。
        # 假 pipe（无 cache 探测能力）返回 None 时不处理，保持原值。
        if rec.get("prompt_cache_hit") is True:
            rec["text_encode_s"] = None
        rec["timing_source"] = metrics.get("timing_source", getattr(pipe, "timing_source", None))
        rec["missing_hooks"] = metrics.get(
            "missing_hooks", list(getattr(pipe, "missing_hooks", []) or []))
        ratio = _first_step_ratio(rec["first_step_s"], rec["denoise_step_p50_s"])
        rec["first_step_ratio"] = ratio
        threshold = spec.get("warm_first_step_ratio")
        rec["is_warm"] = (None if ratio is None or threshold is None
                          else bool(ratio <= float(threshold)))
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)
        for key in ("end_to_end_s", "generate_s", "save_s", "output_path", "output_sha256",
                    "pixel_sha256"):
            rec[key] = None
        rec["ended_at_epoch"] = round(time.time(), 3)
    finally:
        cleanup = getattr(pipe, "cleanup", None)
        if callable(cleanup):
            try:
                cleanup(rec["image_cleanup"])
            except Exception:  # noqa: BLE001
                pass
        rec["peak_rss_gb"] = _peak_rss_gb()
    return rec



# ---------------------------------------------------------------------------
# 常驻服务模式（方案 A：tools/mflux_server.py 常驻 + 本脚本瘦客户端）
# ---------------------------------------------------------------------------

_SERVER_TIMEOUT_S = 3600.0  # 单张同步生成上限（80% 带宽档单张 <10min，留足余量）


def _server_http(url: str, payload=None, timeout: float = 30.0):
    """最小 HTTP/JSON 客户端（标准库，无第三方依赖）。非 2xx 抛 ServerHttpError。"""
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = None
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            pass
        raise ServerHttpError(e.code, (body or {}).get("error") or str(e),
                              interrupted=bool((body or {}).get("interrupted"))) from e


class ServerHttpError(RuntimeError):
    def __init__(self, status, message, interrupted=False):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.interrupted = interrupted


class _ServerImage:
    """服务端回传的 PNG 字节包装：接口对齐 mflux GeneratedImage（save / .image.tobytes）。"""

    def __init__(self, png_bytes: bytes, pixel_sha256):
        self._png = png_bytes
        self._pixel_sha256 = pixel_sha256
        self.image = self  # _pixel_sha256() 走 .image.tobytes()

    def save(self, path, overwrite=False):
        mode = "wb" if overwrite else "xb"
        with open(path, mode) as f:
            f.write(self._png)

    def tobytes(self):
        # 像素指纹在服务端算（客户端无 PIL 依赖）；这里返回哨兵让上层用服务端值覆盖
        return None


def check_server_fingerprint(health: dict, args) -> list:
    """客户端参数 vs 服务端指纹逐项比对，返回不一致项列表（空 = 通过）。

    比对字段：model_path / quant / resolution / steps / guidance / scheduler /
    negative_prompt。防止「连到别的模型 / 别的服务」污染整轮数据。
    """
    params = (health or {}).get("params") or {}
    w, h = _parse_resolution(args.resolution)
    expect = {
        "model_path": args.model_path,
        "quant": args.quant,
        "resolution": f"{w}x{h}",
        "steps": int(args.steps),
        "guidance": float(args.guidance),
        "scheduler": args.scheduler,
        "negative_prompt": args.negative_prompt,
    }
    mismatches = []
    for key, want in expect.items():
        got = params.get(key)
        if key == "guidance":
            ok = _finite(got) and abs(float(got) - want) < 1e-9
        elif key == "negative_prompt":
            ok = got == want
        else:
            ok = got == want
        if not ok:
            mismatches.append(f"{key}: client={want!r} server={got!r}")
    return mismatches


class ServerPipe:
    """瘦客户端 pipe：接口对齐 MfluxPipe（generate/last_metrics/cleanup/bits...）。

    * ``load()`` 不加载权重：GET /health 校验指纹，返回服务端历史 load_s（记录用）；
    * ``generate()`` POST /generate，PNG 落内存、分段计时取服务端 hooks（语义同进程内）；
    * ``cleanup()`` 不在客户端做任何事（gc / mx.clear_cache 由服务端按 image_cleanup 执行）；
    * ``reset_prompt_cache()`` POST /reset_cache：常驻后缓存跨档存活，每档开始必须清。
    """

    def __init__(self, server_url, args):
        self.server_url = server_url.rstrip("/")
        self._args = args
        self.bits = None
        self.missing_hooks = []
        self.timing_source = "none"
        self.last_metrics = {}
        self.health = None
        self.server_load_s = None
        self.last_pixel_sha256 = None
        self.last_peak_rss_gb = None
        self.reset_cache_result = None

    def load(self) -> float:
        self.health = _server_http(self.server_url + "/health", timeout=15.0)
        if not self.health.get("ok"):
            raise RuntimeError(f"server 未就绪: {self.health.get('error')}")
        mismatches = check_server_fingerprint(self.health, self._args)
        if mismatches:
            raise RuntimeError("server 参数指纹不一致（拒绝开跑）: " + "; ".join(mismatches))
        self.bits = self.health.get("quantization_bits")
        self.missing_hooks = list(self.health.get("missing_hooks") or [])
        self.timing_source = self.health.get("timing_source") or "none"
        self.server_load_s = self.health.get("model_load_s")
        return 0.0  # 客户端不加载权重；服务端历史 load_s 记在 run_summary.server 里

    def reset_prompt_cache(self):
        self.reset_cache_result = _server_http(
            self.server_url + "/reset_cache", payload={}, timeout=30.0)
        return self.reset_cache_result

    def generate(self, prompt: str, seed: int):
        resp = _server_http(self.server_url + "/generate", payload={
            "prompt": str(prompt), "seed": int(seed),
            "image_cleanup": self._args.image_cleanup,
        }, timeout=_SERVER_TIMEOUT_S)
        png = base64.b64decode(resp.get("png_b64") or "")
        self.last_metrics = dict(resp.get("metrics") or {})
        self.last_pixel_sha256 = resp.get("pixel_sha256")
        self.last_peak_rss_gb = resp.get("peak_rss_gb")
        return _ServerImage(png, self.last_pixel_sha256)

    def cleanup(self, mode: str = "gc-cache"):
        # 清理在服务端 generate finally 里做；客户端无事可做（保留接口兼容 run_one）
        return


_WARMUP_PROMPT_POOL = (_DEFAULT_WARMUP_PROMPT, _DEFAULT_WARMUP_PROMPT_2)


def _resolve_warmup_prompts(args) -> list:
    """返回长度 >= n_warmup 的预热 prompt 列表（逐张互不相同）。

    优先用 ``--warmup-prompts``（逗号分隔）；否则第 1 张取 ``--warmup-prompt``，
    第 2 张起从内置备用池补。池子不够时用「内置 prompt + 序号」兜底，保证互不相同
    （序号后缀足以让 prompt_cache 键不同），并在 stderr 提示。
    """
    n = max(0, int(args.warmup))
    if args.warmup_prompts:
        got = [x.strip() for x in str(args.warmup_prompts).split(",") if x.strip()]
    else:
        got = [args.warmup_prompt]
    out = list(got)
    i = 0
    while len(out) < n:
        cand = _WARMUP_PROMPT_POOL[i % len(_WARMUP_PROMPT_POOL)]
        if i >= len(_WARMUP_PROMPT_POOL) or cand in out:
            cand = f"{_DEFAULT_WARMUP_PROMPT} (variant {len(out) + 1})"
        out.append(cand)
        i += 1
    if len(out) > n:
        print(f"[bench_t2i] WARN: 提供了 {len(out)} 条预热 prompt 但 --warmup={n}，"
              f"只用前 {n} 条", file=sys.stderr)
        out = out[:n]
    return out


def _summary_base(args, width: int, height: int) -> dict:
    return {
        "task": "t2i",
        "model_path": args.model_path,
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "quantization": args.quant,
        "quantization_bits": None,
        "resolution": f"{width}x{height}",
        "steps": int(args.steps),
        "guidance": float(args.guidance),
        "scheduler": args.scheduler,
        "negative_prompt": args.negative_prompt,
        "batch_size": int(args.batch_size),
        "image_cleanup": args.image_cleanup,
        "warmup_runs": 0,
        "warmup_prompt": args.warmup_prompt,
        "warmup_prompts": _resolve_warmup_prompts(args),
        "warmup_seed": int(args.warmup_seed),
        "model_load_s": None,
        "model_load_started_at_epoch": None,
        "model_load_ended_at_epoch": None,
        "warmup_end_to_end_s": None,
        "warmup_error": None,
        "scored_e2e_median_s": None,
        "first_image_ratio": None,
        "warm_first_step_ratio": float(args.warm_first_step_ratio),
        "image_cleanup": args.image_cleanup,
        "warm_first_image_ratio": float(args.warm_first_image_ratio),
        "tier_is_warm": None,
        "n_scored": 0,
        "n_ok": 0,
        "timing_source": None,
        "missing_hooks": None,
        "error": None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="mflux 生图 harness（Qwen-Image 20B）")
    p.add_argument("--manifest", required=True)
    p.add_argument("--model-path", default=None,
                   help="Qwen-Image 权重目录（必填；禁止回退 mflux qwen-image 别名 = Qwen-Image-2512）")
    p.add_argument("--model-repo", default=None, help="权重来源 repo（记录用，如 Qwen/Qwen-Image）")
    p.add_argument("--model-revision", default=None, help="权重 revision（记录用）")
    p.add_argument("--quant", default="8bit", help="4bit / 8bit / none（none = 不量化，bf16 直跑）")
    p.add_argument("--resolution", default="1024x1024")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--scheduler", default="linear")
    p.add_argument("--negative-prompt", default=" ")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1, help="预热图张数（0 = 关闭；预热图不计入统计）")
    p.add_argument("--warmup-prompt", default=_DEFAULT_WARMUP_PROMPT)
    p.add_argument("--warmup-prompts", default=None,
                   help="多张预热图各自的 prompt，逗号分隔（逐张轮换，避免 prompt_cache 命中）。"
                        "数量须 >= --warmup；不传则第 1 张用 --warmup-prompt、第 2 张起用内置备用 prompt")
    p.add_argument("--warmup-seed", type=int, default=1000)
    p.add_argument("--warm-first-step-ratio", type=float, default=1.5)
    p.add_argument("--warm-first-image-ratio", type=float, default=1.5)
    p.add_argument("--image-cleanup", default="gc-cache", choices=["gc-cache", "gc", "none"],
                   help="每张后的清理：gc-cache=gc+mx.clear_cache()（默认）；gc=只 gc；none=不清理")
    p.add_argument("--out", required=True)
    p.add_argument("--live-counters-file", default=None)
    p.add_argument("--server-url", default=None,
                   help="常驻 mflux 服务地址（http://127.0.0.1:18092）。指定后本进程不加载权重，"
                        "生成走 HTTP；参数指纹与服务端不一致直接拒绝开跑")
    p.add_argument("--reset-prompt-cache", default="auto", choices=["auto", "always", "never"],
                   help="档前清服务端 prompt_cache：auto/always=常驻模式每档开始清一次"
                        "（缓存键不含 seed、跨档存活，不清则第 2 档起 text_encode_s≈0）；"
                        "never=不清（仅调试）。进程内模式无此问题，忽略")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    items = load_manifest(args.manifest)
    width, height = _parse_resolution(args.resolution)
    os.makedirs(args.out, exist_ok=True)

    if args.dry_run:
        print(f"[bench_t2i] dry-run manifest={args.manifest} n={len(items)} "
              f"model_path={args.model_path or '<未指定>'} quant={args.quant} "
              f"res={width}x{height} steps={args.steps} guidance={args.guidance} "
              f"scheduler={args.scheduler} neg={args.negative_prompt!r} "
              f"batch={args.batch_size} warmup={args.warmup}")
        for it in items:
            print(f"  {it['prompt_id']} [{it.get('benchmark')}/{it.get('category')}] seed={it.get('seed')}")
        return 0

    # ---- 预热 prompt 解析（多张必须互不相同，否则第 2 张起命中 prompt_cache）----
    warmup_prompts = _resolve_warmup_prompts(args)

    # ---- 口径守卫：fail fast，不加载任何权重 --------------------------------
    if not args.model_path:
        print("[bench_t2i] 必须显式传 --model-path：mflux 的 qwen-image 别名默认指向 "
              "Qwen/Qwen-Image-2512，不回退别名", file=sys.stderr)
        return 1
    if args.quant not in _QUANT_MAP:
        print(f"[bench_t2i] 未知 --quant={args.quant}（可选 {sorted(_QUANT_MAP)}）", file=sys.stderr)
        return 1
    if int(args.batch_size) != 1:
        print(f"[bench_t2i] 生图口径固定 batch=1（收到 --batch-size={args.batch_size}）", file=sys.stderr)
        return 1
    if width % 16 or height % 16:
        print(f"[bench_t2i] 分辨率必须是 16 的倍数（收到 {width}x{height}）：mflux 会静默向下取整，"
              "口径会漂", file=sys.stderr)
        return 1

    # 多张预热图 prompt 必须互不相同：mflux prompt_cache 键 = f"{prompt}|NEG|{negative}"
    # （seed 不参与），重复 prompt 会让第 2 张起直接命中缓存、text_encode_s 变成 0.00。
    n_warm_guard = max(0, int(args.warmup)) if items else 0
    if len(set(warmup_prompts[:n_warm_guard])) != n_warm_guard:
        print(f"[bench_t2i] --warmup={n_warm_guard} 但预热 prompt 有重复：{warmup_prompts[:n_warm_guard]!r}。"
              "重复 prompt 会命中 mflux prompt_cache（键不含 seed）→ text_encode_s 变 0.00，"
              "预热图失去意义。请传互不相同的 --warmup-prompts。", file=sys.stderr)
        return 1
    # 预热 prompt 不得与计分题重叠（方案 §5.2）：重叠会让计分题命中缓存
    scored_prompts = {str(it.get("prompt")) for it in items}
    overlap = [w for w in warmup_prompts[:n_warm_guard] if w in scored_prompts]
    if overlap:
        print(f"[bench_t2i] 预热 prompt 与计分题重叠：{overlap!r} → 计分题会命中 prompt_cache，"
              "text_encode_s 失真。预热 prompt 必须与清单题不重叠。", file=sys.stderr)
        return 1

    resident = bool(args.server_url)
    load_started = time.time()
    if resident:
        pipe = ServerPipe(args.server_url, args)
        try:
            load_s = pipe.load()
        except Exception as e:  # noqa: BLE001
            print(f"[bench_t2i] 常驻服务不可用/指纹不一致: {e}", file=sys.stderr)
            summary = _summary_base(args, width, height)
            summary["error"] = f"server_unavailable: {e}"
            summary["server"] = {"url": args.server_url, "health": pipe.health}
            _write_json(os.path.join(args.out, "run_summary.json"), summary)
            return 1
    else:
        mflux = _import_mflux()
        if mflux is None:
            print("[bench_t2i] mflux 不可用（需在 ~/mflux-bench-venv 运行）", file=sys.stderr)
            return 1
        quantize = _QUANT_MAP[args.quant]
        try:
            pipe = MfluxPipe(mflux, quantize, width, height, args.steps,
                             model_path=args.model_path, guidance=float(args.guidance),
                             scheduler=args.scheduler, negative_prompt=args.negative_prompt)
            load_s = pipe.load()
        except Exception as e:  # noqa: BLE001
            print(f"[bench_t2i] 模型加载失败: {e}", file=sys.stderr)
            summary = _summary_base(args, width, height)
            summary["error"] = f"model_load_failed: {e}"
            _write_json(os.path.join(args.out, "run_summary.json"), summary)
            return 1
    load_ended = time.time()

    # 常驻模式：档前清 prompt_cache（等价于旧口径「每档新进程天然空缓存」）
    cache_reset = None
    if resident and args.reset_prompt_cache in ("auto", "always"):
        try:
            cache_reset = pipe.reset_prompt_cache()
        except Exception as e:  # noqa: BLE001
            print(f"[bench_t2i] WARN: reset_prompt_cache 失败: {e}（继续，"
                  "prompt_cache_hit 字段仍会标注命中）", file=sys.stderr)
            cache_reset = {"error": str(e)}

    spec_base = {
        "model_path": args.model_path,
        "model_repo": args.model_repo,
        "model_revision": args.model_revision,
        "quantization": args.quant,
        "guidance": float(args.guidance),
        "scheduler": args.scheduler,
        "negative_prompt": args.negative_prompt,
        "batch_size": int(args.batch_size),
        "warm_first_step_ratio": float(args.warm_first_step_ratio),
        "image_cleanup": args.image_cleanup,
        "runtime_version": _pkg_version("mflux"),
        "mlx_version": _pkg_version("mlx"),
        "machine": platform.node() or None,
        "macos_version": platform.mac_ver()[0] or None,
        "text_encoder_precision": (_text_encoder_precision() if not resident
                                   else (pipe.health or {}).get("text_encoder_precision")),
        "model_load_s": round(load_s, 3),
        "runtime_mode": "resident" if resident else "in_process",
    }
    if resident:
        spec_base["server_url"] = args.server_url

    # ---- 预热图（不计分、不进 workload.jsonl）------------------------------
    warmup_e2e = None
    warmup_error = None
    n_warmup = max(0, int(args.warmup)) if items else 0
    if n_warmup > 0:
        wdir = os.path.join(args.out, "warmup")
        os.makedirs(wdir, exist_ok=True)
        for i in range(n_warmup):
            wid = f"warmup_{i + 1:02d}"
            witem = {"prompt_id": wid, "prompt": warmup_prompts[i],
                     "seed": int(args.warmup_seed) + i}
            wrec = run_one(pipe, witem, wdir, width, height, args.steps,
                           dict(spec_base, is_warmup=True, index_in_tier=i))
            _write_record(os.path.join(wdir, f"{wid}.json"), wrec)
            if wrec["error"] is None:
                if warmup_e2e is None:
                    warmup_e2e = wrec["end_to_end_s"]
            else:
                warmup_error = wrec["error"]
            status = "ok" if wrec["error"] is None else f"err={str(wrec['error'])[:60]}"
            print(f"[bench_t2i] {wid} e2e={wrec['end_to_end_s']}s {status}", flush=True)

    # ---- 计分图 -----------------------------------------------------------
    ok = 0
    scored = []
    for idx, it in enumerate(items):
        rec = run_one(pipe, it, args.out, width, height, args.steps,
                      dict(spec_base, is_warmup=False, index_in_tier=idx))
        scored.append(rec)
        _write_record(os.path.join(args.out, f"{rec['prompt_id']}.json"), rec)
        if args.live_counters_file:
            _append_jsonl(args.live_counters_file, rec)
        ok += 1 if rec["error"] is None else 0
        status = "ok" if rec["error"] is None else f"err={str(rec['error'])[:60]}"
        print(f"[bench_t2i] {it['prompt_id']} e2e={rec['end_to_end_s']}s {status}", flush=True)

    # ---- 档级判据 + run_summary.json --------------------------------------
    scored_e2e = [r["end_to_end_s"] for r in scored
                  if r["error"] is None and _finite(r["end_to_end_s"])]
    median_e2e = _median(scored_e2e)
    ratio = None
    if warmup_e2e is not None and median_e2e is not None and float(median_e2e) > 0:
        ratio = round(float(warmup_e2e) / float(median_e2e), 6)
    tier_is_warm = None if ratio is None else bool(ratio <= float(args.warm_first_image_ratio))

    summary = _summary_base(args, width, height)
    summary.update({
        "quantization_bits": getattr(pipe, "bits", None),
        "warmup_runs": n_warmup,
        "model_load_s": round(load_s, 3),
        "model_load_started_at_epoch": round(load_started, 3),
        "model_load_ended_at_epoch": round(load_ended, 3),
        "warmup_end_to_end_s": warmup_e2e,
        "warmup_error": warmup_error,
        "scored_e2e_median_s": median_e2e,
        "first_image_ratio": ratio,
        "tier_is_warm": tier_is_warm,
        "n_scored": len(scored),
        "n_ok": ok,
        "timing_source": getattr(pipe, "timing_source", None),
        "missing_hooks": list(getattr(pipe, "missing_hooks", []) or []),
        "runtime_mode": "resident" if resident else "in_process",
        "prompt_cache_reset": cache_reset,
    })
    if resident:
        h = pipe.health or {}
        summary["server"] = {
            "url": args.server_url,
            "pid": h.get("pid"),
            "model_load_s": h.get("model_load_s"),
            "model_load_started_at_epoch": h.get("model_load_started_at_epoch"),
            "model_load_ended_at_epoch": h.get("model_load_ended_at_epoch"),
            "started_at_epoch": h.get("started_at_epoch"),
            "runtime_version": h.get("runtime_version"),
            "mlx_version": h.get("mlx_version"),
            "machine": h.get("machine"),
            "protocol": h.get("protocol"),
        }
        # 常驻模式：客户端进程 load_s≈0，模型加载耗时以服务端为准（单列，不混入 e2e）
        summary["model_load_s_server"] = h.get("model_load_s")
    _write_json(os.path.join(args.out, "run_summary.json"), summary)

    print(f"[bench_t2i] done n={len(items)} ok={ok} first_image_ratio={ratio} "
          f"tier_is_warm={tier_is_warm}", flush=True)
    return 0 if ok == len(scored) else 1


if __name__ == "__main__":
    raise SystemExit(main())
