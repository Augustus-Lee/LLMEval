#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常驻 mflux 推理服务（方案 A：常驻 server + 瘦客户端）。

动机（docs/Qwen-Image_常驻mflux改造方案.md）：进程内 harness 每档新起进程 → 每档冷加载
26–34GB 权重 → 系统被迫压缩/换页（12-24 两轮 Δswapins 每档 3–6M 页）。本服务把「模型
生命周期」从「档位生命周期」剥出来：加载一次常驻，13 档通过 HTTP 提交单张生成请求，
对齐生视频线（ComfyUI 常驻服务）的架构。

编排：tools/stress_sweep_t2i.sh RUNTIME_MODE=resident 时负责启动/健康检查/精确 PID 关停；
      tools/bench_t2i.py --server-url 为瘦客户端（预热图/逐条记录/档级判据仍在客户端）。

协议（HTTP/JSON，仅绑定 127.0.0.1，单 worker 串行 = batch 1 口径）：
  GET  /health        → 就绪状态 + 参数指纹（quant/resolution/steps/guidance/scheduler/
                        negative_prompt/model_path）+ 版本 + load_s；客户端据此做指纹校验
  POST /generate      → {prompt, seed, prompt_id?, image_cleanup?, reset_prompt_cache?}
                        同步生成一张，返回 {metrics, png_b64, png_sha256, pixel_sha256,
                        peak_rss_gb, server_wall_s, interrupted}；busy 时 409（不排队）
  POST /reset_cache   → 清空 mflux prompt_cache（键 = prompt|NEG|negative，不含 seed、
                        跨档不失效；常驻后每档开始必须重置，否则第 2 档起 text_encode_s≈0）
  POST /interrupt     → 置中断标志：正在跑的张在下一个 in-loop 回调处抛 InterruptedError
                        尽快收尾（MLX 无法打断单步内核，粒度 = 1 步）；空闲时也置位，
                        下一次 /generate 直接拒绝，需再次 POST /interrupt 清除
  POST /shutdown      → 优雅退出（sweep 只对自己启动的服务调用；按 mflux.pid 精确管理）

口径守卫：
  * 权重必须显式 --model-path（mflux qwen-image 别名默认指向 Qwen/Qwen-Image-2512）。
  * 分辨率必须 16 的倍数；quant 只收 4bit/8bit/none。
  * 生成参数（steps/guidance/scheduler/negative_prompt）在 load 时锁定，/generate 不接受
    覆盖 —— 13 档同参由「服务指纹 + 客户端校验」保证，而不是靠每次调用传参。
  * 计时 hook / TimingCallback 与进程内 harness 完全同源（复用 bench_t2i.MfluxPipe），
    分段计时语义不变；EXIF 关闭、pixel_sha256 口径不变。
  * 缺失字段保持 null，不补 0、不估算。
  * **MLX 线程亲和**：mlx 的默认 Stream 是 thread-local（模型在哪个线程建，eval 就必须
    在哪个线程）。HTTP  handler 线程 ≠ 加载线程，直接 generate 会抛
    「There is no Stream(cpu, 0) in current thread」。因此 load 与全部生成都固定在
    同一个专用 worker 线程执行（HTTP 线程只投递任务 + 等结果），单 worker 串行口径不变。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import queue
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.bench_t2i import (  # noqa: E402
    MfluxPipe,
    _QUANT_MAP,
    _import_mflux,
    _parse_resolution,
    _peak_rss_gb,
    _pixel_sha256,
    _pkg_version,
    _text_encoder_precision,
)

SERVER_PROTOCOL = 1
_MAX_BODY_BYTES = 1 << 20  # 请求体上限 1MiB（prompt 再长也远小于此）


class ServerInterrupted(InterruptedError):
    """看门狗 POST /interrupt 后在 in-loop 回调处抛出，尽快结束当前张。"""


class ResidentService:
    """模型 + 状态容器。pipe 可注入（测试用假 pipe），真实运行时为 MfluxPipe。"""

    def __init__(self, args, pipe=None, mflux_module=None):
        self.args = args
        self.width, self.height = _parse_resolution(args.resolution)
        self._lock = threading.Lock()   # 单 worker：busy 时直接 409，不排队
        self._busy = False
        self.interrupted = False
        self.n_generated = 0
        self.n_failed = 0
        self.n_interrupted = 0
        self.started_at_epoch = round(time.time(), 3)
        self.load_s = None
        self.load_started_at_epoch = None
        self.load_ended_at_epoch = None
        self.error = None
        self._pipe = pipe
        self._mflux = mflux_module
        self._orig_call_in_loop = None
        # MLX 线程亲和：所有模型操作（load/generate/reset_cache）都投递到该 worker 线程
        self._jobs = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop,
                                        name="mflux-mlx-worker", daemon=True)
        self._worker.start()

    def _worker_loop(self):
        while True:
            fn, done, box = self._jobs.get()
            try:
                box["result"] = fn()
            except BaseException as e:  # noqa: BLE001
                box["error"] = e
            finally:
                done.set()

    def _run_on_worker(self, fn, timeout=None):
        done = threading.Event()
        box = {}
        self._jobs.put((fn, done, box))
        if not done.wait(timeout):
            raise TimeoutError("mlx worker 任务超时")
        if "error" in box:
            raise box["error"]
        return box.get("result")

    # ---- 生命周期 --------------------------------------------------------

    def load(self) -> float:
        def _do():
            if self._pipe is None:
                mflux = self._mflux if self._mflux is not None else _import_mflux()
                if mflux is None:
                    raise RuntimeError("mflux 不可用（需在 ~/mflux-bench-venv 运行）")
                self._pipe = MfluxPipe(
                    mflux, _QUANT_MAP[self.args.quant], self.width, self.height,
                    int(self.args.steps), model_path=self.args.model_path,
                    guidance=float(self.args.guidance), scheduler=self.args.scheduler,
                    negative_prompt=self.args.negative_prompt)
            self.load_started_at_epoch = round(time.time(), 3)
            self.load_s = round(float(self._pipe.load()), 3)
            self.load_ended_at_epoch = round(time.time(), 3)
            self._install_interrupt_hook()
            return self.load_s
        return self._run_on_worker(_do)

    def _install_interrupt_hook(self):
        """在 TimingCallback.call_in_loop 外包一层中断检查（保留原计时语义）。

        不改 bench_t2i 的回调本体：只在实例上包一层，先走原回调（mx.eval + 时间戳），
        再检查中断标志。中断粒度 = 1 个去噪步（单步 MLX 内核不可打断）。
        """
        model = getattr(self._pipe, "_model", None)
        registry = getattr(model, "callbacks", None)
        cbs = getattr(registry, "callbacks", None)
        if cbs is None:
            cbs = getattr(registry, "_callbacks", None)
        if not isinstance(cbs, (list, tuple)):
            return
        for cb in cbs:
            orig = getattr(cb, "call_in_loop", None)
            if orig is None or getattr(cb, "_resident_wrapped", False):
                continue

            def wrapped(*a, _orig=orig, **kw):
                _orig(*a, **kw)
                if self.interrupted:
                    raise ServerInterrupted("interrupted by /interrupt")

            try:
                cb.call_in_loop = wrapped
                cb._resident_wrapped = True
            except Exception:  # noqa: BLE001
                pass

    # ---- 指纹 / 健康 ------------------------------------------------------

    def fingerprint(self) -> dict:
        return {
            "model_path": self.args.model_path,
            "quant": self.args.quant,
            "resolution": f"{self.width}x{self.height}",
            "steps": int(self.args.steps),
            "guidance": float(self.args.guidance),
            "scheduler": self.args.scheduler,
            "negative_prompt": self.args.negative_prompt,
        }

    def health(self) -> dict:
        pipe = self._pipe
        return {
            "ok": self.error is None and pipe is not None,
            "protocol": SERVER_PROTOCOL,
            "pid": os.getpid(),
            "busy": self._busy,
            "interrupted": self.interrupted,
            "params": self.fingerprint(),
            "quantization_bits": getattr(pipe, "bits", None),
            "text_encoder_precision": _text_encoder_precision(),
            "runtime": "mflux-resident",
            "runtime_version": _pkg_version("mflux"),
            "mlx_version": _pkg_version("mlx"),
            "machine": platform.node() or None,
            "macos_version": platform.mac_ver()[0] or None,
            "model_load_s": self.load_s,
            "model_load_started_at_epoch": self.load_started_at_epoch,
            "model_load_ended_at_epoch": self.load_ended_at_epoch,
            "started_at_epoch": self.started_at_epoch,
            "n_generated": self.n_generated,
            "n_failed": self.n_failed,
            "n_interrupted": self.n_interrupted,
            "timing_source": getattr(pipe, "timing_source", None),
            "missing_hooks": list(getattr(pipe, "missing_hooks", []) or []),
            "error": self.error,
        }

    # ---- prompt_cache ----------------------------------------------------

    def _cache_mounts(self):
        model = getattr(self._pipe, "_model", None)
        mounts = []
        for holder in (model, getattr(model, "prompt_encoder", None),
                       getattr(model, "text_encoder", None)):
            if holder is None:
                continue
            for attr in ("prompt_cache", "_prompt_cache"):
                cache = getattr(holder, attr, None)
                if isinstance(cache, dict):
                    mounts.append((f"{type(holder).__name__}.{attr}", cache))
        return mounts

    def reset_prompt_cache(self) -> dict:
        """清空 mflux prompt_cache（best-effort，多个可能挂载点都清）。

        缓存键 = f"{prompt}|NEG|{negative}"（seed 不参与、跨档不失效）。常驻后若不清，
        第 2 档起计分题全部命中缓存 → text_encode_s≈0，主判据失真。
        返回各挂载点清理条数；找不到挂载点返回 cleared=null（客户端据此标注）。
        """
        def _do():
            cleared = {}
            for name, cache in self._cache_mounts():
                cleared[name] = len(cache)
                cache.clear()
            return {"cleared": cleared or None,
                    "total": sum(cleared.values()) if cleared else None}
        return self._run_on_worker(_do, timeout=60.0)

    # ---- 生成 --------------------------------------------------------------

    def generate(self, req: dict) -> dict:
        if self._pipe is None:
            raise RuntimeError("model not loaded")
        prompt = req.get("prompt")
        seed = req.get("seed")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt 必须为非空字符串")
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            raise ValueError("seed 必须为整数")
        cleanup = req.get("image_cleanup", "gc-cache")
        if cleanup not in ("gc-cache", "gc", "none"):
            raise ValueError(f"未知 image_cleanup={cleanup!r}")
        if not self._lock.acquire(blocking=False):
            raise BusyError("server busy（单 worker 串行，batch=1 口径不排队）")
        self._busy = True

        def _do():
            # 本函数整体在 mlx worker 线程执行（与 load 同线程 → Stream 亲和成立）
            tmp_path = None
            try:
                if self.interrupted:
                    raise ServerInterrupted("interrupt flag set（POST /interrupt 清除后重试）")
                if req.get("reset_prompt_cache"):
                    self._reset_cache_unlocked()
                t0 = time.monotonic()
                image = self._pipe.generate(prompt, seed)
                metrics = dict(getattr(self._pipe, "last_metrics", None) or {})
                pixel_sha = _pixel_sha256(image)
                # PNG 字节走临时文件中转：与进程内 harness 相同的 save 路径（EXIF 已关）
                fd, tmp_path = tempfile.mkstemp(suffix=".png", prefix="mflux_resident_")
                os.close(fd)
                image.save(path=tmp_path, overwrite=True)
                with open(tmp_path, "rb") as f:
                    png_bytes = f.read()
                wall = round(time.monotonic() - t0, 3)
                self.n_generated += 1
                return {
                    "metrics": metrics,
                    "png_b64": base64.b64encode(png_bytes).decode("ascii"),
                    "png_sha256": hashlib.sha256(png_bytes).hexdigest(),
                    "pixel_sha256": pixel_sha,
                    "peak_rss_gb": _peak_rss_gb(),
                    "server_wall_s": wall,
                    "interrupted": False,
                }
            except ServerInterrupted:
                self.n_interrupted += 1
                raise
            except Exception:
                self.n_failed += 1
                raise
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                cleanup_fn = getattr(self._pipe, "cleanup", None)
                if callable(cleanup_fn):
                    try:
                        cleanup_fn(cleanup)
                    except Exception:  # noqa: BLE001
                        pass

        try:
            return self._run_on_worker(_do)
        finally:
            self._busy = False
            self._lock.release()

    def _reset_cache_unlocked(self):
        """worker 线程内部用：直接清缓存（不再投递任务，避免自等待死锁）。"""
        for _name, cache in self._cache_mounts():
            cache.clear()


class BusyError(RuntimeError):
    pass


def make_handler(service: ResidentService, shutdown_cb=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):  # 精简访问日志
            sys.stderr.write("[mflux_server] %s %s\n" % (self.address_string(), fmt % a))

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > _MAX_BODY_BYTES:
                raise ValueError("request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise ValueError("body 必须为 JSON object")
            return data

        def do_GET(self):
            if self.path.split("?")[0] == "/health":
                self._send(200, service.health())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?")[0]
            try:
                if path == "/generate":
                    req = self._read_json()
                    try:
                        self._send(200, service.generate(req))
                    except BusyError as e:
                        self._send(409, {"error": str(e)})
                    except ServerInterrupted as e:
                        self._send(409, {"error": str(e), "interrupted": True})
                    except ValueError as e:
                        self._send(400, {"error": str(e)})
                    except Exception as e:  # noqa: BLE001
                        self._send(500, {"error": f"{type(e).__name__}: {e}"})
                elif path == "/reset_cache":
                    self._read_json()
                    self._send(200, service.reset_prompt_cache())
                elif path == "/interrupt":
                    self._read_json()
                    #  toggle：置位中断；已置位时再 POST 清除（看门狗恢复 / 误触发撤销）
                    service.interrupted = not service.interrupted
                    self._send(200, {"interrupted": service.interrupted})
                elif path == "/shutdown":
                    self._read_json()
                    self._send(200, {"shutting_down": True})
                    if shutdown_cb:
                        threading.Thread(target=shutdown_cb, daemon=True).start()
                else:
                    self._send(404, {"error": "not found"})
            except ValueError as e:
                self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="常驻 mflux 推理服务（Qwen-Image，仅 127.0.0.1）")
    p.add_argument("--model-path", required=True,
                   help="Qwen-Image 权重目录（必填；禁止回退 mflux qwen-image 别名）")
    p.add_argument("--quant", default="8bit", help="4bit / 8bit / none")
    p.add_argument("--resolution", default="1024x1024")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--scheduler", default="linear")
    p.add_argument("--negative-prompt", default=" ")
    p.add_argument("--host", default="127.0.0.1", help="只允许回环地址（口径红线）")
    p.add_argument("--port", type=int, default=18092)
    p.add_argument("--pid-file", default=None, help="写入服务 PID（sweep 按精确 PID 关停）")
    return p


def main(argv=None, pipe=None, mflux_module=None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        print(f"[mflux_server] 只允许绑定回环地址（收到 --host={args.host}）", file=sys.stderr)
        return 1
    if args.quant not in _QUANT_MAP:
        print(f"[mflux_server] 未知 --quant={args.quant}", file=sys.stderr)
        return 1
    w, h = _parse_resolution(args.resolution)
    if w % 16 or h % 16:
        print(f"[mflux_server] 分辨率必须是 16 的倍数（收到 {w}x{h}）", file=sys.stderr)
        return 1
    if not os.path.isdir(args.model_path) and pipe is None:
        print(f"[mflux_server] 权重目录不存在: {args.model_path}", file=sys.stderr)
        return 1

    service = ResidentService(args, pipe=pipe, mflux_module=mflux_module)
    try:
        service.load()
    except Exception as e:  # noqa: BLE001
        print(f"[mflux_server] 模型加载失败: {e}", file=sys.stderr)
        return 1

    box = {}
    handler = make_handler(service, shutdown_cb=lambda: box["httpd"].shutdown())
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    box["httpd"] = httpd
    return _serve(httpd, service, args)


def _serve(httpd, service, args) -> int:
    if args.pid_file:
        with open(args.pid_file, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()) + "\n")
    print(f"[mflux_server] ready host={args.host} port={args.port} pid={os.getpid()} "
          f"load_s={service.load_s} quant={args.quant} res={args.resolution} steps={args.steps}",
          flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if args.pid_file:
            try:
                os.unlink(args.pid_file)
            except OSError:
                pass
    print("[mflux_server] stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
