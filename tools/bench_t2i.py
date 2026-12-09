#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生图 harness：驱动 mflux（Qwen-Image 20B）按固定清单逐条生成，记录端到端耗时 + 元数据。

编排：tools/stress_sweep_t2i.sh 每档起一次本脚本，单并发（batch=1）跑完固定清单后退出。

输入  --manifest JSONL           prompt_id / benchmark / category / prompt / seed（seed 内联，同题配对）
输出  --out DIR                  每张图 + 同名 <prompt_id>.json 元数据
      --live-counters-file JSONL 每完成一条追加一行，供 sweep 用 ``wc -l`` 计数

分段计时：本脚本可靠记录 ``model_load_s`` 与 ``end_to_end_s``；text_encode / denoise 步级 / vae
细粒度分段依赖 mflux 内部 hook（版本相关），首版置 null，待在目标机核实 mflux 0.24.0 API 后补齐。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time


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


class MfluxPipe:
    """mflux 生成封装。TODO：按 mflux 0.24.0 的 Qwen-Image 实际入口修正类名/参数。

    参考 mflux 通用入口（FLUX 系）：::

        from mflux import Flux1, Config
        flux = Flux1(model_name="...", quantize=8, local_path="...")
        image = flux.generate_image(seed=..., prompt=..., config=Config(...))

    Qwen-Image 的 ``model_name`` / ``local_path`` / 是否独立类名，需在目标机实测确认后替换下方
    ``_load`` 里的占位调用；其余结构（计时/落盘/计数）不变。
    """

    def __init__(self, mflux, quantize, width, height, steps):
        self._mflux = mflux
        self.quantize = quantize
        self.width = width
        self.height = height
        self.steps = steps
        self._pipe = None
        self._config_cls = None

    def load(self) -> float:
        t0 = time.monotonic()
        try:
            flux_cls = getattr(self._mflux, "Flux1")
            self._config_cls = getattr(self._mflux, "Config")
            # TODO(核实)：model_name / local_path / quantize 按实际 Qwen-Image 权重目录填
            self._pipe = flux_cls(model_name="qwen-image", quantize=self.quantize)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"mflux 初始化失败（需核实 Qwen-Image 入口）: {e}") from e
        return time.monotonic() - t0

    def generate(self, prompt: str, seed: int):
        cfg = self._config_cls(num_inference_steps=self.steps,
                               height=self.height, width=self.width)
        return self._pipe.generate_image(seed=seed, prompt=prompt, config=cfg)


def run_one(pipe: MfluxPipe, item, out_dir: str, width: int, height: int, steps: int) -> dict:
    prompt_id = item["prompt_id"]
    img_path = os.path.join(out_dir, f"{prompt_id}.png")
    rec = {
        "prompt_id": prompt_id,
        "benchmark": item.get("benchmark"),
        "category": item.get("category"),
        "prompt_text": item.get("prompt"),
        "seed": item.get("seed"),
        "quantization": getattr(pipe, "quantize", None),
        "resolution": f"{width}x{height}",
        "steps": steps,
        "batch_size": 1,
        "model_load_s": None,
        "text_encode_s": None,
        "denoise_step_s_p50": None,
        "denoise_step_s_p95": None,
        "vae_decode_s": None,
        "end_to_end_s": None,
        "output_path": None,
        "output_sha256": None,
        "error": None,
        "retry_count": 0,
    }
    try:
        t0 = time.monotonic()
        image = pipe.generate(str(item["prompt"]), int(item["seed"]))
        image.save(img_path)
        rec["end_to_end_s"] = round(time.monotonic() - t0, 3)
        rec["output_path"] = img_path
        rec["output_sha256"] = _sha256_file(img_path)
    except Exception as e:  # noqa: BLE001
        rec["error"] = str(e)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="mflux 生图 harness")
    p.add_argument("--manifest", required=True)
    p.add_argument("--quant", default="8bit")
    p.add_argument("--resolution", default="1024x1024")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--live-counters-file", default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    items = load_manifest(args.manifest)
    width, height = _parse_resolution(args.resolution)
    os.makedirs(args.out, exist_ok=True)

    if args.dry_run:
        print(f"[bench_t2i] dry-run manifest={args.manifest} n={len(items)} "
              f"quant={args.quant} res={width}x{height} steps={args.steps} batch={args.batch_size}")
        for it in items:
            print(f"  {it['prompt_id']} [{it.get('benchmark')}/{it.get('category')}] seed={it.get('seed')}")
        return 0

    mflux = _import_mflux()
    if mflux is None:
        print("[bench_t2i] mflux 不可用（需在 ~/mflux-bench-venv 运行）", file=sys.stderr)
        return 1

    quantize = {"4bit": 4, "8bit": 8}.get(args.quant, 8)
    try:
        pipe = MfluxPipe(mflux, quantize, width, height, args.steps)
        load_s = pipe.load()
        print(f"[bench_t2i] model_load_s={load_s:.2f} quant={args.quant} res={width}x{height} "
              f"steps={args.steps}", flush=True)
    except RuntimeError as e:
        print(f"[bench_t2i] {e}", file=sys.stderr)
        return 1

    ok = 0
    for it in items:
        rec = run_one(pipe, it, args.out, width, height, args.steps)
        rec["model_load_s"] = round(load_s, 3)
        ok += 1 if rec["error"] is None else 0
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        with open(os.path.join(args.out, f"{rec['prompt_id']}.json"), "w", encoding="utf-8") as f:
            f.write(line + "\n")
        if args.live_counters_file:
            with open(args.live_counters_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        status = "ok" if rec["error"] is None else f"err={rec['error'][:60]}"
        print(f"[bench_t2i] {it['prompt_id']} e2e={rec['end_to_end_s']}s {status}", flush=True)

    print(f"[bench_t2i] done n={len(items)} ok={ok}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
