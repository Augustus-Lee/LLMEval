#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生视频 harness：经 ComfyUI HTTP API 驱动 Wan2.2 T2V-A14B 按固定清单逐条生成，记录端到端耗时 + 元数据。

编排：tools/stress_sweep_t2v.sh 每档起一次本脚本，单并发（batch=1）跑完固定清单后退出。

输入  --manifest JSONL           prompt_id / benchmark / category / prompt / seed
      --workflow JSON             Wan2.2 ComfyUI-GGUF workflow 模板，占位符 {prompt}/{seed}/{steps}/
                                  {width}/{height}/{frames}/{fps}/{quantity} 由本脚本按清单替换
输出  --out DIR                  每条视频 + 同名 <prompt_id>.json 元数据
      --live-counters-file JSONL 每完成一条追加一行，供 sweep 用 ``wc -l`` 计数

说明：本脚本走 HTTP ``/prompt`` 提交 + ``/history/<id>`` 轮询完成（不依赖 websocket），
     e2e 计时 = 提交到 history 出现该 prompt_id 完成；高噪/低噪/专家切换/3D VAE 分段需按
     ComfyUI workflow 节点埋点（版本相关），首版置 null。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
import uuid

_VIDEO_EXT = (".mp4", ".webm", ".gif", ".mov", ".avi")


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


def _http_json(url: str, data=None, timeout: float = 30.0):
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _submit(host: str, workflow: dict, client_id: str) -> str:
    resp = _http_json(f"{host}/prompt", {"prompt": workflow, "client_id": client_id})
    return resp["prompt_id"]


def _history(host: str, prompt_id: str) -> dict:
    return _http_json(f"{host}/history/{prompt_id}")


def _download(host: str, out_path: str, filename: str, subfolder: str, node_type: str) -> None:
    import urllib.parse
    q = urllib.parse.urlencode(
        {"filename": filename, "subfolder": subfolder, "type": node_type})
    url = f"{host}/view?{q}"
    with urllib.request.urlopen(url, timeout=120) as r, open(out_path, "wb") as f:
        f.write(r.read())


def _iter_output_files(hist: dict):
    """遍历 history 的 outputs，产出 (filename, subfolder, type)。"""
    outputs = hist.get("outputs", {})
    for _node_id, node_out in outputs.items():
        for _key, items in node_out.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, dict) and it.get("filename"):
                    yield it.get("filename"), it.get("subfolder", ""), it.get("type", "output")


class ComfyClient:
    def __init__(self, host: str, workflow_template: dict):
        self.host = host.rstrip("/")
        self.tpl = workflow_template
        self.client_id = uuid.uuid4().hex

    def ping(self) -> bool:
        try:
            _http_json(f"{self.host}/system_stats", timeout=5)
            return True
        except Exception:  # noqa: BLE001
            return False

    def generate(self, prompt: str, seed: int, params: dict, out_dir: str, prompt_id: str) -> dict:
        workflow = self._fill(prompt, seed, params)
        t0 = time.monotonic()
        comfy_id = _submit(self.host, workflow, self.client_id)

        deadline = t0 + params["timeout_s"]
        hist = None
        while time.monotonic() < deadline:
            data = _history(self.host, comfy_id)
            if comfy_id in data:
                hist = data[comfy_id]
                break
            time.sleep(params["poll_s"])
        e2e = time.monotonic() - t0
        if hist is None:
            raise TimeoutError(f"ComfyUI 未在 {params['timeout_s']}s 内完成 {prompt_id}")

        status = hist.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError("ComfyUI 执行报错: " + json.dumps(status, ensure_ascii=False)[:200])

        files = list(_iter_output_files(hist))
        if not files:
            raise RuntimeError("history 中未找到输出视频文件")
        filename, subfolder, node_type = files[0]
        out_path = os.path.join(out_dir, f"{prompt_id}{os.path.splitext(filename)[1]}")
        _download(self.host, out_path, filename, subfolder, node_type)
        return {"e2e_s": round(e2e, 3), "output_path": out_path,
                "output_sha256": _sha256_file(out_path)}

    def _fill(self, prompt: str, seed: int, params: dict) -> dict:
        """把模板转成 JSON 字符串做占位符替换（避免遍历节点结构）。"""
        raw = json.dumps(self.tpl, ensure_ascii=False)
        reps = {
            "{prompt}": prompt,
            "{seed}": str(seed),
            "{steps}": str(params["steps"]),
            "{frames}": str(params["frames"]),
            "{fps}": str(params["fps"]),
            "{width}": str(params["width"]),
            "{height}": str(params["height"]),
        }
        for k, v in reps.items():
            raw = raw.replace(k, v)
        return json.loads(raw)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="ComfyUI 生视频 harness")
    p.add_argument("--manifest", required=True)
    p.add_argument("--task", default="t2v")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--resolution", default="480p")
    p.add_argument("--frames", type=int, default=81)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    p.add_argument("--workflow", default=None, help="Wan2.2 ComfyUI-GGUF workflow JSON 模板（占位符见模块 docstring）")
    p.add_argument("--timeout", type=float, default=7200.0)
    p.add_argument("--poll-seconds", type=float, default=2.0)
    p.add_argument("--out", required=True)
    p.add_argument("--live-counters-file", default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    items = load_manifest(args.manifest)
    os.makedirs(args.out, exist_ok=True)

    # 480p -> 832x480（Wan2.2 官方 480p 口径）
    res = {"480p": (832, 480), "720p": (1280, 720)}.get(args.resolution)
    width, height = res if res else (832, 480)

    if args.dry_run:
        print(f"[bench_t2v] dry-run manifest={args.manifest} n={len(items)} "
              f"task={args.task} quant={args.quant} res={args.resolution} frames={args.frames} "
              f"fps={args.fps} steps={args.steps} comfyui={args.comfyui_url}")
        for it in items:
            print(f"  {it['prompt_id']} [{it.get('benchmark')}/{it.get('category')}] seed={it.get('seed')}")
        return 0

    if not args.workflow or not os.path.exists(args.workflow):
        print("[bench_t2v] 需提供 --workflow（Wan2.2 ComfyUI-GGUF workflow JSON 模板）",
              file=sys.stderr)
        return 1
    with open(args.workflow, "r", encoding="utf-8") as f:
        tpl = json.load(f)

    client = ComfyClient(args.comfyui_url, tpl)
    if not client.ping():
        print(f"[bench_t2v] ComfyUI 不可达: {args.comfyui_url}（先启动 ComfyUI 并加载 Wan2.2 workflow）",
              file=sys.stderr)
        return 1

    params = {"steps": args.steps, "frames": args.frames, "fps": args.fps,
              "width": width, "height": height, "timeout_s": args.timeout,
              "poll_s": args.poll_seconds}

    ok = 0
    for it in items:
        prompt_id = it["prompt_id"]
        rec = {
            "prompt_id": prompt_id, "task": args.task,
            "benchmark": it.get("benchmark"), "category": it.get("category"),
            "prompt_text": it.get("prompt"), "seed": it.get("seed"),
            "quantization": args.quant, "resolution": args.resolution,
            "num_frames": args.frames, "fps": args.fps, "steps": args.steps,
            "batch_size": 1,
            "load_s": None, "text_encode_s": None,
            "denoise_high_noise_s": None, "denoise_low_noise_s": None,
            "expert_switch_s": None, "vae_decode_s": None,
            "end_to_end_s": None, "output_path": None, "output_sha256": None,
            "error": None, "retry_count": 0,
        }
        st = None
        try:
            st = client.generate(str(it["prompt"]), int(it["seed"]), params,
                                 args.out, prompt_id)
            rec.update(st)
        except Exception as e:  # noqa: BLE001
            rec["error"] = str(e)
        rec["end_to_end_s"] = st["e2e_s"] if st else None
        ok += 1 if rec["error"] is None else 0
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        with open(os.path.join(args.out, f"{prompt_id}.json"), "w", encoding="utf-8") as f:
            f.write(line + "\n")
        if args.live_counters_file:
            with open(args.live_counters_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        status = "ok" if rec["error"] is None else f"err={rec['error'][:60]}"
        print(f"[bench_t2v] {prompt_id} e2e={rec['end_to_end_s']}s {status}", flush=True)

    print(f"[bench_t2v] done n={len(items)} ok={ok}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())