#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生视频 sweep 的环境/口径快照：写 env.json，供报告与复现引用。

只做只读采集（子进程调用系统命令 + 读 ComfyUI /system_stats），任何一项失败都记 null，
不抛异常、不补 0。所有凭据类信息不采集。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional


def _run(cmd: List[str], timeout: float = 30.0) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            return None
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def _file_facts(path: str, with_sha: bool = False) -> Dict[str, Any]:
    try:
        st = os.stat(path)
    except OSError:
        return {"path": path, "exists": False}
    d = {"path": path, "exists": True, "size_bytes": st.st_size,
         "mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(st.st_mtime))}
    if with_sha:
        d["sha256"] = _sha256_file(path)
    return d


def _comfy_stats(url: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"reachable": False, "error": str(e)[:200]}
    sysinfo = data.get("system") or {}
    return {
        "reachable": True,
        "comfyui_version": sysinfo.get("comfyui_version"),
        "python_version": sysinfo.get("python_version"),
        "os": sysinfo.get("os"),
        "embedded_python": sysinfo.get("embedded_python"),
        "devices": [{"name": d.get("name"), "type": d.get("type"), "index": d.get("index")}
                    for d in (data.get("devices") or []) if isinstance(d, dict)],
    }


def _gpu_cores() -> Optional[str]:
    txt = _run(["system_profiler", "SPDisplaysDataType"], timeout=60)
    if not txt:
        return None
    for line in txt.splitlines():
        if "Total Number of Cores" in line:
            return line.split(":", 1)[-1].strip()
    return None


def _weights(root: str, with_sha: bool) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(root):
        return out
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            if fn.lower().endswith((".gguf", ".safetensors", ".pt", ".pth", ".bin")):
                out.append(_file_facts(os.path.join(dirpath, fn), with_sha))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生视频 sweep 环境快照")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=None, help="项目根目录（默认取本脚本上级目录）")
    ap.add_argument("--workflow", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    ap.add_argument("--models-root", default=None)
    ap.add_argument("--powermetrics-file", default=None)
    ap.add_argument("--calibration-file", default=None,
                    help="带宽校准曲线（机器级共享只读资产），记录路径+sha256")
    ap.add_argument("--hash-weights", action="store_true", help="对权重文件算 sha256（慢，10GB 级）")
    ap.add_argument("--params-json", default=None, help="sweep 口径参数 JSON 字符串")
    args = ap.parse_args(argv)

    repo = args.repo or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    params = None
    if args.params_json:
        try:
            params = json.loads(args.params_json)
        except Exception:  # noqa: BLE001
            params = {"_parse_error": args.params_json[:200]}

    env: Dict[str, Any] = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "user": _run(["whoami"]),
        "macos": _run(["sw_vers"]),
        "cpu_brand": _run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cpu_count": _run(["sysctl", "-n", "hw.ncpu"]),
        "mem_bytes": _run(["sysctl", "-n", "hw.memsize"]),
        "gpu_cores": _gpu_cores(),
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "repo": repo,
        "git_head": _run(["git", "-C", repo, "rev-parse", "HEAD"]),
        "git_dirty": _run(["git", "-C", repo, "status", "--porcelain"]),
        "comfyui": _comfy_stats(args.comfyui_url),
        "workflow": _file_facts(args.workflow, with_sha=True) if args.workflow else None,
        "manifest": _file_facts(args.manifest, with_sha=True) if args.manifest else None,
        "powermetrics_file": _file_facts(args.powermetrics_file) if args.powermetrics_file else None,
        "calibration_file": _file_facts(args.calibration_file, with_sha=True) if args.calibration_file else None,
        "weights": _weights(args.models_root, args.hash_weights) if args.models_root else [],
        "params": params,
    }
    for mod in ("numpy", "mlx"):
        try:
            m = __import__(mod)
            env[f"{mod}_version"] = getattr(m, "__version__", None)
        except Exception:  # noqa: BLE001
            env[f"{mod}_version"] = None

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=2)
    print(f"[snapshot] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
