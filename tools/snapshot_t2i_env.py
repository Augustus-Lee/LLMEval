#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生图 sweep 的环境/口径快照：写 env.json，供报告与复现引用。

只做只读采集（子进程调用系统命令 + 读权重目录文件清单），任何一项失败都记 null，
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
from typing import Any, Dict, List, Optional

_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth")
_CONFIG_SUFFIXES = (".json", ".jinja", ".txt", ".model")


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


def _gpu_cores() -> Optional[str]:
    txt = _run(["system_profiler", "SPDisplaysDataType"], timeout=60)
    if not txt:
        return None
    for line in txt.splitlines():
        if "Total Number of Cores" in line:
            return line.split(":", 1)[-1].strip()
    return None


def _pkg_version(name: str) -> Optional[str]:
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def _model_facts(path: Optional[str], repo: Optional[str], revision: Optional[str],
                 with_sha: bool) -> Dict[str, Any]:
    """权重目录事实：路径 / 存在性 / 来源 repo+revision / 文件清单（可选 sha256）。"""
    if not path:
        return {"path": None, "exists": False, "repo": repo, "revision": revision, "files": []}
    if not os.path.isdir(path):
        return {"path": path, "exists": False, "repo": repo, "revision": revision, "files": []}
    files: List[Dict[str, Any]] = []
    for dirpath, _dirs, names in os.walk(path):
        for fn in sorted(names):
            low = fn.lower()
            if low.endswith(_WEIGHT_SUFFIXES) or low.endswith(_CONFIG_SUFFIXES):
                files.append(_file_facts(os.path.join(dirpath, fn), with_sha))
    files.sort(key=lambda d: d.get("path") or "")
    return {"path": path, "exists": True, "repo": repo, "revision": revision, "files": files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生图 sweep 环境快照（mflux / MLX）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=None, help="项目根目录（默认取本脚本上级目录）")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--model-path", default=None, help="Qwen-Image 权重目录（显式路径，不用别名）")
    ap.add_argument("--model-repo", default=None)
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--powermetrics-file", default=None)
    ap.add_argument("--calibration-file", default=None,
                    help="带宽校准曲线（机器级共享只读资产），记录路径+sha256")
    ap.add_argument("--hash-weights", action="store_true", help="对权重文件算 sha256（慢，几十 GB）")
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
        "model": _model_facts(args.model_path, args.model_repo, args.model_revision,
                              args.hash_weights),
        "manifest": _file_facts(args.manifest, with_sha=True) if args.manifest else None,
        "powermetrics_file": _file_facts(args.powermetrics_file) if args.powermetrics_file else None,
        "calibration_file": (_file_facts(args.calibration_file, with_sha=True)
                             if args.calibration_file else None),
        "params": params,
    }
    for pkg in ("mflux", "mlx", "mlx-metal", "numpy", "transformers", "tokenizers"):
        env[pkg.replace("-", "_") + "_version"] = _pkg_version(pkg)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=2)
    print(f"[snapshot] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
