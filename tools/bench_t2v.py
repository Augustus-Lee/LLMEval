#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生视频 harness：经 ComfyUI HTTP API 驱动 Wan2.2 T2V-A14B 按固定清单逐条生成，记录端到端耗时 + 元数据。

编排：tools/stress_sweep_t2v.sh 每档起一次本脚本，单并发（batch=1）跑完固定清单后退出。

输入
  --manifest JSONL   prompt_id / benchmark / category / prompt / seed
  --workflow JSON    Wan2.2 ComfyUI-GGUF **API 格式** workflow 模板（节点 id -> {class_type, inputs}）。
                     占位符在模板里一律写成 JSON 字符串，提交前由本脚本**按节点定位**替换
                     （不做整份 JSON 文本替换，prompt 含引号/反斜杠/花括号也不会破坏 JSON）：
                       文本   {prompt} {negative_prompt}
                       整数   {seed} {steps} {frames} {fps} {width} {height} {batch_size}
                              {high_end_step} {low_start_step}
                       浮点   {cfg_high} {cfg_low} {shift} {boundary}
                       字符串 {sampler} {scheduler} {lora} {quant}
输出
  --out DIR                  每条视频 + 同名 <prompt_id>.json 元数据 + runtime.json（环境/参数/workflow 指纹）
  --live-counters-file JSONL 每完成一条**正式**记录追加一行；预热记录只写 <out>/warmup/warmup.jsonl

计时口径
  end_to_end_s = 提交 /prompt 到 /history/<id> 出现该任务完成的墙钟时间（含排队与模型加载）。
  为保证 13 档可比，默认每档先跑 --warmup 条同参数预热（输出落 <out>/warmup/，不计入 workload），
  正式记录为「热态」耗时，冷加载代价体现在 warmup_e2e_s / cold_minus_warm_s。
  分段计时（load / text_encode / denoise_high_noise / denoise_low_noise / expert_switch /
  vae_decode / save）与逐步耗时（first_step_s / denoise_*_step_p50|p95）**从 /ws 事件还原**：
  ComfyUI 的 /history 里只有 execution_start/cached/success/error/interrupted，没有逐节点
  executing 事件，因此必须订阅 /ws?clientId=<本次 client_id>（仅标准库实现，无第三方依赖）。
  取不到时保持 null，不估算、不补 0（timing_source / segment_source 标明来源）。
  热启动校验：loader 节点一定会执行，是否真的从磁盘加载权重看 load_s 是否超过
  --warm-load-threshold（默认 5s）→ is_warm（True/False/None=未知）。

前置校验（fail-fast，避免白跑 2h）
  --validate-workflow  只校验模板后退出：结构、占位符覆盖、class_type 是否存在于 /object_info、
                       必填/未知输入名、INT/FLOAT/STRING/BOOLEAN/枚举类型、.gguf 文件名与 --quant 是否一致。
  正式运行前同样跑一遍校验，并检查 /queue 为空（--clear-queue 才允许清空队列）。
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import os
import re
import socket
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

_VIDEO_EXT = (".mp4", ".webm", ".gif", ".mov", ".avi")

# 数值占位符：提交前转成 int/float，避免 ComfyUI 输入类型校验失败
_NUMERIC_TOKENS: Dict[str, type] = {
    "{seed}": int,
    "{steps}": int,
    "{frames}": int,
    "{fps}": int,
    "{width}": int,
    "{height}": int,
    "{batch_size}": int,
    "{high_end_step}": int,
    "{low_start_step}": int,
    "{cfg_high}": float,
    "{cfg_low}": float,
    "{shift}": float,
    "{boundary}": float,
}
_TEXT_TOKENS = ("{prompt}", "{negative_prompt}", "{sampler}", "{scheduler}", "{lora}", "{quant}")
ALL_TOKENS: Tuple[str, ...] = tuple(_NUMERIC_TOKENS) + _TEXT_TOKENS
# 口径锁定类占位符：模板里缺任何一个都意味着该维度不受控，直接判错
REQUIRED_TOKENS = ("{prompt}", "{seed}", "{steps}", "{frames}", "{fps}",
                   "{width}", "{height}", "{batch_size}")
# 仅用于记录/派生、不需要出现在模板里的占位符
RECORD_ONLY_TOKENS = ("{boundary}",)
_TOKEN_RE = re.compile("|".join(re.escape(t) for t in sorted(ALL_TOKENS, key=len, reverse=True)))
# 模板里任何 {xxx} 形状的串都视为占位符；不在 ALL_TOKENS 里的即为「未知占位符」
_PLACEHOLDER_LIKE_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")

_SEGMENT_KEYS = ("load_s", "text_encode_s", "denoise_high_noise_s", "denoise_low_noise_s",
                 "expert_switch_s", "denoise_total_s", "denoise_step_s", "vae_decode_s", "save_s")
# 逐步耗时（来自 /ws progress 事件）
_STEP_KEYS = ("first_step_s", "denoise_step_p50_s", "denoise_step_p95_s",
              "denoise_high_step_p50_s", "denoise_high_step_p95_s",
              "denoise_low_step_p50_s", "denoise_low_step_p95_s")
# 热启动校验 / 计时来源
_CHECK_KEYS = ("loader_node_count", "is_warm", "warm_load_threshold_s", "warm_first_step_ratio",
               "first_step_ratio", "timing_source", "ws_event_count", "ws_error")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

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
        raw = r.read().decode("utf-8")
    return json.loads(raw) if raw.strip() else {}


def _submit(host: str, workflow: dict, client_id: str) -> str:
    resp = _http_json(f"{host}/prompt", {"prompt": workflow, "client_id": client_id})
    return resp["prompt_id"]


def _history(host: str, prompt_id: str) -> dict:
    return _http_json(f"{host}/history/{prompt_id}")


def _download(host: str, out_path: str, filename: str, subfolder: str, node_type: str) -> None:
    q = urllib.parse.urlencode(
        {"filename": filename, "subfolder": subfolder, "type": node_type})
    url = f"{host}/view?{q}"
    with urllib.request.urlopen(url, timeout=300) as r, open(out_path, "wb") as f:
        f.write(r.read())


def _iter_output_files(hist: dict, video_only: bool = True):
    """遍历 history 的 outputs，产出 (filename, subfolder, type)。

    video_only=True 时只保留视频扩展名（_VIDEO_EXT），避免把 preview png/webp 当成结果下载。
    """
    outputs = (hist or {}).get("outputs", {}) or {}
    for _node_id, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        for _key, items in node_out.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if not (isinstance(it, dict) and it.get("filename")):
                    continue
                fn = str(it["filename"])
                if video_only and not fn.lower().endswith(_VIDEO_EXT):
                    continue
                yield fn, it.get("subfolder", ""), it.get("type", "output")


# ---------------------------------------------------------------------------
# workflow 占位符填充（按节点定位，不做整份文本替换）
# ---------------------------------------------------------------------------

def build_mapping(params: Dict[str, Any], prompt: str, seed: int) -> Dict[str, Any]:
    """由评测参数 + 单条 prompt/seed 生成占位符映射（值已是最终类型）。"""
    steps = int(params["steps"])
    boundary = float(params.get("boundary", 0.875))
    split = int(params.get("split_step") or round(steps * boundary))
    split = min(max(split, 1), max(steps - 1, 1))
    return {
        "{prompt}": prompt,
        "{negative_prompt}": str(params.get("negative_prompt") or ""),
        "{seed}": int(seed),
        "{steps}": steps,
        "{frames}": int(params["frames"]),
        "{fps}": int(params["fps"]),
        "{width}": int(params["width"]),
        "{height}": int(params["height"]),
        "{batch_size}": int(params.get("batch_size", 1)),
        "{high_end_step}": split,
        "{low_start_step}": split,
        "{cfg_high}": float(params.get("cfg_high", 4.0)),
        "{cfg_low}": float(params.get("cfg_low", 3.0)),
        "{shift}": float(params.get("shift", 12.0)),
        "{boundary}": boundary,
        "{sampler}": str(params.get("sampler") or ""),
        "{scheduler}": str(params.get("scheduler") or ""),
        "{lora}": str(params.get("lora") or ""),
        "{quant}": str(params.get("quant") or ""),
    }


def fill_workflow(tpl: dict, mapping: Dict[str, Any]) -> Tuple[dict, Set[str], Set[str]]:
    """返回 (填充后的 workflow, 已使用占位符, 模板中出现的未知占位符)。

    单趟正则替换：插入的文本不会被再次当作占位符扫描（prompt 里写 "{seed}" 不会被串改）。
    """
    used: Set[str] = set()
    unknown: Set[str] = set()

    def _sub(text: str) -> str:
        def repl(m):
            tok = m.group(0)
            if tok not in mapping:
                unknown.add(tok)
                return tok
            used.add(tok)
            return str(mapping[tok])
        return _TOKEN_RE.sub(repl, text)

    def walk(v):
        if isinstance(v, str):
            if v in _NUMERIC_TOKENS:
                if v not in mapping:
                    unknown.add(v)
                    return v
                used.add(v)
                return _NUMERIC_TOKENS[v](mapping[v])
            return _sub(v)
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    whole, embedded = scan_unknown_tokens(tpl)
    unknown |= whole | embedded
    return walk(copy.deepcopy(tpl)), used, unknown


def scan_unknown_tokens(tpl: dict) -> Tuple[Set[str], Set[str]]:
    """返回 (整体就是占位符的未知 token, 嵌在文本里的未知 token)。"""
    whole: Set[str] = set()
    embedded: Set[str] = set()

    def walk(v):
        if isinstance(v, str):
            found = [t for t in _PLACEHOLDER_LIKE_RE.findall(v) if t not in ALL_TOKENS]
            if not found:
                return
            target = whole if _PLACEHOLDER_LIKE_RE.fullmatch(v) else embedded
            target.update(found)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(tpl)
    return whole, embedded


def _count_token(tpl: dict, token: str) -> int:
    n = 0

    def walk(v):
        nonlocal n
        if isinstance(v, str):
            n += v.count(token)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(tpl)
    return n


# ---------------------------------------------------------------------------
# workflow 校验（结构 + 占位符 + /object_info 类型/枚举）
# ---------------------------------------------------------------------------

def _input_specs(cls_info: dict) -> Dict[str, Any]:
    inp = (cls_info or {}).get("input") or {}
    specs: Dict[str, Any] = {}
    specs.update(inp.get("optional") or {})
    specs.update(inp.get("required") or {})
    return specs


def _check_input_value(name: str, value: Any, spec: Any, node_ids: Set[str]) -> Optional[str]:
    t = spec[0] if isinstance(spec, (list, tuple)) and spec else None
    if isinstance(t, list):  # 枚举 / combo
        if not isinstance(value, str):
            return f"{name}={value!r} 应为可选列表中的字符串（共 {len(t)} 项），实际类型 {type(value).__name__}"
        if value not in t:
            return f"{name}={value!r} 不在可选列表（共 {len(t)} 项）"
        return None
    if t == "INT":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{name} 应为 INT，实际 {value!r}"
        return None
    if t == "FLOAT":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{name} 应为 FLOAT，实际 {value!r}"
        return None
    if t == "STRING":
        if not isinstance(value, str):
            return f"{name} 应为 STRING，实际 {value!r}"
        return None
    if t == "BOOLEAN":
        if not isinstance(value, bool):
            return f"{name} 应为 BOOLEAN，实际 {value!r}"
        return None
    if t is None:
        return None
    # MODEL / CLIP / VAE / LATENT / IMAGE 等链接型输入：[节点 id, 输出口]
    if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in node_ids):
        return f"{name} 应为 [节点id, 输出口] 形式的链接，实际 {value!r}"
    return None


def validate_workflow(tpl: dict, mapping: Dict[str, Any], object_info: Optional[dict] = None,
                      quant: Optional[str] = None, expect_seed_count: int = 2) -> Dict[str, List[str]]:
    """返回 {"errors": [...], "warnings": [...], "hints": [...]}。errors 非空即不可提交。"""
    errors: List[str] = []
    warnings: List[str] = []
    hints: List[str] = []

    if not isinstance(tpl, dict) or not tpl:
        return {"errors": ["workflow 模板必须是非空对象（API 格式：节点 id -> {class_type, inputs}）"],
                "warnings": [], "hints": []}

    for nid, node in tpl.items():
        if not isinstance(node, dict):
            errors.append(f"节点 {nid} 不是对象")
            continue
        if not node.get("class_type"):
            errors.append(f"节点 {nid} 缺少 class_type")
        if "inputs" in node and not isinstance(node["inputs"], dict):
            errors.append(f"节点 {nid} 的 inputs 不是对象")

    wf, used, unknown = fill_workflow(tpl, mapping)
    unknown_whole, unknown_embedded = scan_unknown_tokens(tpl)
    if unknown_whole:
        errors.append("模板含未知占位符（本脚本无法填充）: " + ", ".join(sorted(unknown_whole)))
    if unknown_embedded:
        warnings.append("模板文本中含未知占位符（将原样提交）: " + ", ".join(sorted(unknown_embedded)))
    if unknown - unknown_whole - unknown_embedded:
        errors.append("占位符缺少取值: " + ", ".join(sorted(unknown - unknown_whole - unknown_embedded)))
    missing_req = [t for t in REQUIRED_TOKENS if t not in used]
    if missing_req:
        errors.append("模板缺少口径锁定占位符（同题配对不可控）: " + ", ".join(missing_req))
    missing_opt = [t for t in ALL_TOKENS
                   if t not in used and t not in REQUIRED_TOKENS and t not in RECORD_ONLY_TOKENS]
    if missing_opt:
        warnings.append("模板未使用以下占位符（对应参数将不受模板控制）: " + ", ".join(missing_opt))
    if str(mapping.get("{lora}") or "").strip() and "{lora}" not in used:
        errors.append(f"指定了 --lora={mapping['{lora}']}，但模板未使用 {{lora}}")

    seed_n = _count_token(tpl, "{seed}")
    if seed_n < expect_seed_count:
        warnings.append(
            f"模板中 {{seed}} 只出现 {seed_n} 次（期望 ≥{expect_seed_count}）："
            "Wan2.2 双专家需要高噪/低噪两个 KSampler 各自填 noise_seed")

    if not str(mapping.get("{negative_prompt}") or "").strip():
        warnings.append("negative_prompt 为空：Wan2.2 官方 workflow 带默认负向提示词，请确认口径")

    if quant:
        for nid, node in wf.items():
            cls_l = str((node or {}).get("class_type") or "").lower()
            for name, val in ((node or {}).get("inputs") or {}).items():
                if not (isinstance(val, str) and val.lower().endswith(".gguf")):
                    continue
                # 只校验扩散模型权重（unet_name / Unet* 节点）；文本编码器 gguf 不受 --quant 约束
                if name != "unet_name" and "unet" not in cls_l:
                    continue
                if quant.lower() not in val.lower():
                    errors.append(f"节点 {nid} {name}={val} 与 --quant={quant} 不一致")

    if object_info is not None:
        node_ids = set(tpl.keys())
        for nid, node in wf.items():
            cls = (node or {}).get("class_type")
            info = object_info.get(cls) if isinstance(object_info, dict) else None
            if info is None:
                errors.append(f"节点 {nid}: ComfyUI 不认识 class_type={cls}")
                continue
            specs = _input_specs(info)
            inputs = (node or {}).get("inputs") or {}
            for name in ((info.get("input") or {}).get("required") or {}):
                if name not in inputs:
                    errors.append(f"节点 {nid}({cls}) 缺少必填输入 {name}")
            for name, val in inputs.items():
                spec = specs.get(name)
                if spec is None:
                    errors.append(f"节点 {nid}({cls}) 未知输入名 {name}")
                    continue
                err = _check_input_value(name, val, spec, node_ids)
                if err:
                    errors.append(f"节点 {nid}({cls}) {err}")
                    t = spec[0] if isinstance(spec, (list, tuple)) and spec else None
                    if isinstance(t, list) and any(str(x).lower().endswith(".gguf") for x in t):
                        hints.append(f"{cls}.{name} 可选 .gguf: " + ", ".join(str(x) for x in t))
        for nid, node in wf.items():
            cls = (node or {}).get("class_type")
            info = object_info.get(cls) if isinstance(object_info, dict) else None
            specs = _input_specs(info or {})
            for name, val in ((node or {}).get("inputs") or {}).items():
                if not (isinstance(val, str) and val.lower().endswith(".gguf")):
                    continue
                spec = specs.get(name)
                t = spec[0] if isinstance(spec, (list, tuple)) and spec else None
                if isinstance(t, list):
                    hints.append(f"{cls}.{name} 可选 .gguf: " + ", ".join(str(x) for x in t))
    else:
        warnings.append("未获取 /object_info：仅做结构与占位符校验，class_type/权重名未验证")

    return {"errors": errors, "warnings": warnings, "hints": sorted(set(hints))}


def _load_workflow(path: str) -> Tuple[dict, str]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    return json.loads(raw), hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 分段计时（best-effort：取不到就 null）
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# /ws 事件订阅（仅标准库）与逐节点 / 逐步耗时还原
# ---------------------------------------------------------------------------

class _WSClosed(Exception):
    """对端关闭连接（正常结束，不记为错误）。"""


class MiniWebSocket:
    """最小 WebSocket 客户端：只读文本帧 + 自动 pong，用于订阅 ComfyUI /ws 事件。

    ComfyUI 的 /history 里没有逐节点 executing 事件（只有 execution_start / execution_cached /
    execution_success / execution_error / execution_interrupted），逐节点与逐步耗时必须从
    /ws?clientId=<本次提交用的 client_id> 的 executing / progress 事件还原。
    """

    def __init__(self, host: str, client_id: str, path: str = "/ws",
                 connect_timeout: float = 10.0, read_timeout: float = 1.0):
        u = urllib.parse.urlparse(host if "://" in host else f"http://{host}")
        self.hostname = u.hostname or "127.0.0.1"
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.path = path
        self.client_id = client_id
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self.sock: Optional[socket.socket] = None
        self.events: List[Dict[str, Any]] = []
        self.error: Optional[str] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pending = bytearray()

    # -- 连接 / 关闭 ---------------------------------------------------
    def connect(self) -> None:
        s = socket.create_connection((self.hostname, self.port), timeout=self.connect_timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (f"GET {self.path}?clientId={self.client_id} HTTP/1.1\r\n"
               f"Host: {self.hostname}:{self.port}\r\n"
               "Upgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        s.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket 握手失败：连接被关闭")
            buf += chunk
            if len(buf) > 65536:
                raise ConnectionError("WebSocket 握手失败：响应头过长")
        head, _, rest = buf.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        if " 101 " not in status_line:
            raise ConnectionError(f"WebSocket 握手失败：{status_line}")
        accept = base64.b64encode(hashlib.sha1(
            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()).decode("ascii")
        if accept.encode("ascii") not in head:
            raise ConnectionError("WebSocket 握手失败：Sec-WebSocket-Accept 不匹配")
        s.settimeout(self.read_timeout)
        self.sock = s
        self._pending = bytearray(rest)

    def start(self) -> "MiniWebSocket":
        self.connect()
        self._thread = threading.Thread(target=self._run, name="bench-t2v-ws", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.events)

    # -- 帧读写 -------------------------------------------------------
    def _read_exact(self, n: int) -> bytes:
        buf = bytearray(self._pending)
        while len(buf) < n:
            try:
                chunk = self.sock.recv(max(4096, n - len(buf)))
            except socket.timeout:
                if self._stop.is_set():
                    raise _WSClosed("已停止")
                continue
            if not chunk:
                raise _WSClosed("对端关闭连接")
            buf.extend(chunk)
        out = bytes(buf[:n])
        self._pending = bytearray(buf[n:])
        return out

    def _send_frame(self, opcode: int, payload: bytes = b"") -> None:
        header = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", n))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _run(self) -> None:
        frag = bytearray()
        try:
            while not self._stop.is_set():
                hdr = self._read_exact(2)
                b1, b2 = hdr[0], hdr[1]
                fin = bool(b1 & 0x80)
                opcode = b1 & 0x0F
                masked = bool(b2 & 0x80)
                ln = b2 & 0x7F
                if ln == 126:
                    ln = struct.unpack(">H", self._read_exact(2))[0]
                elif ln == 127:
                    ln = struct.unpack(">Q", self._read_exact(8))[0]
                mask = self._read_exact(4) if masked else None
                payload = self._read_exact(ln) if ln else b""
                if mask:
                    payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
                if opcode == 0x8:                      # close
                    break
                if opcode == 0x9:                      # ping → pong
                    try:
                        self._send_frame(0xA, payload)
                    except OSError:
                        break
                    continue
                if opcode == 0xA:                      # pong
                    continue
                if opcode in (0x0, 0x1, 0x2):
                    frag.extend(payload)
                    if not fin:
                        continue
                    data = bytes(frag)
                    frag = bytearray()
                    try:
                        msg = json.loads(data.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue                        # 二进制预览帧等，跳过
                    if isinstance(msg, dict):
                        with self._lock:
                            self.events.append({"recv": time.time(),
                                                "type": msg.get("type"),
                                                "data": msg.get("data") or {}})
        except _WSClosed:
            pass                                   # 对端关闭：正常收尾
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.error = f"{type(e).__name__}: {e}"


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pct(values: List[float], q: float) -> Optional[float]:
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not vals:
        return None
    if len(vals) == 1:
        return round(vals[0], 3)
    pos = (len(vals) - 1) * (float(q) / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo), 3)


def timings_from_events(events: List[Dict[str, Any]], prompt_id: Optional[str],
                        submit_epoch: float) -> List[Dict[str, Any]]:
    """从 /ws 事件还原逐节点耗时：executing 为边界，execution_success/error 收尾。"""
    bnd: List[Tuple[float, str, Optional[str]]] = []
    for ev in events or []:
        name = ev.get("type")
        data = ev.get("data") or {}
        pid = data.get("prompt_id")
        recv = ev.get("recv")
        if not isinstance(recv, (int, float)) or isinstance(recv, bool):
            continue
        if prompt_id is not None and pid is not None and str(pid) != str(prompt_id):
            continue
        if name == "executing":
            node = data.get("node")
            bnd.append((float(recv), "executing", str(node) if node is not None else None))
        elif name in ("execution_success", "execution_error", "execution_interrupted"):
            bnd.append((float(recv), str(name), None))
    if not bnd:
        return []
    bnd.sort(key=lambda e: e[0])
    starts: Dict[str, float] = {}
    out: List[Dict[str, Any]] = []
    for i, (ts, name, node) in enumerate(bnd):
        if name != "executing" or node is None or node in starts:
            continue
        starts[node] = ts
        end = bnd[i + 1][0] if i + 1 < len(bnd) else ts
        out.append({"node": node,
                    "start_offset_s": round(ts - float(submit_epoch), 3),
                    "dur_s": round(max(end - ts, 0.0), 3)})
    out.sort(key=lambda d: d["start_offset_s"])
    return out


def step_timings_from_events(events: List[Dict[str, Any]], prompt_id: Optional[str],
                             node_starts: Dict[str, float]) -> Dict[str, List[float]]:
    """从 /ws progress 事件还原每个采样节点的逐步耗时（首步以 executing 起点为 0）。"""
    first_seen: Dict[str, Dict[int, float]] = {}
    for ev in events or []:
        if ev.get("type") != "progress":
            continue
        data = ev.get("data") or {}
        pid = data.get("prompt_id")
        recv = ev.get("recv")
        node = data.get("node")
        if node is None or not isinstance(recv, (int, float)) or isinstance(recv, bool):
            continue
        if prompt_id is not None and pid is not None and str(pid) != str(prompt_id):
            continue
        try:
            value = int(data.get("value"))
        except (TypeError, ValueError):
            continue
        if value <= 0:
            continue
        first_seen.setdefault(str(node), {}).setdefault(value, float(recv))
    out: Dict[str, List[float]] = {}
    for node, vals in first_seen.items():
        prev = node_starts.get(node)
        steps: List[float] = []
        for k in sorted(vals):
            t = vals[k]
            if prev is None:
                prev = t
                continue                     # 无 executing 起点 → 首步无法定界，跳过
            steps.append(round(max(t - prev, 0.0), 3))
            prev = t
        if steps:
            out[node] = steps
    return out


def segments_from_events(events: List[Dict[str, Any]], prompt_id: Optional[str],
                         submit_epoch: float, wf: dict, params: Dict[str, Any],
                         warm_load_threshold_s: float = 5.0,
                         warm_first_step_ratio: float = 1.5) -> Dict[str, Any]:
    """由 /ws 事件产出分段计时 + 逐步耗时 + 热启动校验字段。"""
    timings = timings_from_events(events, prompt_id, submit_epoch)
    segs = segments_from_timings(timings, wf, params)
    for k in _STEP_KEYS:
        segs[k] = None
    node_starts = {t["node"]: float(submit_epoch) + t["start_offset_s"] for t in timings}
    steps_by_node = step_timings_from_events(events, prompt_id, node_starts)
    cls = {nid: str((node or {}).get("class_type") or "") for nid, node in (wf or {}).items()}
    ordered = sorted([n for n in steps_by_node if "ksampler" in cls.get(n, "").lower()],
                     key=lambda n: node_starts.get(n, 0.0))
    high = low = None
    for n in ordered:
        inp = ((wf.get(n) or {}).get("inputs") or {})
        if high is None and "end_at_step" in inp:
            high = n
        elif low is None and "start_at_step" in inp:
            low = n
    if high is None and low is None and len(ordered) >= 2:
        high, low = ordered[0], ordered[1]
    all_steps: List[float] = []
    for n in ordered:
        all_steps.extend(steps_by_node.get(n, []))
    high_steps = steps_by_node.get(high, []) if high else []
    low_steps = steps_by_node.get(low, []) if low else []
    if high_steps:
        segs["first_step_s"] = round(high_steps[0], 3)
    segs["denoise_step_p50_s"] = _pct(all_steps, 50)
    segs["denoise_step_p95_s"] = _pct(all_steps, 95)
    segs["denoise_high_step_p50_s"] = _pct(high_steps, 50)
    segs["denoise_high_step_p95_s"] = _pct(high_steps, 95)
    segs["denoise_low_step_p50_s"] = _pct(low_steps, 50)
    segs["denoise_low_step_p95_s"] = _pct(low_steps, 95)
    loader_nodes = [t["node"] for t in timings if "loader" in cls.get(t["node"], "").lower()]
    segs["loader_node_count"] = len(loader_nodes)
    thr = float(warm_load_threshold_s)
    segs["warm_load_threshold_s"] = thr
    ratio_thr = float(warm_first_step_ratio)
    segs["warm_first_step_ratio"] = ratio_thr
    load_s = segs.get("load_s")
    first = segs.get("first_step_s")
    p50_high = segs.get("denoise_high_step_p50_s")
    ratio: Optional[float] = None
    if _finite(first) and _finite(p50_high) and float(p50_high) > 0:
        ratio = round(float(first) / float(p50_high), 3)
    segs["first_step_ratio"] = ratio
    # 冷/热判据（双信号）：loader 节点耗时**不含**权重真正载入（权重在首个采样步内载入），
    # 因此必须同时看首步相对稳态步的比值。
    load_ok = None if load_s is None else (float(load_s) <= thr)
    ratio_ok = None if ratio is None else (ratio <= ratio_thr)
    signals = [x for x in (load_ok, ratio_ok) if x is not None]
    if not signals:
        segs["is_warm"] = None
    elif any(x is False for x in signals):
        segs["is_warm"] = False
    else:
        segs["is_warm"] = True
    segs["timing_source"] = "ws_events" if timings else None
    segs["ws_event_count"] = len(events or [])
    if timings:
        segs["segment_source"] = "ws_events"
    return segs


def node_timings(hist: dict, submit_epoch: float) -> List[Dict[str, Any]]:
    """从 history.status.messages 还原逐节点耗时；结构不符时返回空列表。

    兼容两种结构：``[ts, name, data]``（旧）与 ``(event, data)``（ComfyUI 当前版本，
    时间戳在 ``data["timestamp"]``，毫秒）。注意：当前 ComfyUI 的 status.messages 里
    **没有逐节点 executing 事件**，因此本函数通常返回空列表，逐节点耗时改由 /ws 事件还原。
    """
    msgs = ((hist or {}).get("status") or {}).get("messages") or []
    evs: List[Tuple[float, str, Optional[str]]] = []
    for m in msgs:
        if not isinstance(m, (list, tuple)):
            continue
        if len(m) >= 3:
            ts, name, data = m[0], m[1], m[2]
        elif len(m) == 2:
            name, data = m[0], m[1]
            ts = (data or {}).get("timestamp") if isinstance(data, dict) else None
            if isinstance(ts, bool) or not isinstance(ts, (int, float)):
                continue
            ts = float(ts) / 1000.0          # ComfyUI 的 timestamp 固定是毫秒
        else:
            continue
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            continue
        data = data if isinstance(data, dict) else {}
        node = data.get("node")
        evs.append((float(ts), str(name), str(node) if node is not None else None))
    if not evs:
        return []
    evs.sort(key=lambda e: e[0])
    starts: Dict[str, float] = {}
    for ts, name, node in evs:
        if name == "executing" and node is not None and node not in starts:
            starts[node] = ts
    out: List[Dict[str, Any]] = []
    for i, (ts, name, node) in enumerate(evs):
        if name != "executing" or node is None or starts.get(node) != ts:
            continue
        end = evs[i + 1][0] if i + 1 < len(evs) else ts
        out.append({"node": node,
                    "start_offset_s": round(ts - submit_epoch, 3),
                    "dur_s": round(max(end - ts, 0.0), 3)})
    out.sort(key=lambda d: d["start_offset_s"])
    return out


def segments_from_timings(timings: List[Dict[str, Any]], wf: dict,
                          params: Dict[str, Any]) -> Dict[str, Any]:
    segs: Dict[str, Any] = {k: None for k in _SEGMENT_KEYS}
    segs["segment_source"] = None
    if not timings:
        return segs
    cls = {nid: str((node or {}).get("class_type") or "") for nid, node in (wf or {}).items()}
    by = {t["node"]: t for t in timings}

    def _sum(pred) -> Optional[float]:
        vals = [by[n]["dur_s"] for n in by if pred(cls.get(n, ""))]
        return round(sum(vals), 3) if vals else None

    segs["load_s"] = _sum(lambda c: "loader" in c.lower())
    segs["text_encode_s"] = _sum(lambda c: "cliptextencode" in c.lower())
    segs["vae_decode_s"] = _sum(lambda c: "vaedecode" in c.lower())
    segs["save_s"] = _sum(lambda c: "videocombine" in c.lower() or c.lower().startswith("save"))

    ks = sorted([n for n in by if "ksampler" in cls.get(n, "").lower()],
                key=lambda n: by[n]["start_offset_s"])
    high = low = None
    for n in ks:
        inp = ((wf.get(n) or {}).get("inputs") or {})
        if high is None and "end_at_step" in inp:
            high = n
        elif low is None and "start_at_step" in inp:
            low = n
    if high is None and low is None and len(ks) >= 2:
        high, low = ks[0], ks[1]
    if high is not None:
        segs["denoise_high_noise_s"] = by[high]["dur_s"]
    if low is not None:
        segs["denoise_low_noise_s"] = by[low]["dur_s"]
    if high is not None and low is not None:
        gap = by[low]["start_offset_s"] - (by[high]["start_offset_s"] + by[high]["dur_s"])
        segs["expert_switch_s"] = round(gap, 3) if gap >= 0 else None
        total = by[high]["dur_s"] + by[low]["dur_s"]
        segs["denoise_total_s"] = round(total, 3)
        steps = int(params.get("steps") or 0)
        if steps > 0:
            segs["denoise_step_s"] = round(total / steps, 3)
    if any(segs[k] is not None for k in _SEGMENT_KEYS):
        segs["segment_source"] = "history_status_messages"
    return segs


# ---------------------------------------------------------------------------
# ComfyUI 客户端
# ---------------------------------------------------------------------------

class ComfyClient:
    def __init__(self, host: str, workflow_template: dict, poll_s: float = 2.0,
                 timeout_s: float = 7200.0, queue_check_every: int = 5,
                 use_ws: bool = True, warm_load_threshold_s: float = 5.0,
                 warm_first_step_ratio: float = 1.5):
        self.host = host.rstrip("/")
        self.tpl = workflow_template
        self.client_id = uuid.uuid4().hex
        self.poll_s = float(poll_s)
        self.timeout_s = float(timeout_s)
        self.queue_check_every = max(1, int(queue_check_every))
        self.use_ws = bool(use_ws)
        self.warm_load_threshold_s = float(warm_load_threshold_s)
        self.warm_first_step_ratio = float(warm_first_step_ratio)
        self.ws_error: Optional[str] = None

    # -- 只读探测 -------------------------------------------------------
    def ping(self) -> bool:
        try:
            _http_json(f"{self.host}/system_stats", timeout=5)
            return True
        except Exception:  # noqa: BLE001
            return False

    def system_stats(self) -> dict:
        try:
            return _http_json(f"{self.host}/system_stats", timeout=10) or {}
        except Exception:  # noqa: BLE001
            return {}

    def object_info(self) -> dict:
        return _http_json(f"{self.host}/object_info", timeout=60) or {}

    def queue_state(self) -> Dict[str, Any]:
        q = _http_json(f"{self.host}/queue", timeout=10) or {}
        running = q.get("queue_running") or []
        pending = q.get("queue_pending") or []
        ids: Set[str] = set()
        for item in list(running) + list(pending):
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], str):
                ids.add(item[1])
        return {"running": len(running), "pending": len(pending), "ids": ids}

    # -- 队列 / 显存管理（仅作用于本次评测自己启动的 ComfyUI 实例）--------
    def clear_queue(self) -> None:
        _http_json(f"{self.host}/interrupt", data={}, timeout=10)
        _http_json(f"{self.host}/queue", data={"clear": True}, timeout=10)

    def free_memory(self) -> None:
        _http_json(f"{self.host}/free",
                   data={"unload_models": True, "free_memory": True}, timeout=30)

    # -- 生成 -----------------------------------------------------------
    def _fill(self, prompt: str, seed: int, params: dict) -> dict:
        return fill_workflow(self.tpl, build_mapping(params, prompt, seed))[0]

    def generate(self, prompt: str, seed: int, params: dict, out_dir: str, prompt_id: str) -> dict:
        workflow = self._fill(prompt, seed, params)
        submit_epoch = time.time()
        t0 = time.monotonic()
        ws = None
        if self.use_ws:
            try:
                ws = MiniWebSocket(self.host, self.client_id).start()
            except Exception as e:  # noqa: BLE001
                ws = None
                self.ws_error = f"{type(e).__name__}: {e}"
        try:
            comfy_id = _submit(self.host, workflow, self.client_id)
        except Exception:
            if ws is not None:
                ws.close()
            raise

        deadline = t0 + float(params.get("timeout_s", self.timeout_s))
        poll_s = float(params.get("poll_s", self.poll_s))
        hist = None
        seen_in_queue = False
        polls = 0
        while time.monotonic() < deadline:
            data = _history(self.host, comfy_id)
            if comfy_id in data:
                hist = data[comfy_id]
                break
            polls += 1
            if polls % self.queue_check_every == 0:
                try:
                    q = self.queue_state()
                except Exception as e:  # noqa: BLE001
                    raise RuntimeError(f"轮询期间 ComfyUI 不可达: {e}") from e
                if comfy_id in q["ids"]:
                    seen_in_queue = True
                elif seen_in_queue:
                    raise RuntimeError(
                        f"任务 {comfy_id} 从队列消失且无 history（可能被 interrupt/clear 或 ComfyUI 重启）")
            time.sleep(poll_s)
        e2e = time.monotonic() - t0
        events: List[Dict[str, Any]] = []
        ws_err = None
        if ws is not None:
            ws.close()
            events = ws.snapshot()
            ws_err = ws.error
        if hist is None:
            raise TimeoutError(f"ComfyUI 未在 {params.get('timeout_s', self.timeout_s)}s 内完成 {prompt_id}")

        status = hist.get("status", {}) or {}
        if status.get("status_str") == "error":
            raise RuntimeError("ComfyUI 执行报错: " + json.dumps(status, ensure_ascii=False)[:400])

        files = list(_iter_output_files(hist, video_only=True))
        if not files:
            raise RuntimeError("history 中未找到输出视频文件（只接受 " + "/".join(_VIDEO_EXT) + "）")
        filename, subfolder, node_type = files[0]
        ext = os.path.splitext(filename)[1] or ".mp4"
        out_path = os.path.join(out_dir, f"{prompt_id}{ext}")
        _download(self.host, out_path, filename, subfolder, node_type)

        segs = segments_from_events(events, comfy_id, submit_epoch, workflow, params,
                                    self.warm_load_threshold_s, self.warm_first_step_ratio)
        timings = timings_from_events(events, comfy_id, submit_epoch)
        if not timings:                      # 兜底：/history（当前 ComfyUI 通常为空）
            timings = node_timings(hist, submit_epoch)
            if timings:
                segs = segments_from_timings(timings, workflow, params)
                for k in _STEP_KEYS:
                    segs[k] = None
                segs["loader_node_count"] = None
                segs["is_warm"] = None
                segs["warm_load_threshold_s"] = self.warm_load_threshold_s
                segs["warm_first_step_ratio"] = self.warm_first_step_ratio
                segs["first_step_ratio"] = None
                segs["timing_source"] = "history_status_messages"
                segs["ws_event_count"] = len(events)
        res = {"e2e_s": round(e2e, 3), "output_path": out_path,
               "output_sha256": _sha256_file(out_path),
               "comfy_prompt_id": comfy_id,
               "node_timings": timings,
               "ws_error": ws_err or self.ws_error}
        res.update(segs)
        return res


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_report(rep: Dict[str, List[str]], prefix: str = "[bench_t2v]") -> None:
    for e in rep["errors"]:
        print(f"{prefix} ERROR: {e}", file=sys.stderr)
    for w in rep["warnings"]:
        print(f"{prefix} WARN: {w}")
    for h in rep["hints"]:
        print(f"{prefix} HINT: {h}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="ComfyUI 生视频 harness")
    p.add_argument("--manifest", required=True)
    p.add_argument("--task", default="t2v")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--resolution", default="480p")
    p.add_argument("--frames", type=int, default=81)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    p.add_argument("--workflow", default=None,
                   help="Wan2.2 ComfyUI-GGUF workflow JSON 模板（API 格式，占位符见模块 docstring）")
    p.add_argument("--timeout", type=float, default=7200.0)
    p.add_argument("--poll-seconds", type=float, default=2.0)
    p.add_argument("--out", required=True)
    p.add_argument("--live-counters-file", default=None)
    p.add_argument("--dry-run", action="store_true")
    # 采样口径（必须与 workflow 模板一起固定，并逐条记录）
    p.add_argument("--cfg-high", type=float, default=4.0, help="高噪专家 guidance（待与官方口径核对）")
    p.add_argument("--cfg-low", type=float, default=3.0, help="低噪专家 guidance（待与官方口径核对）")
    p.add_argument("--shift", type=float, default=12.0)
    p.add_argument("--boundary", type=float, default=0.875,
                   help="专家切换边界（占 steps 的比例）；高噪跑前段，低噪跑后段")
    p.add_argument("--sampler", default="uni_pc")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--lora", default="", help="LoRA 名称/版本；质量基线应留空")
    # 预热 / 重试 / 队列
    p.add_argument("--warmup", type=int, default=0, help="每档正式计时前的同参数预热条数（不进 workload）；热启动口径由 sweep 的 PREWARM 阶段负责")
    p.add_argument("--no-ws", action="store_true", help="禁用 /ws 事件订阅（分段计时与热启动校验将缺失）")
    p.add_argument("--warm-load-threshold", type=float, default=5.0,
                   help="load_s 超过该阈值（秒）判定为发生了权重加载（非热态）")
    p.add_argument("--warm-first-step-ratio", type=float, default=1.5,
                   help="first_step_s / 高噪 step p50 超过该比值判定为含冷启动代价（非热态）")
    p.add_argument("--warmup-seed-offset", type=int, default=1000)
    p.add_argument("--retries", type=int, default=0, help="单条失败后的重试次数（记录 retry_count）")
    p.add_argument("--retry-sleep", type=float, default=5.0, help="重试前等待秒数")
    p.add_argument("--clear-queue", action="store_true",
                   help="队列非空时允许 interrupt + clear（仅限本次评测自己启动的 ComfyUI）")
    p.add_argument("--free-after", action="store_true", help="跑完后 POST /free 释放模型与显存")
    # 校验
    p.add_argument("--validate-workflow", action="store_true", help="只校验 workflow 模板后退出")
    p.add_argument("--no-validate", action="store_true", help="跳过 /object_info 校验（离线调试用）")
    p.add_argument("--expect-seed-count", type=int, default=2)
    args = p.parse_args(argv)

    items = load_manifest(args.manifest)
    os.makedirs(args.out, exist_ok=True)

    # 480p -> 832x480（Wan2.2 官方 480p 口径）
    res = {"480p": (832, 480), "720p": (1280, 720)}.get(args.resolution)
    width, height = res if res else (832, 480)

    steps = int(args.steps)
    split_step = min(max(int(round(steps * float(args.boundary))), 1), max(steps - 1, 1))
    params: Dict[str, Any] = {
        "steps": steps, "frames": int(args.frames), "fps": int(args.fps),
        "width": width, "height": height, "batch_size": int(args.batch_size),
        "cfg_high": float(args.cfg_high), "cfg_low": float(args.cfg_low),
        "shift": float(args.shift), "boundary": float(args.boundary),
        "split_step": split_step,
        "sampler": args.sampler, "scheduler": args.scheduler,
        "negative_prompt": args.negative_prompt, "lora": args.lora,
        "quant": args.quant,
        "timeout_s": float(args.timeout), "poll_s": float(args.poll_seconds),
    }

    if args.dry_run:
        print(f"[bench_t2v] dry-run manifest={args.manifest} n={len(items)} "
              f"task={args.task} quant={args.quant} res={args.resolution}({width}x{height}) "
              f"frames={args.frames} fps={args.fps} steps={args.steps} split_step={split_step} "
              f"cfg_high={args.cfg_high} cfg_low={args.cfg_low} shift={args.shift} "
              f"sampler={args.sampler} scheduler={args.scheduler} batch={args.batch_size} "
              f"warmup={args.warmup} retries={args.retries} comfyui={args.comfyui_url}")
        for it in items:
            print(f"  {it['prompt_id']} [{it.get('benchmark')}/{it.get('category')}] seed={it.get('seed')}")
        return 0

    if not args.workflow or not os.path.exists(args.workflow):
        print("[bench_t2v] 需提供 --workflow（Wan2.2 ComfyUI-GGUF workflow JSON 模板）",
              file=sys.stderr)
        return 1
    try:
        tpl, tpl_sha = _load_workflow(args.workflow)
    except Exception as e:  # noqa: BLE001
        print(f"[bench_t2v] workflow 模板解析失败: {args.workflow}: {e}", file=sys.stderr)
        return 1

    first_seed = int(items[0].get("seed", 0)) if items else 0
    probe_mapping = build_mapping(params, "<validate>", first_seed)

    client = ComfyClient(args.comfyui_url, tpl, poll_s=args.poll_seconds, timeout_s=args.timeout,
                        use_ws=not args.no_ws, warm_load_threshold_s=args.warm_load_threshold,
                        warm_first_step_ratio=args.warm_first_step_ratio)

    if args.validate_workflow:
        obj = None
        if not args.no_validate:
            if not client.ping():
                print(f"[bench_t2v] ComfyUI 不可达: {args.comfyui_url}", file=sys.stderr)
                return 1
            obj = client.object_info()
        rep = validate_workflow(tpl, probe_mapping, obj, args.quant, args.expect_seed_count)
        _print_report(rep)
        print(f"[bench_t2v] validate workflow={args.workflow} sha256={tpl_sha[:12]} "
              f"errors={len(rep['errors'])} warnings={len(rep['warnings'])}")
        return 1 if rep["errors"] else 0

    if not client.ping():
        print(f"[bench_t2v] ComfyUI 不可达: {args.comfyui_url}（先启动 ComfyUI 并加载 Wan2.2 workflow）",
              file=sys.stderr)
        return 1

    stats = client.system_stats()
    obj = None if args.no_validate else client.object_info()
    rep = validate_workflow(tpl, probe_mapping, obj, args.quant, args.expect_seed_count)
    _print_report(rep)
    if rep["errors"]:
        print("[bench_t2v] workflow 校验未通过，已中止（修模板或加 --no-validate）", file=sys.stderr)
        return 1

    # 队列前置检查：非空即视为上一档残留/他人任务，默认拒绝，只在 --clear-queue 时清空
    try:
        q = client.queue_state()
    except Exception as e:  # noqa: BLE001
        print(f"[bench_t2v] 读取 /queue 失败: {e}", file=sys.stderr)
        return 1
    queue_at_start = {"running": q["running"], "pending": q["pending"]}
    if q["running"] or q["pending"]:
        if args.clear_queue:
            print(f"[bench_t2v] 队列非空（running={q['running']} pending={q['pending']}），"
                  "按 --clear-queue 清空")
            client.clear_queue()
            queue_at_start["cleared"] = True
        else:
            print(f"[bench_t2v] ComfyUI 队列非空（running={q['running']} pending={q['pending']}）："
                  "疑似上一档残留或他人任务。确认归属后重跑并加 --clear-queue", file=sys.stderr)
            return 1

    sysinfo = (stats or {}).get("system") or {}
    devices = (stats or {}).get("devices") or []
    runtime = {
        "comfyui_url": args.comfyui_url,
        "comfyui_version": sysinfo.get("comfyui_version"),
        "python_version": sysinfo.get("python_version"),
        "os": sysinfo.get("os"),
        "devices": [{"name": d.get("name"), "type": d.get("type"), "index": d.get("index")}
                    for d in devices if isinstance(d, dict)],
        "workflow_path": os.path.abspath(args.workflow),
        "workflow_sha256": tpl_sha,
        "manifest": os.path.abspath(args.manifest),
        "n_items": len(items),
        "params": params,
        "warmup": int(args.warmup),
        "retries": int(args.retries),
        "queue_at_start": queue_at_start,
        "validate": rep,
        "client_id": client.client_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(args.out, "runtime.json"), "w", encoding="utf-8") as f:
        json.dump(runtime, f, ensure_ascii=False, indent=2)

    def _record(it: dict, st: Optional[dict], retry_count: int, error: Optional[str]) -> dict:
        return {
            "prompt_id": it["prompt_id"], "task": args.task,
            "benchmark": it.get("benchmark"), "category": it.get("category"),
            "prompt_text": it.get("prompt"), "seed": it.get("seed"),
            "quantization": args.quant, "resolution": args.resolution,
            "width": width, "height": height,
            "num_frames": args.frames, "fps": args.fps, "steps": args.steps,
            "split_step": split_step, "boundary": float(args.boundary),
            "cfg_high": float(args.cfg_high), "cfg_low": float(args.cfg_low),
            "shift": float(args.shift), "sampler": args.sampler, "scheduler": args.scheduler,
            "negative_prompt": args.negative_prompt, "lora": args.lora,
            "batch_size": int(args.batch_size),
            "warmup_runs": int(args.warmup), "warmup_e2e_s": None, "cold_minus_warm_s": None,
            "load_s": None, "text_encode_s": None,
            "denoise_high_noise_s": None, "denoise_low_noise_s": None,
            "expert_switch_s": None, "denoise_total_s": None, "denoise_step_s": None,
            "vae_decode_s": None, "save_s": None, "segment_source": None,
            "first_step_s": None, "denoise_step_p50_s": None, "denoise_step_p95_s": None,
            "denoise_high_step_p50_s": None, "denoise_high_step_p95_s": None,
            "denoise_low_step_p50_s": None, "denoise_low_step_p95_s": None,
            "loader_node_count": None, "is_warm": None, "warm_load_threshold_s": None,
            "warm_first_step_ratio": None, "first_step_ratio": None,
            "timing_source": None, "ws_event_count": None, "ws_error": None,
            "node_timings": None, "comfy_prompt_id": None,
            "end_to_end_s": None, "output_path": None, "output_sha256": None,
            "error": error, "retry_count": retry_count,
        }

    # ---- 预热（同参数，输出隔离，不计入 workload）----
    warmup_e2e: Optional[float] = None
    if args.warmup > 0 and items:
        wdir = os.path.join(args.out, "warmup")
        os.makedirs(wdir, exist_ok=True)
        for i in range(int(args.warmup)):
            it = items[0]
            wseed = int(it.get("seed", 0)) + int(args.warmup_seed_offset) + i
            wid = f"warmup_{i + 1:02d}"
            try:
                st = client.generate(str(it["prompt"]), wseed, params, wdir, wid)
                warmup_e2e = st["e2e_s"] if warmup_e2e is None else warmup_e2e
                line = json.dumps({"warmup_id": wid, "seed": wseed, **st},
                                  ensure_ascii=False, sort_keys=True)
                print(f"[bench_t2v] {wid} e2e={st['e2e_s']}s seed={wseed}", flush=True)
            except Exception as e:  # noqa: BLE001
                line = json.dumps({"warmup_id": wid, "seed": wseed, "error": str(e)},
                                  ensure_ascii=False, sort_keys=True)
                print(f"[bench_t2v] {wid} 预热失败: {str(e)[:120]}", flush=True)
            with open(os.path.join(wdir, "warmup.jsonl"), "a", encoding="utf-8") as f:
                f.write(line + "\n")

    # ---- 正式计时 ----
    ok = 0
    for it in items:
        prompt_id = it["prompt_id"]
        st = None
        err = None
        retry_count = 0
        for attempt in range(int(args.retries) + 1):
            try:
                st = client.generate(str(it["prompt"]), int(it["seed"]), params,
                                     args.out, prompt_id)
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = str(e)
                st = None
                if attempt < int(args.retries):
                    retry_count += 1
                    print(f"[bench_t2v] {prompt_id} 第 {attempt + 1} 次失败，重试: {err[:100]}",
                          flush=True)
                    time.sleep(max(0.0, float(args.retry_sleep)))
        rec = _record(it, st, retry_count, err)
        if st:
            for k in ("e2e_s", "output_path", "output_sha256", "comfy_prompt_id",
                      "node_timings", "segment_source") + _CHECK_KEYS:
                if k in st:
                    rec[k] = st[k]
            for k in _SEGMENT_KEYS + _STEP_KEYS:
                if k in st:
                    rec[k] = st[k]
            rec["end_to_end_s"] = st["e2e_s"]
            rec["warmup_e2e_s"] = warmup_e2e
            if warmup_e2e is not None:
                rec["cold_minus_warm_s"] = round(warmup_e2e - st["e2e_s"], 3)
            ok += 1
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        with open(os.path.join(args.out, f"{prompt_id}.json"), "w", encoding="utf-8") as f:
            f.write(line + "\n")
        if args.live_counters_file:
            with open(args.live_counters_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        status = "ok" if rec["error"] is None else f"err={rec['error'][:80]}"
        print(f"[bench_t2v] {prompt_id} e2e={rec['end_to_end_s']}s {status}", flush=True)

    if args.free_after:
        try:
            client.free_memory()
        except Exception as e:  # noqa: BLE001
            print(f"[bench_t2v] /free 失败（忽略）: {e}", flush=True)

    print(f"[bench_t2v] done n={len(items)} ok={ok}", flush=True)
    return 0 if ok > 0 or not items else 1


if __name__ == "__main__":
    raise SystemExit(main())
