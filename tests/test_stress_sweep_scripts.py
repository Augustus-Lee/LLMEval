# -*- coding: utf-8 -*-
"""资源竞争 sweep 脚本测试：文本线/生视频为口径静态测试，生图为真跑行为测试。"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestStressSweepScripts(unittest.TestCase):
    def test_all_sweeps_use_fixed_15_question_manifest(self):
        scripts = [
            ROOT / "tools/stress_sweep_15min.sh",
            ROOT / "tools/stress_sweep_35b_a3b.sh",
            ROOT / "tools/stress_sweep_mlx_gemma4.sh",
        ]
        for script in scripts:
            with self.subTest(script=script.name):
                text = script.read_text(encoding="utf-8")
                self.assertIn('SHARD_DIR="$HOME/AA/results/stress_shards_fixed15"', text)
                self.assertIn('SHARD_FILE="$SHARD_DIR/shard_01.jsonl"', text)
                self.assertIn('--manifest "$SHARD_FILE"', text)
                self.assertNotIn("SHARD_IDX", text)
                self.assertNotIn('shard_%02d.jsonl', text)

    def test_mlx_sweep_requires_fixed_manifest(self):
        text = (ROOT / "tools/stress_sweep_mlx_gemma4.sh").read_text(encoding="utf-8")
        self.assertIn('[ -f "$SHARD_FILE" ]', text)
        self.assertIn('shard_total=$(wc -l < "$SHARD_FILE"', text)
        self.assertIn('[ "$shard_total" = "15" ]', text)
        self.assertNotIn('shard_total=$(cat "$SHARD_DIR"/shard_', text)

    def test_t2v_prewarm_shares_bench_invocation_with_units(self):
        """生视频预热条必须与正式档走同一个 bench 调用（参数完全一致）。

        2026-12-15 sweep 复盘：预热条当时用 PREWARM_STEPS=10（正式档 20 步）且写死
        warmup/retries，baseline 因此成为全程内存最紧的一档（首 8 步 180–200s/it）。
        预热条与正式档现在共用 run_bench，不再保留独立调参开关。
        """
        text = (ROOT / "tools/stress_sweep_t2v.sh").read_text(encoding="utf-8")
        bs = chr(92)  # 反斜杠
        # 真正发起生成的调用只有 run_bench 一处（preflight 的 --validate-workflow 不生成）
        self.assertEqual(text.count("--live-counters-file"), 1)
        self.assertIn('run_bench "$PW/bench" "$PW/workload.jsonl" "$PW/bench.log"', text)
        self.assertIn('run_bench "$unit/bench" "$unit/workload.jsonl" "$unit/bench.log"', text)
        # 共享调用里的口径参数必须取自正式档变量
        self.assertIn('--steps "$STEPS" ' + bs, text)
        self.assertIn('--warmup "$WARMUP" ' + bs, text)
        self.assertIn('--retries "$RETRIES" ' + bs, text)
        # 不再保留预热条独立步数开关（变量不再被赋值或引用；注释里可提及历史），也不再写死 warmup / retries
        self.assertNotIn("$PREWARM_STEPS", text)
        self.assertNotIn("${PREWARM_STEPS}", text)
        self.assertNotIn('PREWARM_STEPS="${', text)
        self.assertNotIn("--warmup 0 " + bs, text)
        self.assertNotIn("--retries 0 " + bs, text)

    def test_deferred_launcher_does_not_override_prewarm_params(self):
        text = (ROOT / "tools/deferred_sweep_wan22_t2v.sh").read_text(encoding="utf-8")
        self.assertNotIn("PREWARM_STEPS", text)
        self.assertIn("export WARMUP PREWARM RETRIES", text)

    def test_t2v_sweep_has_memory_guard(self):
        """生视频 sweep 必须带档前门槛 / 档内看门狗 / 档后判据，并真正接进档位循环。"""
        text = (ROOT / "tools/stress_sweep_t2v.sh").read_text(encoding="utf-8")
        for knob in ("MEM_GUARD", "MEM_GATE", "GATE_MIN_AVAIL_GIB", "GATE_MAX_WIRED_GIB",
                     "GATE_WAIT_S", "GATE_FREE_ON_TIMEOUT", "GATE_ON_FAIL", "MEM_WATCHDOG",
                     "WATCHDOG_AVAIL_GIB", "WATCHDOG_HOLD_S", "MAX_SWAPIN_PAGES",
                     "MAX_EXCESS_S", "MAX_TIER_RETRY", "RETRY_COOLDOWN_S"):
            self.assertIn(f'{knob}="${{{knob}:-', text, f"{knob} 未做成可覆盖")
        # 总开关默认 low（尽量不干预），三档预设齐全
        self.assertIn('MEM_GUARD="${MEM_GUARD:-low}"', text)
        for preset in ("off)", "low)", "strict)"):
            self.assertIn(preset, text)
        # 门槛最终不满足：warn 继续开跑 / skip 放弃该档
        self.assertIn('[ "$GATE_ON_FAIL" = "warn" ]', text)
        for fn in ("mem_avail_gib()", "mem_wired_gib()", "mem_gate_wait()",
                   "mem_watchdog()", "tier_mem_metrics()"):
            self.assertIn(fn, text, f"缺函数 {fn}")
        # 三个环节都要在档位循环里被调用
        self.assertIn('mem_gate_wait "${dim}_${tier}"', text)
        self.assertIn('mem_watchdog "$unit" &', text)
        self.assertIn('metrics=$(tier_mem_metrics "$unit")', text)
        # 污染现场保留目录用 contaminated_ 前缀，报告脚本按 <dim>_<tier> 解析时自动跳过
        self.assertIn('contaminated_${dim}_${tier}_', text)
        # 看门狗只 interrupt 当前任务，不按名杀进程
        self.assertIn('"$COMFYUI_URL/interrupt"', text)
        self.assertNotIn("pkill", text)
        self.assertNotIn("killall", text)

    def test_t2v_sweep_supports_single_unit_mode(self):
        """SWEEP_MODE=units + UNITS="<dim> <tier> ..." 只跑指定档位（定向验证 / 污染档重跑）。"""
        text = (ROOT / "tools/stress_sweep_t2v.sh").read_text(encoding="utf-8")
        self.assertIn('[ "$SWEEP_MODE" = "units" ]', text)
        self.assertIn("set -- $UNITS", text)
        self.assertIn('run_dim "$1" "$2"', text)
        self.assertIn('if [ -z "${UNITS:-}" ]', text)

    def test_deferred_launcher_kills_memory_hogs_safely(self):
        """延迟启动器清场时可停 Splash / pair-bench 等常驻进程，但必须精确且可关闭。"""
        text = (ROOT / "tools/deferred_sweep_wan22_t2v.sh").read_text(encoding="utf-8")
        for knob in ("KILL_EXTRA", "KILL_COMM", "KILL_ARGS", "KILL_ARGS_ALL"):
            self.assertIn(f'{knob}="${{{knob}:-', text, f"{knob} 未做成可覆盖")
        self.assertIn('KILL_EXTRA="${KILL_EXTRA:-1}"', text)
        self.assertIn("nvpair-*", text)
        self.assertIn("kill_extra_procs() {", text)
        self.assertIn("kill_extra_procs", text.split("# ---------------- 3) preflight")[0])
        # 只按进程短名 / python 关键字匹配；自身与祖先链、sshd、powermetrics 一律跳过
        self.assertIn("ps -Ao pid=,ucomm=,args=", text)
        self.assertIn('case "$vcomm" in sshd*|launchd|kernel_task|powermetrics) continue ;; esac', text)
        self.assertIn('local skip=" $$ " pid ppid', text)
        # dry 模式只预览不杀；TERM 不退才升级 SIGKILL
        self.assertIn('if [ "$KILL_EXTRA" = "dry" ]; then', text)
        self.assertIn("kill -9", text)


# ---------------------------------------------------------------------------
# 生图 sweep（tools/stress_sweep_t2i.sh v2）：用假 PY 真跑脚本，验证行为而非源码文本
# ---------------------------------------------------------------------------

_FAKE_PY = r'''#!__PYTHON__
import json, os, sys, time

argv = sys.argv[1:]
log = os.environ.get("FAKE_PY_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(argv, ensure_ascii=False) + "\n")

if argv and argv[0] == "-c":
    # sweep 用 "$PY" -c 读 workload.jsonl 算 excess → 这类片段必须真跑；
    # preflight 的 `import numpy, mlx.core` 探测则直接放行。
    if len(argv) > 1 and "excess_s" in argv[1]:
        os.execv(__PYTHON_REPR__, [__PYTHON_REPR__, "-c", argv[1]] + argv[2:])
    sys.exit(0)

if argv and argv[0].endswith("mflux_server.py"):
    # 常驻服务替身：真跑（真 HTTP，标准库），不依赖 mflux
    os.execv(__PYTHON_REPR__, [__PYTHON_REPR__] + argv)

if argv and argv[0].endswith("bench_t2i.py"):
    if "--dry-run" in argv:
        sys.exit(0)

    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    out = opt("--out")
    counters = opt("--live-counters-file")
    if out:
        os.makedirs(out, exist_ok=True)
    if counters:
        os.makedirs(os.path.dirname(counters) or ".", exist_ok=True)
        n = int(os.environ.get("FAKE_BENCH_N", "10"))
        with open(counters, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({
                    "prompt_id": "p%02d" % i, "task": "t2i", "error": None,
                    "end_to_end_s": 1.0, "steps": 30,
                    "denoise_total_s": 100.0, "denoise_step_p50_s": 3.0,
                    "excess_s": 1.0,
                }, ensure_ascii=False) + "\n")
    time.sleep(float(os.environ.get("FAKE_BENCH_SLEEP", "0")))
    sys.exit(0)

if argv and argv[0].endswith("snapshot_t2i_env.py"):
    os.execv(__PYTHON_REPR__, [__PYTHON_REPR__] + argv)

sys.exit(0)
'''


class TestT2iSweep(unittest.TestCase):
    """真跑 stress_sweep_t2i.sh（假 PY + 临时产物），验证档位循环 / 口径参数 / 内存保护行为。"""

    SCRIPT = ROOT / "tools/stress_sweep_t2i.sh"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t2i_sweep_"))
        self.log = self.tmp / "py_calls.jsonl"
        self.model = self.tmp / "model"
        (self.model / "transformer").mkdir(parents=True)
        (self.model / "transformer" / "w.safetensors").write_bytes(b"weights")
        (self.model / "config.json").write_text('{"a": 1}', encoding="utf-8")
        self.manifest = self.tmp / "manifest.jsonl"
        self.manifest.write_text(
            "".join(json.dumps({"prompt_id": "p%02d" % i, "prompt": "x %d" % i, "seed": 42 + i}) + "\n"
                    for i in range(6)), encoding="utf-8")
        self.cal = self.tmp / "cal.json"
        self.cal.write_text('{"workers": [1, 2]}', encoding="utf-8")
        self.artifacts = self.tmp / "artifacts"
        self.artifacts.mkdir()
        self.fake_py = self.tmp / "fake_python"
        body = (_FAKE_PY.replace("__PYTHON_REPR__", repr(sys.executable))
                .replace("__PYTHON__", sys.executable))
        self.fake_py.write_text(body, encoding="utf-8")
        self.fake_py.chmod(0o755)

    def _env(self, **over):
        env = dict(os.environ)
        env.update({
            "PY": str(self.fake_py),
            "FAKE_PY_LOG": str(self.log),
            "MANIFEST": str(self.manifest),
            "CALIBRATION_FILE": str(self.cal),
            "ARTIFACT_ROOT": str(self.artifacts),
            "PM_FILE": str(self.tmp / "pm.txt"),
            "MODEL_PATH": str(self.model),
            "MODEL_REPO": "Qwen/Qwen-Image",
            "MODEL_REVISION": "ea93a423",
            "SWEEP_MODE": "units",
            "UNITS": "baseline 0",
            "COOLDOWN_S": "0",
            "STRESSOR_SETTLE_S": "0",
            "STOP_SETTLE_S": "0",
            "STOP_ON_FAIL": "0",
        })
        for k, v in over.items():
            env[k] = str(v)
        return env

    def _run(self, **over):
        return subprocess.run(["bash", str(self.SCRIPT)], capture_output=True, text=True,
                              env=self._env(**over), cwd=str(ROOT), timeout=180)

    def _calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _bench_calls(self, dry_run=False):
        out = []
        for argv in self._calls():
            if argv and argv[0].endswith("bench_t2i.py") and (("--dry-run" in argv) == dry_run):
                out.append(argv)
        return out

    @staticmethod
    def _opts(argv):
        d = {}
        i = 0
        while i < len(argv):
            if argv[i].startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                d[argv[i]] = argv[i + 1]
                i += 2
            else:
                i += 1
        return d

    def _read_jsonl(self, path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def _out_dir(self):
        dirs = sorted(self.artifacts.glob("stress_sweep_t2i_*"))
        self.assertEqual(len(dirs), 1, f"产物目录数量异常: {dirs}")
        return dirs[0]

    def _run_log(self):
        return (self._out_dir() / "run.log").read_text(encoding="utf-8")

    # ---- 口径参数 --------------------------------------------------------

    def test_bench_invocation_carries_explicit_model_path_and_params(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._bench_calls()
        self.assertEqual(len(calls), 1, self._calls())
        o = self._opts(calls[0])
        self.assertEqual(o["--model-path"], str(self.model))
        self.assertEqual(o["--model-repo"], "Qwen/Qwen-Image")
        self.assertEqual(o["--model-revision"], "ea93a423")
        self.assertEqual(o["--quant"], "8bit")
        self.assertEqual(o["--resolution"], "1024x1024")
        self.assertEqual(o["--steps"], "20")
        self.assertEqual(o["--guidance"], "4.0")
        self.assertEqual(o["--scheduler"], "linear")
        self.assertEqual(o["--negative-prompt"], " ")
        self.assertEqual(o["--batch-size"], "1")
        self.assertEqual(o["--warmup"], "1")
        self.assertTrue(o["--live-counters-file"].endswith("/baseline_0/workload.jsonl"))
        self.assertTrue(o["--out"].endswith("/baseline_0/bench"))
        # preflight 必须用 --dry-run 先验清单与口径（不加载权重）
        self.assertEqual(len(self._bench_calls(dry_run=True)), 1)

    def test_default_manifest_steps_and_expect_n(self):
        # 不覆盖 MANIFEST / EXPECT_N / STEPS：默认必须走 6 题清单 + 20 步
        env = self._env()
        for k in ("MANIFEST", "EXPECT_N", "STEPS"):
            env.pop(k, None)
        r = subprocess.run(["bash", str(self.SCRIPT)], capture_output=True, text=True,
                           env=env, cwd=str(ROOT), timeout=180)
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._bench_calls()
        self.assertEqual(len(calls), 1, self._calls())
        o = self._opts(calls[0])
        self.assertEqual(o["--steps"], "20")
        self.assertTrue(o["--manifest"].endswith("results/t2i_fixed6_v2.jsonl"), o["--manifest"])

    def test_no_sweep_level_prewarm_dir(self):
        # in_process（默认旧口径）：mflux 每档新进程 → 预热图由 bench 在档内出；
        # sweep 不得有 prewarm 阶段（resident 模式的 sweep 级预热条另有测试）
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        for argv in self._bench_calls():
            self.assertNotIn("prewarm", self._opts(argv).get("--out", ""))

    def test_env_json_records_model_and_params(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        env = json.loads((self._out_dir() / "env.json").read_text(encoding="utf-8"))
        self.assertEqual(env["model"]["path"], str(self.model))
        self.assertTrue(env["model"]["exists"])
        self.assertEqual(env["model"]["repo"], "Qwen/Qwen-Image")
        self.assertEqual(env["model"]["revision"], "ea93a423")
        self.assertTrue(any(f["path"].endswith("w.safetensors") for f in env["model"]["files"]))
        self.assertEqual(env["params"]["steps"], 20)
        self.assertEqual(env["params"]["resolution"], "1024x1024")
        self.assertEqual(env["params"]["warmup"], 1)
        self.assertIsNotNone(env["manifest"]["sha256"])
        self.assertTrue(env["calibration_file"]["exists"])

    # ---- 前置检查 --------------------------------------------------------

    def test_aborts_when_model_dir_missing(self):
        r = self._run(MODEL_PATH=str(self.tmp / "nope"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("权重", r.stderr + r.stdout)
        self.assertEqual(self._bench_calls(), [])

    def test_aborts_when_manifest_line_count_wrong(self):
        self.manifest.write_text(
            "".join(json.dumps({"prompt_id": "p%02d" % i, "prompt": "x", "seed": i}) + "\n"
                    for i in range(5)), encoding="utf-8")
        r = self._run()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("6", r.stderr + r.stdout)
        self.assertEqual(self._bench_calls(), [])

    # ---- 档位 ------------------------------------------------------------

    def test_full_mode_runs_13_tiers_without_baseline_recheck(self):
        r = self._run(SWEEP_MODE="full")
        self.assertEqual(r.returncode, 0, r.stderr)
        units = [Path(self._opts(a)["--out"]).parent.name for a in self._bench_calls()]
        expected = ["baseline_0"] + [f"{d}_{t}" for d in ("cpu", "gpu", "bandwidth") for t in (20, 40, 60, 80)]
        self.assertEqual(sorted(units), sorted(expected))
        self.assertEqual(len(units), 13)
        self.assertFalse(any("recheck" in u for u in units))
        self.assertIn("units_ok=13", self._run_log())

    def test_smoke_mode_runs_four_key_tiers(self):
        r = self._run(SWEEP_MODE="smoke")
        self.assertEqual(r.returncode, 0, r.stderr)
        units = sorted(Path(self._opts(a)["--out"]).parent.name for a in self._bench_calls())
        self.assertEqual(units, ["bandwidth_60", "baseline_0", "cpu_60", "gpu_60"])

    # ---- 内存保护 --------------------------------------------------------

    # ---- 内存观测：只记录、不拦截（2026-12-21 决定）------------------------

    def test_gate_records_but_does_not_skip_tier(self):
        # 门槛不满足也照常开跑；结果只写 run.log 与 mem_metrics.json
        r = self._run(GATE_MIN_AVAIL_GIB="999999")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self._bench_calls()), 1)
        self.assertIn("units_ok=1", self._run_log())
        metrics = json.loads((self._out_dir() / "baseline_0" / "mem_metrics.json")
                             .read_text(encoding="utf-8"))
        self.assertEqual(metrics["mode"], "record_only")
        self.assertIs(metrics["gate"]["met"], False)
        self.assertIn("gate_unmet", metrics["flags"])

    def test_watchdog_records_but_does_not_kill(self):
        r = self._run(WATCHDOG_AVAIL_GIB="999999", WATCHDOG_HOLD_S="0", WATCHDOG_POLL_S="1",
                      FAKE_BENCH_SLEEP="20")
        self.assertEqual(r.returncode, 0, r.stderr)
        unit = self._out_dir() / "baseline_0"
        self.assertTrue(unit.is_dir())                       # 单元没被改名/移走
        self.assertEqual(len(self._read_jsonl(unit / "workload.jsonl")), 10)   # bench 正常跑完
        self.assertIn("bench_rc=0", self._run_log())
        self.assertTrue((unit / "watchdog.low_mem_observed").exists())
        self.assertEqual(list(self._out_dir().glob("contaminated_*")), [])
        metrics = json.loads((unit / "mem_metrics.json").read_text(encoding="utf-8"))
        self.assertIs(metrics["watchdog_low_mem_observed"], True)
        self.assertIn("watchdog_low_mem", metrics["flags"])

    def test_no_contaminated_dir_and_no_retry_when_thresholds_exceeded(self):
        r = self._run(SWEEP_MODE="full", MAX_EXCESS_S="0", MAX_EXCESS_MEAN_S="0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self._bench_calls()), 13)       # 每档只跑一次，不重跑
        self.assertEqual(list(self._out_dir().glob("contaminated_*")), [])
        files = sorted(self._out_dir().glob("*/mem_metrics.json"))
        self.assertEqual(len(files), 13)
        m = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(m["mode"], "record_only")
        self.assertIn("excess_over", m["flags"])
        self.assertNotIn("mem_contaminated.json", files[0].read_text(encoding="utf-8"))

    def test_mem_guard_env_is_ignored_with_warning(self):
        r = self._run(MEM_GUARD="strict")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(self._bench_calls()), 1)
        self.assertIn("MEM_GUARD", self._run_log())

    def test_no_name_based_kill(self):
        # 红线：不得按名杀进程；且只记录不拦截 → 不得再对 bench 进程发信号
        text = self.SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("pkill", text)
        self.assertNotIn("killall", text)
        self.assertNotIn('kill -TERM "$bench_pid"', text)
        self.assertNotIn('kill -KILL "$bench_pid"', text)


class _T2iSweepResidentMixin:
    """RUNTIME_MODE=resident（方案 A）：常驻服务生命周期 / prewarm / 客户端参数 / 门禁默认。

    复用 TestT2iSweep 的假 PY 装置；服务用「假 mflux_server.py」替身（真 HTTP，标准库），
    由 FAKE_SERVER_FILE 注入。不依赖 mflux / MLX。
    注意：用 Mixin 而非继承 TestT2iSweep，避免把 in_process 用例重复跑一遍。
    """

    def _env(self, **over):
        env = super()._env(**over)
        env["RUNTIME_MODE"] = "resident"
        env["FAKE_SERVER_FILE"] = str(self._fake_server())
        env["FAKE_SERVER_LOG"] = str(self.tmp / "fake_server_requests.jsonl")
        env["SERVER_START_TIMEOUT_S"] = "30"
        # 随机空闲端口：避免与真实服务/并行测试撞端口
        import socket
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            env["SERVER_PORT"] = str(sk.getsockname()[1])
        env.setdefault("PREWARM", "0")   # 多数测试聚焦档位行为；prewarm 专项测试显式开
        return env

    def _fake_server(self):
        """真 HTTP 假服务：/health 指纹与 sweep 参数一致；记录请求供断言。"""
        path = self.tmp / "fake_mflux_server.py"
        if path.exists():
            return path
        path.write_text(_FAKE_SERVER.replace("__PYTHON__", sys.executable), encoding="utf-8")
        return path

    def _server_requests(self):
        log = self.tmp / "fake_server_requests.jsonl"
        if not log.exists():
            return []
        return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]

    # ---- 服务生命周期 ------------------------------------------------------

    def test_server_started_once_and_bench_gets_server_url(self):
        r = self._run(SWEEP_MODE="full")
        self.assertEqual(r.returncode, 0, r.stderr)
        starts = [a for a in self._calls() if a and a[0].endswith("mflux_server.py")]
        self.assertEqual(len(starts), 1, "服务只能启动一次（常驻）")
        o = self._opts(starts[0])
        self.assertEqual(o["--model-path"], str(self.model))
        self.assertEqual(o["--quant"], "8bit")
        self.assertEqual(o["--steps"], "20")
        self.assertEqual(o["--host"], "127.0.0.1")
        calls = self._bench_calls()
        self.assertEqual(len(calls), 13)
        for argv in calls:
            opts = self._opts(argv)
            self.assertIn("--server-url", opts)
            self.assertTrue(opts["--server-url"].startswith("http://127.0.0.1:"))
        self.assertIn("units_ok=13", self._run_log())

    def test_server_stopped_via_shutdown_after_sweep(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        paths = [q["path"] for q in self._server_requests()]
        self.assertIn("/shutdown", paths)
        self.assertIn("[server] 停止常驻服务", self._run_log())

    def test_prewarm_runs_same_params_before_tiers(self):
        r = self._run(PREWARM="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._bench_calls()
        self.assertEqual(len(calls), 2)   # prewarm + baseline_0
        pw = self._opts(calls[0])
        unit = self._opts(calls[1])
        self.assertIn("/prewarm/bench", pw["--out"])
        # 完全同参（除输出路径 / counters）
        for key in ("--model-path", "--quant", "--resolution", "--steps", "--guidance",
                    "--scheduler", "--negative-prompt", "--batch-size", "--warmup"):
            self.assertEqual(pw[key], unit[key], key)
        self.assertIn("[prewarm] ok", self._run_log())

    def test_prewarm_n_limits_prewarm_manifest_and_warmup(self):
        """PREWARM_N=1：预热条只跑清单首题（warmup=0），正式档参数不受影响。"""
        r = self._run(PREWARM="1", PREWARM_N="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        calls = self._bench_calls()
        self.assertEqual(len(calls), 2)   # prewarm + baseline_0
        pw = self._opts(calls[0])
        unit = self._opts(calls[1])
        self.assertIn("/prewarm/bench", pw["--out"])
        self.assertTrue(pw["--manifest"].endswith("/prewarm/manifest_prewarm.jsonl"), pw["--manifest"])
        self.assertEqual(pw["--warmup"], "0")
        # 预热清单 = 原清单首行
        pw_manifest = Path(pw["--manifest"]).read_text(encoding="utf-8").splitlines()
        self.assertEqual(pw_manifest, [self.manifest.read_text(encoding="utf-8").splitlines()[0]])
        # 正式档不受影响
        self.assertEqual(unit["--warmup"], "1")
        self.assertEqual(unit["--manifest"], str(self.manifest))
        # 其余口径参数仍完全同参
        for key in ("--model-path", "--quant", "--resolution", "--steps", "--guidance",
                    "--scheduler", "--negative-prompt", "--batch-size"):
            self.assertEqual(pw[key], unit[key], key)
        env = json.loads((self._out_dir() / "env.json").read_text(encoding="utf-8"))
        self.assertEqual(env["params"]["prewarm_n"], "1")
        self.assertIn("[prewarm] ok", self._run_log())

    def test_prewarm_n_rejects_non_positive_integer(self):
        r = self._run(PREWARM="1", PREWARM_N="0")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("PREWARM_N", r.stderr)

    def test_gate_default_relaxed_to_12_in_resident(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        m = json.loads((self._out_dir() / "baseline_0" / "mem_metrics.json")
                       .read_text(encoding="utf-8"))
        self.assertEqual(m["gate"]["min_avail_gib"], 12)

    def test_gate_explicit_env_still_wins(self):
        r = self._run(GATE_MIN_AVAIL_GIB="20")
        self.assertEqual(r.returncode, 0, r.stderr)
        m = json.loads((self._out_dir() / "baseline_0" / "mem_metrics.json")
                       .read_text(encoding="utf-8"))
        self.assertEqual(m["gate"]["min_avail_gib"], 20)

    def test_env_json_records_runtime_mode_and_server(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stderr)
        env = json.loads((self._out_dir() / "env.json").read_text(encoding="utf-8"))
        self.assertEqual(env["params"]["runtime_mode"], "resident")
        self.assertTrue(env["params"]["server_url"].startswith("http://127.0.0.1:"))

    def test_watchdog_interrupt_opt_in_posts_interrupt(self):
        r = self._run(WATCHDOG_AVAIL_GIB="999999", WATCHDOG_HOLD_S="0", WATCHDOG_POLL_S="1",
                      FAKE_BENCH_SLEEP="15", RESIDENT_WATCHDOG_INTERRUPT="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        unit = self._out_dir() / "baseline_0"
        self.assertTrue((unit / "watchdog.interrupt_sent").exists())
        self.assertIn("/interrupt", [q["path"] for q in self._server_requests()])

    def test_watchdog_default_does_not_interrupt(self):
        r = self._run(WATCHDOG_AVAIL_GIB="999999", WATCHDOG_HOLD_S="0", WATCHDOG_POLL_S="1",
                      FAKE_BENCH_SLEEP="15")
        self.assertEqual(r.returncode, 0, r.stderr)
        unit = self._out_dir() / "baseline_0"
        self.assertFalse((unit / "watchdog.interrupt_sent").exists())
        self.assertNotIn("/interrupt", [q["path"] for q in self._server_requests()])


class TestT2iSweepResident(_T2iSweepResidentMixin, TestT2iSweep):
    pass


_FAKE_SERVER = r"""#!__PYTHON__
# 假 mflux_server：真 HTTP（标准库），/health 指纹取自启动参数；请求记录到 FAKE_SERVER_LOG。
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

argv = sys.argv[1:]
def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default

log = os.environ.get("FAKE_SERVER_LOG") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "fake_server_requests.jsonl")
port = int(opt("--port", "18092"))
params = {"model_path": opt("--model-path"), "quant": opt("--quant"),
          "resolution": opt("--resolution"), "steps": int(opt("--steps", "20")),
          "guidance": float(opt("--guidance", "4.0")), "scheduler": opt("--scheduler"),
          "negative_prompt": opt("--negative-prompt", " ")}

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def _record(self):
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"path": self.path, "method": self.command}) + "\n")
    def do_GET(self):
        self._record()
        if self.path == "/health":
            self._send(200, {"ok": True, "params": params, "pid": os.getpid(),
                             "protocol": 1, "model_load_s": 0.1})
        else:
            self._send(404, {"error": "nf"})
    def do_POST(self):
        self._record()
        n = int(self.headers.get("Content-Length") or 0)
        if n: self.rfile.read(n)
        if self.path == "/shutdown":
            self._send(200, {"shutting_down": True})
            threading.Thread(target=httpd.shutdown, daemon=True).start()
        elif self.path == "/interrupt":
            self._send(200, {"interrupted": True})
        else:
            self._send(200, {})

httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
pid_file = opt("--pid-file")
if pid_file:
    with open(pid_file, "w") as f: f.write(str(os.getpid()) + "\n")
print("fake server ready", flush=True)
httpd.serve_forever(poll_interval=0.1)
"""


class TestSnapshotT2iEnv(unittest.TestCase):
    SCRIPT = ROOT / "tools/snapshot_t2i_env.py"

    def _run(self, **over):
        d = Path(tempfile.mkdtemp(prefix="snap_t2i_"))
        model = d / "model"
        (model / "transformer").mkdir(parents=True)
        (model / "transformer" / "w.safetensors").write_bytes(b"weights")
        (model / "config.json").write_text('{"a": 1}', encoding="utf-8")
        manifest = d / "manifest.jsonl"
        manifest.write_text('{"prompt_id": "a"}\n', encoding="utf-8")
        cal = d / "cal.json"
        cal.write_text('{"x": 1}', encoding="utf-8")
        out = d / "env.json"
        argv = [sys.executable, str(self.SCRIPT), "--out", str(out), "--repo", str(ROOT),
                "--manifest", str(manifest), "--calibration-file", str(cal),
                "--model-path", str(model), "--model-repo", "Qwen/Qwen-Image",
                "--model-revision", "ea93a423", "--params-json", '{"steps": 30}']
        for k, v in over.items():
            argv.append(k)
            if v is not None:
                argv.append(str(v))
        r = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(out.read_text(encoding="utf-8"))

    def test_records_model_files_manifest_and_params(self):
        env = self._run()
        self.assertEqual(env["model"]["path"].split("/")[-1], "model")
        self.assertTrue(env["model"]["exists"])
        self.assertEqual(env["model"]["repo"], "Qwen/Qwen-Image")
        files = {Path(f["path"]).name: f for f in env["model"]["files"]}
        self.assertIn("w.safetensors", files)
        self.assertIn("config.json", files)
        self.assertEqual(files["w.safetensors"]["size_bytes"], len(b"weights"))
        self.assertIsNone(files["w.safetensors"].get("sha256"))     # 默认不算 sha256
        self.assertIsNotNone(env["manifest"]["sha256"])
        self.assertTrue(env["calibration_file"]["exists"])
        self.assertEqual(env["params"]["steps"], 30)
        for key in ("mflux_version", "mlx_version", "numpy_version"):
            self.assertIn(key, env)

    def test_hash_weights_adds_sha256(self):
        env = self._run(**{"--hash-weights": None})
        files = {Path(f["path"]).name: f for f in env["model"]["files"]}
        self.assertEqual(files["w.safetensors"]["sha256"],
                         hashlib.sha256(b"weights").hexdigest())

    def test_missing_model_dir_is_recorded_not_fatal(self):
        d = Path(tempfile.mkdtemp(prefix="snap_t2i_missing_"))
        out = d / "env.json"
        r = subprocess.run(
            [sys.executable, str(self.SCRIPT), "--out", str(out), "--repo", str(ROOT),
             "--model-path", str(d / "nope")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        env = json.loads(out.read_text(encoding="utf-8"))
        self.assertFalse(env["model"]["exists"])
        self.assertEqual(env["model"]["files"], [])


if __name__ == "__main__":
    unittest.main()
