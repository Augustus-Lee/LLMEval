# -*- coding: utf-8 -*-
"""资源竞争 sweep 脚本的题目口径静态测试。"""
from pathlib import Path
import unittest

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


if __name__ == "__main__":
    unittest.main()
