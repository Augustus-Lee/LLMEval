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


if __name__ == "__main__":
    unittest.main()
