# -*- coding: utf-8 -*-
"""resource_stressor：带宽 GPU worker 的 MLX 缓冲缓存上限与内存统计。

`_gpu_stream_worker` 每轮新分配一个 buf_bytes 的 out；这里用假 mlx.core 验证防御性约束：
缓存上限被设为 2×buf_bytes、门控空闲期按 _MLX_CLEAR_EVERY 轮 clear_cache()、status 能读到
MLX 内存统计；不依赖真 MLX。（2026-12-15 单跑压测：新旧版实测带宽与内存占用无差异，
sweep 中 bandwidth_60 的 +16GiB wired 尖峰不是压测自身分配。）
"""
import os
import sys
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import resource_stressor as rs  # noqa: E402


class _Arr:
    def __add__(self, other):  # noqa: D105
        return _Arr()


def _fake_mlx(stop_evt, stop_after):
    calls = {"cache_limit": [], "clear": 0, "eval": 0}
    core = types.ModuleType("mlx.core")
    core.random = types.SimpleNamespace(normal=lambda shape: _Arr())
    core.eval = lambda x: _bump(calls, stop_evt, stop_after)
    core.set_cache_limit = lambda n: calls["cache_limit"].append(n)
    core.clear_cache = lambda: calls.__setitem__("clear", calls["clear"] + 1)
    core.get_active_memory = lambda: 1 << 20
    core.get_cache_memory = lambda: 2 << 20
    core.get_peak_memory = lambda: 3 << 20
    pkg = types.ModuleType("mlx")
    pkg.core = core
    return pkg, core, calls


def _bump(calls, stop_evt, stop_after):
    calls["eval"] += 1
    if calls["eval"] >= stop_after:
        stop_evt.set()


class GpuStreamWorkerTest(unittest.TestCase):
    def test_cache_limit_and_periodic_clear(self):
        stop = threading.Event()
        gate = threading.Event()
        gate.set()
        pkg, _core, calls = _fake_mlx(stop, stop_after=200)
        buf_bytes = 64 << 20
        counter = [0]
        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": pkg.core}):
            t = threading.Thread(target=rs._gpu_stream_worker,
                                 args=(stop, gate, counter, buf_bytes), daemon=True)
            t.start()
            t.join(timeout=10)
        self.assertFalse(t.is_alive(), "worker 未按 stop_evt 退出")
        # 缓存池最多留 2 个 out 缓冲
        self.assertEqual(calls["cache_limit"], [2 * buf_bytes])
        # 200 轮 → 第 65/129/193 轮开头各清一次
        self.assertEqual(calls["clear"], 200 // rs._MLX_CLEAR_EVERY)
        n = buf_bytes // 4
        self.assertEqual(counter[0], 200 * 3 * n * 4)

    def test_no_cache_limit_api_is_tolerated(self):
        """老版本 MLX 没有 set_cache_limit / clear_cache 时不能崩。"""
        stop = threading.Event()
        gate = threading.Event()
        gate.set()
        pkg, core, calls = _fake_mlx(stop, stop_after=5)
        del core.set_cache_limit
        del core.clear_cache
        counter = [0]
        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": core}):
            t = threading.Thread(target=rs._gpu_stream_worker,
                                 args=(stop, gate, counter, 8 << 20), daemon=True)
            t.start()
            t.join(timeout=10)
        self.assertFalse(t.is_alive())
        self.assertEqual(calls["eval"], 5)
        self.assertEqual(calls["clear"], 0)


class MlxMemStatsTest(unittest.TestCase):
    def test_returns_mib_fields(self):
        stop = threading.Event()
        pkg, core, _calls = _fake_mlx(stop, stop_after=1)
        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": core}):
            stats = rs._mlx_mem_stats()
        self.assertEqual(stats, {"mlx_active_mib": 1.0, "mlx_cache_mib": 2.0,
                                 "mlx_peak_mib": 3.0})

    def test_missing_mlx_returns_empty(self):
        with mock.patch.dict(sys.modules, {"mlx": None, "mlx.core": None}):
            self.assertEqual(rs._mlx_mem_stats(), {})


if __name__ == "__main__":
    unittest.main()
