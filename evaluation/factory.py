# -*- coding: utf-8 -*-
"""Trimmed evaluator factory for LLMEval resource-contention benchmarks.

Keeps only the six datasets used by the fixed 15-question manifest:
GPQA / MMLUPro / MATH500 / ARCC / GSM8K / MMLU.
"""
from enum import Enum
from typing import Optional, Dict, Any

from evaluation.ARCC import ARCCEvaluator
from evaluation.GPQA import GPQAEvaluator
from evaluation.GSM8K import GSM8KEvaluator
from evaluation.MATH500 import MATH500Evaluator
from evaluation.MMLU import MMLUEvaluator
from evaluation.MMLUPro import MMLUProEvaluator


class Benchmark(Enum):
    GPQA = "gpqa"
    MMLUPRO = "mmlupro"
    MATH500 = "math500"
    ARCC = "arcc"
    GSM8K = "gsm8k"
    MMLU = "mmlu"


class EvaluatorFactory:
    def __init__(self, max_workers: int = 8, mode: str = "test",
                 grader_cache_config: Optional[Dict[str, Any]] = None):
        self.max_workers = max_workers
        assert mode in ["test", "full"], f"Invalid mode: {mode}, mode should be in ['test', 'full']"
        self.mode = mode
        self.grader_cache_config = grader_cache_config

    def get_evaluator(self, task: str | Benchmark):
        if isinstance(task, str):
            task = Benchmark(task)

        if not isinstance(task, Benchmark):
            raise TypeError(f"Invalid task type: {type(task)}, task: {task}")

        if task == Benchmark.GPQA:
            return GPQAEvaluator()
        elif task == Benchmark.MMLUPRO:
            return MMLUProEvaluator(split="test")
        elif task == Benchmark.MATH500:
            return MATH500Evaluator()
        elif task == Benchmark.ARCC:
            return ARCCEvaluator()
        elif task == Benchmark.GSM8K:
            return GSM8KEvaluator()
        elif task == Benchmark.MMLU:
            return MMLUEvaluator(split="test")
        else:
            raise ValueError(f"Invalid task: {task}")
