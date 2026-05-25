"""Experiment infrastructure for grokking-attention."""

from src.experiments.config import Condition, ExperimentResult, RunResult
from src.experiments.runner import run_experiment

__all__ = [
    "Condition",
    "ExperimentResult",
    "RunResult",
    "run_experiment",
]
