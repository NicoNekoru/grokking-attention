"""Core dataclasses for the experiment system.

These define the invariant contract that all experiments share:
every experiment is a list of :class:`Condition` objects, run across seeds,
producing an :class:`ExperimentResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from torch import Tensor

from src.config import TrainConfig
from src.train import PriorArg


@dataclass(frozen=True)
class Condition:
    """One experimental condition (task + prior + hyperparams).

    A condition fully specifies a single arm of an experiment: the task,
    its constructor kwargs, training hyperparams, the prior (if any), and
    which metric callbacks to attach.

    The experiment runner sweeps each condition across seeds.
    """

    name: str
    task_name: str  # registry key for build_task()
    task_kwargs: dict[str, Any]  # forwarded to build_task()
    train_config: TrainConfig
    prior: PriorArg = None
    oracle: Tensor | list[Tensor | None] | None = None  # for metric callbacks (not used in training)
    callbacks: list[Any] = field(default_factory=list)


@dataclass
class RunResult:
    """Result from a single (condition, seed) run."""

    seed: int
    memorization_epoch: int
    grokking_epoch: int
    history: dict[str, list[Any]]  # base metrics + callback metrics


@dataclass
class ExperimentResult:
    """Full results from one experiment across all conditions and seeds.

    Invariant: ``runs[cond_name]`` has exactly ``n_seeds`` entries,
    ordered by seed.  Each ``RunResult.history`` has identical keys
    across seeds for a given condition.
    """

    name: str
    conditions: list[Condition] = field(default_factory=list)
    runs: dict[str, list[RunResult]] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        """Persist runs (histories + milestones) to a binary file.

        Uses :func:`torch.save` (pickle) for compact, fast serialization
        of the large float arrays in training histories.  Only saves the
        data needed to regenerate all plots: per-run histories, seed,
        memorization_epoch, grokking_epoch.  Does NOT save conditions /
        priors (those are code-defined).
        """
        import torch

        data: dict[str, Any] = {"name": self.name, "runs": {}}
        for cond_name, run_list in self.runs.items():
            data["runs"][cond_name] = [
                {
                    "seed": r.seed,
                    "memorization_epoch": r.memorization_epoch,
                    "grokking_epoch": r.grokking_epoch,
                    "history": r.history,
                }
                for r in run_list
            ]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, p)

    @classmethod
    def load(cls, path: str | Path) -> ExperimentResult:
        """Load an ``ExperimentResult`` from a file saved by
        :meth:`save`."""
        import torch

        data = torch.load(Path(path), map_location="cpu", weights_only=False)
        result = cls(name=data["name"])
        for cond_name, run_list in data["runs"].items():
            result.runs[cond_name] = [
                RunResult(
                    seed=r["seed"],
                    memorization_epoch=r["memorization_epoch"],
                    grokking_epoch=r["grokking_epoch"],
                    history=r["history"],
                )
                for r in run_list
            ]
        return result
