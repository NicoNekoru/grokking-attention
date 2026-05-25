"""Dataset registry and convenience factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.datasets.base import AbstractTask, TaskMetadata

if TYPE_CHECKING:
    from typing import Any

__all__ = ["AbstractTask", "TaskMetadata", "build_task", "register_task"]

_TASK_REGISTRY: dict[str, type[AbstractTask]] = {}


def register_task(name: str):  # noqa: ANN201
    """Class decorator that registers a task dataset under *name*."""

    def _decorator(cls: type[AbstractTask]) -> type[AbstractTask]:
        if name in _TASK_REGISTRY:
            msg = f"Task '{name}' is already registered"
            raise ValueError(msg)
        _TASK_REGISTRY[name] = cls
        return cls

    return _decorator


def build_task(name: str, **kwargs: Any) -> AbstractTask:
    """Instantiate a registered task by name."""
    if name not in _TASK_REGISTRY:
        available = ", ".join(sorted(_TASK_REGISTRY)) or "(none)"
        msg = f"Unknown task '{name}'. Available: {available}"
        raise KeyError(msg)
    return _TASK_REGISTRY[name](**kwargs)


from src.datasets import k_sparse_parity as _  # noqa: E402
from src.datasets import modular_addition as _  # noqa: E402, F811
from src.datasets import modular_addition_distractors as _  # noqa: E402, F811
from src.datasets import modular_multiplication as _  # noqa: E402, F811
from src.datasets import nested_composition as _  # noqa: E402, F811
from src.datasets import permutation_composition as _  # noqa: E402, F811
from src.datasets import variable_position_addition as _  # noqa: E402, F811
from src.datasets import varied_operand_count as _  # noqa: E402, F811
from src.datasets import varied_operator as _  # noqa: E402, F811, F401

