"""Single entry point for plot generation.

Used by :mod:`scripts.plot_from_checkpoints` and the Colab notebook to
regenerate all paper figures from saved experiment results.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from src.experiments.config import ExperimentResult
from src.experiments.plotting import (
    plot_autoregressive_grokking,
    plot_comparison,
    plot_decoupled_generalization,
    plot_dimension_ablation,
    plot_dynamic_routing_plateau,
    plot_embedding_evolution,
    plot_explaining_away_bound,
    plot_goldilocks_zone,
    plot_kl_injection_ablations,
    plot_kl_injection_scaling,
    plot_length_generalization,
    plot_multi_head_mass,
    plot_necessity,
    plot_optimizer_robustness_decay,
    plot_regularizers_comparison,
    plot_task_diversity_grid,
    plot_teacher_student_distillation,
    plot_temporal,
)


def _print_header(title: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}")


def plot_all(
    results: dict[str, ExperimentResult | None],
    *,
    dimension_ablation_results: Iterable[ExperimentResult] | None = None,
    out_dir: Path = Path("figures"),
    only: set[str] | None = None,
) -> None:
    """Run every plotter on the given results.

    Args:
        results: Mapping from a canonical role name to its
            :class:`ExperimentResult`.  ``None`` values are skipped.
            Recognized roles:

            ``temporal``, ``necessity``, ``necessity_norm_matched``,
            ``lambda_sweep``, ``partial_oracle``, ``annealing``,
            ``late_start``, ``comparison``, ``explaining_away``,
            ``embedding_dynamics``, ``regularizers``, ``decoupled``,
            ``length_generalization``, ``multi_head``, ``autoregressive``,
            ``goldilocks``, ``dynamic_routing``, ``teacher_student``,
            ``optimizer_robustness``, ``task_diversity``.

        dimension_ablation_results: List of per-dim
            :class:`ExperimentResult` objects (one per ``d_model`` value).

        out_dir: Output directory for figures.

        only: If provided, restricts plotting to roles whose names contain
            any of these tags (case-insensitive substring match).  ``None``
            plots everything.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    def want(role: str) -> bool:
        if only is None:
            return True
        return any(tag.lower() in role.lower() for tag in only)

    def get(role: str) -> ExperimentResult | None:
        return results.get(role)

    temporal = get("temporal")
    if temporal and want("temporal"):
        _print_header("Temporal Ordering")
        plot_temporal(temporal, out_dir=out_dir)

    necessity = get("necessity")
    necessity_nm = get("necessity_norm_matched")
    if want("necessity"):
        if necessity is not None:
            _print_header("Necessity")
            plot_necessity(
                necessity,
                baseline_result=temporal,
                norm_matched_result=necessity_nm,
                out_dir=out_dir,
            )
        elif necessity_nm is not None:
            _print_header("Necessity: Norm-Matched Controls")
            plot_necessity(
                necessity_nm, baseline_result=temporal, out_dir=out_dir,
            )

    lambda_sweep = get("lambda_sweep")
    partial = get("partial_oracle")
    annealing = get("annealing")
    late_start = get("late_start")

    if lambda_sweep and want("kl_injection"):
        _print_header("KL Injection: Lambda Sweep")
        plot_kl_injection_scaling(lambda_sweep, out_dir=out_dir)

    if any(r is not None for r in (partial, annealing, late_start)) and want("kl_injection"):
        _print_header("KL Injection: Ablations")
        plot_kl_injection_ablations(
            annealing_result=annealing,
            partial_result=partial,
            late_start_result=late_start,
            out_dir=out_dir,
        )

    comparison = get("comparison")
    if comparison and want("comparison"):
        _print_header("Comparison: Lottery Ticket vs Attention Prior")
        plot_comparison(comparison, out_dir=out_dir)

    explaining_away = get("explaining_away")
    if explaining_away and want("theory"):
        _print_header("Theory: Explaining-Away Bound")
        plot_explaining_away_bound(explaining_away, out_dir=out_dir)

    embedding = get("embedding_dynamics")
    if embedding and want("theory"):
        _print_header("Theory: Embedding Evolution")
        plot_embedding_evolution(embedding, out_dir=out_dir)

    regularizers = get("regularizers")
    if regularizers and want("ablation"):
        _print_header("Ablation: Regularizers")
        plot_regularizers_comparison(regularizers, out_dir=out_dir)

    decoupled = get("decoupled")
    if decoupled and want("ablation"):
        _print_header("Ablation: Decoupled Training")
        plot_decoupled_generalization(decoupled, out_dir=out_dir)

    length = get("length_generalization")
    if length and want("generalization"):
        _print_header("Generalization: Length")
        plot_length_generalization(length, out_dir=out_dir)

    multi_head = get("multi_head")
    if multi_head and want("architecture"):
        _print_header("Architecture: Multi-Head")
        plot_multi_head_mass(multi_head, out_dir=out_dir)

    if dimension_ablation_results and want("architecture"):
        dim_list = list(dimension_ablation_results)
        if dim_list:
            _print_header("Architecture: Dimension Ablation")
            plot_dimension_ablation(dim_list, out_dir=out_dir)

    autoregressive = get("autoregressive")
    if autoregressive and want("appendix"):
        _print_header("Appendix: Autoregressive Parity")
        plot_autoregressive_grokking(autoregressive, out_dir=out_dir)

    goldilocks = get("goldilocks")
    if goldilocks and want("appendix"):
        _print_header("Appendix: Goldilocks Zone")
        plot_goldilocks_zone(goldilocks, out_dir=out_dir)

    routing = get("dynamic_routing")
    if routing and want("appendix"):
        _print_header("Appendix: Dynamic Routing")
        plot_dynamic_routing_plateau(routing, out_dir=out_dir)

    teacher = get("teacher_student")
    if teacher and want("appendix"):
        _print_header("Appendix: Teacher-Student Distillation")
        plot_teacher_student_distillation(teacher, out_dir=out_dir)

    optimizer = get("optimizer_robustness")
    if optimizer and want("appendix"):
        _print_header("Appendix: Optimizer Robustness")
        plot_optimizer_robustness_decay(optimizer, out_dir=out_dir)

    diversity = get("task_diversity")
    if diversity and want("appendix"):
        _print_header("Appendix: Task Diversity Grid")
        plot_task_diversity_grid(diversity, out_dir=out_dir)
