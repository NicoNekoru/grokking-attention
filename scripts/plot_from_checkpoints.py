#!/usr/bin/env python3
"""Regenerate all paper figures from saved experiment checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.config import ExperimentResult
from src.experiments.plot_all import plot_all

# Maps plot_all role names to checkpoint subdirectories under checkpoints/.
CHECKPOINT_MAP: dict[str, str] = {
    "temporal": "temporal_full",
    "necessity": "necessity_full",
    "necessity_norm_matched": "necessity_norm_matched",
    "lambda_sweep": "lambda_sweep_full",
    "partial_oracle": "partial_oracle_full",
    "annealing": "annealing_full",
    "late_start": "late_start_full",
    "comparison": "E5_comparison_modular_addition",  # legacy checkpoint dir name
    "explaining_away": "explaining_away_modular_addition",
    "embedding_dynamics": "embedding_dynamics_modular_addition",
    "regularizers": "regularizers_modular_addition",
    "decoupled": "decoupled_modular_addition",
    "length_generalization": "length_generalization_113",
    "multi_head": "multi_head_modular_addition",
    "autoregressive": "autoregressive_parity_n20_k3",
    "goldilocks": "goldilocks_zone",
    "dynamic_routing": "dynamic_routing",
    "teacher_student": "teacher_student",
    "optimizer_robustness": "optimizer_robustness",
    "task_diversity": "task_diversity",
}

DIMENSION_ABLATION_DIRS = (
    "dimension_ablation_d32_modular_addition",
    "dimension_ablation_d64_modular_addition",
    "dimension_ablation_d128_modular_addition",
)


def load_results(checkpoint_root: Path) -> tuple[dict[str, ExperimentResult | None], list[ExperimentResult]]:
    """Load ``results.pt`` files from the checkpoint tree."""
    results: dict[str, ExperimentResult | None] = {}
    for role, subdir in CHECKPOINT_MAP.items():
        path = checkpoint_root / subdir / "results.pt"
        results[role] = ExperimentResult.load(path) if path.exists() else None

    dimension_ablation: list[ExperimentResult] = []
    for subdir in DIMENSION_ABLATION_DIRS:
        path = checkpoint_root / subdir / "results.pt"
        if path.exists():
            dimension_ablation.append(ExperimentResult.load(path))

    return results, dimension_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Root directory containing experiment checkpoint folders",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for generated PDF figures",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional substring tags to restrict which figure groups are plotted",
    )
    args = parser.parse_args()

    results, dimension_ablation = load_results(args.checkpoint_dir)
    only = set(args.only) if args.only else None
    plot_all(
        results,
        dimension_ablation_results=dimension_ablation or None,
        out_dir=args.out_dir,
        only=only,
    )
    print(f"Figures written to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
