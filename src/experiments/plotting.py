"""Publication-quality plotting for all experiments.

Uses seaborn for statistical plotting with automatic CI bands.
Consistent color scheme, grayscale-friendly linestyles.
Each experiment has a dedicated plotting function that takes its
:class:`ExperimentResult` and produces camera-ready figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.experiments.config import ExperimentResult

sns.set_theme(
    style="whitegrid",
    context="paper",
    font_scale=1.0,
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
    },
)

BASELINE_COLOR = "#6B7280"
ORACLE_COLOR = "#10B981"
ADVERSARIAL_COLOR = "#EF4444"
EMPIRICAL_COLOR = "#8B5CF6"
LOTTERY_COLOR = "#F97316"
COMBINED_COLOR = "#EC4899"


PALETTE: dict[str, tuple[str, str]] = {
    "baseline":          (BASELINE_COLOR, "-"),
    "oracle":            (ORACLE_COLOR, "-"),
    "adversarial":       (ADVERSARIAL_COLOR, "-"),
    "empirical":         (EMPIRICAL_COLOR, "-"),
    "lottery_ticket":    (LOTTERY_COLOR, "-."),
    "attention_prior":   (ORACLE_COLOR, "-"),
    "combined":          (COMBINED_COLOR, "-"),
    "baseline_wd":       (BASELINE_COLOR, "-"),
    "baseline_nowd":     (BASELINE_COLOR, ":"),
    "oracle_wd":         (ORACLE_COLOR, "-"),
    "oracle_nowd":       (ORACLE_COLOR, ":"),
    "adversarial_wd":    (ADVERSARIAL_COLOR, "-"),
    "adversarial_nowd":  (ADVERSARIAL_COLOR, ":"),
    "always_on":         (ORACLE_COLOR, "-"),
    "full_oracle":       (ORACLE_COLOR, "-"),
    "baseline_nm":       (BASELINE_COLOR, "--"),
    "oracle_nm":         (ORACLE_COLOR, "--"),
    "adversarial_nm":    (ADVERSARIAL_COLOR, "--"),

    "T=6 (Train Len)":   ("#2563EB", "-"),
    "T=10":              ("#7C3AED", "-"),
    "T=20":              ("#DB2777", "-"),
    "T=50":              ("#EA580C", "-"),
    "T6":                ("#2563EB", "-"),
    "T10":               ("#7C3AED", "-"),
    "T20":               ("#DB2777", "-"),
    "T50":               ("#EA580C", "-"),

    "fully_coupled":            (BASELINE_COLOR, "-"),
    "attention_frozen_oracle":  (ORACLE_COLOR, "--"),
    "embedding_dynamics":       (BASELINE_COLOR, "-"),
    "embedding_dynamics_kl":    (ORACLE_COLOR, "-"),
    "bound_validation":         (BASELINE_COLOR, "-"),
    "bound_validation_kl":      (ORACLE_COLOR, "-"),
    "multi_head_baseline":      (BASELINE_COLOR, "-"),
    "multi_head_kl":            (ORACLE_COLOR, "-"),
    "autoregressive_baseline":  (BASELINE_COLOR, "-"),
    "autoregressive_kl":        (ORACLE_COLOR, "-"),
    "baseline_distractors":     (BASELINE_COLOR, "-"),
    "kl_accelerated_distractors": (ORACLE_COLOR, "-"),
    "kl_acceleration":          (ORACLE_COLOR, "-"),
    "oracle_prior":             (ORACLE_COLOR, "-"),
    "teacher_distillation":     (EMPIRICAL_COLOR, "-"),

    "weight_decay_only":    (BASELINE_COLOR, "-"),
    "kl_prior":             (ORACLE_COLOR, "-"),
    "entropy_minimization": ("#F59E0B", "-"),
    "l1_sparsity":          (ADVERSARIAL_COLOR, "-"),
}


_LABEL: dict[str, str] = {
    "baseline_wd": "Baseline (WD)",
    "baseline_nowd": "Baseline (no WD)",
    "oracle_wd": "Oracle (WD)",
    "oracle_nowd": "Oracle (no WD)",
    "standard_wd": "Standard (WD)",
    "standard_nowd": "Standard (no WD)",
    "adversarial_wd": "Adversarial (WD)",
    "adversarial_nowd": "Adversarial (no WD)",
    "baseline": "Baseline",
    "oracle": "Oracle",
    "adversarial": "Adversarial",
    "baseline_nm": "Baseline (NM)",
    "oracle_nm": "Oracle (NM)",
    "adversarial_nm": "Adversarial (NM)",
    "always_on": "Always On",
    "full_oracle": "Full Oracle",
    "kl_acceleration": "KL Acceleration",
    "kl_accelerated_distractors": "KL Accelerated",
    "multi_head_kl": "Multi-Head KL",
    "autoregressive_kl": "Autoregressive KL",
    "embedding_dynamics_kl": "Embedding Dynamics KL",
    "bound_validation_kl": "Bound Validation KL",
    "kl_prior": "KL Prior",
    "oracle_prior": "Oracle Prior",
    "fully_coupled": "Fully Coupled",
    "attention_frozen_oracle": "Attention Frozen (Oracle)",
}


def _label(cond_name: str) -> str:
    """Return a human-readable label for a condition name."""
    if cond_name in _LABEL:
        return _LABEL[cond_name]
    if cond_name.startswith("bs_"):
        return f"Batch {cond_name.split('_', 1)[1]}"
    if cond_name.startswith("beta_"):
        parts = cond_name.split("_")
        if len(parts) == 3:
            return rf"$\beta=({parts[1]}, {parts[2]})$"
    label = cond_name.replace("_", " ").title()
    return label.replace(" Kl", " KL").replace("Kl ", "KL ")


def _style(cond_name: str) -> tuple[str, str]:
    """Return (color, linestyle) for a condition name."""
    if cond_name in PALETTE:
        return PALETTE[cond_name]
    normalized = cond_name.lower().replace(" ", "_").replace("-", "_")
    normalized = normalized.replace("(", "").replace(")", "")
    if normalized in PALETTE:
        return PALETTE[normalized]

    # Handle suffixes for factorial plots (wd, nm, nowd)
    ls = "-"
    base = cond_name
    if cond_name.endswith("_nm"):
        ls = "--"
        base = cond_name[:-3]
    elif cond_name.endswith("_nowd"):
        ls = ":"
        base = cond_name[:-5]
    elif cond_name.endswith("_wd"):
        ls = "-"
        base = cond_name[:-3]

    if base in PALETTE:
        return PALETTE[base][0], ls

    if base.endswith("_kl") or "_kl_" in base or base.startswith("kl_") or "kl_accel" in base:
        return ORACLE_COLOR, ls
    if base.endswith("_baseline") or "_baseline_" in base:
        return BASELINE_COLOR, ls
    if "oracle" in base:
        return ORACLE_COLOR, "--" if ls == "-" else ls
    if "adversarial" in base:
        return ADVERSARIAL_COLOR, ls
    if "teacher" in base or "empirical" in base:
        return EMPIRICAL_COLOR, ls

    if cond_name.startswith("lambda_"):
        return BASELINE_COLOR, "-"
    if cond_name.startswith("partial_"):
        return "#F59E0B", "-."
    if cond_name.startswith("anneal_"):
        return "#6366F1", "-"
    if cond_name.startswith("late_"):
        return "#F59E0B", "-"
    if cond_name.startswith("baseline_"):
        return BASELINE_COLOR, "--"
    return BASELINE_COLOR, ls


def _to_long_df(
    result: ExperimentResult,
    cond_names: list[str],
    metric: str,
) -> pd.DataFrame:
    """Convert metric data to seaborn-ready long-form DataFrame.

    Columns: condition, seed, epoch, value

    Uses vectorized construction (np.repeat/tile) instead of row-by-row
    dict append for ~10-50x speedup on typical histories.
    """
    all_cond: list[np.ndarray] = []
    all_seed: list[np.ndarray] = []
    all_epoch: list[np.ndarray] = []
    all_value: list[np.ndarray] = []

    for cond in cond_names:
        if cond not in result.runs:
            continue
        for run in result.runs[cond]:
            epochs = np.asarray(run.history["epoch"])
            values = np.asarray(run.history.get(metric, []))
            if len(values) == 0:
                continue
            n = len(epochs)
            all_cond.append(np.full(n, cond, dtype=object))
            all_seed.append(np.full(n, run.seed, dtype=np.int32))
            all_epoch.append(epochs)
            all_value.append(values)

    if not all_epoch:
        return pd.DataFrame(columns=["condition", "seed", "epoch", "value"])

    return pd.DataFrame({
        "condition": np.concatenate(all_cond),
        "seed": np.concatenate(all_seed),
        "epoch": np.concatenate(all_epoch),
        "value": np.concatenate(all_value),
    })


def _runs_mean_std(
    runs: list,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast mean ± std from runs, bypassing DataFrame construction entirely.

    Returns (epochs, mean, std).
    """
    if metric not in runs[0].history:
        available = list(runs[0].history.keys())
        raise KeyError(f"Metric '{metric}' not found in run history. Available metrics: {available}")
    epochs = np.asarray(runs[0].history["epoch"])

    # Metrics may have different lengths if logged multiple times per epoch (e.g. legacy/buggy runs)
    # or if the history was corrupted. We align to epochs to ensure ax.plot works.
    raw_histories = [r.history[metric] for r in runs]

    aligned_histories = []
    for h in raw_histories:
        h_arr = np.asarray(h)
        if len(h_arr) != len(epochs):
            if len(h_arr) > len(epochs) and len(h_arr) % len(epochs) == 0:
                # Metrics were logged N times per epoch. Subsample to get one value per epoch.
                factor = len(h_arr) // len(epochs)
                h_arr = h_arr[factor-1::factor] # take the last one in each group
            elif len(h_arr) > len(epochs):
                h_arr = h_arr[:len(epochs)]
            else:
                # h_arr is shorter; pad with NaN or truncate epochs?
                # We'll truncate epochs for this specific slice
                h_arr = np.pad(h_arr, (0, max(0, len(epochs) - len(h_arr))), constant_values=np.nan)[:len(epochs)]
        aligned_histories.append(h_arr)

    stack = np.array(aligned_histories)
    return epochs, stack.mean(axis=0), stack.std(axis=0)


def _plot_mean_ci(
    ax: plt.Axes,
    runs: list,
    metric: str,
    *,
    color: str | None = None,
    linestyle: str = "-",
    linewidth: float = 2.0,
    label: str | None = None,
    alpha_band: float = 0.15,
    alpha_line: float = 1.0,
    show_band: bool = True,
    zorder: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Plot mean ± 95% CI band using numpy (no seaborn bootstrap).

    ~100x faster than ``sns.lineplot(errorbar=("ci", 95))``.
    Returns (epochs, mean) for downstream annotation.
    """
    epochs, mean, std = _runs_mean_std(runs, metric)
    n = len(runs)
    ci = 1.96 * std / np.sqrt(max(n, 1))

    if color is None:
        if label and label in PALETTE:
            color, linestyle = PALETTE[label]
        else:
            color, linestyle = _style(label if label else metric)

    line_kw: dict = {
        "color": color, "linestyle": linestyle,
        "linewidth": linewidth, "label": label, "alpha": alpha_line,
    }
    if zorder is not None:
        line_kw["zorder"] = zorder
    line, = ax.plot(epochs, mean, **line_kw)

    if show_band and n > 1:
        band_kw: dict = {
            "color": color, "alpha": alpha_band * alpha_line, "linewidth": 0,
        }
        if zorder is not None:
            band_kw["zorder"] = zorder - 0.5
        ax.fill_between(epochs, mean - ci, mean + ci, **band_kw)
    return epochs, mean


def _label_pos(
    epochs: np.ndarray,
    mean: np.ndarray,
    *,
    frac: float = 0.6,
) -> tuple[float, float]:
    """Find the best position for a direct curve label.

    Places the label at the steepest-ascent point (inflection) where curves
    are most visually separated.  Falls back to ``frac`` along the curve
    for flat/monotonic data.

    Returns (x, y).
    """
    if len(mean) < 5:
        idx = len(mean) // 2
        return float(epochs[idx]), float(mean[idx])

    diff = np.diff(mean)
    k = max(1, len(diff) // 50)
    if k > 1:
        kernel = np.ones(k) / k
        diff_smooth = np.convolve(diff, kernel, mode="same")
    else:
        diff_smooth = diff

    peak_idx = int(np.argmax(diff_smooth))
    lo = len(mean) // 10
    hi = len(mean) * 9 // 10
    if peak_idx < lo or peak_idx > hi or diff_smooth[peak_idx] <= 0:
        peak_idx = int(len(mean) * frac)

    return float(epochs[peak_idx]), float(mean[peak_idx])


def _cr_legend(ax: plt.Axes, *, loc: str = "best", ncol: int = 1) -> None:
    """Add a compact legend sized for camera-ready (3.25″) figures."""
    ax.legend(
        fontsize=5, framealpha=0.85, edgecolor="none",
        loc=loc, ncol=ncol, handlelength=1.5, handletextpad=0.4,
        borderpad=0.3, labelspacing=0.25,
    )


def _grokking_df(result: ExperimentResult, max_epochs: int) -> pd.DataFrame:
    """Build a DataFrame of grokking epochs (capped at max_epochs for failures)."""
    rows: list[dict] = []
    for cond, runs in result.runs.items():
        for run in runs:
            g = run.grokking_epoch if run.grokking_epoch >= 0 else max_epochs
            rows.append({"condition": cond, "seed": run.seed, "grokking_epoch": g,
                          "failed": run.grokking_epoch < 0})
    return pd.DataFrame(rows)


def _save(fig: plt.Figure, name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pdf"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Saved {path}")


def _max_epochs(result: ExperimentResult) -> int:
    """Infer max epochs from the first available run."""
    if not result.runs:
        return 0
    first_runs = next(iter(result.runs.values()))
    if not first_runs:
        return 0
    epochs = first_runs[0].history["epoch"]
    if not epochs:
        return 0
    return int(epochs[-1]) + 1


def plot_temporal_hero(
    result: ExperimentResult,
    cond_name: str,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Dual-axis test accuracy vs. D_KL(oracle || attention).

    Args:
        camera_ready: If True, produce a compact (3.25 in) figure with direct
            labels and shaded phases, saved with ``_cr`` suffix.  If False,
            produce a full-size (6.75 in) annotated figure with a legend,
            milestone vertical lines, and epoch numbers.
    """
    if cond_name not in result.runs:
        print(f"[Warning] Condition '{cond_name}' not found in {result.name}. Skipping hero plot.")
        return
    runs = result.runs[cond_name]
    epochs = np.array(runs[0].history["epoch"])
    last_epoch = int(epochs[-1]) if len(epochs) > 0 else 10000

    c_acc, c_kl = "#3B82F6", "#DC2626"

    acc_all = np.array([r.history["test_acc"] for r in runs])
    acc_mean = acc_all.mean(axis=0)

    kl_key = "l2_kl_oracle"
    has_kl = kl_key in runs[0].history
    kl_mean = None
    if has_kl:
        kl_all = np.array([r.history[kl_key] for r in runs])
        kl_mean = kl_all.mean(axis=0)

    mem_epochs = [r.memorization_epoch for r in runs if r.memorization_epoch >= 0]
    mean_mem = int(np.mean(mem_epochs)) if mem_epochs else None

    t_struct: int | None = None
    if has_kl and kl_mean is not None:
        threshold = kl_mean[0] * 0.5
        below = np.where(kl_mean < threshold)[0]
        if len(below) > 0:
            t_struct = int(epochs[below[0]])

    grok_epochs = [r.grokking_epoch for r in runs if r.grokking_epoch >= 0]
    mean_grok = int(np.mean(grok_epochs)) if grok_epochs else None

    if camera_ready:
        _plot_temporal_hero_cr(
            runs, epochs, acc_mean, kl_mean, has_kl,
            mean_mem, t_struct, mean_grok, last_epoch,
            c_acc, c_kl, cond_name, out_dir,
        )
    else:
        _plot_temporal_hero_full(
            result, cond_name, epochs, acc_mean, kl_mean, has_kl,
            mean_mem, t_struct, mean_grok, last_epoch,
            c_acc, c_kl, out_dir,
        )


def _plot_temporal_hero_cr(
    runs: list,
    epochs: np.ndarray,
    acc_mean: np.ndarray,
    kl_mean: np.ndarray | None,
    has_kl: bool,
    mean_mem: int | None,
    t_struct: int | None,
    mean_grok: int | None,
    last_epoch: int,
    c_acc: str,
    c_kl: str,
    cond_name: str,
    out_dir: Path,
) -> None:
    """Camera-ready hero: compact, direct labels, shaded phases."""
    fig, ax1 = plt.subplots(figsize=(3.25, 2.2))

    phase_colors = ["#F3F4F6", "#E5E7EB", "#FEE2E2", "#DBEAFE"]
    phase_labels = ["Memo.", "Plateau", "Resurgence", "Grokking"]
    boundaries = [0]
    if mean_mem is not None:
        boundaries.append(mean_mem)
    if t_struct is not None:
        boundaries.append(t_struct)
    if mean_grok is not None:
        boundaries.append(mean_grok)
    boundaries.append(last_epoch)

    if len(boundaries) == 5:
        min_width = last_epoch * 0.08
        for i in range(4):
            ax1.axvspan(boundaries[i], boundaries[i + 1],
                        color=phase_colors[i], alpha=0.45, zorder=0,
                        linewidth=0)
            width = boundaries[i + 1] - boundaries[i]
            if width >= min_width:
                mid = (boundaries[i] + boundaries[i + 1]) / 2
                ax1.text(mid, 1.03, phase_labels[i], ha="center",
                         va="bottom", transform=ax1.get_xaxis_transform(),
                         fontsize=5.5, color="#6B7280", style="italic")

    _plot_mean_ci(ax1, runs, "test_acc", color=c_acc,
                  linewidth=1.6, zorder=3)
    ax1.set_ylabel("Test Accuracy", color=c_acc, fontsize=8)
    ax1.tick_params(axis="y", labelcolor=c_acc, labelsize=7)
    ax1.set_ylim(-0.05, 1.05)

    ax2 = ax1.twinx()
    if has_kl and kl_mean is not None:
        _plot_mean_ci(ax2, runs, "l2_kl_oracle", color=c_kl,
                      linewidth=1.6, linestyle="--", zorder=3)
        ax2.set_ylabel(r"$D_{KL}$", color=c_kl, fontsize=8, rotation=0,
                       labelpad=12, va="center")
        ax2.tick_params(axis="y", labelcolor=c_kl, labelsize=6, length=2)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(c_kl)
        ax2.spines["right"].set_alpha(0.2)
        ax2.spines["right"].set_linewidth(0.5)
    else:
        ax2.set_yticks([])

    label_x = mean_grok * 0.55 if mean_grok is not None else last_epoch * 0.5
    ax1.text(label_x, 0.15, "Test Acc.", color=c_acc, fontsize=6,
             fontweight="bold", ha="center", va="bottom", zorder=5,
             bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none",
                   "pad": 1})

    if has_kl and kl_mean is not None:
        kl_label_x = last_epoch * 0.20
        kl_label_idx = int(np.argmin(np.abs(epochs - kl_label_x)))
        ax2.text(kl_label_x, kl_mean[kl_label_idx] * 1.15,
                 r"$D_{KL}$", color=c_kl, fontsize=6, fontweight="bold",
                 ha="center", va="bottom", zorder=5,
                 bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none",
                       "pad": 1})

    ax1.set_xlabel("Epoch", fontsize=8)
    ax1.tick_params(axis="x", labelsize=7)
    ax1.spines["left"].set_color(c_acc)
    ax1.spines["left"].set_alpha(0.4)
    ax1.spines["left"].set_linewidth(0.5)

    fig.tight_layout()
    _save(fig, f"temporal_hero_{cond_name}_cr", out_dir)


def _plot_temporal_hero_full(
    result: ExperimentResult,
    cond_name: str,
    epochs: np.ndarray,
    acc_mean: np.ndarray,
    kl_mean: np.ndarray | None,
    has_kl: bool,
    mean_mem: int | None,
    t_struct: int | None,
    mean_grok: int | None,
    last_epoch: int,
    c_acc: str,
    c_kl: str,
    out_dir: Path,
) -> None:
    """Full-size hero: annotated with legend, milestone lines, Δt."""
    from matplotlib.lines import Line2D

    fig, ax1 = plt.subplots(figsize=(6.75, 3.5))

    runs = result.runs[cond_name]
    _plot_mean_ci(ax1, runs, "test_acc", color=c_acc, label="Test Accuracy")
    ax1.set_ylabel("Test Accuracy", color=c_acc, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=c_acc, labelsize=9)
    ax1.set_ylim(-0.05, 1.05)

    ax2 = ax1.twinx()
    if has_kl:
        _plot_mean_ci(ax2, runs, "l2_kl_oracle", color=c_kl,
                      linestyle="--", label=r"$D_{KL}$")
        ax2.set_ylabel(r"$D_{KL}(\mathrm{oracle} \| \mathrm{attention})$",
                       color=c_kl, fontsize=11)
        ax2.tick_params(axis="y", labelcolor=c_kl, labelsize=9)

    if mean_mem is not None:
        ax1.axvline(mean_mem, color="#9CA3AF", linestyle=":", alpha=0.6,
                    label=f"Memorization ({mean_mem})")
    if t_struct is not None:
        ax1.axvline(t_struct, color=c_kl, linestyle=":", alpha=0.6,
                    label=f"Structure ({t_struct})")
    if mean_grok is not None:
        ax1.axvline(mean_grok, color=c_acc, linestyle=":", alpha=0.6,
                    label=f"Grokking ({mean_grok})")

    if mean_grok is not None and t_struct is not None:
        delta = mean_grok - t_struct
        ax1.annotate(
            rf"$\Delta t = {delta}$",
            xy=(mean_grok, 0.5), fontsize=10, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
                  "edgecolor": "#9CA3AF", "alpha": 0.9},
        )

    custom_main = [
        Line2D([0], [0], color=c_acc, linewidth=2, label="Test Accuracy"),
        Line2D([0], [0], color=c_kl, linewidth=2, linestyle="--", label=r"$D_{KL}$"),
    ]
    annot_lines, annot_labels = [], []
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    for handle, lbl in zip(lines1 + lines2, labels1 + labels2, strict=False):
        if "Test Accuracy" not in lbl and "D_{KL}" not in lbl:
            annot_lines.append(handle)
            annot_labels.append(lbl)
    pairs = list(zip(annot_lines, annot_labels, strict=False))
    pairs.sort(key=lambda p: int(p[1].split("(")[1].split(")")[0]) if "(" in p[1] else 0)
    annot_lines = [p[0] for p in pairs]
    annot_labels = [p[1] for p in pairs]

    ax1.legend(handles=custom_main + annot_lines,
               labels=["Test Accuracy", r"$D_{KL}$", *annot_labels],
               loc="center right", framealpha=0.9, fontsize=9)
    if ax2.get_legend() is not None:
        ax2.get_legend().remove()

    if mean_mem is not None and t_struct is not None and mean_grok is not None:
        trans = ax1.get_xaxis_transform()
        phase_names = [
            (mean_mem / 2, "Phase 1\nMemorization"),
            ((mean_mem + t_struct) / 2, "Phase 2\nPlateau"),
            ((t_struct + mean_grok) / 2, "Phase 3\nResurgence"),
            (mean_grok + (last_epoch - mean_grok) / 2, "Phase 4\nGrokking"),
        ]
        for x, label in phase_names:
            ax1.text(x, 1.02, label, ha="center", va="bottom",
                     transform=trans, fontsize=9)

    ax1.set_xlabel("Epoch", fontsize=11)
    fig.tight_layout()
    _save(fig, f"temporal_hero_{cond_name}", out_dir)


def plot_temporal_attention_heatmaps(
    result: ExperimentResult,
    cond_name: str,
    *,
    snapshot_fractions: tuple[float, ...] = (0.05, 0.25, 0.5, 1.0),
    out_dir: Path = Path("figures"),
) -> None:
    """Attention mass snapshots during training (mean ± 95% CI across seeds)."""
    runs = result.runs[cond_name]
    if not runs:
        return
    epochs = np.array(runs[0].history["epoch"])
    mass_keys = sorted(k for k in runs[0].history if "attn_mass" in k)

    if not mass_keys:
        return

    n_cols = len(mass_keys)
    fig, axes = plt.subplots(2, n_cols, figsize=(3 * n_cols, 3.5), squeeze=False)
    fig.suptitle(
        f"Attention Mass Over Training (mean ± 95% CI, n={len(runs)} seeds)",
        fontweight="bold",
    )

    snap_indices = [max(0, min(int(f * len(epochs)) - 1, len(epochs) - 1))
                    for f in snapshot_fractions]

    for col, key in enumerate(mass_keys):
        layer = key.split("_")[0]
        ax = axes[0, col]
        _plot_mean_ci(ax, runs, key, color="#3B82F6", linewidth=1.5)
        ax.set_title(key)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mass on oracle positions")
        ax.set_ylim(-0.05, 1.05)

        all_vals = np.array([r.history[key] for r in runs])  # [n_seeds, T]
        snap_means = all_vals[:, snap_indices].mean(axis=0)
        snap_stds = all_vals[:, snap_indices].std(axis=0)
        snap_ci = 1.96 * snap_stds / np.sqrt(max(len(runs), 1))
        snap_labels = [f"e={epochs[s]}" for s in snap_indices]
        colors_snap = sns.color_palette("Blues_d", len(snap_means))

        ax2 = axes[1, col]
        ax2.bar(
            range(len(snap_means)), snap_means,
            yerr=snap_ci, capsize=3,
            color=colors_snap,
        )
        ax2.set_xticks(range(len(snap_means)))
        ax2.set_xticklabels(snap_labels, rotation=45, ha="right")
        ax2.set_ylabel("Mass")
        ax2.set_ylim(0, 1.05)
        ax2.set_title(f"Snapshots ({layer})")

    fig.tight_layout()
    _save(fig, f"temporal_attention_snapshots_{cond_name}", out_dir)


def plot_temporal_phase_diagram(
    result: ExperimentResult,
    cond_name: str,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Phase diagram of structural alignment vs. generalization."""
    runs = result.runs[cond_name]
    if "l2_wq_grad_norm" not in runs[0].history:
        return

    fig, ax = plt.subplots(figsize=(3.25, 2.0 if camera_ready else 2.5))
    _plot_mean_ci(ax, runs, "l2_wq_grad_norm", color="#8B5CF6")

    fs = 7 if camera_ready else 10
    ax.set_yscale("log")
    ax.set_ylabel(r"$\|\partial\mathcal{L}/\partial\theta_{\text{attn}}\|_F$", fontsize=fs)
    ax.set_xlabel("Epoch", fontsize=fs)
    if not camera_ready:
        ax.set_title("Attention Gradient Norm by Training Phase", pad=20)

    if camera_ready:
        ax.tick_params(labelsize=5.5)

    mem_epochs = [r.memorization_epoch for r in runs if r.memorization_epoch >= 0]
    grok_epochs = [r.grokking_epoch for r in runs if r.grokking_epoch >= 0]

    if mem_epochs and grok_epochs:
        mem = int(np.mean(mem_epochs))
        grok = int(np.mean(grok_epochs))

        epochs = np.array(runs[0].history["epoch"])

        kl_all = np.array([r.history["l2_kl_oracle"] for r in runs])
        kl_mean = kl_all.mean(axis=0)
        threshold = kl_mean[0] * 0.5
        below = np.where(kl_mean < threshold)[0]
        t_c = int(epochs[below[0]]) if len(below) > 0 else (mem + grok) // 2

        ax.axvline(mem, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(t_c, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(grok, color="gray", linestyle="--", alpha=0.5)

        trans = ax.get_xaxis_transform()
        style = {"ha": "center", "va": "bottom", "transform": trans, "fontsize": 6, "color": "#6B7280", "style": "italic"}

        ax.text(mem/2, 1.03, "Memorization", **style)
        ax.text((mem+t_c)/2, 1.03, "Plateau", **style)
        ax.text((t_c+grok)/2, 1.03, "Resurgence", **style)

        last_epoch = runs[0].history["epoch"][-1] if runs[0].history["epoch"] else grok
        ax.text(grok + (last_epoch - grok)/2, 1.03, "Grokking", **style)

    fig.tight_layout()
    suffix = "_cr" if camera_ready else ""
    _save(fig, f"temporal_phase_diagram_{cond_name}{suffix}", out_dir)


def plot_temporal_supplementary(
    result: ExperimentResult,
    cond_name: str,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Supplementary: Per-layer weight norms over time."""
    norm_keys = ["wq_norm", "wk_norm", "wv_norm", "mlp_norm"]
    layers = ["l1", "l2"]

    fig, axes = plt.subplots(2, 4, figsize=(6.75, 3.5))
    fig.suptitle("Weight Norm Trajectories", fontweight="bold")

    for col, nk in enumerate(norm_keys):
        for row, layer in enumerate(layers):
            ax = axes[row, col]
            key = f"{layer}_{nk}"
            if key not in result.runs[cond_name][0].history:
                ax.set_visible(False)
                continue
            _plot_mean_ci(ax, result.runs[cond_name], key,
                          color="#3B82F6", linewidth=1.5)
            ax.set_title(f"Layer {row + 1}: {nk}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Frobenius norm")

    fig.tight_layout()
    _save(fig, f"temporal_supplementary_{cond_name}", out_dir)


def plot_necessity_factorial(
    result: ExperimentResult,
    *,
    baseline_result: ExperimentResult | None = None,
    norm_matched_result: ExperimentResult | None = None,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """1×3 grid of train/test accuracy per condition.

    Columns: Baseline | Oracle | Adversarial
    Overlaid in each cell: Weight Decay ON (-), Norm-Matched Control (--), Weight Decay OFF (:)
    """
    runs = dict(result.runs)
    if baseline_result is not None and "baseline_wd" not in runs:
        for key in ("baseline_add", "baseline"):
            if key in baseline_result.runs:
                runs["baseline_wd"] = baseline_result.runs[key]
                break

    if norm_matched_result is not None:
        for key in ["baseline_nm", "oracle_nm", "adversarial_nm"]:
            if key in norm_matched_result.runs:
                runs[key] = norm_matched_result.runs[key]

    columns = [
        ("Baseline", "baseline"),
        ("Oracle Prior", "oracle"),
        ("Adversarial Prior", "adversarial"),
    ]

    active_cols = []
    for title, prefix in columns:
        if any(c.startswith(prefix + "_") for c in runs):
            active_cols.append((title, prefix))

    ncols = len(active_cols)
    if ncols == 0:
        return

    if camera_ready:
        fig, axes = plt.subplots(1, ncols, figsize=(3.25 if ncols == 2 else 4.75, 1.5),
                                 sharex=True, sharey=True)
    else:
        fig, axes = plt.subplots(1, ncols, figsize=(6.75 if ncols == 2 else 9.5, 2.5),
                                 sharex=True, sharey=True)

    if ncols == 1:
        axes = [axes]

    styles = {
        "wd": ("-", "WD"),
        "nm": ("--", "NM"),
        "nowd": (":", "No WD"),
    }

    for col_idx, (title, prefix) in enumerate(active_cols):
        ax = axes[col_idx]

        for suffix, (ls, _label) in styles.items():
            cond_name = f"{prefix}_{suffix}"
            if cond_name not in runs:
                continue

            color, ls = _style(cond_name)

            alpha = 1.0
            if suffix == "nm":
                alpha = 0.85
            elif suffix == "nowd":
                alpha = 0.7

            cond_runs = runs[cond_name]
            lw = 1.5 if camera_ready else 2.5
            _plot_mean_ci(
                ax, cond_runs, "test_acc",
                color=color, linestyle=ls, linewidth=lw,
                alpha_line=alpha,
                show_band=not camera_ready,
            )

        if not camera_ready:
            ax.set_title(title)
        else:
            ax.set_title(title, fontsize=6, pad=3)

        ax.set_ylim(-0.05, 1.05)

    fs = 6 if camera_ready else 10
    axes[0].set_ylabel("Test Accuracy", fontsize=fs)
    for col in range(ncols):
        axes[col].set_xlabel("Epoch", fontsize=fs)

    import matplotlib.lines as mlines
    legend_handles = [
        mlines.Line2D([], [], color="#4B5563", linestyle="-", linewidth=1.5, label="WD"),
        mlines.Line2D([], [], color="#4B5563", linestyle="--", linewidth=1.5, alpha=0.85, label="NM"),
        mlines.Line2D([], [], color="#4B5563", linestyle=":", linewidth=1.5, alpha=0.7, label="No WD"),
    ]

    if camera_ready:
        for ax in axes:
            ax.tick_params(labelsize=5)
        axes[-1].legend(handles=legend_handles, fontsize=6, loc="upper right", framealpha=0.9)
    else:
        axes[-1].legend(handles=legend_handles, fontsize=8, loc="upper right", framealpha=0.9)

    fig.tight_layout()
    suffix = "_cr" if camera_ready else ""
    _save(fig, f"necessity_factorial{suffix}", out_dir)


def plot_necessity_bar(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    max_epochs: int | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Bar chart of grokking epoch per condition."""
    if max_epochs is None:
        max_epochs = _max_epochs(result)

    df = _grokking_df(result, max_epochs)
    cond_order = list(result.runs.keys())
    palette = {c: _style(c)[0] for c in cond_order}

    if camera_ready:
        fig, ax = plt.subplots(figsize=(3.25, 1.8))
        sns.barplot(
            data=df, y="condition", x="grokking_epoch", hue="condition",
            order=cond_order, hue_order=cond_order,
            palette=palette, errorbar=("ci", 95), capsize=0.1, ax=ax,
            edgecolor="black", linewidth=0.6, saturation=0.85, legend=False,
            orient="h",
        )
        for i, cond in enumerate(cond_order):
            if df[df["condition"] == cond]["failed"].all():
                ax.patches[i].set_hatch("///")
        ax.axvline(max_epochs, color="#EF4444", linestyle=":", alpha=0.4, linewidth=0.8)
        ax.set_yticks(range(len(cond_order)))
        ax.set_yticklabels([_label(c) for c in cond_order], fontsize=6)
        ax.set_xlabel("Grokking Epoch", fontsize=7)
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=6)
    else:
        fig, ax = plt.subplots(figsize=(3.25, 2.2))
        sns.barplot(
            data=df, x="condition", y="grokking_epoch", hue="condition",
            order=cond_order, hue_order=cond_order,
            palette=palette, errorbar=("ci", 95), capsize=0.15, ax=ax,
            edgecolor="black", linewidth=0.8, saturation=0.85, legend=False,
        )
        for i, cond in enumerate(cond_order):
            if df[df["condition"] == cond]["failed"].all():
                ax.patches[i].set_hatch("///")
        ax.axhline(max_epochs, color="#EF4444", linestyle=":", alpha=0.5,
                   label=f"Max epochs ({max_epochs})")
        ax.set_xticks(range(len(cond_order)))
        ax.set_xticklabels([_label(c) for c in cond_order], rotation=30, ha="right")
        ax.set_ylabel("Grokking Epoch")
        ax.set_title("Grokking Epoch by Condition")
        ax.legend()

    fig.tight_layout()
    suffix = "_cr" if camera_ready else ""
    _save(fig, f"necessity_bar{suffix}", out_dir)


def plot_necessity_norm_overlay(
    result: ExperimentResult,
    *,
    r_min: float | None = None,
    r_max: float | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Norm-matched disambiguation plot (Section 6.2).

    Overlays MLP norm trajectories for ``oracle_wd`` and ``adversarial_wd``
    on the same axes.  If ``r_min`` / ``r_max`` are provided, a shaded
    horizontal band marks the Goldilocks zone [r_min, r_max].

    Visually proves that both models enter the Goldilocks zone at the same
    epoch, but only the oracle model groks.
    """
    wd_conds = [c for c in result.runs if c.endswith("_wd")]
    if not wd_conds:
        return

    fig, ax = plt.subplots(figsize=(3.25, 2.2))

    for cond_name in wd_conds:
        color, ls = _style(cond_name)
        runs = result.runs[cond_name]

        norm_key = None
        for key_candidate in ["l2_mlp_norm", "l1_mlp_norm"]:
            if key_candidate in runs[0].history:
                norm_key = key_candidate
                break
        if norm_key is None:
            continue

        label = _label(cond_name)
        _plot_mean_ci(ax, runs, norm_key, color=color, linestyle=ls,
                      label=label)

    if r_min is not None and r_max is not None:
        ax.axhspan(r_min, r_max, color="#10B981", alpha=0.12, label="Goldilocks zone")
        ax.axhline(r_min, color="#10B981", linestyle=":", alpha=0.4)
        ax.axhline(r_max, color="#10B981", linestyle=":", alpha=0.4)
        mid = (r_min + r_max) / 2
        ax.text(ax.get_xlim()[1] * 0.02, mid,
                r"$\mathcal{N}$: Goldilocks zone",
                fontsize=7, color="#10B981", fontweight="bold",
                va="center", ha="left",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white",
                      "edgecolor": "#10B981", "alpha": 0.85})
    elif r_max is not None:
        ax.axhline(r_max, color="#10B981", linestyle="--", alpha=0.6,
                   label=r"$r_{\max}$ (Goldilocks upper bound)")

    for cond_name in wd_conds:
        color, ls = _style(cond_name)
        grok_epochs = [r.grokking_epoch for r in result.runs[cond_name]
                       if r.grokking_epoch >= 0]
        if grok_epochs:
            mean_grok = int(np.mean(grok_epochs))
            ax.axvline(mean_grok, color=color, linestyle=":", alpha=0.6,
                       label=f"{cond_name} grokking ({mean_grok})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\|\theta_{\text{MLP}}\|_F$")
    ax.set_title("MLP Norm Trajectories")
    ax.legend(fontsize=6)
    fig.tight_layout()
    _save(fig, "necessity_norm_overlay", out_dir)


def plot_necessity_norm_matched_bars(
    result: ExperimentResult,
    *,
    max_epochs: int | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Grouped bar chart: grokking epoch for {baseline, oracle, adversarial} x {standard, norm-matched}.

    Groups are separated by prior type, with standard/norm-matched bars side-by-side.
    Color encodes prior type; hatching marks norm-matched variants.
    Failed conditions (no grokking) are capped at max_epochs and hatched.
    """
    if max_epochs is None:
        max_epochs = _max_epochs(result)

    df = _grokking_df(result, max_epochs)

    nm_conds = [c for c in result.runs if c.endswith("_nm")]
    if not nm_conds:
        return

    prior_types = []
    for c in nm_conds:
        base = c[:-3]
        if base in result.runs:
            prior_types.append(base)

    if not prior_types:
        return

    group_labels = []
    group_positions = []
    group_colors = []
    group_hatches = []
    group_heights = []
    group_errs = []

    bar_width = 0.35
    for i, pt in enumerate(prior_types):
        for j, (suffix, hatch) in enumerate([
            ("", ""),
            ("_nm", "xx"),
        ]):
            cond = f"{pt}{suffix}"
            if cond not in result.runs:
                continue
            subset = df[df["condition"] == cond]["grokking_epoch"]
            mean_val = subset.mean()
            ci = 1.96 * subset.std() / max(1, np.sqrt(len(subset)))
            group_labels.append(cond)
            group_positions.append(i + j * bar_width)
            group_colors.append(_style(cond)[0])
            group_hatches.append(hatch)
            group_heights.append(mean_val)
            group_errs.append(ci)

    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    bars = ax.bar(
        group_positions, group_heights,
        width=bar_width,
        color=group_colors,
        edgecolor="black",
        linewidth=0.8,
        yerr=group_errs,
        capsize=4,
    )

    for bar, hatch in zip(bars, group_hatches, strict=False):
        bar.set_hatch(hatch)

    ax.axhline(max_epochs, color="#EF4444", linestyle=":", alpha=0.5,
               label=f"Max epochs ({max_epochs})")

    tick_positions = [i + bar_width / 2 for i in range(len(prior_types))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([_label(pt) for pt in prior_types])
    ax.set_ylabel("Grokking Epoch")
    ax.set_title("Norm-Matched Comparison")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#CCCCCC", edgecolor="black", label="Standard"),
        Patch(facecolor="#CCCCCC", edgecolor="black", hatch="///", label="Norm-matched"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")

    fig.tight_layout()
    _save(fig, "necessity_norm_matched_bars", out_dir)


def plot_necessity_composite(
    factorial_result: ExperimentResult,
    norm_matched_result: ExperimentResult,
    *,
    camera_ready: bool = False,
    max_epochs: int | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Two-panel figure combining the factorial and norm-matched results."""
    from matplotlib.patches import Patch

    if max_epochs is None:
        max_epochs = max(_max_epochs(factorial_result), _max_epochs(norm_matched_result))

    cr = camera_ready
    figw = 6.75
    figh = 2.0 if cr else 2.5
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(figw, figh), sharey=True)

    df_a = _grokking_df(factorial_result, max_epochs)
    cond_order_a = list(factorial_result.runs.keys())
    palette_a = {c: _style(c)[0] for c in cond_order_a}

    sns.barplot(
        data=df_a, x="condition", y="grokking_epoch", hue="condition",
        order=cond_order_a, hue_order=cond_order_a,
        palette=palette_a, errorbar=("ci", 95), capsize=0.15, ax=ax_a,
        edgecolor="black", linewidth=0.8, saturation=0.85, legend=False,
    )
    for i, cond in enumerate(cond_order_a):
        if df_a[df_a["condition"] == cond]["failed"].all():
            ax_a.patches[i].set_hatch("///")
    ax_a.axhline(max_epochs, color="#EF4444", linestyle=":", alpha=0.5)
    ax_a.set_xticks(range(len(cond_order_a)))
    fs_tick = 5.5 if cr else 7
    ax_a.set_xticklabels(
        [_label(c) for c in cond_order_a],
        rotation=30, ha="right", fontsize=fs_tick,
    )
    fs_lab = 7 if cr else 10
    ax_a.set_ylabel("Grokking Epoch", fontsize=fs_lab)
    title_a = "(a)" if cr else "(a) Prior x Weight Decay"
    ax_a.set_title(title_a, fontweight="bold", fontsize=fs_lab)

    df_b = _grokking_df(norm_matched_result, max_epochs)
    nm_conds = [c for c in norm_matched_result.runs if c.endswith("_nm")]
    prior_types = [c[:-3] for c in nm_conds if c[:-3] in norm_matched_result.runs]

    bar_width = 0.35
    positions, heights, errs, colors, hatches, alphas = [], [], [], [], [], []

    for i, pt in enumerate(prior_types):
        for j, (suffix, hatch, alpha) in enumerate([
            ("", "", 1.0),
            ("_nm", "xx", 0.6),
        ]):
            cond = f"{pt}{suffix}"
            if cond not in norm_matched_result.runs:
                continue
            subset = df_b[df_b["condition"] == cond]["grokking_epoch"]
            positions.append(i + j * bar_width)
            heights.append(subset.mean())
            errs.append(1.96 * subset.std() / max(1, np.sqrt(len(subset))))
            colors.append(_style(cond)[0])
            hatches.append(hatch)
            alphas.append(alpha)

    bars = ax_b.bar(
        positions, heights, width=bar_width,
        color=colors, edgecolor="black", linewidth=0.8,
        yerr=errs, capsize=4,
    )
    for bar, hatch, alpha in zip(bars, hatches, alphas, strict=False):
        bar.set_hatch(hatch)
        bar.set_alpha(alpha)

    ax_b.axhline(max_epochs, color="#EF4444", linestyle=":", alpha=0.5)
    tick_pos = [i + bar_width / 2 for i in range(len(prior_types))]
    ax_b.set_xticks(tick_pos)
    ax_b.set_xticklabels(
        [_label(pt) for pt in prior_types],
        fontsize=fs_tick,
    )
    title_b = "(b)" if cr else "(b) Prior x Norm Matching"
    ax_b.set_title(title_b, fontweight="bold", fontsize=fs_lab)

    legend_fs = 5.5 if cr else 7
    legend_elements = [
        Patch(facecolor="#CCCCCC", edgecolor="black", label="Standard"),
        Patch(facecolor="#CCCCCC", edgecolor="black", hatch="///", label="Norm-matched"),
    ]
    ax_b.legend(handles=legend_elements, loc="upper right", fontsize=legend_fs)

    if not cr:
        fig.suptitle(
            "Structural Alignment vs. Norm Control",
            fontweight="bold", fontsize=10, y=1.02,
        )

    if cr:
        ax_a.tick_params(axis="y", labelsize=5.5)
        ax_b.tick_params(axis="y", labelsize=5.5)

    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"necessity_composite{suffix}", out_dir)


def plot_necessity_nm_norm_overlay(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Norm-matched disambiguation plot: Targeted QK Norm Trajectories.

    Shows that the QK penalty successfully matches the targeted norms across
    baseline, oracle, and adversarial models compared to their standard counterparts.
    """
    nm_conds = [c for c in result.runs if c.endswith("_nm")]
    if not nm_conds:
        return

    prior_types = [c[:-3] for c in nm_conds if c[:-3] in result.runs]
    if not prior_types:
        return

    fig, ax = plt.subplots(figsize=(3.25, 2.2))

    norm_key = None
    for key_candidate in ["l2_wq_norm", "l1_wq_norm"]:
        if key_candidate in result.runs[nm_conds[0]][0].history:
            norm_key = key_candidate
            break

    if norm_key is None:
        return

    for pt in prior_types:
        for suffix, ls in [("", "-"), ("_nm", "--")]:
            cond = f"{pt}{suffix}"
            if cond not in result.runs:
                continue
            color, ls = _style(cond)
            runs = result.runs[cond]
            label = _label(cond)
            _plot_mean_ci(ax, runs, norm_key, color=color, linestyle=ls,
                          label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\|W_Q\|_F$")
    ax.set_title("Targeted QK Norm Trajectories")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    _save(fig, "necessity_nm_norm_overlay", out_dir)


def plot_kl_injection_lambda_sweep(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Test accuracy trajectories across lambda_prior values."""
    cr = camera_ready
    cond_names = list(result.runs.keys())
    lambda_conds = sorted(
        [c for c in cond_names if c.startswith("lambda_")],
        key=lambda c: float(c.split("_")[1]),
    )
    lambda_vals = [float(c.split("_")[1]) for c in lambda_conds]

    fig, ax = plt.subplots(figsize=(3.25, 2.0 if cr else 2.2))

    if "baseline" in result.runs:
        lw_b = 1.2 if cr else 2
        _plot_mean_ci(ax, result.runs["baseline"], "test_acc",
                      color=BASELINE_COLOR, linestyle="--", linewidth=lw_b,
                      label="Baseline (β=0)",
                      show_band=not cr)

    cmap = sns.color_palette("viridis", n_colors=len(lambda_conds))
    for i, (cond, lam) in enumerate(zip(lambda_conds, lambda_vals, strict=True)):
        lw = 1.0 if cr else 1.5
        _plot_mean_ci(ax, result.runs[cond], "test_acc",
                      color=cmap[i], linewidth=lw,
                      label=f"β={lam:g}",
                      show_band=not cr)

    fs = 7 if cr else 10
    ax.set_xlabel("Epoch", fontsize=fs)
    ax.set_ylabel("Test Accuracy", fontsize=fs)
    if not cr:
        ax.set_title(r"Test Accuracy by KL Injection Strength ($\beta$)")
    ax.set_ylim(-0.05, 1.05)

    if cr:
        _cr_legend(ax, loc="lower right", ncol=2)
        ax.tick_params(labelsize=5.5)
    else:
        ax.legend(fontsize=6, ncol=2)
        if lambda_vals:
            norm = mpl.colors.LogNorm(vmin=min(lambda_vals), vmax=max(lambda_vals))
            sm = mpl.cm.ScalarMappable(cmap="viridis", norm=norm)
            sm.set_array([])
            plt.colorbar(sm, ax=ax, label=r"$\beta$")

    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"kl_injection_lambda_sweep{suffix}", out_dir)


def plot_kl_injection_scaling_law(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Grokking epoch vs. 1/lambda_prior scaling law."""
    cr = camera_ready
    max_ep = _max_epochs(result)
    cond_names = list(result.runs.keys())
    lambda_conds = [c for c in cond_names if c.startswith("lambda_")]
    if not lambda_conds:
        return

    rows: list[dict] = []
    for cond in lambda_conds:
        lam = float(cond.split("_")[1])
        if lam == 0:
            continue
        for run in result.runs[cond]:
            g = run.grokking_epoch if run.grokking_epoch >= 0 else max_ep
            rows.append({"lambda": lam, "inv_lambda": 1.0 / lam, "grokking_epoch": g})

    if not rows:
        return
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(3.25, 2.0 if cr else 2.5))
    sns.scatterplot(
        data=df,
        x="inv_lambda",
        y="grokking_epoch",
        ax=ax,
        alpha=0.5,
        s=20 if cr else 50,
        color="#6366F1",
        edgecolor=None,
    )

    # The theorem predicts initial speedup with effective KL strength, but
    # finite optimization runs can saturate. Plot condition means so that
    # saturation is visible instead of hidden behind an unconstrained line fit.
    means = (
        df.groupby("lambda", as_index=False)
        .agg(inv_lambda=("inv_lambda", "mean"), grokking_epoch=("grokking_epoch", "mean"))
        .sort_values("inv_lambda")
    )
    ax.plot(
        means["inv_lambda"],
        means["grokking_epoch"],
        color="#EF4444",
        linewidth=1.2 if cr else 2,
        marker="o",
        markersize=3 if cr else 5,
        label="Mean",
    )

    fs = 7 if cr else 10
    ax.set_xlabel(r"$1/\beta$", fontsize=fs)
    ax.set_ylabel("Grokking Epoch", fontsize=fs)
    if not cr:
        ax.set_title("KL Speedup Scaling with Saturation")
        ax.legend(fontsize=7)
    if cr:
        ax.tick_params(labelsize=5.5)

    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"kl_injection_scaling_law{suffix}", out_dir)


def plot_kl_injection_partial_oracle(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure 6: Full oracle vs partial oracles."""
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    partial_colors = sns.color_palette("YlOrRd", n_colors=5)
    pi = 0

    for cond_name in result.runs:
        if cond_name == "full_oracle":
            color, ls = "#10B981", "-"
            label = "Full Oracle"
        elif cond_name.startswith("partial_"):
            color = partial_colors[pi % len(partial_colors)]
            ls = "-."
            label = cond_name.replace("_", " ").title()
            pi += 1
        else:
            continue
        _plot_mean_ci(ax, result.runs[cond_name], "test_acc",
                      color=color, linestyle=ls, label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Partial Oracle — Test Accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()
    _save(fig, "kl_injection_partial_oracle", out_dir)


def plot_kl_injection_annealing(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Grokking epoch vs. annealing cutoff."""
    cr = camera_ready
    max_ep = _max_epochs(result)
    anneal_conds = sorted(
        [c for c in result.runs if c.startswith("anneal_")],
        key=lambda c: int(c.split("_")[1]),
    )
    if not anneal_conds:
        return

    rows: list[dict] = []
    for cond in anneal_conds:
        cutoff = int(cond.split("_")[1])
        for r in result.runs[cond]:
            g = r.grokking_epoch if r.grokking_epoch >= 0 else max_ep
            rows.append({"cutoff": cutoff, "grokking_epoch": g, "seed": r.seed})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(3.25, 2.0 if cr else 2.5))

    for ref_name, ref_color, ref_label in [
        ("baseline", "#3B82F6", "Baseline"),
        ("always_on", "#10B981", "Always On"),
    ]:
        if ref_name in result.runs:
            grok = [r.grokking_epoch if r.grokking_epoch >= 0 else max_ep
                    for r in result.runs[ref_name]]
            mean_g = np.mean(grok)
            lw_ref = 1.0 if cr else 1.5
            ref_lbl = ref_label if cr else f"{ref_label} ({mean_g:.0f})"
            ax.axhline(mean_g, color=ref_color, linestyle="--", alpha=0.6,
                       linewidth=lw_ref, label=ref_lbl)

    ms = 4 if cr else 7
    lw = 1.2 if cr else 2
    sns.lineplot(data=df, x="cutoff", y="grokking_epoch", color="#6366F1",
                 marker="o", markersize=ms, linewidth=lw, ax=ax,
                 errorbar=("ci", 95), label="Annealing")

    fs = 7 if cr else 10
    ax.set_xlabel("Annealing Cutoff Epoch", fontsize=fs)
    ax.set_ylabel("Grokking Epoch", fontsize=fs)
    if not cr:
        ax.set_title("Annealing \u2014 Grokking Epoch vs. Cutoff")
        ax.legend()
    if cr:
        _cr_legend(ax, loc="center right")
        ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"kl_injection_annealing{suffix}", out_dir)


def plot_kl_injection_late_start(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Late injection: Grokking epoch vs late-start activation epoch."""
    cr = camera_ready
    max_ep = _max_epochs(result)
    late_conds = sorted(
        [c for c in result.runs if c.startswith("late_")],
        key=lambda c: int(c.split("_")[1]),
    )
    if not late_conds:
        return

    rows: list[dict] = []
    for cond in late_conds:
        start = int(cond.split("_")[1])
        for r in result.runs[cond]:
            g = r.grokking_epoch if r.grokking_epoch >= 0 else max_ep
            rows.append({"start_epoch": start, "grokking_epoch": g, "seed": r.seed})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(3.25, 2.0 if cr else 2.5))

    for ref_name, ref_color, ref_label in [
        ("baseline", "#3B82F6", "Baseline"),
        ("always_on", "#10B981", "Always On"),
    ]:
        if ref_name in result.runs:
            grok = [r.grokking_epoch if r.grokking_epoch >= 0 else max_ep
                    for r in result.runs[ref_name]]
            mean_g = np.mean(grok)
            lw_ref = 1.0 if cr else 1.5
            ref_lbl = ref_label if cr else f"{ref_label} ({mean_g:.0f})"
            ax.axhline(mean_g, color=ref_color, linestyle="--", alpha=0.6,
                       linewidth=lw_ref, label=ref_lbl)

    ms = 4 if cr else 7
    lw = 1.2 if cr else 2
    sns.lineplot(data=df, x="start_epoch", y="grokking_epoch", color="#F59E0B",
                 marker="s", markersize=ms, linewidth=lw, ax=ax,
                 errorbar=("ci", 95), label="Late Start")

    fs = 7 if cr else 10
    ax.set_xlabel("Activation Epoch", fontsize=fs)
    ax.set_ylabel("Grokking Epoch", fontsize=fs)
    if not cr:
        ax.set_title("Late Injection \u2014 Grokking Epoch vs. Activation")
        ax.legend()
    if cr:
        _cr_legend(ax, loc="center left")
        ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"kl_injection_late_start{suffix}", out_dir)


COMPARISON_STYLE: dict[str, tuple[str, str, str]] = {
    "baseline":        (BASELINE_COLOR, "--",  "Baseline"),
    "lottery_ticket":  (LOTTERY_COLOR, "-.",  "Lottery Ticket (Minegishi)"),
    "attention_prior": (ORACLE_COLOR, "-",   "Attention Prior (Ours)"),
    "combined":        (COMBINED_COLOR, "-",   "Combined"),
}


def plot_comparison_curves(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Comparison learning curves across transfer methods."""
    cr = camera_ready
    fig, ax = plt.subplots(figsize=(3.25, 2.0 if cr else 2.2))
    lw = 1.2 if cr else 2
    for cond_name in result.runs:
        if cond_name in COMPARISON_STYLE:
            color, ls, label = COMPARISON_STYLE[cond_name]
        else:
            color, ls = _style(cond_name)
            label = cond_name
        if cr:
            label = {"Lottery Ticket (Minegishi)": "Lottery Ticket",
                     "Attention Prior (Ours)": "Ours",
                     "Combined": "Combined",
                     "Baseline": "Baseline"}.get(label, label)
        runs = result.runs[cond_name]
        _plot_mean_ci(
            ax, runs, "test_acc", color=color, linestyle=ls,
            linewidth=lw, label=label, show_band=not cr)

    fs = 7 if cr else 10
    ax.set_xlabel("Epoch", fontsize=fs)
    ax.set_ylabel("Test Accuracy", fontsize=fs)
    if not cr:
        ax.set_title("Lottery Ticket vs. Attention Prior")
        ax.legend()
    ax.set_ylim(-0.05, 1.05)
    if cr:
        _cr_legend(ax, loc="center right", ncol=1)
        ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"comparison_curves_{result.name}{suffix}", out_dir)


def plot_comparison_scatter(
    result: ExperimentResult,
    *,
    camera_ready: bool = False,
    out_dir: Path = Path("figures"),
) -> None:
    """Per-seed grokking epoch scatter for comparison conditions."""
    cr = camera_ready
    if "lottery_ticket" not in result.runs or "attention_prior" not in result.runs:
        return
    max_ep = _max_epochs(result)
    lt_grok = np.array([r.grokking_epoch if r.grokking_epoch >= 0 else max_ep
                        for r in result.runs["lottery_ticket"]], dtype=float)
    ap_grok = np.array([r.grokking_epoch if r.grokking_epoch >= 0 else max_ep
                        for r in result.runs["attention_prior"]], dtype=float)

    figh = 2.8 if cr else 3.0
    fig, ax = plt.subplots(figsize=(3.25, figh))
    lim = max(lt_grok.max(), ap_grok.max()) * 1.1
    ax.plot([0, lim], [0, lim], color="#9CA3AF", linestyle="--", alpha=0.5,
            label=None if cr else "y = x")
    ss = 40 if cr else 70
    ax.scatter(lt_grok, ap_grok, s=ss, color="#10B981", edgecolor="black",
              linewidth=0.5, label=None if cr else "Per-seed")
    ms = 100 if cr else 180
    ax.scatter(lt_grok.mean(), ap_grok.mean(), s=ms, marker="*", c="#EF4444",
              edgecolors="black", label=None if cr else "Mean")
    fs = 7 if cr else 10
    ax.set_xlabel("LT Grokking Epoch" if cr else "Lottery Ticket \u2014 Grokking Epoch",
                 fontsize=fs)
    ax.set_ylabel("Ours Grokking Epoch" if cr else "Attention Prior \u2014 Grokking Epoch",
                 fontsize=fs)
    if not cr:
        ax.set_title("Per-Seed Grokking Epoch Comparison")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    if not cr:
        ax.legend(loc="lower right")
    if cr:
        ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    suffix = "_cr" if cr else ""
    _save(fig, f"comparison_scatter_{result.name}{suffix}", out_dir)


def plot_temporal(result: ExperimentResult, out_dir: Path = Path("figures")) -> None:
    """Generate all temporal ordering plots (full-size + camera-ready variants)."""
    print(f"[Temporal] Plotting {result.name}...")
    for cond_name in result.runs:
        plot_temporal_hero(result, cond_name, out_dir=out_dir)  # full-size
        plot_temporal_hero(result, cond_name, camera_ready=True, out_dir=out_dir)  # _cr
        plot_temporal_phase_diagram(result, cond_name, out_dir=out_dir)
        plot_temporal_phase_diagram(result, cond_name, camera_ready=True, out_dir=out_dir)
        plot_temporal_attention_heatmaps(result, cond_name, out_dir=out_dir)
        plot_temporal_supplementary(result, cond_name, out_dir=out_dir)


def plot_necessity(
    result: ExperimentResult,
    *,
    baseline_result: ExperimentResult | None = None,
    norm_matched_result: ExperimentResult | None = None,
    r_min: float | None = None,
    r_max: float | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Generate all necessity plots (full-size + camera-ready variants)."""
    print(f"[Necessity] Plotting {result.name}...")
    has_factorial = any(c in result.runs for c in ["oracle_wd", "adversarial_wd"])
    has_norm_matched = any(c.endswith("_nm") for c in result.runs)
    if has_factorial:
        plot_necessity_factorial(result, baseline_result=baseline_result, norm_matched_result=norm_matched_result, out_dir=out_dir)
        plot_necessity_factorial(result, baseline_result=baseline_result, norm_matched_result=norm_matched_result, camera_ready=True, out_dir=out_dir)
    plot_necessity_bar(result, out_dir=out_dir)
    plot_necessity_bar(result, camera_ready=True, out_dir=out_dir)
    plot_necessity_norm_overlay(result, r_min=r_min, r_max=r_max, out_dir=out_dir)
    if has_norm_matched:
        plot_necessity_norm_matched_bars(result, out_dir=out_dir)
        plot_necessity_nm_norm_overlay(result, out_dir=out_dir)
    if norm_matched_result is not None and has_factorial:
        plot_necessity_nm_norm_overlay(norm_matched_result, out_dir=out_dir)
        plot_necessity_composite(result, norm_matched_result, out_dir=out_dir)
        plot_necessity_composite(result, norm_matched_result, camera_ready=True, out_dir=out_dir)


def plot_kl_injection_scaling(
    lambda_result: ExperimentResult,
    out_dir: Path = Path("figures"),
) -> None:
    """Generate KL injection scaling-law plots (full-size + camera-ready)."""
    print(f"[KL Injection Scaling] Plotting {lambda_result.name}...")
    plot_kl_injection_lambda_sweep(lambda_result, out_dir=out_dir)
    plot_kl_injection_lambda_sweep(lambda_result, camera_ready=True, out_dir=out_dir)
    plot_kl_injection_scaling_law(lambda_result, out_dir=out_dir)
    plot_kl_injection_scaling_law(lambda_result, camera_ready=True, out_dir=out_dir)


def plot_kl_injection_ablations(
    annealing_result: ExperimentResult | None = None,
    partial_result: ExperimentResult | None = None,
    late_start_result: ExperimentResult | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Generate KL injection ablation plots (full-size + camera-ready)."""
    print("[KL Injection Ablations] Plotting...")
    if partial_result is not None:
        plot_kl_injection_partial_oracle(partial_result, out_dir=out_dir)
    if annealing_result is not None:
        plot_kl_injection_annealing(annealing_result, out_dir=out_dir)
        plot_kl_injection_annealing(annealing_result, camera_ready=True, out_dir=out_dir)
    if late_start_result is not None:
        plot_kl_injection_late_start(late_start_result, out_dir=out_dir)
        plot_kl_injection_late_start(late_start_result, camera_ready=True, out_dir=out_dir)


def plot_kl_injection(
    lambda_result: ExperimentResult,
    partial_result: ExperimentResult | None = None,
    annealing_result: ExperimentResult | None = None,
    late_start_result: ExperimentResult | None = None,
    out_dir: Path = Path("figures"),
) -> None:
    """Generate all KL injection plots (backward-compatible entry point)."""
    plot_kl_injection_scaling(lambda_result, out_dir=out_dir)
    plot_kl_injection_ablations(
        annealing_result=annealing_result,
        partial_result=partial_result,
        late_start_result=late_start_result,
        out_dir=out_dir,
    )


def plot_comparison(result: ExperimentResult, out_dir: Path = Path("figures")) -> None:
    """Generate all comparison plots (full-size + camera-ready)."""
    print(f"[Comparison] Plotting {result.name}...")
    plot_comparison_curves(result, out_dir=out_dir)
    plot_comparison_curves(result, camera_ready=True, out_dir=out_dir)
    plot_comparison_scatter(result, out_dir=out_dir)
    plot_comparison_scatter(result, camera_ready=True, out_dir=out_dir)


def plot_explaining_away_bound(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Empirical gradient norm vs theoretical upper bound."""
    print(f"[Explaining-Away] Plotting {result.name}...")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.0), sharex=True)

    for i, cond in enumerate(["bound_validation", "bound_validation_kl"]):
        if cond not in result.runs:
            continue
        ax = axes[i]
        runs = result.runs[cond]

        if "l2_grad_bound" in runs[0].history:
            _plot_mean_ci(ax, runs, "l2_grad_bound", color="#9CA3AF", linestyle="--", label="Theoretical Bound")

        if "l2_empirical_grad_norm" in runs[0].history:
            _plot_mean_ci(ax, runs, "l2_empirical_grad_norm", color="#8B5CF6", label="Empirical Gradient")
        elif "l2_wq_grad_norm" in runs[0].history:
            _plot_mean_ci(ax, runs, "l2_wq_grad_norm", color="#8B5CF6", label=r"$\|\nabla W_Q\|$")

        ax.set_yscale("log")
        ax.set_title(_label(cond))
        ax.set_ylabel(r"$\|\partial\mathcal{L}/\partial\ell_j\|$")
        ax.set_xlabel("Epoch")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)

    fig.tight_layout()
    _save(fig, "explaining_away_bound", out_dir)


def plot_embedding_evolution(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Evolution of Delta_emb geometric components."""
    print(f"[Embedding Dynamics] Plotting {result.name}...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 3.0))

    conds = list(result.runs.keys())
    for cond in conds:
        runs = result.runs[cond]
        color, ls = _style(cond)

        if "subspace_incoherence" in runs[0].history:
            _plot_mean_ci(ax1, runs, "subspace_incoherence", color=color, label=_label(cond))

        if "min_informative_dist" in runs[0].history:
            _plot_mean_ci(ax2, runs, "min_informative_dist", color=color, label=_label(cond))

    ax1.set_title("Subspace Incoherence")
    ax1.set_ylabel(r"$\delta$ (max cosine sim)")
    ax1.set_xlabel("Epoch")

    ax2.set_title("Embedding Separation")
    ax2.set_ylabel(r"$\varepsilon_{\mathrm{raw}}$ (min dist)")
    ax2.set_xlabel("Epoch")

    ax1.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "embedding_evolution", out_dir)


def plot_regularizers_comparison(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Comparison of different regularizers."""
    print(f"[Regularizers] Plotting {result.name}...")
    fig, ax = plt.subplots(figsize=(4.5, 3.0))

    for cond in result.runs:
        color, ls = _style(cond)
        _plot_mean_ci(ax, result.runs[cond], "test_acc", label=_label(cond), color=color, linestyle=ls)

    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_title("Regularizer Comparison")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "regularizers_comparison", out_dir)


def plot_decoupled_generalization(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Training with frozen attention weights."""
    print(f"[Decoupled] Plotting {result.name}...")
    expected = {"fully_coupled", "attention_frozen_oracle"}
    missing = expected - set(result.runs)
    if missing:
        print(f"[Decoupled] Warning: missing condition(s): {sorted(missing)}")
    fig, ax = plt.subplots(figsize=(4.5, 3.0))

    for cond in result.runs:
        color, ls = _style(cond)
        _plot_mean_ci(ax, result.runs[cond], "test_acc", label=_label(cond), color=color, linestyle=ls)

    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_title("Decoupled Training (Frozen Attention)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "decoupled_generalization", out_dir)


def plot_length_generalization(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Accuracy on T=10, 20, 50 after training on T=5."""
    print(f"[Length Gen] Plotting {result.name}...")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.0), sharey=True)

    lengths = ["test", "T10", "T20", "T50"]
    labels = ["T=6 (Train Len)", "T=10", "T=20", "T=50"]

    for i, cond in enumerate(["baseline_distractors", "kl_accelerated_distractors"]):
        if cond not in result.runs:
            continue
        ax = axes[i]
        runs = result.runs[cond]
        for length, lbl in zip(lengths, labels, strict=False):
            metric = f"{length}_acc" if length != "test" else "test_acc"
            _plot_mean_ci(ax, runs, metric, label=lbl)

        ax.set_title(_label(cond))
        ax.set_xlabel("Epoch")
        if i == 0:
            ax.set_ylabel("Accuracy")
        ax.legend(fontsize=6)

    fig.tight_layout()
    _save(fig, "length_generalization", out_dir)


def plot_multi_head_mass(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Aggregated attention mass in multi-head models."""
    print(f"[Multi-Head] Plotting {result.name}...")
    fig, ax = plt.subplots(figsize=(4.5, 3.0))

    for cond in result.runs:
        history = result.runs[cond][0].history
        mass_keys = [k for k in history if "attn_mass" in k]
        if not mass_keys:
            continue
        # Layer 1 uses diagonal attention, so off-diagonal oracle-token mass is
        # structurally zero. The routing claim is about the causal second layer.
        mass_key = next((k for k in mass_keys if k.startswith("l2_")), mass_keys[0])
        color, ls = _style(cond)
        _plot_mean_ci(ax, result.runs[cond], mass_key, label=_label(cond), color=color, linestyle=ls)

    ax.set_ylabel("Aggregated Attention Mass")
    ax.set_xlabel("Epoch")
    ax.set_title("Multi-Head Attention Convergence")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "multi_head_mass", out_dir)


def plot_autoregressive_grokking(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: 4-phase grokking in autoregressive parity."""
    print(f"[Autoregressive] Plotting {result.name}...")
    hero_cond = "autoregressive_kl"
    if hero_cond not in result.runs and result.runs:
        hero_cond = next(iter(result.runs.keys()))
    plot_temporal_hero(result, hero_cond, out_dir=out_dir)
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    for cond in result.runs:
        color, ls = _style(cond)
        _plot_mean_ci(ax, result.runs[cond], "test_acc", label=_label(cond), color=color, linestyle=ls)
    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_title("Autoregressive Sparse Parity Grokking")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "autoregressive_parity", out_dir)


def plot_dimension_ablation(
    results: list[ExperimentResult],
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Effect of embedding dimension on grokking speed."""
    print("[Dim Ablation] Plotting...")
    fig, ax = plt.subplots(figsize=(4.5, 3.0))

    dim_palette = ["#2563EB", "#7C3AED", "#DB2777", "#EA580C", "#10B981"]

    def _dim_key(res: ExperimentResult) -> int:
        kl_conds = [c for c in res.runs if "kl" in c]
        cond = kl_conds[0] if kl_conds else (next(iter(res.runs.keys())) if res.runs else "")
        parts = cond.split("_")
        try:
            return int(parts[2]) if len(parts) > 2 else 0
        except ValueError:
            return 0

    results_sorted = sorted(results, key=_dim_key)

    for i, res in enumerate(results_sorted):
        kl_conds = [c for c in res.runs if "kl" in c]
        if not kl_conds and res.runs:
            kl_conds = [next(iter(res.runs.keys()))]

        if kl_conds:
            kl_cond = kl_conds[0]
            parts = kl_cond.split("_")
            dim = parts[2] if len(parts) > 2 else kl_cond
            color = dim_palette[i % len(dim_palette)]
            _plot_mean_ci(ax, res.runs[kl_cond], "test_acc", label=f"d={dim}", color=color)

    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_title("Impact of Embedding Dimension")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "dimension_ablation", out_dir)


def plot_goldilocks_zone(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Test Accuracy vs Fixed Norm r (Goldilocks Zone)."""
    print(f"[Goldilocks] Plotting {result.name}...")
    fig, ax = plt.subplots(figsize=(4.5, 3.0))

    norms = []
    accuracies = []
    cis = []

    for cond_name, runs in result.runs.items():
        parts = cond_name.split("_")
        try:
            r = float(parts[1]) if len(parts) > 1 else float(cond_name)
        except ValueError:
            r = 1.0 # fallback
        norms.append(r)

        accs = [r.history["test_acc"][-1] for r in runs]
        accuracies.append(np.mean(accs))
        cis.append(1.96 * np.std(accs) / np.sqrt(len(accs)))

    idx = np.argsort(norms)
    norms = np.array(norms)[idx]
    accuracies = np.array(accuracies)[idx]
    cis = np.array(cis)[idx]

    ax.errorbar(norms, accuracies, yerr=cis, fmt='-o', color="#10B981", capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("Fixed Frobenius Norm $r$ (Log Scale)")
    ax.set_ylabel("Final Test Accuracy")
    ax.set_title("The Capacity Goldilocks Zone")
    ax.set_ylim(-0.05, 1.05)

    ax.text(0.15, 0.1, "$r_{min}$", color="red", fontsize=8, ha="center")
    ax.text(10, 0.9, "Grokking", color="green", fontsize=8, ha="center")
    ax.text(70, 0.1, "$r_{max}$", color="red", fontsize=8, ha="center")

    fig.tight_layout()
    _save(fig, "goldilocks_zone", out_dir)


def plot_dynamic_routing_plateau(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Explaining-away plateau in Variable-Position Addition."""
    print(f"[Dynamic Routing] Plotting {result.name}...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.0))

    for cond_name, runs in result.runs.items():
        if not runs:
            continue
        color, ls = _style(cond_name)
        _plot_mean_ci(ax1, runs, "test_acc", label=_label(cond_name), color=color, linestyle=ls)

    ax1.set_ylabel("Test Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_title("Grokking Dynamics (Dynamic Positions)")
    ax1.legend()

    baseline_runs = result.runs.get("baseline", [])
    if baseline_runs and "l2_grad_bound_ratio" in baseline_runs[0].history:
        _plot_mean_ci(ax2, result.runs["baseline"], "l2_grad_bound_ratio", color="#EF4444", label="Empirical / Bound")
        ax2.axhline(1.0, color="black", linestyle="--", alpha=0.5)
        ax2.set_ylabel("Gradient Ratio")
        ax2.set_xlabel("Epoch")
        ax2.set_title("Explaining-Away Bound")
    elif baseline_runs and "l2_wq_grad_norm" in baseline_runs[0].history:
        _plot_mean_ci(ax2, result.runs["baseline"], "l2_wq_grad_norm", color="#EF4444", label=r"$\|\nabla W_Q\|$")
        ax2.set_yscale("log")
        ax2.set_ylabel("Attention Gradient Norm")
        ax2.set_xlabel("Epoch")
        ax2.set_title("Attention Gradient")

    fig.tight_layout()
    _save(fig, "dynamic_routing_plateau", out_dir)


def plot_teacher_student_distillation(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Acceleration via Teacher-Student structural distillation."""
    print(f"[Teacher-Student] Plotting {result.name}...")
    fig, ax = plt.subplots(figsize=(4.5, 3.0))

    for cond_name, runs in result.runs.items():
        color, ls = _style(cond_name)
        _plot_mean_ci(ax, runs, "test_acc", label=_label(cond_name), color=color, linestyle=ls)

    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_title("Structural Distillation Acceleration")
    ax.legend(fontsize=8)

    fig.tight_layout()
    _save(fig, "teacher_student_distillation", out_dir)


def plot_optimizer_robustness_decay(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: Parameter norm decay robustness across batch sizes and momentum."""
    print(f"[Optimizer Robustness] Plotting {result.name}...")
    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    active = [(c, r) for c, r in result.runs.items() if r]
    colors = sns.color_palette("tab10", n_colors=max(1, len(active)))

    for i, (cond_name, runs) in enumerate(active):
        metric = "mlp_norm" if "mlp_norm" in runs[0].history else "l2_mlp_norm"
        if metric not in runs[0].history:
            continue
        _epochs, mean, std = _runs_mean_std(runs, metric)
        x_key = "optimizer_step" if "optimizer_step" in runs[0].history else "epoch"
        x = np.asarray(runs[0].history[x_key])
        if len(x) != len(mean):
            x = x[:len(mean)]
            mean = mean[:len(x)]
            std = std[:len(x)]
        n = len(runs)
        ci = 1.96 * std / np.sqrt(max(n, 1))
        ls = "--" if cond_name.startswith("beta_") else "-"
        color = colors[i]
        ax.plot(x, mean, color=color, linestyle=ls, linewidth=1.8, label=_label(cond_name))
        if n > 1:
            ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.15, linewidth=0)

    ax.set_yscale("log")
    ax.set_ylabel("MLP Parameter Norm (Log Scale)")
    ax.set_xlabel("Optimizer Step" if active and "optimizer_step" in active[0][1][0].history else "Epoch")
    ax.set_title("Optimizer Robustness (Phase 2 Decay)")
    ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    _save(fig, "optimizer_robustness_decay", out_dir)


def plot_task_diversity_grid(
    result: ExperimentResult,
    *,
    out_dir: Path = Path("figures"),
) -> None:
    """Figure: 3×3 diversity grid (Addition, Parity, Permutations).

    Columns:
      0. Train (blue) vs Test (grey) accuracy on the baseline — visualizes the
         memorization-to-generalization gap.
      1. Empirical attention-gradient norm divided by the explaining-away
         bound (red); the dashed line at 1 marks where the bound becomes tight.
      2. Baseline test accuracy (grey) vs KL-prior test accuracy (green) —
         visualizes KL acceleration.
    """
    print(f"[Task Diversity] Plotting {result.name}...")
    tasks = ["add", "parity", "perm"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))

    for i, task in enumerate(tasks):
        baseline_cond = f"{task}_baseline"
        kl_cond = f"{task}_kl"

        ax0 = axes[i, 0]
        if "train_acc" in result.runs[baseline_cond][0].history:
            _plot_mean_ci(ax0, result.runs[baseline_cond], "train_acc",
                          color="#3B82F6", label="Train")
        if "test_acc" in result.runs[baseline_cond][0].history:
            _plot_mean_ci(ax0, result.runs[baseline_cond], "test_acc",
                          color="#6B7280", label="Test")
        ax0.set_title(f"{task.upper()}: Train vs Test (Baseline)")
        ax0.set_ylabel("Accuracy")
        ax0.set_ylim(-0.05, 1.05)
        ax0.legend(fontsize=8, loc="lower right")

        ax1 = axes[i, 1]
        if "l2_grad_bound_ratio" in result.runs[baseline_cond][0].history:
            _plot_mean_ci(ax1, result.runs[baseline_cond],
                          "l2_grad_bound_ratio",
                          color="#EF4444", label="Empirical / Bound")
            ax1.axhline(1.0, color="black", linestyle="--", alpha=0.5,
                        label="Bound threshold")
            ax1.set_title(f"{task.upper()}: Explaining-Away Bound")
            ax1.set_ylabel(r"$\|\nabla\mathcal{L}\|\,/\,\mathrm{bound}$")
            ax1.legend(fontsize=8, loc="upper right")

        ax2 = axes[i, 2]
        if "test_acc" in result.runs[baseline_cond][0].history:
            _plot_mean_ci(ax2, result.runs[baseline_cond], "test_acc",
                          color="#6B7280", label="Baseline")
        if "test_acc" in result.runs[kl_cond][0].history:
            _plot_mean_ci(ax2, result.runs[kl_cond], "test_acc",
                          color="#10B981", label="KL Prior")
        ax2.set_title(f"{task.upper()}: Baseline vs KL Prior (Test Acc.)")
        ax2.set_ylabel("Test Accuracy")
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=8, loc="lower right")

    for ax in axes.flat:
        ax.set_xlabel("Epoch")

    fig.tight_layout()
    _save(fig, "task_diversity_grid", out_dir)
