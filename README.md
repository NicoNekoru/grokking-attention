# Grokking as Structural Inference

Code for [**Grokking as Structural Inference: Transformers Need Bayesian Lottery Tickets**](https://arxiv.org/abs/2605.15787) (Kai Hidajat, Solden Stoll, Joseph An, 2026).

This repository trains small causal Transformers on algorithmic sequence tasks and studies grokking through the lens of **structural inference**: generalization requires both a Goldilocks MLP capacity bound and sufficient attention mass on informative tokens. The codebase implements the paper's KL-based structural prior, reproduces all main and appendix figures, and provides a modular experiment runner for ablations.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/) (recommended) or pip.

```bash
git clone https://github.com/niconekoru/grokking-attention.git
cd grokking-attention
uv sync
```

Or with pip:

```bash
pip install -e .
```

For Google Colab, open [`notebooks/colab_experiments.ipynb`](notebooks/colab_experiments.ipynb). The notebook installs the package and walks through every experiment in paper order.

## Quick start

Train a single modular-addition run from the command line:

```bash
uv run python main.py --task modular_addition --epochs 5000 --weight-decay 1.0
```

Add a structural prior (oracle KL regularization):

```bash
uv run python main.py --lambda-prior 1.0 --prior-path path/to/oracle.pt
```

## Reproducing figures

Precomputed training histories are stored under [`checkpoints/`](checkpoints/) (Git LFS). Regenerate all PDF figures with:

```bash
uv run python scripts/plot_from_checkpoints.py
```

Figures are written to [`figures/`](figures/). To plot a subset:

```bash
uv run python scripts/plot_from_checkpoints.py --only temporal kl_injection comparison
```

To rerun experiments from scratch instead of using saved checkpoints, use the Colab notebook or call experiment modules directly:

```python
from src.experiments.oracles import make_sparse_oracle
from src.experiments import temporal, necessity, comparison
from src.experiments.kl_injection import build_lambda_sweep

oracle = make_sparse_oracle(seq_len=5, query_idx=4, key_positions=[1, 3])
result = temporal.run("modular_addition", {"p": 113, "train_frac": 0.3}, oracle, seeds=range(5))
```

Each experiment module exposes a `run()` function (or `build_*` helpers for factorial designs) and returns an `ExperimentResult` with per-epoch histories and grokking milestones.

## Repository layout

```
src/
  model.py          # Two-layer causal Transformer (diagonal + full attention)
  train.py          # Training loop with optional KL structural prior
  config.py         # ModelConfig, TrainConfig, DataConfig dataclasses
  datasets/         # Algorithmic task registry (modular arithmetic, parity, etc.)
  experiments/      # Paper experiments, metrics callbacks, and plotting
scripts/
  plot_from_checkpoints.py
notebooks/
  colab_experiments.ipynb
checkpoints/        # Saved experiment results (Git LFS)
figures/            # Generated PDFs
```

## Experiments and paper figures

| Module | Paper section | What it tests |
|--------|---------------|---------------|
| `temporal` | 6.1, Fig. 1 | Four-phase dynamics; structural alignment precedes generalization |
| `necessity` | 6.2, Fig. 2 | 2×2 factorial: oracle/adversarial × weight decay |
| `kl_injection` | 6.3, Fig. 3 | KL prior strength scaling and intervention timing |
| `comparison` | 6.4, Fig. 4 | Bayesian ticket vs. magnitude-pruned lottery ticket |
| `explaining_away` | App. | Attention gradient norm vs. theoretical bound |
| `embedding_dynamics` | App. | Embedding geometry during grokking |
| `regularizers` | App. | KL prior vs. entropy / L1 attention penalties |
| `decoupled` | App. | Frozen-oracle two-phase training |
| `goldilocks` | App. | MLP capacity (QK norm) ablation |
| `dynamic_routing` | App. | Variable-position addition with distractors |
| `task_diversity` | App. | Prior transfer across task families |
| `teacher_student` | App. | Empirical vs. oracle vs. distilled priors |
| `comparison` + others | App. | Additional ablations (length, multi-head, optimizer, etc.) |

## Tasks

Tasks are registered in `src/datasets/` and instantiated via `build_task(name, **kwargs)`:

| Task | Description |
|------|-------------|
| `modular_addition` | `(a + b + ...) mod p` |
| `modular_multiplication` | `(a × b) mod p` |
| `k_sparse_parity` | Parity of k selected bits |
| `permutation_composition` | Compose permutations on n elements |
| `variable_position_addition` | Operands at random positions with distractors |
| `varied_operand_count` / `varied_operator` | Generalization stress tests |
| `nested_composition` | Nested modular operations |

Each task exposes an oracle dependency graph used for metric callbacks and KL priors via `src/experiments/oracles.py`.

## Citation

```bibtex
@article{hidajat2026grokking,
  title={Grokking as Structural Inference: Transformers Need Bayesian Lottery Tickets},
  author={Hidajat, Kai and Stoll, Solden and An, Joseph},
  journal={arXiv preprint arXiv:2605.15787},
  year={2026}
}
```
