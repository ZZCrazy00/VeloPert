# VeloPert

VeloPert predicts drug-induced gene-expression perturbations with an
XPert-style encoder/decoder and a continuous-time Neural ODE latent dynamics
module.

The final model uses a Neural ODE transition, a smooth time decoder, and
reconstruction, direction, and DEG losses. A `cond_latent_ode` baseline is
included for ODE-family comparisons.

## Repository

- `main.py`: train/evaluate CLI.
- `run.sh`: command wrapper for common training, evaluation, and data-prep jobs.
- `velopert_models/`: model definitions.
- `velopert_utils/`: splits, metrics, paths, and data utilities.
- `scripts/`: core training, evaluation, and dataset preparation scripts.
- `configs/`: lightweight experiment configs.
- `docs/`: project notes and reproducibility documentation.

Large local artifacts are intentionally ignored by git:

- `data/`: processed datasets.
- `saved_models/`: checkpoints.
- `logs/`: run logs.
- `result/`: generated tables and outputs.
- `figures/`: generated publication figures.
- `external_baselines/`: optional third-party baseline checkouts kept out of git.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build for your system if the default pip
wheel is not appropriate.

## Quick Start

Place the required processed L1000 files under `data/`:

- `data/l1000_mdmt_68830_subset.h5ad`
- `data/l1000_mdmt_68830_subset_with_ood_splits.h5ad`
- `data/all_drugs_idx2morgan.npy`

Then run:

```bash
./run.sh train --split split_1 --device cuda:0
./run.sh eval --split split_1 --device cuda:0
```

Useful references:

- `RUNBOOK.md`: common commands.
- `docs/PROJECT_STRUCTURE.md`: repository layout.
- `docs/SCRIPT_INDEX.md`: script map.
- `data/README.md`: expected local datasets.
- `saved_models/README.md`: checkpoint organization.

## GitHub Notes

This repository is configured so `git add .` keeps source and lightweight
documentation while excluding datasets, checkpoints, logs, generated results,
figures, manuscript binaries, local environments, and caches.

Choose and add a `LICENSE` before publishing.
