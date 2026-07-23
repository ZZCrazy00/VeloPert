# Project Structure

This repository is organized around a compact source tree plus local artifacts
that are intentionally excluded from GitHub.

## Source Code

- `main.py`: primary VeloPert train/eval CLI.
- `run.sh`: wrapper for training, evaluation, and data-prep commands.
- `velopert_models/`: model definitions.
- `velopert_utils/`: data splits, metrics, paths, and helper utilities.
- `scripts/train.py`: shared training loop used by `main.py`.
- `scripts/eval*.py`: standard, time, and dose evaluation entry points.
- `scripts/build_l1000_ood_splits.py`: create OOD split CSV files.
- `scripts/materialize_l1000_ood_splits.py`: add OOD split labels to an h5ad file.
- `scripts/download_l1000_pretrain_zenodo.py`: optional pretraining-data downloader.
- `configs/`: lightweight model/config examples.

## Local Artifacts

These directories are intentionally local and can be large:

- `data/`: processed L1000 datasets.
- `saved_models/`: checkpoints organized by experiment family.
- `logs/`: background manager logs and per-job logs.
- `result/`: generated tables and summaries.
- `figures/`: generated publication figures.
- `external_baselines/`: optional third-party checkouts.

The artifact directories are ignored by git. Keep public code in the source
tree above; keep generated outputs under ignored artifact directories.

Local one-off analysis, plotting, queue, and external-baseline scripts are not
part of the default GitHub export.
