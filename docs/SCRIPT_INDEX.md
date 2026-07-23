# Script Index

Use `./run.sh` first. Public scripts are limited to stable entry points:

- `scripts/train.py`: shared VeloPert training loop.
- `scripts/eval.py`: standard split evaluation.
- `scripts/eval_time_extrapolation.py`: continuous-time evaluation.
- `scripts/eval_dose_generalization.py`: continuous-dose evaluation.
- `scripts/build_l1000_ood_splits.py`: create OOD split CSV files.
- `scripts/materialize_l1000_ood_splits.py`: add OOD split labels to an h5ad file.
- `scripts/download_l1000_pretrain_zenodo.py`: download the optional pretraining archive.

Local paper-analysis, plotting, queue, and baseline scripts are excluded from
the default GitHub export to keep the repository compact.
