# Scripts

Use `./run.sh` for routine commands. The public script surface is intentionally
small:

- `train.py`: shared VeloPert training loop.
- `eval.py`: standard split evaluation and full-input prediction.
- `eval_time_extrapolation.py`: continuous-time evaluation.
- `eval_dose_generalization.py`: continuous-dose evaluation.
- `build_l1000_ood_splits.py`: create sidecar OOD split CSV files.
- `materialize_l1000_ood_splits.py`: add sidecar split labels to an h5ad file.
- `download_l1000_pretrain_zenodo.py`: download the optional pretraining archive.
