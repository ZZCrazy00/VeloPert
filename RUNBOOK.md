# VeloPert Runbook

Use `./run.sh` for routine work. The public command surface is intentionally
small; local paper-analysis and queue scripts are excluded from the default
GitHub export.

## Train And Evaluate

```bash
./run.sh train --split split_1 --device cuda:0 --epochs 100 --batch_size 128
./run.sh eval --split split_1 --device cuda:0 --batch_size 128
```

## Continuous Generalization

```bash
./run.sh eval-time --split time_extrap_clean --ckpt saved_models/velopert_time_extrap_clean_best.pth
./run.sh eval-dose --split dose_extrap --ckpt saved_models/velopert_dose_extrap_best.pth
```

## Data Utilities

```bash
./run.sh check-splits data/l1000_mdmt_68830_subset.h5ad
./run.sh build-ood-splits --data_path data/l1000_mdmt_68830_subset.h5ad
./run.sh materialize-ood-splits
./run.sh download-pretrain
```

Artifact directories:

- `saved_models/`: checkpoints grouped by experiment family.
- `logs/`: manager logs, per-job logs, launch scripts, and pid files.
- `result/`: generated CSV/MD/PNG/PDF outputs.
- `data/`: local processed datasets.

These directories are local and ignored by git.
