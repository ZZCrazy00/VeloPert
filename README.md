# VeloPert: Drug Perturbation Prediction with Neural ODEs

VeloPert is a biologically informed model for predicting gene expression changes
under drug perturbations across different treatment times. It combines the
gene-specific modeling of **XPert** with the continuous-time trajectory
inference of **VeloTrace**.

## Features
- **Neural ODE Engine**: Models gene expression as a continuous trajectory, allowing prediction at any time point.
- **Gene-Specific Embeddings**: Inspired by XPert, learns individual representations for each gene.
- **Smooth Time Decoder**: A learnable low-frequency time embedding feeds the decoder, keeping predictions well-behaved between observed time anchors.
- **Drug Integration**: Incorporates molecular features (e.g., Morgan fingerprints) to guide the ODE trajectory.
- **Scalable Architecture**: Works on high-dimensional scRNA-seq data (HVGs).

## Project Layout
```
VeloPert/
├── main.py                       # CLI entry point (train / predict)
├── run_xpert_mdmt.py             # XPert baseline using the same splits
├── velopert_models/
│   ├── __init__.py
│   └── model.py                  # VeloPert architecture (encoder, ODEFunc, smooth time decoder)
├── velopert_utils/
│   ├── data_utils.py             # L1000Dataset + data split loading
│   ├── metrics.py                # Shared evaluation helpers
│   ├── paths.py                  # Centralized default paths
│   ├── check_splits.py           # Sanity-check split sizes
│   └── check_velocity_cheating.py# ODE velocity diagnostic
├── scripts/
│   ├── train.py                  # Training loop
│   ├── eval.py                   # Standalone evaluation
│   ├── reeval_5fold.py           # Clean 5-fold recompute (MDMT)
│   ├── reeval_sdst_5fold.py      # Clean 5-fold recompute (SDST)
│   ├── eval_time_extrapolation.py# Few-shot continuous-time generalization
│   ├── eval_dose_generalization.py# Dose generalization
│   ├── consolidate_all.py         # Consolidate experiment outputs into result/
│   ├── plot_results.py           # VeloPert vs XPert results bar chart
│   ├── vorinostat_figures.py     # Continuous dose×time case study
│   └── plot_trajectories_paper.py# Publication trajectory figure
├── benchmarks/
│   ├── RESULTS.md                # Headline results (VeloPert vs XPert)
│   ├── run_standard_splits.sh    # split_1..split_5
│   ├── run_time_dose_splits.sh   # time / dose generalization
│   ├── figures/                  # Generated figures (incl. fig_results_bar.png)
│   └── logs/                     # compact summary markdown files
├── result/                       # consolidated tables, analysis, and charts
├── data/                         # h5ad datasets (not tracked in git)
└── saved_models/                 # Trained checkpoints (not tracked in git)
    ├── velopert_split_*_best.pth # MDMT-subset checkpoints used by eval.py
    ├── mdmt_split/               # MDMT 5-fold checkpoints
    └── sdst_split/               # SDST 5-fold checkpoints
```

## Quick Start

### Installation
```bash
pip install torch torchdiffeq scanpy scikit-learn scipy rdkit-pypi
```

### Training
Default split is `split_1`. Override with `--split` and `--device`:
```bash
python main.py --mode train --split split_1 --device cuda:0
```
Checkpoints are written to `saved_models/velopert_<split>_best.pth`.

### Evaluation
```bash
python scripts/eval.py --split split_1 --device cuda:0
```

### Benchmark sweeps
```bash
./benchmarks/run_standard_splits.sh cuda:0       # split_1..5
./benchmarks/run_time_dose_splits.sh cuda:0      # time / dose splits
python scripts/consolidate_all.py                # writes result/*.csv and summary markdown
```

### Clean 5-fold recompute
```bash
python scripts/reeval_5fold.py        # -> benchmarks/logs/SUMMARY_5fold_clean.md
python scripts/reeval_sdst_5fold.py   # -> benchmarks/logs/SUMMARY_sdst_5fold_clean.md
```

### Continuous time/dose generalization (vs static SOTA XPert)
Headline results and figure: see `EXPERIMENTAL_SUMMARY.md`,
`result/EXPERIMENT_ANALYSIS.md`, and `benchmarks/figures/fig_results_bar.png`.

```bash
# Dose generalization: hold out high doses, predict them.
python main.py --mode train --split dose_extrap --device cuda:0
python scripts/eval_dose_generalization.py --split dose_extrap \
       --ckpt saved_models/velopert_dose_extrap_best.pth

# Few-shot continuous-time: <pct>% of the target-horizon (24h) labels
# in training, predict the held-out 24h state.
python main.py --mode train --split time_extrap_clean_few_20 --device cuda:0 --tag few20
python scripts/eval_time_extrapolation.py --split time_extrap_clean_few_20 \
       --ckpt saved_models/velopert_time_extrap_clean_few_20_few20_best.pth

# XPert baseline on the identical split (same get_data_splits partition):
python run_xpert_mdmt.py --split time_extrap_clean_few_20 --device cuda:0

# Regenerate the results bar chart:
python scripts/plot_results.py
```

### Inference (programmatic)
```python
from velopert_models import VeloPert
import torch

model = VeloPert(gene_num=5000)
model.load_state_dict(torch.load('saved_models/velopert_split_1_best.pth'))
x_pred, _, _ = model(x0, drug_feat, dose, torch.tensor([[1.5]]))
```

## Configuration
All default paths live in `velopert_utils/paths.py`. CLI flags
`--data_path` / `--drug_feat_path` override them.

## Notes
- `data/` and `saved_models/` are excluded from git (large `.h5ad` and `.pth`
  files) and are kept locally only.

## References
1. XPert: Modelling drug-induced cellular perturbation responses.
2. VeloTrace: RNA velocity trajectory inference with Deep Neural ODE.
