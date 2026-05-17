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
│   ├── make_moa_figure.py        # Mechanism-of-action recovery figures
│   ├── vorinostat_figures.py     # Continuous dose×time case study
│   └── plot_trajectories_paper.py# Publication trajectory figure
├── benchmarks/
│   ├── run_standard_splits.sh    # split_1..split_5
│   ├── run_time_dose_splits.sh   # time / dose generalization
│   ├── aggregate_results.py      # Logs -> summary CSV
│   ├── figures/                  # Generated figures
│   └── logs/                     # Benchmark logs and 5-fold summaries
├── result/                       # Loss-curve plotting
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
cd benchmarks
./run_standard_splits.sh cuda:0       # split_1..5
./run_time_dose_splits.sh cuda:0      # time / dose splits
python aggregate_results.py           # writes the summary CSV
```

### Clean 5-fold recompute
```bash
python scripts/reeval_5fold.py        # -> benchmarks/logs/SUMMARY_5fold_clean.md
python scripts/reeval_sdst_5fold.py   # -> benchmarks/logs/SUMMARY_sdst_5fold_clean.md
```

### Capability experiments (what static baselines structurally cannot do)
These showcase VeloPert's continuous-time/dose ODE and interpretability.
They each write a `SUMMARY_*.md` table under `benchmarks/logs/`.

```bash
# A1 — time extrapolation: hold a time point out, predict it.
#   Baselines: NoChange(x0) and NearestSeenTime (the static-model ceiling).
python main.py --mode train --split time_prognostic --device cuda:0   # train first
python scripts/eval_time_extrapolation.py --split time_prognostic \
       --ckpt saved_models/velopert_time_prognostic_best.pth

# A2 — dose generalization: hold doses out, predict unseen doses.
python main.py --mode train --split dose_extrap --device cuda:0
python scripts/eval_dose_generalization.py --split dose_extrap \
       --ckpt saved_models/velopert_dose_extrap_best.pth

# C — ablations (ODE on/off, decoder time encoder, loss terms).
python scripts/ablation.py --split split_1 --device cuda:0 --epochs 100

# B — sci-Plex cross-dataset + unseen-drug (ood) generalization.
python scripts/eval_sciplex.py --split sciplex_ood --device cuda:0

# D — quantitative MoA recovery (Morgan vs VeloPert v0 / drug_embed).
VELOPERT_CKPT=saved_models/velopert_split_1_best.pth python scripts/moa_quant.py
```

Ablation knobs are also exposed on the trainer:
`python main.py --mode train --use_ode False --dec_time sincos --w_curv 0 --tag myablation`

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
