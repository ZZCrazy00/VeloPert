# VeloPert

VeloPert: a conditional neural ordinary differential equationmodel for continuous-time and dose-conditioned transcriptional response prediction

Predicting drug-induced transcriptional responses across unobserved concentrations and exposure times remains a central challenge in virtual cell modeling. Despite their extensive coverage of chemical perturbations, existing transcriptomic atlases provide limited temporal resolution, hindering the characterization of dynamic cellular responses. Here, we introduce VeloPert, a conditional neural ordinary differential equation model that captures the continuous evolution of drug-induced transcriptional responses. VeloPert encodes matched untreated expression profiles into initial latent cellular states. Drug concentration continuously modulates the latent velocity field by scaling and shifting features derived from molecular fingerprints. Numerical integration of this field enables prediction at arbitrary exposure times. We evaluated VeloPert using 68,830 L1000 expression profiles collected at 3, 6 and 24 h. Across 30 time and dose generalization settings, VeloPert achieved the highest Pearson correlation between predicted and observed expression changes, averaging 0.6478, a 15.4\% relative improvement over a state-of-the-art baseline (0.5612). VeloPert further preserved differential gene expression rankings and pathway signatures in unseen drug–cell line combinations. These findings highlight the potential of continuous dynamical modeling to guide experimental design and facilitate the investigation of drug-induced transcriptional dynamics.

## Repository

- `main.py`: train/evaluate/predict CLI.
- `run.sh`: command wrapper for common training, evaluation, and data-prep jobs.
- `velopert_models/`: model definitions.
- `velopert_utils/`: splits, metrics, paths, and data utilities.
- `scripts/`: core training, evaluation, and dataset preparation scripts.
- `configs/`: lightweight experiment configs.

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

## Prediction

After training, run the following command to predict treated expression for
every input row, preserving the original row and gene order.

```bash
./run.sh predict --split split_1 --output_path result/predictions.h5ad
```

Use `--data_path` to select an input H5AD with controls in `obsm["X_ctl"]`,
the training gene order, and `pert_idx`, `pert_dose`, and `pert_time` in
`obs`. Each drug index needs an entry in the training feature dictionary.
Prediction uses `--split` to locate weights only. It requires no split labels
or measured targets. The default output is `result/predictions.npy`.
An H5AD output stores predictions in `X` and retains `obs` and `var`.

For both `eval` and `predict`, match the training options `--model`,
`--latent_dim`, `--drug_dim`, `--dec_time`, `--split`, and `--tag`.
Use distinct tags when training multiple models on the same split.
An explicit `--model_path` overrides automatic checkpoint selection.

## Useful references

- `RUNBOOK.md`: common commands.
- `scripts/README.md`: script map.
- `data/README.md`: expected local datasets.
- `saved_models/README.md`: checkpoint organization.

