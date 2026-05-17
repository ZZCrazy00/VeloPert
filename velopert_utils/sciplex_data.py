"""sci-Plex (combo Sci-Plex, A549) adapter for VeloPert.

This is a second, independent dataset. Unlike L1000 it is single-cell-line,
single-time, drug-COMBINATION data with a built-in train/test/ood split, so
we use it for:
  - cross-dataset validation, and
  - unseen-drug(-combination) generalization via the dataset's `ood` split.

We map it onto VeloPert's (x0, x_target, drug_feat, dose, time) interface:
  - x0      : pseudobulk mean of vehicle (control==1) cells
  - x_target: a treated cell's expression
  - drug_feat: 1024-bit Morgan fingerprint of the primary SMILES
  - dose    : primary log_dose value
  - time    : constant (combo Sci-Plex is a single 24h readout) -> 24h
"""
from __future__ import annotations
import numpy as np
import scanpy as sc
import torch
from torch.utils.data import Dataset, DataLoader

SCIPLEX_PATH = "/home/zhouzhecheng_cluster/project/CPA-main/datasets/combo_sciplex_prep_hvg_filtered.h5ad"


def _morgan(smiles: str, n_bits: int = 1024) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    primary = str(smiles).split("..")[0].split("+")[0].strip()
    mol = Chem.MolFromSmiles(primary)
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    from rdkit.DataStructs import ConvertToNumpyArray
    ConvertToNumpyArray(fp, arr)
    return arr


def _first_float(v, default=0.0):
    try:
        return float(str(v).split("+")[0])
    except Exception:
        return default


class SciPlexVeloDataset(Dataset):
    def __init__(self, adata, x0_ref, fp_cache):
        self.X = adata.X
        self.x0 = x0_ref.astype(np.float32)
        self.smiles = adata.obs["smiles_rdkit"].astype(str).values
        self.dose = adata.obs["log_dose"].values
        self.fp_cache = fp_cache

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        xt = self.X[i]
        if hasattr(xt, "toarray"):
            xt = xt.toarray().flatten()
        xt = np.asarray(xt, dtype=np.float32).flatten()
        sm = self.smiles[i]
        fp = self.fp_cache[sm]
        dose = _first_float(self.dose[i], 1.0)
        return {
            "x0": torch.tensor(self.x0, dtype=torch.float32),
            "x_target": torch.tensor(xt, dtype=torch.float32),
            "drug_feat": torch.tensor(fp, dtype=torch.float32),
            "dose": torch.tensor([np.log1p(dose)], dtype=torch.float32),
            "time": torch.tensor([24.0 / 24.0], dtype=torch.float32),
        }


def load_sciplex(path=SCIPLEX_PATH, split="sciplex", batch_size=128):
    """split: 'sciplex' -> obs.split train/test ; 'sciplex_ood' -> train vs ood."""
    adata = sc.read_h5ad(path)
    is_ctrl = adata.obs["control"].astype(str) == "1"
    Xc = adata.X[is_ctrl.values]
    if hasattr(Xc, "toarray"):
        Xc = Xc.toarray()
    x0_ref = np.asarray(Xc, dtype=np.float32).mean(0)

    trt = adata[(~is_ctrl).values].copy()
    sp = trt.obs["split"].astype(str)
    if split == "sciplex_ood":
        train_a, test_a = trt[(sp == "train").values], trt[(sp == "ood").values]
    else:
        train_a, test_a = trt[(sp == "train").values], trt[(sp == "test").values]

    uniq = np.unique(trt.obs["smiles_rdkit"].astype(str).values)
    fp_cache = {s: _morgan(s) for s in uniq}

    tl = DataLoader(SciPlexVeloDataset(train_a, x0_ref, fp_cache),
                    batch_size=batch_size, shuffle=True)
    el = DataLoader(SciPlexVeloDataset(test_a, x0_ref, fp_cache),
                    batch_size=batch_size, shuffle=False)
    return tl, el, adata.n_vars
