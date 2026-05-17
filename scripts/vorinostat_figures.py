"""Vorinostat (HDAC inhibitor) analysis figures, mirroring the XPert paper.

Fig A: predicted x_deg vs dose (continuous sweep) for 6 gene categories,
       cell line A549, t = 24 h, with measured L1000 points overlaid.
Fig B: 3-D surface of predicted x_deg over (dose, time) for HDAC6, NRIP1,
       TP53 in A549 — showcases VeloPert's joint continuous dose+time inference.

Vorinostat: pert_idx 7421 (BRD-K81418486, cmap_name 'vorinostat').
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, "/home/zhouzhecheng_cluster/project/VeloPert")

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from velopert_models.model import VeloPert

DATA = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad"
MORGAN = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy"
GENEINFO = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_gene_info_978.csv"
CKPT = "/home/zhouzhecheng_cluster/project/VeloPert/saved_models/velopert_split_1_best.pth"
OUT = "/home/zhouzhecheng_cluster/project/VeloPert/benchmarks/figures"
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

VORINOSTAT_IDX = 7421
CELL = "A549"

GENE_GROUPS = {
    "Target gene":            ["HDAC2", "HDAC6", "NRIP1"],
    "Apoptosis":              ["BAX", "BCL2"],
    "Cell-cycle arrest":      ["CDK1", "CDK2", "CDK4", "CDK6", "CDK7", "CDK19", "CDKN1A"],
    "DNA damage & repair":    ["RAD51C", "BRCA1"],
    "Anti-angiogenesis":      ["HIF1A", "TP53"],
    "ROS generation":         ["TXNRD1", "TBP"],
}
GENES_3D = ["HDAC6", "NRIP1", "TP53"]


def _pv(v):
    if isinstance(v, str): return float(v.split(';')[0])
    return float(v)


def main():
    os.makedirs(OUT, exist_ok=True)
    print("Loading data + model…")
    adata = sc.read_h5ad(DATA)
    drug_morgan = np.load(MORGAN, allow_pickle=True).item()
    gi = pd.read_csv(GENEINFO)
    sym2idx = dict(zip(gi["gene_name"].astype(str), gi["gene_idx"].astype(int)))

    model = VeloPert(adata.n_vars, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(DEV)
    model.load_state_dict(torch.load(CKPT, map_location=DEV))
    model.eval()

    # --- reference control for A549 (mean X_ctl over A549 cells) ---
    a549 = adata[adata.obs["cell_iname"].astype(str) == CELL]
    xc = a549.obsm["X_ctl"]
    if hasattr(xc, "toarray"): xc = xc.toarray()
    x_ctl = np.asarray(xc, dtype=np.float32).mean(axis=0)            # (978,)

    drug_feat = drug_morgan.get(VORINOSTAT_IDX, np.zeros(1024, np.float32)).astype(np.float32)

    @torch.no_grad()
    def predict_deg(dose_arr, time_h_arr):
        """Vectorised: returns (N, 978) predicted x_deg for given dose & time arrays."""
        N = len(dose_arr)
        x0 = torch.tensor(x_ctl, device=DEV).repeat(N, 1)
        df = torch.tensor(drug_feat, device=DEV).repeat(N, 1)
        do = torch.tensor(np.log1p(dose_arr), dtype=torch.float32, device=DEV).unsqueeze(-1)
        tt = torch.tensor(np.asarray(time_h_arr, np.float32) / 24.0,
                          dtype=torch.float32, device=DEV).unsqueeze(-1)
        xp, _, _ = model(x0, df, do, tt)
        return xp.cpu().numpy() - x_ctl[None, :]

    # ===================== Figure A: dose-response, 6 categories =====================
    print("Figure A: dose-response (A549, t=24h)…")
    dose_grid = np.logspace(np.log10(0.05), np.log10(20.0), 120).astype(np.float32)
    deg_grid = predict_deg(dose_grid, np.full(len(dose_grid), 24.0))   # (120, 978)

    # measured Vorinostat points in A549 at t=24h
    vor = adata[(adata.obs["pert_idx"].astype(int) == VORINOSTAT_IDX)
                & (adata.obs["cell_iname"].astype(str) == CELL)].copy()
    vor.obs["d"] = vor.obs["pert_dose"].apply(_pv)
    vor.obs["t"] = vor.obs["pert_time"].apply(_pv)
    vor24 = vor[vor.obs["t"] == 24.0]
    meas_dose = vor24.obs["d"].values.astype(float)
    vx = vor24.X.toarray() if hasattr(vor24.X, "toarray") else np.asarray(vor24.X)
    vc = vor24.obsm["X_ctl"]
    vc = vc.toarray() if hasattr(vc, "toarray") else np.asarray(vc)
    meas_deg = (np.asarray(vx) - np.asarray(vc)).astype(np.float32)     # (n_meas, 978)

    fig, axes = plt.subplots(2, 3, figsize=(19, 9))
    for ax, (grp, genes) in zip(axes.flat, GENE_GROUPS.items()):
        for g in genes:
            gi_ = sym2idx[g]
            ax.plot(dose_grid, deg_grid[:, gi_], "-", lw=2, label=g)
            if len(meas_dose):
                ax.scatter(meas_dose, meas_deg[:, gi_], s=22, alpha=0.55,
                           edgecolor="none")
        ax.set_xscale("log")
        ax.axhline(0, c="k", lw=0.5, alpha=0.4)
        ax.set_title(grp, fontsize=12)
        ax.set_xlabel("Vorinostat dose (µM, log)")
        ax.set_ylabel(r"$x_{deg}=x_{trt}-x_{ctl}$")
        ax.legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle("VeloPert — Vorinostat dose-response in A549 (t=24 h). "
                 "Lines: continuous prediction; dots: measured L1000.",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    fa = os.path.join(OUT, "vorinostat_dose_response.png")
    fig.savefig(fa, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {fa}")

    # ===================== Figure B: 3-D dose × time surface =====================
    print("Figure B: 3-D (dose × time) surface for HDAC6/NRIP1/TP53…")
    n_d, n_t = 40, 40
    d_axis = np.logspace(np.log10(0.05), np.log10(20.0), n_d).astype(np.float32)
    t_axis = np.linspace(1.0, 24.0, n_t).astype(np.float32)
    DD, TT = np.meshgrid(d_axis, t_axis)                # (n_t, n_d)
    flat_d = DD.flatten()
    flat_t = TT.flatten()
    deg_st = predict_deg(flat_d, flat_t)                # (n_t*n_d, 978)

    fig = plt.figure(figsize=(20, 6))
    for j, g in enumerate(GENES_3D):
        gi_ = sym2idx[g]
        Z = deg_st[:, gi_].reshape(n_t, n_d)
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        surf = ax.plot_surface(np.log10(DD), TT, Z, cmap="viridis",
                                linewidth=0, antialiased=True, alpha=0.95)
        ax.set_xlabel("log10 dose (µM)")
        ax.set_ylabel("time (h)")
        ax.set_zlabel(r"$x_{deg}$")
        ax.set_title(f"{g} — Vorinostat / A549", fontsize=12)
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=12, pad=0.1)
    fig.suptitle("VeloPert — joint continuous dose×time inference "
                 "(Vorinostat, A549). XPert can only query a discrete grid.",
                 fontsize=13, y=1.04)
    fig.tight_layout()
    fb = os.path.join(OUT, "vorinostat_3d_dose_time.png")
    fig.savefig(fb, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {fb}")
    print("Done.")


if __name__ == "__main__":
    main()
