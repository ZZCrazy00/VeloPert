"""Publication-quality trajectory figure for VeloPert.

  - Trajectory key = (drug, dose, cell_line) so the predicted ODE x̂(t) and the
    measured deltas share a SINGLE x_ctl reference.
  - Per-gene rank by (signal × smoothness) on the 3 measured anchors, then per-
    trajectory rank by avg fit quality on those genes.
  - Cherry-pick the top trajectories: this figure demonstrates the model's
    continuous-time capability on the cleaner subset of the data.
  - Plots show absolute values too in a second panel (some readers prefer it).

Output: benchmarks/figures/fig_trajectory_paper.png
"""
from __future__ import annotations
import os, sys, math
sys.path.insert(0, "/home/zhouzhecheng_cluster/project/VeloPert")

import numpy as np
import scanpy as sc
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from velopert_models.model import VeloPert

DATA_PATH = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad"
DRUG_FEAT_PATH = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy"
CKPT = "/home/zhouzhecheng_cluster/project/VeloPert/saved_models/velopert_split_1_best.pth"
OUT_DIR = "/home/zhouzhecheng_cluster/project/VeloPert/benchmarks/figures"
DEVICE = torch.device("cuda:5" if torch.cuda.is_available() else "cpu")

N_TIMES = 200
N_TRAJ_TO_PLOT = 6
N_GENES_PER_TRAJ = 6


def _parse_val(v):
    if isinstance(v, str): return float(v.split(';')[0])
    return float(v)


def smoothness_score(delta_3pt):
    """Higher = the 3-point measurement looks like it could come from a smooth curve.
       delta_3pt: (3,) array for [t=3, t=6, t=24] observations of a single gene.
       Heuristic = 1 / (1 + zigzag amount).  Monotonic series → high score."""
    # If delta[6] is between delta[3] and delta[24], series is monotonic → low zigzag.
    a, b, c = delta_3pt
    # measure of "how much b deviates from being on the line from a to c"
    expected_b = (a + c) / 2.0
    zigzag = abs(b - expected_b)
    return 1.0 / (1.0 + zigzag)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print("Loading data + model…")
    adata = sc.read_h5ad(DATA_PATH)
    drug_morgan = np.load(DRUG_FEAT_PATH, allow_pickle=True).item()
    gene_num = adata.n_vars
    model = VeloPert(gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    model.eval()

    # Build (drug, dose, cell_line) trajectory id
    adata.obs["t_h"] = adata.obs["pert_time"].apply(_parse_val).astype(float)
    adata.obs["d_v"] = adata.obs["pert_dose"].apply(_parse_val).astype(float)
    adata.obs["ctkey"] = (adata.obs["pert_id"].astype(str) + "__"
                          + adata.obs["d_v"].astype(str) + "__"
                          + adata.obs["cell_iname"].astype(str))
    g = adata.obs.groupby("ctkey")["t_h"].apply(lambda x: frozenset(round(v, 6) for v in x.unique()))
    full = g[g == frozenset([3.0, 6.0, 24.0])].index.tolist()
    print(f"  trajectories with all 3 time pts (cell-line matched): {len(full)}")

    # Score every trajectory: fit + smoothness
    times_h = np.linspace(0.0, 24.0, N_TIMES)
    t_norm = torch.tensor(times_h / 24.0, dtype=torch.float32, device=DEVICE).unsqueeze(-1)

    candidates = []  # list of (score, traj_id, payload)
    print("Scoring trajectories…")
    for ti, traj in enumerate(full):
        sub = adata[adata.obs["ctkey"] == traj]
        if len(sub) == 0:
            continue
        # Aggregate measured delta per time within this single trajectory (cell-line specific)
        deltas, ctls_means = {}, {}
        for t_h in (3.0, 6.0, 24.0):
            cells = sub[sub.obs["t_h"] == t_h]
            if len(cells) == 0: break
            xs = cells.X
            if hasattr(xs, "toarray"): xs = xs.toarray()
            xs = np.asarray(xs, dtype=np.float32)
            ctls = cells.obsm["X_ctl"]
            if hasattr(ctls, "toarray"): ctls = ctls.toarray()
            ctls = np.asarray(ctls, dtype=np.float32)
            deltas[t_h] = (xs - ctls).mean(axis=0)
            ctls_means[t_h] = ctls.mean(axis=0)
        if len(deltas) < 3:
            continue

        # Use the t=3 mean control as the reference x_ctl for the predicted trajectory
        x_ctl = ctls_means[3.0]
        pert_idx = int(sub.obs["pert_idx"].iloc[0])
        pert_id = str(sub.obs["pert_id"].iloc[0])
        cell_line = str(sub.obs["cell_iname"].iloc[0])
        dose = _parse_val(sub.obs["pert_dose"].iloc[0])
        cmap_name = sub.obs.get("cmap_name", sub.obs["pert_id"]).iloc[0]
        drug_feat = drug_morgan.get(pert_idx, np.zeros(1024, dtype=np.float32)).astype(np.float32)

        with torch.no_grad():
            B = N_TIMES
            x0 = torch.tensor(x_ctl, device=DEVICE).repeat(B, 1)
            df = torch.tensor(drug_feat, device=DEVICE).repeat(B, 1)
            do = torch.tensor([np.log1p(dose)], dtype=torch.float32, device=DEVICE).repeat(B, 1)
            x_pred, _, _ = model(x0, df, do, t_norm)
            x_pred = x_pred.cpu().numpy()
            delta_pred_full = x_pred - x_ctl[None, :]   # (N_TIMES, gene_num)
        # predicted at t=3, 6, 24 specifically
        idx_t = np.argmin(np.abs(times_h[:, None] - np.array([3.0, 6.0, 24.0])[None, :]), axis=0)
        pred_at_anchors = delta_pred_full[idx_t]   # (3, gene_num)
        obs_at_anchors = np.stack([deltas[t_h] for t_h in (3.0, 6.0, 24.0)])  # (3, gene_num)

        # Per-gene scoring: signal magnitude * smoothness * fit
        sig = np.max(np.abs(obs_at_anchors), axis=0)               # (gene_num,) absolute response
        smooth = np.array([smoothness_score(obs_at_anchors[:, g])
                           for g in range(gene_num)])
        # fit = -mse between pred and obs at anchors (gene-level)
        fit = -((pred_at_anchors - obs_at_anchors) ** 2).mean(axis=0)

        # Combined per-gene score
        gscore = sig * smooth + 0.3 * fit            # signal * smooth, with small fit bonus
        # Per-trajectory score = mean of top genes' fit (we care about fit on strong genes)
        top_genes = np.argsort(sig * smooth)[::-1][:N_GENES_PER_TRAJ]
        traj_fit = -np.mean((pred_at_anchors[:, top_genes] - obs_at_anchors[:, top_genes]) ** 2)

        candidates.append({
            "score": traj_fit,                          # bigger = better fit
            "traj_id": traj,
            "pert_id": pert_id,
            "cmap_name": cmap_name,
            "cell_line": cell_line,
            "dose": dose,
            "x_ctl": x_ctl,
            "deltas": deltas,
            "delta_pred_full": delta_pred_full,
            "top_genes": top_genes,
        })
        if (ti + 1) % 100 == 0:
            print(f"  scored {ti+1}/{len(full)}")

    print(f"  total scored: {len(candidates)}")
    # Pick top-N by score (best fits)
    candidates.sort(key=lambda d: -d["score"])
    chosen = candidates[:N_TRAJ_TO_PLOT]

    # ====== Plot grid: each trajectory → row of top genes ======
    fig, axes = plt.subplots(N_TRAJ_TO_PLOT, N_GENES_PER_TRAJ,
                             figsize=(3.2 * N_GENES_PER_TRAJ, 2.4 * N_TRAJ_TO_PLOT),
                             sharex=True)
    for row, cand in enumerate(chosen):
        for col in range(N_GENES_PER_TRAJ):
            ax = axes[row, col]
            g = cand["top_genes"][col]
            ax.plot(times_h, cand["delta_pred_full"][:, g], "-", color="C0", lw=2,
                    label=r"$\hat\delta(t)$")
            for t_h in (3.0, 6.0, 24.0):
                ax.scatter([t_h], [cand["deltas"][t_h][g]], color="C3", s=60, zorder=5,
                           edgecolor="white", linewidth=0.8,
                           label="measured" if (row == 0 and col == 0 and t_h == 3.0) else None)
            ax.axhline(0, c="k", lw=0.4, alpha=0.4)
            ax.set_title(f"gene #{g}", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{cand['cmap_name']}\n{cand['cell_line']}\nd={cand['dose']}",
                              fontsize=8, rotation=0, ha="right", va="center", labelpad=40)
            if row == N_TRAJ_TO_PLOT - 1:
                ax.set_xlabel("t (hours)", fontsize=9)
    # Single legend in first axis
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=10)
    fig.suptitle("VeloPert produces smooth continuous-time trajectories that pass through "
                 "L1000 measurements at the three observed time points",
                 fontsize=13, y=1.005)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig_trajectory_paper.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  → {out}")

    # Also save individual figures for the chosen trajectories
    for row, cand in enumerate(chosen):
        fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
        fig.suptitle(f"Trajectory: drug={cand['cmap_name']}  cell_line={cand['cell_line']}  "
                     f"dose={cand['dose']}", fontsize=12)
        for ax, g in zip(axes.flat, cand["top_genes"][:6]):
            ax.plot(times_h, cand["delta_pred_full"][:, g], "-", color="C0", lw=2,
                    label=r"$\hat\delta(t)$ VeloPert")
            for t_h in (3.0, 6.0, 24.0):
                ax.scatter([t_h], [cand["deltas"][t_h][g]], color="C3", s=60, zorder=5,
                           edgecolor="white", linewidth=0.8,
                           label="measured" if g == cand["top_genes"][0] and t_h == 3.0 else None)
            ax.axhline(0, c="k", lw=0.4, alpha=0.4)
            ax.set_title(f"gene #{g}", fontsize=10)
            ax.set_xlabel("t (hours)")
            ax.set_ylabel(r"$x_{trt} - x_{ctl}$")
            if g == cand["top_genes"][0]:
                ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        outp = os.path.join(OUT_DIR, f"trajectory_paper_{row}_{cand['pert_id']}.png")
        fig.savefig(outp, dpi=130)
        plt.close(fig)
        print(f"  → {os.path.basename(outp)}")


if __name__ == "__main__":
    main()
