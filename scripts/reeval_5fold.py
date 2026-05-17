"""Clean 5-fold re-evaluation of VeloPert on the MDMT subset.

Recomputes every metric the same consistent way across all 5 test splits
(the in-training final-eval can log an inconsistent R2_deg, so the table is
regenerated here from the saved checkpoints).
"""
import sys, statistics
sys.path.insert(0, "/home/zhouzhecheng_cluster/project/VeloPert")
import numpy as np
import torch
from sklearn.metrics import r2_score
from scipy.stats import pearsonr, spearmanr, wasserstein_distance

from velopert_models.model import VeloPert
from velopert_utils.data_utils import load_l1000_mdmt

DATA = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad"
MORGAN = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy"
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def collect(model, loader):
    model.eval()
    P, T, X = [], [], []
    for b in loader:
        x0 = b["x0"].to(DEV)
        xp, _, _ = model(x0, b["drug_feat"].to(DEV), b["dose"].to(DEV), b["time"].to(DEV))
        P.append(xp.cpu().numpy()); T.append(b["x_target"].numpy()); X.append(b["x0"].numpy())
    return np.vstack(P), np.vstack(T), np.vstack(X)


def metrics(P, T, X):
    dt, dp = (T - X), (P - X)
    idx = range(0, len(dt), 3)  # subsample x3 for speed
    return dict(
        MSE=float(np.mean((T - P) ** 2)),
        R2=r2_score(T.flatten(), P.flatten()),
        R2_deg=r2_score(dt.flatten(), dp.flatten()),
        Pearson=float(np.mean([pearsonr(T[i], P[i])[0] for i in idx])),
        Pearson_deg=float(np.mean([pearsonr(dt[i], dp[i])[0] for i in idx])),
        Spearman_deg=float(np.mean([spearmanr(dt[i], dp[i])[0] for i in idx])),
        Wasserstein=float(np.mean([wasserstein_distance(T[i], P[i]) for i in range(min(len(T), 500))])),
    )


def main():
    rows = []
    for i in range(1, 6):
        _, _, test_loader, gene_num = load_l1000_mdmt(DATA, MORGAN, split_name=f"split_{i}", batch_size=256)
        m = VeloPert(gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(DEV)
        m.load_state_dict(torch.load(f"saved_models/mdmt_split/velopert_split_{i}_best.pth", map_location=DEV))
        r = metrics(*collect(m, test_loader))
        rows.append((i, r))
        print(f"split_{i}:  MSE={r['MSE']:.4f} R2={r['R2']:.4f} R2_deg={r['R2_deg']:.4f} "
              f"Pearson_deg={r['Pearson_deg']:.4f}")

    print("\n=== 5-fold mean ± std ===")
    for key in ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg", "Spearman_deg", "Wasserstein"]:
        v = [r[key] for _, r in rows]
        print(f"  {key:14s}  {statistics.mean(v):.4f} ± {statistics.pstdev(v):.4f}")

    with open("benchmarks/logs/SUMMARY_5fold_clean.md", "w") as f:
        f.write("# VeloPert MDMT 5-fold (clean recompute)\n\n")
        f.write("| Split | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | Wasserstein |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for i, r in rows:
            f.write(f"| split_{i} | {r['MSE']:.4f} | {r['R2']:.4f} | {r['R2_deg']:.4f} | "
                    f"{r['Pearson']:.4f} | {r['Pearson_deg']:.4f} | {r['Spearman_deg']:.4f} | "
                    f"{r['Wasserstein']:.4f} |\n")
    print("\n  → benchmarks/logs/SUMMARY_5fold_clean.md")


if __name__ == "__main__":
    main()
