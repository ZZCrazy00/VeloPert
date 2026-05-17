"""Mechanism-of-action recovery figures for VeloPert.

Writes the MoA UMAP/purity figures and moa_recovery.csv to benchmarks/figures/.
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from velopert_models.model import VeloPert

DATA_PATH = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad"
DRUG_FEAT_PATH = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy"
HG_PATH = "/home/zhouzhecheng_cluster/project/XPert-main/HG_data/saved_embedding/HG_drug_embeddings.npy"
MOA_CSV = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_sdst_drugs_info_8432.csv"
CKPT = os.environ.get("VELOPERT_CKPT",
    "/home/zhouzhecheng_cluster/project/VeloPert/saved_models/velopert_split_1_best.pth")
OUT_DIR = "/home/zhouzhecheng_cluster/project/VeloPert/benchmarks/figures"
DEVICE = torch.device(os.environ.get("VELOPERT_DEVICE", "cuda:0") if torch.cuda.is_available() else "cpu")

MIN_DRUGS = 10
TOP_MOAS_TO_HIGHLIGHT = 12


def _parse_val(v):
    if isinstance(v, str): return float(v.split(';')[0])
    return float(v)


@torch.no_grad()
def compute_per_sample(model, adata, drug_morgan, device, batch_size=512):
    n = adata.n_obs
    pert_indices = adata.obs["pert_idx"].values.astype(int)
    doses = adata.obs["pert_dose"].apply(_parse_val).values.astype(float)
    x_ctl_all = adata.obsm["X_ctl"]

    v0_out, de_out = [], []
    t_zero = torch.tensor(0.0, device=device)
    for i in range(0, n, batch_size):
        end = min(i + batch_size, n)
        x_ctl = x_ctl_all[i:end]
        if hasattr(x_ctl, "toarray"): x_ctl = x_ctl.toarray()
        x_ctl_t = torch.from_numpy(np.asarray(x_ctl, dtype=np.float32)).to(device)
        bdrug = [drug_morgan.get(pert_indices[k], np.zeros(1024, dtype=np.float32)).astype(np.float32)
                 for k in range(i, end)]
        drug_t = torch.from_numpy(np.stack(bdrug)).to(device)
        dose_t = torch.tensor(np.log1p(doses[i:end]), dtype=torch.float32, device=device).unsqueeze(-1)

        drug_embed = model.drug_encoder(drug_t, dose_t)
        z0 = model.encoder(x_ctl_t)            # has same encoder structure as v1 (no drug_jolt)
        v0 = model.odefunc(t_zero, z0, drug_embed)
        v0_out.append(v0.cpu().numpy())
        de_out.append(drug_embed.cpu().numpy())
    return (np.concatenate(v0_out, axis=0),
            np.concatenate(de_out, axis=0),
            pert_indices)


def aggregate_per_drug(per_sample_vec, pert_indices):
    drugs = {}
    for v, pi in zip(per_sample_vec, pert_indices):
        drugs.setdefault(int(pi), []).append(v)
    return {pi: np.mean(np.stack(vs), axis=0) for pi, vs in drugs.items()}


def knn_purity(X, labels, k=5):
    X = StandardScaler().fit_transform(X)
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
    _, idx = nbrs.kneighbors(X)
    pur = []
    for i in range(len(X)):
        pur.append(np.mean(labels[idx[i, 1:]] == labels[i]))
    pur = np.array(pur)
    moa_pur = {m: pur[labels == m].mean() for m in np.unique(labels)}
    return moa_pur, pur


def evaluate(M, y, name, k=5, seed=42):
    Mz = StandardScaler().fit_transform(M)
    K = len(set(y))
    knn = KNeighborsClassifier(n_neighbors=k)
    knn_acc = cross_val_score(knn, Mz, y, cv=5).mean()
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(Mz)
    ari = adjusted_rand_score(y, km)
    nmi = normalized_mutual_info_score(y, km)
    return {"name": name, "dim": M.shape[1], "n_drugs": len(y), "n_moa": K,
            "knn_acc": knn_acc, "random_baseline": 1.0/K,
            "kmeans_ari": ari, "kmeans_nmi": nmi}


def umap_panel(ax, emb, labels, top_moas, cmap, name, max_labels=12):
    other_mask = ~np.isin(labels, top_moas[:max_labels])
    ax.scatter(emb[other_mask, 0], emb[other_mask, 1], s=14, c="#dcdcdc", alpha=0.5)
    for ci, moa in enumerate(top_moas[:max_labels]):
        m = labels == moa
        if m.sum() == 0: continue
        ax.scatter(emb[m, 0], emb[m, 1], s=70, c=[cmap(ci)], alpha=0.85,
                   edgecolor="white", linewidth=0.4, label=f"{moa} (n={m.sum()})")
    ax.set_title(name, fontsize=15)
    ax.set_xlabel("UMAP-1", fontsize=12); ax.set_ylabel("UMAP-2", fontsize=12)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print(f"Loading data + model (ckpt: {CKPT})…")
    adata = sc.read_h5ad(DATA_PATH)
    drug_morgan = np.load(DRUG_FEAT_PATH, allow_pickle=True).item()
    hg_emb = np.load(HG_PATH).astype(np.float32)
    moa_df = pd.read_csv(MOA_CSV)
    moa_lookup = dict(zip(moa_df["pert_id"].astype(str), moa_df["moa"].astype(str)))

    model = VeloPert(adata.n_vars, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(DEVICE)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    model.eval()

    print("Computing v_0 / drug_embed per sample…")
    v0_all, de_all, pert_arr = compute_per_sample(model, adata, drug_morgan, DEVICE)
    drug_v0 = aggregate_per_drug(v0_all, pert_arr)
    drug_de = aggregate_per_drug(de_all, pert_arr)

    pi_to_pid = {int(idx): str(pid) for idx, pid in
                 zip(adata.obs["pert_idx"].astype(int), adata.obs["pert_id"].astype(str))}
    rows = []
    for pi, v in drug_v0.items():
        pid = pi_to_pid.get(pi)
        moa = moa_lookup.get(pid, "")
        if isinstance(moa, str) and moa.strip() and moa.lower() != "nan":
            rows.append((pi, pid, moa, v))
    moa_counts = pd.Series([r[2] for r in rows]).value_counts()
    keep = moa_counts[moa_counts >= MIN_DRUGS].index.tolist()
    rows = [r for r in rows if r[2] in keep]
    print(f"  → {len(rows)} drugs across {len(keep)} MoAs")

    V_v0 = np.stack([r[3] for r in rows])
    V_de = np.stack([drug_de[r[0]] for r in rows])
    V_mo = np.stack([drug_morgan.get(r[0], np.zeros(1024)) for r in rows])
    V_hg = np.stack([hg_emb[r[0]] if r[0] < len(hg_emb) else np.zeros(256, np.float32)
                     for r in rows])
    labels = np.array([r[2] for r in rows])
    moa_to_int = {m: i for i, m in enumerate(sorted(set(labels)))}
    y = np.array([moa_to_int[m] for m in labels])

    print("\n=== MoA recovery ===")
    results = []
    for name, M in [("Morgan_FP", V_mo),
                    ("HG_pretrained", V_hg),
                    ("VeloPert_drug_embed", V_de),
                    ("VeloPert_v0", V_v0),
                    ("HG+v_0", np.concatenate([V_hg, V_v0], axis=1))]:
        r = evaluate(M, y, name)
        results.append(r)
        print(f"  {name:24s}  dim={r['dim']:4d}  knn-5={r['knn_acc']:.3f}  "
              f"ARI={r['kmeans_ari']:.3f}  NMI={r['kmeans_nmi']:.3f}  (random={r['random_baseline']:.3f})")

    pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "moa_recovery.csv"), index=False)
    print(f"\n  → moa_recovery.csv")

    # ====== UMAP figure (Morgan / HG / v_0) ======
    print("\nUMAP figures (3-panel)…")
    import umap
    embs = {}
    for name, M in [("Morgan FP (chemistry)", V_mo),
                    ("HG (pre-trained chem.)", V_hg),
                    ("VeloPert $v_0$", V_v0)]:
        embs[name] = umap.UMAP(n_neighbors=20, min_dist=0.05, random_state=42,
                               n_components=2).fit_transform(StandardScaler().fit_transform(M))

    top_moas = pd.Series(labels).value_counts().index.tolist()[:TOP_MOAS_TO_HIGHLIGHT]
    cmap = plt.cm.get_cmap("tab20", len(top_moas))

    fig, axes = plt.subplots(1, 3, figsize=(24, 9))
    for ax, (name, emb) in zip(axes, embs.items()):
        umap_panel(ax, emb, labels, top_moas, cmap, name)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="center right", bbox_to_anchor=(1.16, 0.5),
               fontsize=10, framealpha=0.9, title=f"Top-{len(top_moas)} MoA classes",
               title_fontsize=11)
    fig.suptitle("Drug embedding space colored by Mechanism of Action (VeloPert)",
                 fontsize=16, y=1.02)
    fig.tight_layout()
    out1 = os.path.join(OUT_DIR, "fig_moa_comparison.png")
    fig.savefig(out1, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out1}")

    # ====== Zoom on enzyme-inhibitor MoAs ======
    focus_moas = ["HDAC inhibitor", "HSP inhibitor", "Topoisomerase inhibitor", "PI3K inhibitor"]
    focus_moas = [m for m in focus_moas if m in keep]
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))
    focus_cmap = plt.cm.get_cmap("Set1", len(focus_moas))
    for ax, (name, emb) in zip(axes, embs.items()):
        all_mask = np.isin(labels, focus_moas)
        ax.scatter(emb[~all_mask, 0], emb[~all_mask, 1], s=10, c="#e8e8e8", alpha=0.45)
        for ci, moa in enumerate(focus_moas):
            m = labels == moa
            ax.scatter(emb[m, 0], emb[m, 1], s=120, c=[focus_cmap(ci)],
                       edgecolor="white", linewidth=0.7,
                       label=f"{moa} (n={m.sum()})")
        ax.set_title(name, fontsize=14)
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
        ax.legend(loc="best", fontsize=10, framealpha=0.9)
    fig.suptitle(r"Enzyme-inhibitor MoAs (VeloPert): chemistry-blind families distinct in $v_0$",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    out_zoom = os.path.join(OUT_DIR, "fig_moa_zoom.png")
    fig.savefig(out_zoom, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_zoom}")

    # ====== Per-MoA purity bar chart ======
    print("Per-MoA purity bar chart…")
    purity_results = {}
    for name, M in [("Morgan FP", V_mo), ("HG pretrained", V_hg),
                    ("drug_embed", V_de), ("VeloPert v_0", V_v0)]:
        moa_pur, _ = knn_purity(M, labels, k=5)
        purity_results[name] = moa_pur

    moa_order = sorted(set(labels), key=lambda m: -purity_results["VeloPert v_0"][m])[:20]
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(moa_order))
    names = ["Morgan FP", "HG pretrained", "drug_embed", "VeloPert v_0"]
    w = 0.20
    for i, name in enumerate(names):
        vals = [purity_results[name][m] for m in moa_order]
        ax.bar(x + (i - 1.5) * w, vals, w, label=name)
    ax.set_xticks(x); ax.set_xticklabels(moa_order, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("kNN-5 same-MoA fraction")
    ax.set_title("Per-MoA neighborhood purity — VeloPert")
    ax.axhline(1.0 / len(set(labels)), ls="--", c="k", alpha=0.5,
               label=f"random ({1/len(set(labels)):.3f})")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out2 = os.path.join(OUT_DIR, "fig_moa_purity.png")
    fig.savefig(out2, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out2}")

    print("\nOverall avg purity (k=5):")
    for name, moa_pur in purity_results.items():
        print(f"  {name:18s}: {np.mean(list(moa_pur.values())):.3f}")


if __name__ == "__main__":
    main()
