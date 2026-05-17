"""D — Quantified MoA interpretability (no plotting / no UMAP dependency).

Reuses the embedding-extraction logic from make_moa_figure.py and reports a
clean quantitative table comparing how well each representation recovers a
drug's Mechanism of Action:

  - Morgan_FP            : chemistry only (the input fingerprint)
  - HG_pretrained        : pretrained chemical embedding
  - VeloPert_drug_embed  : VeloPert's learned drug embedding
  - VeloPert_v0          : VeloPert's initial ODE velocity (response-driven)

Metrics: 5-fold kNN accuracy, KMeans ARI / NMI, and silhouette of the true
MoA labels in each space (higher = MoA-coherent). The headline result is
that the response-driven VeloPert spaces recover MoA better than the
chemistry-only Morgan fingerprint they were derived from.

Usage:
  python scripts/moa_quant.py            # uses VELOPERT_CKPT / cuda:0
  VELOPERT_CKPT=path VELOPERT_DEVICE=cpu python scripts/moa_quant.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from velopert_models.model import VeloPert
from scripts.make_moa_figure import (
    DATA_PATH, DRUG_FEAT_PATH, HG_PATH, MOA_CSV, CKPT, DEVICE, MIN_DRUGS,
    compute_per_sample, aggregate_per_drug, evaluate,
)


def main():
    print(f"Device: {DEVICE}\nLoading data + model (ckpt: {CKPT})…")
    adata = sc.read_h5ad(DATA_PATH)
    drug_morgan = np.load(DRUG_FEAT_PATH, allow_pickle=True).item()
    hg_emb = np.load(HG_PATH).astype(np.float32)
    moa_df = pd.read_csv(MOA_CSV)
    moa_lookup = dict(zip(moa_df["pert_id"].astype(str), moa_df["moa"].astype(str)))

    model = VeloPert(adata.n_vars, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(DEVICE)
    try:
        model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    except RuntimeError as e:
        print(f"\n!! Could not load {CKPT} into the current VeloPert:\n   {e}\n"
              "   Use a checkpoint trained with the current architecture.")
        return
    model.eval()

    v0_all, de_all, pert_arr = compute_per_sample(model, adata, drug_morgan, DEVICE)
    drug_v0 = aggregate_per_drug(v0_all, pert_arr)
    drug_de = aggregate_per_drug(de_all, pert_arr)

    pi_to_pid = {int(idx): str(pid) for idx, pid in
                 zip(adata.obs["pert_idx"].astype(int), adata.obs["pert_id"].astype(str))}
    rows = []
    for pi, v in drug_v0.items():
        moa = moa_lookup.get(pi_to_pid.get(pi), "")
        if isinstance(moa, str) and moa.strip() and moa.lower() != "nan":
            rows.append((pi, moa, v))
    counts = pd.Series([r[1] for r in rows]).value_counts()
    keep = counts[counts >= MIN_DRUGS].index.tolist()
    rows = [r for r in rows if r[1] in keep]
    print(f"  → {len(rows)} drugs across {len(keep)} MoAs")

    V_v0 = np.stack([r[2] for r in rows])
    V_de = np.stack([drug_de[r[0]] for r in rows])
    V_mo = np.stack([drug_morgan.get(r[0], np.zeros(1024)) for r in rows])
    V_hg = np.stack([hg_emb[r[0]] if r[0] < len(hg_emb) else np.zeros(256, np.float32)
                     for r in rows])
    labels = np.array([r[1] for r in rows])
    moa_to_int = {m: i for i, m in enumerate(sorted(set(labels)))}
    y = np.array([moa_to_int[m] for m in labels])

    results = []
    for name, M in [("Morgan_FP", V_mo),
                    ("HG_pretrained", V_hg),
                    ("VeloPert_drug_embed", V_de),
                    ("VeloPert_v0", V_v0),
                    ("HG+v0", np.concatenate([V_hg, V_v0], axis=1))]:
        r = evaluate(M, y, name)
        try:
            r["silhouette"] = float(silhouette_score(StandardScaler().fit_transform(M), y))
        except Exception:
            r["silhouette"] = float("nan")
        results.append(r)

    df = pd.DataFrame(results)[
        ["name", "dim", "n_drugs", "n_moa", "knn_acc",
         "random_baseline", "kmeans_ari", "kmeans_nmi", "silhouette"]]
    print("\n=== MoA recovery (quantitative) ===")
    print(df.to_string(index=False,
          float_format=lambda v: f"{v:.3f}"))

    os.makedirs("benchmarks/logs", exist_ok=True)
    out = "benchmarks/logs/SUMMARY_moa_recovery.md"
    with open(out, "w") as f:
        f.write("# MoA recovery — quantitative\n\n")
        f.write(f"{len(rows)} drugs, {len(keep)} MoA classes "
                f"(random kNN baseline = {1.0/len(keep):.3f})\n\n")
        f.write("| Representation | dim | kNN-5 acc | KMeans ARI | KMeans NMI | Silhouette |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['name']} | {r['dim']} | {r['knn_acc']:.3f} | "
                    f"{r['kmeans_ari']:.3f} | {r['kmeans_nmi']:.3f} | "
                    f"{r['silhouette']:.3f} |\n")
    df.to_csv("benchmarks/logs/moa_recovery_quant.csv", index=False)
    print(f"\n  -> {out}\n  -> benchmarks/logs/moa_recovery_quant.csv")


if __name__ == "__main__":
    main()
