"""C — Ablation harness.

Trains and evaluates VeloPert variants on the same split to quantify each
component's contribution. Variants:

  full              : the proposed model (ODE + smooth time decoder + all losses)
  no_ode            : ODE replaced by a single learned latent map  -> shows the
                      ODE is what buys continuous-time behaviour
  dec_time_sincos   : high-frequency sin/cos decoder time encoder   -> reproduces
                      the v1 between-anchor oscillation failure
  dec_time_none     : no time signal to the decoder
  no_curv           : curvature regulariser off (w_curv=0)
  no_dir            : direction loss off (w_dir=0)

Each variant is saved to saved_models/velopert_<split>_<tag>_best.pth and the
final test panel is collected into one table.

Usage:
  python scripts/ablation.py --split split_1 --device cuda:0 --epochs 100
  python scripts/ablation.py --split split_1 --only full,no_ode   # subset
"""
from __future__ import annotations
import argparse, os, sys, types
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.train import train

DEFAULT_DATA = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad"
DEFAULT_MORGAN = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy"

VARIANTS = {
    "full":            dict(use_ode=True,  dec_time="smooth", w_dir=1.0, w_curv=0.1),
    "no_ode":          dict(use_ode=False, dec_time="smooth", w_dir=1.0, w_curv=0.1),
    "dec_time_sincos": dict(use_ode=True,  dec_time="sincos", w_dir=1.0, w_curv=0.1),
    "dec_time_none":   dict(use_ode=True,  dec_time="none",   w_dir=1.0, w_curv=0.1),
    "no_curv":         dict(use_ode=True,  dec_time="smooth", w_dir=1.0, w_curv=0.0),
    "no_dir":          dict(use_ode=True,  dec_time="smooth", w_dir=0.0, w_curv=0.1),
}


def make_args(base, tag, cfg):
    a = types.SimpleNamespace(
        epochs=base.epochs, batch_size=base.batch_size, lr=base.lr,
        split=base.split, device=base.device, latent_dim=256, drug_dim=128,
        data_path=base.data_path, drug_feat_path=base.drug_feat_path,
        w_recon=1.0, w_deg=5.0, w_vnorm=0.01, tag=tag,
    )
    a.use_ode = cfg["use_ode"]
    a.dec_time = cfg["dec_time"]
    a.w_dir = cfg["w_dir"]
    a.w_curv = cfg["w_curv"]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split_1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--data_path", default=DEFAULT_DATA)
    ap.add_argument("--drug_feat_path", default=DEFAULT_MORGAN)
    ap.add_argument("--only", default="", help="comma-separated subset of variant names")
    args = ap.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(VARIANTS)
    cols = ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg", "Spearman_deg", "MMD", "Wasserstein"]
    rows = {}
    for name in names:
        if name not in VARIANTS:
            print(f"!! unknown variant '{name}', skipping"); continue
        print(f"\n===== Ablation variant: {name} ({VARIANTS[name]}) =====")
        m = train(make_args(args, name, VARIANTS[name]))
        rows[name] = {c: float(m[c]) for c in cols if c in m}

    print(f"\n=== Ablation summary ({args.split}) ===")
    hdr = f"{'Variant':<18} " + " ".join(f"{c:>12}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for name, mm in rows.items():
        print(f"{name:<18} " + " ".join(f"{mm.get(c, float('nan')):>12.4f}" for c in cols))

    os.makedirs("benchmarks/logs", exist_ok=True)
    out = f"benchmarks/logs/SUMMARY_ablation_{args.split}.md"
    with open(out, "w") as f:
        f.write(f"# Ablation — {args.split}\n\n")
        f.write("| Variant | " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * (len(cols) + 1) + "\n")
        for name, mm in rows.items():
            f.write(f"| {name} | " + " | ".join(f"{mm.get(c, float('nan')):.4f}" for c in cols) + " |\n")
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
