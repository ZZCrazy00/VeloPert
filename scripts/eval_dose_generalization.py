"""A2 — Dose-generalization experiment.

Hold out doses and predict the response at unseen doses.

Same logic as the time experiment: a dose-agnostic static model can at best
reuse its prediction from the nearest trained dose; VeloPert conditions its
ODE drug-modulation on the (continuous) dose, so it should beat that ceiling
and produce a smooth, mostly-monotone dose-response curve.

Baselines:
  - NoChange          : x_hat = x0 (control).
  - NearestSeenDose   : VeloPert queried at the nearest *trained* dose
                        (the "static model" ceiling).

Splits (velopert_utils.data_utils.get_data_splits):
  - dose_extrap   : train doses <= per-drug mean, test doses > mean (extrapolation)
  - multi_dose_5  : per drug with >=5 doses, hold out 40% of doses

Usage:
  python scripts/eval_dose_generalization.py --split dose_extrap --device cuda:0
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from velopert_models.model import VeloPert
from velopert_utils.data_utils import (
    L1000Dataset, load_l1000_splits_adata, _parsed_doses,
)
from velopert_utils.metrics import compute_metrics_gpu, aggregate_trajectory_consistency
from velopert_utils.paths import DEFAULT_DATA_PATH, DEFAULT_DRUG_FEAT_PATH, resolve_checkpoint_path

DEFAULT_DATA = str(DEFAULT_DATA_PATH)
DEFAULT_MORGAN = str(DEFAULT_DRUG_FEAT_PATH)


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    P, T, X = [], [], []
    for b in loader:
        x0 = b["x0"].to(device)
        xp, _, _ = model(x0, b["drug_feat"].to(device), b["dose"].to(device), b["time"].to(device))
        P.append(xp); T.append(b["x_target"].to(device)); X.append(x0)
    return torch.cat(P), torch.cat(T), torch.cat(X)


@torch.no_grad()
def dose_response_grid(model, test_data, drug_dict, device, n_traj=200, n_d=12):
    """Sweep each of a few test samples over a log-spaced dose grid (time
    fixed at the sample's own time) to measure dose-response smoothness."""
    base = L1000Dataset(test_data, drug_dict)
    n = min(n_traj, len(base))
    idx = np.linspace(0, len(base) - 1, n).astype(int)
    raw_doses = _parsed_doses(test_data)
    dmax = float(np.nanpercentile(raw_doses[raw_doses > 0], 95)) if (raw_doses > 0).any() else 10.0
    grid = np.linspace(0.0, dmax, n_d)
    trajs = []
    for i in idx:
        s = base[i]
        x0 = s["x0"].unsqueeze(0).to(device)
        df = s["drug_feat"].unsqueeze(0).to(device)
        t = s["time"].unsqueeze(0).to(device)
        preds = []
        for d in grid:
            dose = torch.tensor([[np.log1p(d)]], dtype=torch.float32, device=device)
            xp, _, _ = model(x0, df, dose, t)
            preds.append(xp.squeeze(0).cpu().numpy())
        trajs.append(np.stack(preds))
    return trajs


def panel(P, T, X, device):
    m = compute_metrics_gpu(T, P, X, device)
    keep = ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg", "Spearman_deg",
            "MMD", "Wasserstein"]
    return {k: float(m[k]) for k in keep if k in m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dose_extrap",
                    help="dose_extrap | dose_extrap_few_<pct> | multi_dose_5")
    ap.add_argument("--data_path", default=DEFAULT_DATA)
    ap.add_argument("--drug_feat_path", default=DEFAULT_MORGAN)
    ap.add_argument("--ckpt", default="saved_models/velopert_dose_extrap_best.pth")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_data, _, test_data, drug_dict, gene_num = load_l1000_splits_adata(
        args.data_path, args.drug_feat_path, split_name=args.split)

    seen = np.unique(np.round(_parsed_doses(train_data), 6))
    held = np.unique(np.round(_parsed_doses(test_data), 6))
    print(f"[{args.split}] #seen doses: {len(seen)}  #held-out doses: {len(held)}")

    try:
        ckpt_path = resolve_checkpoint_path(args.ckpt)
    except FileNotFoundError:
        print(f"\n!! checkpoint not found: {args.ckpt}\n"
              f"   Train it first:\n"
              f"   python main.py --mode train --split {args.split} --device {args.device}\n"
              f"   then rename the checkpoint to {args.ckpt}")
        return

    model = VeloPert(gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(device)
    try:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    except RuntimeError as e:
        print(f"\n!! Could not load {ckpt_path} into the current VeloPert:\n   {e}\n"
              f"   Retrain with the current architecture: "
              f"python main.py --mode train --split {args.split} --device {args.device}")
        return

    test_doses = _parsed_doses(test_data)
    nearest = seen[np.argmin(np.abs(test_doses[:, None] - seen[None, :]), axis=1)]

    loader_true = DataLoader(L1000Dataset(test_data, drug_dict),
                             batch_size=args.batch_size, shuffle=False)
    loader_near = DataLoader(L1000Dataset(test_data, drug_dict, dose_override=nearest),
                             batch_size=args.batch_size, shuffle=False)

    P_t, T, X = collect(model, loader_true, device)
    P_n, _, _ = collect(model, loader_near, device)

    results = {
        "VeloPert @ true-dose (ours)": panel(P_t, T, X, device),
        "NearestSeenDose (static ceiling)": panel(P_n, T, X, device),
        "NoChange (x0)": panel(X, T, X, device),
    }

    tc = aggregate_trajectory_consistency(
        dose_response_grid(model, test_data, drug_dict, device))
    print(f"\nVeloPert dose-response consistency: "
          f"smoothness={tc['smoothness']:.4g}  monotone_frac={tc['monotone_frac']:.3f}")

    cols = ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg", "Spearman_deg", "MMD", "Wasserstein"]
    print(f"\n=== Dose generalization: {args.split} ===")
    hdr = f"{'Method':<34} " + " ".join(f"{c:>12}" for c in cols)
    print(hdr); print("-" * len(hdr))
    for name, mm in results.items():
        print(f"{name:<34} " + " ".join(f"{mm.get(c, float('nan')):>12.4f}" for c in cols))

    os.makedirs("benchmarks/logs", exist_ok=True)
    out = f"benchmarks/logs/SUMMARY_dose_generalization_{args.split}.md"
    with open(out, "w") as f:
        f.write(f"# Dose generalization — {args.split}\n\n")
        f.write(f"#seen doses: {len(seen)} — #held-out doses: {len(held)}\n\n")
        f.write("| Method | " + " | ".join(cols) + " |\n")
        f.write("|" + "---|" * (len(cols) + 1) + "\n")
        for name, mm in results.items():
            f.write(f"| {name} | " + " | ".join(f"{mm.get(c, float('nan')):.4f}" for c in cols) + " |\n")
        f.write(f"\nVeloPert dose-response consistency: "
                f"smoothness={tc['smoothness']:.4g}, "
                f"monotone_frac={tc['monotone_frac']:.3f}\n")
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
