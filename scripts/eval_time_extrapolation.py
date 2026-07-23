"""A1 — Time-extrapolation experiment.

Setup: train on a subset of time points, hold one time point out, predict it.

Why this matters: XPert / TranSiGen treat time as a discrete condition (or
ignore it). They structurally CANNOT predict a time point absent from
training — the best a time-agnostic model can do is reuse its prediction
from the nearest trained time. VeloPert integrates its Neural ODE to the
unseen time, so it should beat that ceiling.

Baselines reported alongside VeloPert@true-t:
  - NoChange          : x_hat = x0 (control); trivial lower bound.
  - NearestSeenTime   : VeloPert queried at the nearest *trained* time
                        instead of the true held-out time. This is the
                        fair "what a time-agnostic static model can do"
                        ceiling — VeloPert with its time advantage removed.

Splits (already defined in velopert_utils.data_utils.get_data_splits):
  - time_prognostic : seen {3h,6h}  -> predict 24h   (forward extrapolation)
  - time_diagnostic : seen {6h,24h} -> predict 3h    (backward extrapolation)

Usage:
  python scripts/eval_time_extrapolation.py --split time_prognostic --device cuda:0
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from velopert_models.model import VeloPert
from velopert_utils.data_utils import (
    L1000Dataset, load_l1000_splits_adata, _parsed_times,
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
def trajectory_grid(model, test_data, drug_dict, device, n_traj=200, n_t=12, t_max_h=24.0):
    """Sample VeloPert over a dense time grid for a handful of test
    trajectories, to measure smoothness/monotonicity between anchors."""
    base = L1000Dataset(test_data, drug_dict)
    n = min(n_traj, len(base))
    idx = np.linspace(0, len(base) - 1, n).astype(int)
    grid_h = np.linspace(1.0, t_max_h, n_t)
    trajs = []
    for i in idx:
        s = base[i]
        x0 = s["x0"].unsqueeze(0).to(device)
        df = s["drug_feat"].unsqueeze(0).to(device)
        dose = s["dose"].unsqueeze(0).to(device)
        preds = []
        for th in grid_h:
            t = torch.tensor([[th / 24.0]], dtype=torch.float32, device=device)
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
    ap.add_argument("--split", default="time_extrap_clean",
                    help="time_extrap_clean | time_extrap_clean_few_<pct> | "
                         "time_prognostic | time_diagnostic")
    ap.add_argument("--data_path", default=DEFAULT_DATA)
    ap.add_argument("--drug_feat_path", default=DEFAULT_MORGAN)
    ap.add_argument("--ckpt", default="saved_models/velopert_time_prognostic_best.pth")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--signal_quantile", type=float, default=0.5,
                    help="also report metrics on the high-signal subset: "
                         "test samples whose true |x_target-x0| L2 norm is in "
                         "the top (1-q) fraction. 'predict control' wins on "
                         "low-signal samples, so this isolates whether the "
                         "model predicts real perturbations.")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_data, _, test_data, drug_dict, gene_num = load_l1000_splits_adata(
        args.data_path, args.drug_feat_path, split_name=args.split)

    seen = np.unique(np.round(_parsed_times(train_data), 6))
    held = np.unique(np.round(_parsed_times(test_data), 6))
    print(f"[{args.split}] seen times (h): {sorted(seen)}   held-out (h): {sorted(held)}")

    try:
        ckpt_path = resolve_checkpoint_path(args.ckpt)
    except FileNotFoundError:
        print(f"\n!! checkpoint not found: {args.ckpt}\n"
              f"   Train it first, e.g.:\n"
              f"   python main.py --mode train --split {args.split} --device {args.device}\n"
              f"   (then move/rename the checkpoint to {args.ckpt})")
        return

    model = VeloPert(gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(device)
    try:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    except RuntimeError as e:
        print(f"\n!! Could not load {ckpt_path} into the current VeloPert:\n   {e}\n"
              "   Pre-consolidation checkpoints used a different decoder shape "
              "(no smooth time embedding) and are incompatible.\n"
              f"   Retrain: python main.py --mode train --split {args.split} "
              f"--device {args.device}")
        return

    # nearest-seen-time override (hours) for every held-out sample
    test_times = _parsed_times(test_data)
    nearest = seen[np.argmin(np.abs(test_times[:, None] - seen[None, :]), axis=1)]

    loader_true = DataLoader(L1000Dataset(test_data, drug_dict),
                             batch_size=args.batch_size, shuffle=False)
    loader_near = DataLoader(L1000Dataset(test_data, drug_dict, time_override=nearest),
                             batch_size=args.batch_size, shuffle=False)

    P_t, T, X = collect(model, loader_true, device)
    P_n, _, _ = collect(model, loader_near, device)

    # high-signal mask: samples with a genuine perturbation to predict
    true_delta = (T - X).norm(dim=-1)
    thr = torch.quantile(true_delta, args.signal_quantile)
    hs = true_delta >= thr
    n_hs = int(hs.sum())
    print(f"\nHigh-signal subset: {n_hs}/{len(true_delta)} samples "
          f"(true |delta| >= q{args.signal_quantile:.2f} = {thr.item():.3f})")

    def both(P):
        return {
            "all": panel(P, T, X, device),
            "highsig": panel(P[hs], T[hs], X[hs], device),
        }

    results = {
        "VeloPert @ true-t (ours)": both(P_t),
        "NearestSeenTime (static ceiling)": both(P_n),
        "NoChange (x0)": both(X),
    }

    tc = aggregate_trajectory_consistency(
        trajectory_grid(model, test_data, drug_dict, device))
    print(f"\nVeloPert trajectory consistency over [1h, 24h] grid: "
          f"smoothness={tc['smoothness']:.4g}  monotone_frac={tc['monotone_frac']:.3f}")

    cols = ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg", "Spearman_deg", "MMD", "Wasserstein"]
    for sub, title in [("all", "ALL test samples"),
                       (f"highsig", f"HIGH-SIGNAL (top {1-args.signal_quantile:.0%}, n={n_hs})")]:
        print(f"\n=== Time extrapolation: {args.split} — {title} ===")
        hdr = f"{'Method':<34} " + " ".join(f"{c:>12}" for c in cols)
        print(hdr); print("-" * len(hdr))
        for name, mm in results.items():
            print(f"{name:<34} " +
                  " ".join(f"{mm[sub].get(c, float('nan')):>12.4f}" for c in cols))

    os.makedirs("benchmarks/logs", exist_ok=True)
    out = f"benchmarks/logs/SUMMARY_time_extrapolation_{args.split}.md"
    with open(out, "w") as f:
        f.write(f"# Time extrapolation — {args.split}\n\n")
        f.write(f"Seen times (h): {sorted(map(float, seen))} — "
                f"held-out (h): {sorted(map(float, held))}\n\n")
        for sub, title in [("all", "All test samples"),
                           ("highsig", f"High-signal subset (top "
                            f"{1-args.signal_quantile:.0%}, n={n_hs})")]:
            f.write(f"## {title}\n\n")
            f.write("| Method | " + " | ".join(cols) + " |\n")
            f.write("|" + "---|" * (len(cols) + 1) + "\n")
            for name, mm in results.items():
                f.write(f"| {name} | " +
                        " | ".join(f"{mm[sub].get(c, float('nan')):.4f}" for c in cols) + " |\n")
            f.write("\n")
        f.write(f"VeloPert trajectory consistency (1h–24h grid): "
                f"smoothness={tc['smoothness']:.4g}, "
                f"monotone_frac={tc['monotone_frac']:.3f}\n")
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
