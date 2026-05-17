"""Confirm WHY VeloPert ignores continuous time/dose.

Three measurements on a trained checkpoint, over a sample of test cells:

  1. ODE latent displacement:  ||z(t) - z0|| as a function of t.
     If ~0, the ODE is a near-identity flow -> time integration is inert.

  2. Output sensitivity to time:  mean ||f(t=1h) - f(t=24h)|| relative to
     the spread of true expression. ~0 means the decoder ignores t.

  3. Output sensitivity to dose:  mean ||f(dose=lo) - f(dose=hi)|| likewise.

Usage:
  python scripts/diagnose_collapse.py --ckpt saved_models/velopert_time_extrap_clean_best.pth --device cuda:0
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from velopert_models.model import VeloPert
from velopert_utils.data_utils import L1000Dataset, load_l1000_splits_adata

DEFAULT_DATA = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad"
DEFAULT_MORGAN = "/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="saved_models/velopert_time_extrap_clean_best.pth")
    ap.add_argument("--split", default="time_extrap_clean")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--data_path", default=DEFAULT_DATA)
    ap.add_argument("--drug_feat_path", default=DEFAULT_MORGAN)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _, _, test_data, drug_dict, gene_num = load_l1000_splits_adata(
        args.data_path, args.drug_feat_path, split_name=args.split)
    ds = L1000Dataset(test_data, drug_dict)
    n = min(args.n, len(ds))
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    batch = [ds[i] for i in idx]
    x0 = torch.stack([b["x0"] for b in batch]).to(dev)
    df = torch.stack([b["drug_feat"] for b in batch]).to(dev)
    dose = torch.stack([b["dose"] for b in batch]).to(dev)
    xt = torch.stack([b["x_target"] for b in batch]).to(dev)

    model = VeloPert(gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev))
    model.eval()

    expr_scale = xt.std().item()
    x0_scale = x0.std().item()
    print(f"checkpoint: {args.ckpt}")
    print(f"n={n}  gene_num={gene_num}  expr std={expr_scale:.3f}  x0 std={x0_scale:.3f}\n")

    # 1. ODE latent displacement vs t
    z0 = model.encoder(x0)
    drug_embed = model.drug_encoder(df, dose)
    from torchdiffeq import odeint
    grid = torch.tensor([0.0, 3/24, 6/24, 12/24, 24/24], device=dev)

    def odef(tau, z):
        return model.odefunc(tau, z, drug_embed)

    zt = odeint(odef, z0, grid, method="rk4", options={"step_size": 0.1})
    z0n = z0.norm(dim=-1).mean().item()
    print("1) ODE latent displacement  ||z(t)-z0|| / ||z0||")
    for k, tt in enumerate(grid.tolist()):
        disp = (zt[k] - z0).norm(dim=-1).mean().item()
        print(f"   t={tt*24:5.1f}h   abs={disp:8.4f}   rel={disp/(z0n+1e-9):7.4f}")

    # 2. Output sensitivity to time
    def pred_at_t(th):
        t = torch.full((n, 1), th / 24.0, device=dev)
        xp, _, _ = model(x0, df, dose, t)
        return xp

    p1, p24 = pred_at_t(1.0), pred_at_t(24.0)
    dt_eff = (p1 - p24).norm(dim=-1).mean().item()
    print(f"\n2) Output sensitivity to TIME  mean||f(1h)-f(24h)|| = {dt_eff:.4f}")
    print(f"   relative to true |x_target-x0| spread "
          f"({(xt-x0).norm(dim=-1).mean().item():.3f}): "
          f"{dt_eff/((xt-x0).norm(dim=-1).mean().item()+1e-9):.4f}")

    # 3. Output sensitivity to dose
    t_fix = torch.full((n, 1), 24.0 / 24.0, device=dev)
    lo = torch.full((n, 1), np.log1p(0.01), device=dev)
    hi = torch.full((n, 1), np.log1p(100.0), device=dev)
    pl, _, _ = model(x0, df, lo, t_fix)
    ph, _, _ = model(x0, df, hi, t_fix)
    dd_eff = (pl - ph).norm(dim=-1).mean().item()
    print(f"\n3) Output sensitivity to DOSE  mean||f(lo)-f(hi)|| = {dd_eff:.4f}")
    print(f"   relative to true spread: "
          f"{dd_eff/((xt-x0).norm(dim=-1).mean().item()+1e-9):.4f}")

    print("\nVerdict:")
    if disp / (z0n + 1e-9) < 0.02:
        print("  - ODE is ~identity (latent barely moves) -> time integration inert.")
    if dt_eff / ((xt - x0).norm(dim=-1).mean().item() + 1e-9) < 0.05:
        print("  - Decoder output barely changes with t -> time signal unused.")
    if dd_eff / ((xt - x0).norm(dim=-1).mean().item() + 1e-9) < 0.05:
        print("  - Decoder output barely changes with dose -> dose signal unused.")


if __name__ == "__main__":
    main()
