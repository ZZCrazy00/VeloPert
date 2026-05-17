"""B — sci-Plex cross-dataset & unseen-drug generalization.

Trains VeloPert on combo Sci-Plex (A549) and evaluates on either the
in-distribution test split or the `ood` split (held-out drug combinations —
a genuinely harder, unseen-chemistry task).

Usage:
  python scripts/eval_sciplex.py --split sciplex      --device cuda:0 --epochs 60
  python scripts/eval_sciplex.py --split sciplex_ood  --device cuda:0 --epochs 60
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from velopert_models.model import VeloPert
from velopert_utils.sciplex_data import load_sciplex
from velopert_utils.metrics import compute_metrics_gpu


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    P, T, X = [], [], []
    for b in loader:
        x0 = b["x0"].to(device)
        xp, _, _ = model(x0, b["drug_feat"].to(device), b["dose"].to(device), b["time"].to(device))
        P.append(xp); T.append(b["x_target"].to(device)); X.append(x0)
    return torch.cat(P), torch.cat(T), torch.cat(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="sciplex", choices=["sciplex", "sciplex_ood"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, gene_num = load_sciplex(
        split=args.split, batch_size=args.batch_size)
    print(f"sci-Plex [{args.split}] genes={gene_num} "
          f"train_batches={len(train_loader)} test_batches={len(test_loader)}")

    model = VeloPert(gene_num, latent_dim=256, drug_feat_dim=1024, drug_dim=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best, patience, bad = float("inf"), 12, 0
    ckpt = f"saved_models/velopert_{args.split}_best.pth"
    os.makedirs("saved_models", exist_ok=True)
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for b in train_loader:
            x0 = b["x0"].to(device); xt = b["x_target"].to(device)
            df = b["drug_feat"].to(device); dose = b["dose"].to(device); t = b["time"].to(device)
            opt.zero_grad()
            xp, v0, _ = model(x0, df, dose, t)
            loss = F.mse_loss(xp, xt) + 5.0 * F.mse_loss(xp - x0, xt - x0) \
                + 0.01 * torch.norm(v0, p=2, dim=-1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        avg = tot / len(train_loader)
        print(f"epoch {ep+1}/{args.epochs}  train_loss={avg:.4f}")
        if avg < best:
            best, bad = avg, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print("early stop"); break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    P, T, X = collect(model, test_loader, device)
    m = compute_metrics_gpu(T, P, X, device)
    cols = ["MSE", "R2", "R2_deg", "Pearson", "Pearson_deg", "Spearman_deg", "MMD", "Wasserstein"]
    print(f"\n=== sci-Plex {args.split} ===")
    for c in cols:
        if c in m:
            print(f"  {c:14s} {float(m[c]):.4f}")

    os.makedirs("benchmarks/logs", exist_ok=True)
    out = f"benchmarks/logs/SUMMARY_sciplex_{args.split}.md"
    with open(out, "w") as f:
        f.write(f"# sci-Plex — {args.split}\n\n")
        f.write("| Metric | VeloPert |\n|---|---|\n")
        for c in cols:
            if c in m:
                f.write(f"| {c} | {float(m[c]):.4f} |\n")
    print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
