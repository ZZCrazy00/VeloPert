import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import sys
import argparse
import csv
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from velopert_models.cond_latent_ode import CondLatentODE
from velopert_models.model import VeloPert
from velopert_utils.data_utils import load_l1000_mdmt
from velopert_utils.metrics import evaluate_model, format_metrics
from velopert_utils.paths import DEFAULT_DATA_PATH, DEFAULT_DRUG_FEAT_PATH, build_checkpoint_path, resolve_checkpoint_path

MODEL_REGISTRY = {
    "velopert": VeloPert,
    "cond_latent_ode": CondLatentODE,
}

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

def write_metrics_csv(row, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    priority = [
        "model", "split", "seed", "epochs", "batch_size", "lr", "best_val_mse",
        "MSE", "RMSE", "R2", "R2_deg", "Pearson", "Pearson_deg",
        "Spearman", "Spearman_deg", "MMD", "Wasserstein", "checkpoint",
    ]
    fields = [field for field in priority if field in row]
    fields.extend(field for field in row if field not in fields)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)

def train(args):
    set_seed(int(getattr(args, "seed", 0)))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, test_loader, gene_num = load_l1000_mdmt(args.data_path, args.drug_feat_path, split_name=args.split, batch_size=args.batch_size)
    use_ode = getattr(args, 'use_ode', True)
    dec_time = getattr(args, 'dec_time', 'smooth')
    model_name = getattr(args, 'model', 'velopert')
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {sorted(MODEL_REGISTRY)}")
    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(gene_num, latent_dim=args.latent_dim, drug_feat_dim=1024,
                      drug_dim=args.drug_dim, use_ode=use_ode, dec_time=dec_time).to(device)
    pretrained_path = getattr(args, 'pretrained_path', '')
    if pretrained_path:
        ckpt_path = resolve_checkpoint_path(pretrained_path)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f'Loaded pretrained checkpoint: {ckpt_path}', flush=True)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Final loss: reconstruction + direction + DEG magnitude. ODE trajectory regularizers were removed after ablation.
    w_recon = getattr(args, 'w_recon', 1.0)
    w_dir_base = getattr(args, 'w_dir', 1.0)
    w_deg = getattr(args, 'w_deg', 5.0)
    warmup_epochs = 5
    best_val_loss = float('inf')
    patience = int(getattr(args, 'patience', 20))
    counter = 0
    tag = getattr(args, 'tag', '')
    save_path = build_checkpoint_path(args.split, tag)
    os.makedirs(save_path.parent, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0
        curr_w_dir = 0.0 if epoch < warmup_epochs else w_dir_base
        for batch in train_loader:
            x0, x_target, drug_feat, dose, t = batch['x0'].to(device), batch['x_target'].to(device), batch['drug_feat'].to(device), batch['dose'].to(device), batch['time'].to(device)
            optimizer.zero_grad()
            x_pred, _, _ = model(x0, drug_feat, dose, t)
            loss_recon = F.mse_loss(x_pred, x_target)
            deg_pred, deg_true = x_pred - x0, x_target - x0
            loss_dir = 1.0 - F.cosine_similarity(deg_pred, deg_true, dim=-1, eps=1e-8).mean()
            loss_deg = F.mse_loss(deg_pred, deg_true)
            loss = w_recon * loss_recon + curr_w_dir * loss_dir + w_deg * loss_deg
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train_loss += loss.item()
            
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x_pred, _, _ = model(batch['x0'].to(device), batch['drug_feat'].to(device), batch['dose'].to(device), batch['time'].to(device))
                total_val_loss += F.mse_loss(x_pred, batch['x_target'].to(device)).item()
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {total_train_loss/len(train_loader):.4f}, Val MSE: {avg_val_loss:.4f}, Dir: {curr_w_dir}")
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs; best_val_mse={best_val_loss:.4f}")
                break
    
    print("Final evaluation with complete metrics...")
    model.load_state_dict(torch.load(save_path))
    metrics = evaluate_model(model, test_loader, device)
    metrics["best_val_mse"] = float(best_val_loss)
    metrics["checkpoint"] = str(save_path)

    if getattr(args, "eval_val", False):
        val_metrics = evaluate_model(model, val_loader, device)
        for key, value in val_metrics.items():
            metrics[f"val_{key}"] = value

    print(format_metrics(metrics))
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=1000); parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4); parser.add_argument('--split', type=str, default='split_1')
    parser.add_argument('--device', type=str, default='cuda:0'); parser.add_argument('--latent_dim', type=int, default=256)
    parser.add_argument('--drug_dim', type=int, default=128)
    parser.add_argument('--model', type=str, default='velopert', choices=sorted(MODEL_REGISTRY))
    parser.add_argument('--pretrained_path', type=str, default='')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output_csv', type=str, default='')
    parser.add_argument('--eval_val', action='store_true')
    parser.add_argument('--data_path', type=str, default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--drug_feat_path', type=str, default=str(DEFAULT_DRUG_FEAT_PATH))
    args = parser.parse_args()
    metrics = train(args)
    if args.output_csv:
        row = {
            "model": args.model,
            "split": args.split,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
        }
        row.update(metrics)
        write_metrics_csv(row, args.output_csv)
        print(f"Wrote {args.output_csv}", flush=True)
