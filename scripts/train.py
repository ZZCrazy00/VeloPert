import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import sys
import argparse
import numpy as np
from scipy.stats import wasserstein_distance

# Add XPert-main and current directory to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    
xpert_path = '/home/zhouzhecheng_cluster/project/XPert-main'
if xpert_path not in sys.path:
    sys.path.append(xpert_path)

from velopert_models.model import VeloPert
from velopert_utils.data_utils import load_l1000_mdmt
from metrics import get_metrics_new

def calculate_mmd_gpu(x, y, sigma=1.0):
    n = min(x.shape[0], 500)
    x, y = x[:n], y[:n]
    xx = torch.matmul(x, x.t())
    yy = torch.matmul(y, y.t())
    xy = torch.matmul(x, y.t())
    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))
    dxx = rx.t() + rx - 2. * xx
    dyy = ry.t() + ry - 2. * yy
    dxy = rx.t() + ry - 2. * xy
    XX = torch.exp(-0.5 * dxx / sigma).mean()
    YY = torch.exp(-0.5 * dyy / sigma).mean()
    XY = torch.exp(-0.5 * dxy / sigma).mean()
    return (XX + YY - 2. * XY).item()

def compute_metrics_gpu(all_trues, all_preds, all_x0s, device):
    # Convert to numpy for XPert metrics compatibility
    y_true_np = all_trues.cpu().numpy()
    y_pred_np = all_preds.cpu().numpy()
    x0_np = all_x0s.cpu().numpy()
    
    # 1. Get Base Metrics from XPert-main
    metrics = get_metrics_new(y_true_np, y_pred_np, x0_np)
    
    # 2. Add Distributional Metrics (MMD and Wasserstein)
    metrics['MMD'] = calculate_mmd_gpu(all_trues, all_preds)
    
    # Wasserstein (Sampled for speed)
    w_dists = [wasserstein_distance(y_true_np[i], y_pred_np[i]) for i in range(min(len(y_true_np), 500))]
    metrics['Wasserstein'] = np.mean(w_dists)
    
    # 3. Add R2 (Global)
    from sklearn.metrics import r2_score
    metrics['R2'] = r2_score(y_true_np.flatten(), y_pred_np.flatten())
    y_true_deg = y_true_np - x0_np
    y_pred_deg = y_pred_np - x0_np
    metrics['R2_deg'] = r2_score(y_true_deg.flatten(), y_pred_deg.flatten())
    
    return metrics

def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_trues, all_x0s = [], [], []
    with torch.no_grad():
        for batch in loader:
            x0 = batch['x0'].to(device)
            x_pred, _, _ = model(x0, batch['drug_feat'].to(device), batch['dose'].to(device), batch['time'].to(device))
            all_preds.append(x_pred)
            all_trues.append(batch['x_target'].to(device))
            all_x0s.append(x0)
            
    all_preds = torch.cat(all_preds, dim=0)
    all_trues = torch.cat(all_trues, dim=0)
    all_x0s = torch.cat(all_x0s, dim=0)
    
    return compute_metrics_gpu(all_trues, all_preds, all_x0s, device)

def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, test_loader, gene_num = load_l1000_mdmt(args.data_path, args.drug_feat_path, split_name=args.split, batch_size=args.batch_size)
    use_ode = getattr(args, 'use_ode', True)
    dec_time = getattr(args, 'dec_time', 'smooth')
    model = VeloPert(gene_num, latent_dim=args.latent_dim, drug_feat_dim=1024,
                     drug_dim=args.drug_dim, use_ode=use_ode, dec_time=dec_time).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Loss weights — overridable for ablations (e.g. --w_curv 0 --w_dir 0).
    w_recon = getattr(args, 'w_recon', 1.0)
    w_dir_base = getattr(args, 'w_dir', 1.0)
    w_deg = getattr(args, 'w_deg', 5.0)
    w_vnorm = getattr(args, 'w_vnorm', 0.01)
    w_curv = getattr(args, 'w_curv', 0.1)
    warmup_epochs = 5
    best_val_loss, patience, counter = float('inf'), 20, 0
    tag = getattr(args, 'tag', '')
    suffix = f'_{tag}' if tag else ''
    save_path = f'saved_models/velopert_{args.split}{suffix}_best.pth'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0
        curr_w_dir = 0.0 if epoch < warmup_epochs else w_dir_base
        for batch in train_loader:
            x0, x_target, drug_feat, dose, t = batch['x0'].to(device), batch['x_target'].to(device), batch['drug_feat'].to(device), batch['dose'].to(device), batch['time'].to(device)
            optimizer.zero_grad()
            x_pred, v0, z_path, t_eval, drug_embed = model(x0, drug_feat, dose, t, return_path=True)
            loss_recon = F.mse_loss(x_pred, x_target)
            deg_pred, deg_true = x_pred - x0, x_target - x0
            loss_dir = 1.0 - F.cosine_similarity(deg_pred, deg_true, dim=-1, eps=1e-8).mean()
            loss_deg = F.mse_loss(deg_pred, deg_true)
            loss_vnorm = torch.norm(v0, p=2, dim=-1).mean()
            loss_curv = 0
            if z_path is not None and len(t_eval) > 2:
                v_path = torch.stack([model.odefunc(t_eval[i], z_path[i], drug_embed) for i in range(len(t_eval))])
                dv = v_path[1:] - v_path[:-1]
                dt = (t_eval[1:] - t_eval[:-1]).view(-1, 1, 1) + 1e-8
                loss_curv = torch.norm(dv / dt, p=2, dim=-1).mean()
            loss = w_recon * loss_recon + curr_w_dir * loss_dir + w_deg * loss_deg + w_vnorm * loss_vnorm + w_curv * loss_curv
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
            if counter >= patience: break
    
    print("Final evaluation with complete metrics...")
    model.load_state_dict(torch.load(save_path))
    metrics = evaluate_model(model, test_loader, device)
    for k, v in metrics.items():
        if isinstance(v, (float, np.float32, np.float64)): print(f"{k}: {v:.4f}")
        else: print(f"{k}: {v}")
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100); parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4); parser.add_argument('--split', type=str, default='split_1')
    parser.add_argument('--device', type=str, default='cuda:0'); parser.add_argument('--latent_dim', type=int, default=256)
    parser.add_argument('--drug_dim', type=int, default=128)
    parser.add_argument('--data_path', type=str, default='/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad')
    parser.add_argument('--drug_feat_path', type=str, default='/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy')
    train(parser.parse_args())
