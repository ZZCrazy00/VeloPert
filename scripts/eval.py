import torch
import os
import sys
import argparse
import numpy as np
from torch.utils.data import DataLoader

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from velopert_models.model import VeloPert
from velopert_utils.data_utils import load_l1000_mdmt
from scripts.train import compute_metrics_gpu

def evaluate(args):
    # Parameters
    data_path = args.data_path
    drug_feat_path = args.drug_feat_path
    batch_size = args.batch_size
    latent_dim = args.latent_dim
    drug_dim = args.drug_dim
    split = args.split
    
    # Device selection
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    _, _, test_loader, gene_num = load_l1000_mdmt(
        data_path, drug_feat_path, split_name=split, batch_size=batch_size
    )
    print(f"Data loaded for {split}. Gene number: {gene_num}")
    
    # Initialize model
    model = VeloPert(gene_num, latent_dim=latent_dim, drug_feat_dim=1024, drug_dim=drug_dim).to(device)
    
    # Load weights
    if args.model_path:
        model_path = args.model_path
    else:
        model_path = f'/home/zhouzhecheng_cluster/project/VeloPert/saved_models/velopert_{split}_best.pth'
    
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return

    print(f"Loading weights from {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    all_preds = []
    all_trues = []
    all_x0s = []
    
    with torch.no_grad():
        for batch in test_loader:
            x0 = batch['x0'].to(device)
            x_pred, _, _ = model(x0, batch['drug_feat'].to(device), batch['dose'].to(device), batch['time'].to(device))
            all_preds.append(x_pred)
            all_trues.append(batch['x_target'].to(device))
            all_x0s.append(x0)
            
    all_preds = torch.cat(all_preds, dim=0)
    all_trues = torch.cat(all_trues, dim=0)
    all_x0s = torch.cat(all_x0s, dim=0)
    
    metrics = compute_metrics_gpu(all_trues, all_preds, all_x0s, device)
    
    print(f"\nResults for {split}:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--split', type=str, default='split_1')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--latent_dim', type=int, default=256)
    parser.add_argument('--drug_dim', type=int, default=128)
    parser.add_argument('--model_path', type=str, default='')
    parser.add_argument('--data_path', type=str, default='/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad')
    parser.add_argument('--drug_feat_path', type=str, default='/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy')
    args = parser.parse_args()
    evaluate(args)
