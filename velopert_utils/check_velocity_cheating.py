import torch
import numpy as np
import os
import sys
import scanpy as sc

# Add VeloPert to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from velopert_models.model import VeloPert
from velopert_utils.data_utils import load_l1000_mdmt

def check_cheating(split_name='time_prognostic', device='cuda:0'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    data_path = '/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/l1000_mdmt_68830_subset.h5ad'
    drug_feat_path = '/home/zhouzhecheng_cluster/project/test_project/XPert-main/processed_data/all_drugs_idx2morgan.npy'
    
    # 1. Load Data
    _, _, test_loader, gene_num = load_l1000_mdmt(data_path, drug_feat_path, split_name=split_name, batch_size=128)
    
    # 2. Load Model - Use drug_feat_dim=1024 to match training
    model = VeloPert(gene_num, drug_feat_dim=1024).to(device)
    ckpt_path = f'saved_models/velopert_{split_name}_best.pth'
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint {ckpt_path} not found!")
        return
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    # 3. Analyze Trajectories
    batch = next(iter(test_loader))
    x0 = batch['x0'].to(device)
    drug_feat = batch['drug_feat'].to(device)
    dose = batch['dose'].to(device)
    
    with torch.no_grad():
        z0 = model.encoder(x0)
        drug_embed = model.drug_encoder(drug_feat, dose)
        
        # Velocity at start (t=0)
        v0 = model.odefunc(torch.tensor(0.0).to(device), z0, drug_embed)
        
        # Get intermediate points
        from torchdiffeq import odeint
        def odefunc_wrapped(tau, z):
            return model.odefunc(tau, z, drug_embed)
        
        t_steps = torch.linspace(0, 2.0, 5).to(device) 
        zt_all = odeint(odefunc_wrapped, z0, t_steps, method='rk4', options={'step_size': 0.1})
        
        print(f"\n--- Velocity Analysis (Split: {split_name}) ---")
        for i in range(len(t_steps)):
            tau = t_steps[i]
            zi = zt_all[i]
            vi = model.odefunc(tau, zi, drug_embed)
            
            cos_sim = torch.nn.functional.cosine_similarity(v0, vi, dim=-1).mean().item()
            mag_v0 = torch.norm(v0, dim=-1).mean().item()
            mag_vi = torch.norm(vi, dim=-1).mean().item()
            
            print(f"Time {tau.item():.2f}: Avg CosSim with v0 = {cos_sim:.6f}, Magnitude = {mag_vi:.6f} (v0_mag: {mag_v0:.6f})")

if __name__ == '__main__':
    check_cheating('time_prognostic')
