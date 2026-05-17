import scanpy as sc
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class L1000Dataset(Dataset):
    def __init__(self, adata, drug_feat_dict):
        self.adata = adata
        self.drug_feat_dict = drug_feat_dict
        self.x_ctl_all = adata.obsm['X_ctl']
        self.x_trt_all = adata.X
        self.pert_indices = adata.obs['pert_idx'].values
        self.doses = adata.obs['pert_dose'].values
        self.times = adata.obs['pert_time'].values

    def __len__(self):
        return self.adata.n_obs

    def __getitem__(self, idx):
        x0 = self.x_ctl_all[idx]
        if hasattr(x0, "toarray"): x0 = x0.toarray().flatten()
        x_target = self.x_trt_all[idx]
        if hasattr(x_target, "toarray"): x_target = x_target.toarray().flatten()
        pert_idx = self.pert_indices[idx]
        drug_fp = self.drug_feat_dict.get(pert_idx, np.zeros(1024))
        
        def parse_val(v):
            if isinstance(v, str): return float(v.split(';')[0])
            return float(v)

        dose, time = parse_val(self.doses[idx]), parse_val(self.times[idx])
        return {
            'x0': torch.tensor(x0, dtype=torch.float32),
            'x_target': torch.tensor(x_target, dtype=torch.float32),
            'drug_feat': torch.tensor(drug_fp, dtype=torch.float32),
            'dose': torch.tensor([np.log1p(dose)], dtype=torch.float32),
            'time': torch.tensor([time / 24.0], dtype=torch.float32)
        }

def get_data_splits(adata, split_name):
    """
    Centralized data splitting logic.
    Returns: train_data, val_data, test_data (AnnData objects)
    """
    def parse_val(v):
        if isinstance(v, str): return float(v.split(';')[0])
        return float(v)
    
    # Pre-calculate parsed doses and times explicitly as float to avoid categorical issues
    if 'parsed_dose' not in adata.obs:
        adata.obs['parsed_dose'] = adata.obs['pert_dose'].apply(parse_val).astype(float)
    if 'parsed_time' not in adata.obs:
        adata.obs['parsed_time'] = adata.obs['pert_time'].apply(parse_val).astype(float)

    if split_name.startswith('time_prognostic') or split_name == 'time_diagnostic':
        # Trajectory identification: pert_id + dose
        adata.obs['traj_id'] = adata.obs['pert_id'].astype(str) + "_" + adata.obs['parsed_dose'].astype(str)
        # Only keep drug-dose pairs with at least 2 time points
        traj_time_counts = adata.obs.groupby('traj_id')['parsed_time'].transform('nunique')
        adata = adata[traj_time_counts >= 2].copy()
        
        # Rank time points within each trajectory
        adata.obs['time_rank'] = adata.obs.groupby('traj_id')['parsed_time'].rank(method='dense', ascending=True)
        adata.obs['max_rank'] = adata.obs.groupby('traj_id')['time_rank'].transform('max')

        if split_name.startswith('time_prognostic'):
            # Default: train on all but last time point, test on last time point
            train_mask = (adata.obs['time_rank'] < adata.obs['max_rank']).values.copy()
            test_mask = (adata.obs['time_rank'] == adata.obs['max_rank']).values.copy()
            
            # Check for future data ratio (e.g., time_prognostic_5)
            # This moves a small portion of the target time point into training
            parts = split_name.split('_')
            if len(parts) == 3 and parts[2].isdigit():
                future_ratio = int(parts[2]) / 100.0
                np.random.seed(42)
                
                # Identify all samples originally in the test set (last time point)
                test_indices = np.where(test_mask)[0]
                n_to_move = int(len(test_indices) * future_ratio)
                
                if n_to_move > 0:
                    # Randomly select samples to move to training
                    move_indices = np.random.choice(test_indices, size=n_to_move, replace=False)
                    
                    # Add to training, REMOVE from testing
                    train_mask[move_indices] = True
                    test_mask[move_indices] = False
                    
                    print(f"Split {split_name}: Moved {n_to_move} samples from last time point to training set.")
            
            train_idx, test_idx = train_mask, test_mask
        else: # time_diagnostic
            train_idx = (adata.obs['time_rank'] > 1)
            test_idx = (adata.obs['time_rank'] == 1)
        val_idx = test_idx

    elif split_name == 'dose_extrap':
        mean_doses = adata.obs.groupby('pert_id')['parsed_dose'].transform('mean')
        train_idx = adata.obs['parsed_dose'] <= mean_doses
        test_idx = adata.obs['parsed_dose'] > mean_doses
        val_idx = test_idx

    elif split_name == 'multi_dose_5':
        drug_counts = adata.obs.groupby('pert_id')['parsed_dose'].nunique()
        rich_drugs = drug_counts[drug_counts >= 5].index
        train_mask, test_mask = np.zeros(len(adata), dtype=bool), np.zeros(len(adata), dtype=bool)
        np.random.seed(42)
        for drug in rich_drugs:
            drug_indices = adata.obs.index[adata.obs['pert_id'] == drug]
            unique_doses = adata.obs.loc[drug_indices, 'parsed_dose'].unique()
            n_test = max(1, int(len(unique_doses) * 0.4))
            test_dose_vals = np.random.choice(unique_doses, size=min(n_test, len(unique_doses)-1), replace=False)
            is_drug = adata.obs['pert_id'] == drug
            is_test_dose = adata.obs['parsed_dose'].isin(test_dose_vals)
            test_mask[is_drug & is_test_dose], train_mask[is_drug & (~is_test_dose)] = True, True
        train_idx, val_idx, test_idx = train_mask, test_mask, test_mask
    else:
        train_idx, test_idx = adata.obs[split_name] == 'train', adata.obs[split_name] == 'test'
        val_idx = adata.obs[split_name] == 'valid' if 'valid' in adata.obs.columns else test_idx
    
    return adata[train_idx], adata[val_idx], adata[test_idx]

def load_l1000_mdmt(path, drug_feat_path, split_name='split_1', batch_size=64):
    adata = sc.read_h5ad(path)
    drug_feat_dict = np.load(drug_feat_path, allow_pickle=True).item()
    train_data, val_data, test_data = get_data_splits(adata, split_name)
    train_loader = DataLoader(L1000Dataset(train_data, drug_feat_dict), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(L1000Dataset(val_data, drug_feat_dict), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(L1000Dataset(test_data, drug_feat_dict), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, adata.n_vars
