import scanpy as sc
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class L1000Dataset(Dataset):
    def __init__(self, adata, drug_feat_dict, time_override=None, dose_override=None, *, include_target=True):
        """time_override / dose_override: optional 1-D arrays (one per obs) of
        times in HOURS / raw doses that replace the measured values.

        Used by generalization studies to ask the model what it would predict
        at the nearest seen time/dose, approximating a static model ceiling.
        """
        self.adata = adata
        self.drug_feat_dict = drug_feat_dict
        self.x_ctl_all = adata.obsm['X_ctl']
        self.x_trt_all = adata.X if include_target else None
        self.pert_indices = adata.obs['pert_idx'].values
        self.doses = adata.obs['pert_dose'].values
        self.times = adata.obs['pert_time'].values
        self.time_override = None
        if time_override is not None:
            self.time_override = np.asarray(time_override, dtype=float)
            assert len(self.time_override) == adata.n_obs, "time_override length mismatch"
        self.dose_override = None
        if dose_override is not None:
            self.dose_override = np.asarray(dose_override, dtype=float)
            assert len(self.dose_override) == adata.n_obs, "dose_override length mismatch"

    def __len__(self):
        return self.adata.n_obs

    def __getitem__(self, idx):
        x0 = self.x_ctl_all[idx]
        if hasattr(x0, "toarray"): x0 = x0.toarray().flatten()
        pert_idx = self.pert_indices[idx]
        drug_fp = self.drug_feat_dict.get(pert_idx, np.zeros(1024))
        
        def parse_val(v):
            if isinstance(v, str): return float(v.split(';')[0])
            return float(v)

        if self.dose_override is not None:
            dose = float(self.dose_override[idx])
        else:
            dose = parse_val(self.doses[idx])
        if self.time_override is not None:
            time = float(self.time_override[idx])
        else:
            time = parse_val(self.times[idx])
        sample = {
            'x0': torch.tensor(x0, dtype=torch.float32),
            'drug_feat': torch.tensor(drug_fp, dtype=torch.float32),
            'dose': torch.tensor([np.log1p(dose)], dtype=torch.float32),
            'time': torch.tensor([time / 24.0], dtype=torch.float32)
        }
        if self.x_trt_all is not None:
            target = self.x_trt_all[idx]
            if hasattr(target, "toarray"):
                target = target.toarray().flatten()
            sample['x_target'] = torch.tensor(target, dtype=torch.float32)
        return sample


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

    def move_fewshot_targets(train_mask, test_mask, pct, label):
        np.random.seed(42)
        test_ix = np.where(test_mask)[0]
        n_move = int(len(test_ix) * pct)
        if n_move > 0:
            mv = np.random.choice(test_ix, size=n_move, replace=False)
            train_mask[mv] = True
            test_mask[mv] = False
            print(f"Split {split_name}: moved {n_move}/{len(test_ix)} "
                  f"{label} samples into training (few-shot {pct:.0%}).")
        return train_mask, test_mask

    if split_name == 'time_extrap_clean' or split_name.startswith('time_extrap_clean_few_'):
        # Clean leave-LAST-timepoint-out: keep ONLY trajectories that contain
        # all 3 measured time points {3,6,24}. Train on the two earliest
        # ({3,6}), test on the latest (24h) only. This guarantees
        # seen=[3,6], held-out=[24] with NO time leakage (the contamination
        # in `time_prognostic`, where 2-timepoint trajectories put 6h in
        # both train and test).
        #
        # `time_extrap_clean_few_<pct>` is the few-shot variant: a small
        # fraction <pct>% of the 24h samples is moved into training (and
        # removed from test). Sweeping <pct> = 0,5,10,20 separates "pure
        # extrapolation is impossible" from "the model just needs a little
        # anchor signal at the target horizon".
        adata.obs['traj_id'] = adata.obs['pert_id'].astype(str) + "_" + adata.obs['parsed_dose'].astype(str)
        n_times = adata.obs.groupby('traj_id')['parsed_time'].transform('nunique')
        adata = adata[n_times >= 3].copy()
        tmax = adata.obs.groupby('traj_id')['parsed_time'].transform('max')
        train_mask = (adata.obs['parsed_time'] < tmax).values.copy()
        test_mask = (adata.obs['parsed_time'] == tmax).values.copy()

        if split_name.startswith('time_extrap_clean_few_'):
            pct = float(split_name.rsplit('_', 1)[1]) / 100.0
            np.random.seed(42)
            test_ix = np.where(test_mask)[0]
            n_move = int(len(test_ix) * pct)
            if n_move > 0:
                mv = np.random.choice(test_ix, size=n_move, replace=False)
                train_mask[mv] = True
                test_mask[mv] = False
                print(f"Split {split_name}: moved {n_move}/{len(test_ix)} "
                      f"24h samples into training (few-shot {pct:.0%}).")

        return adata[train_mask], adata[test_mask], adata[test_mask]

    if split_name.startswith('time_early_few_') or split_name.startswith('time_interp_mid_few_'):
        # Custom continuous-time target-anchor splits.
        #
        # time_early_few_<pct>:
        #   train on later anchors {6h,24h} plus pct% of 3h target samples;
        #   test on the remaining 3h samples. This is reverse/early-time
        #   generalization.
        #
        # time_interp_mid_few_<pct>:
        #   train on bracketing anchors {3h,24h} plus pct% of 6h target samples;
        #   test on the remaining 6h samples. The MDMT subset has no 12h, so
        #   6h is the only strict interpolation target between 3h and 24h.
        adata.obs['traj_id'] = adata.obs['pert_id'].astype(str) + "_" + adata.obs['parsed_dose'].astype(str)
        required = {3.0, 6.0, 24.0}
        time_sets = adata.obs.groupby('traj_id')['parsed_time'].transform(lambda s: required.issubset(set(s)))
        adata = adata[time_sets].copy()

        pct = float(split_name.rsplit('_', 1)[1]) / 100.0
        if split_name.startswith('time_early_few_'):
            target_time = 3.0
            target_label = "3h target"
        else:
            target_time = 6.0
            target_label = "6h target"
        test_mask = (adata.obs['parsed_time'] == target_time).values.copy()
        train_mask = ~test_mask
        train_mask, test_mask = move_fewshot_targets(train_mask, test_mask, pct, target_label)
        return adata[train_mask], adata[test_mask], adata[test_mask]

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

    elif split_name == 'dose_extrap' or split_name.startswith('dose_extrap_few_'):
        mean_doses = adata.obs.groupby('pert_id')['parsed_dose'].transform('mean')
        train_mask = (adata.obs['parsed_dose'] <= mean_doses).values.copy()
        test_mask = (adata.obs['parsed_dose'] > mean_doses).values.copy()
        if split_name.startswith('dose_extrap_few_'):
            # few-shot: leak pct% of the high-dose held-out samples into train
            pct = float(split_name.rsplit('_', 1)[1]) / 100.0
            np.random.seed(42)
            test_ix = np.where(test_mask)[0]
            n_move = int(len(test_ix) * pct)
            if n_move > 0:
                mv = np.random.choice(test_ix, size=n_move, replace=False)
                train_mask[mv] = True
                test_mask[mv] = False
                print(f"Split {split_name}: moved {n_move}/{len(test_ix)} "
                      f"high-dose samples into training (few-shot {pct:.0%}).")
        return adata[train_mask], adata[test_mask], adata[test_mask]

    elif split_name.startswith('dose_low_few_'):
        # Reverse dose extrapolation: train on high doses plus a few low-dose
        # anchors, then test on the remaining low-dose samples.
        mean_doses = adata.obs.groupby('pert_id')['parsed_dose'].transform('mean')
        test_mask = (adata.obs['parsed_dose'] <= mean_doses).values.copy()
        train_mask = (adata.obs['parsed_dose'] > mean_doses).values.copy()
        pct = float(split_name.rsplit('_', 1)[1]) / 100.0
        train_mask, test_mask = move_fewshot_targets(train_mask, test_mask, pct, "low-dose target")
        return adata[train_mask], adata[test_mask], adata[test_mask]

    elif split_name.startswith('dose_interp_mid_few_'):
        # Dose interpolation: for drugs with >=3 unique doses, train on the
        # lowest and highest observed doses plus pct% of middle-dose anchors;
        # test on the remaining middle-dose samples.
        dose_counts = adata.obs.groupby('pert_id')['parsed_dose'].transform('nunique')
        adata = adata[dose_counts >= 3].copy()
        low = adata.obs.groupby('pert_id')['parsed_dose'].transform('min')
        high = adata.obs.groupby('pert_id')['parsed_dose'].transform('max')
        endpoint = (adata.obs['parsed_dose'] == low) | (adata.obs['parsed_dose'] == high)
        train_mask = endpoint.values.copy()
        test_mask = (~endpoint).values.copy()
        pct = float(split_name.rsplit('_', 1)[1]) / 100.0
        train_mask, test_mask = move_fewshot_targets(train_mask, test_mask, pct, "middle-dose target")
        return adata[train_mask], adata[test_mask], adata[test_mask]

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
        split_values = adata.obs[split_name].astype(str)
        train_idx = split_values == 'train'
        test_idx = split_values == 'test'
        val_idx = split_values == 'valid'
        if not np.asarray(val_idx).any():
            val_idx = test_idx
    
    return adata[train_idx], adata[val_idx], adata[test_idx]

def load_l1000_mdmt(path, drug_feat_path, split_name='split_1', batch_size=64):
    adata = sc.read_h5ad(path)
    drug_feat_dict = np.load(drug_feat_path, allow_pickle=True).item()
    train_data, val_data, test_data = get_data_splits(adata, split_name)
    train_loader = DataLoader(L1000Dataset(train_data, drug_feat_dict), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(L1000Dataset(val_data, drug_feat_dict), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(L1000Dataset(test_data, drug_feat_dict), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, adata.n_vars


def load_l1000_splits_adata(path, drug_feat_path, split_name='split_1'):
    """Like load_l1000_mdmt but returns the AnnData splits + drug dict so
    experiment scripts can introspect per-sample time / dose / trajectory
    metadata (needed for the time- and dose-generalization studies)."""
    adata = sc.read_h5ad(path)
    drug_feat_dict = np.load(drug_feat_path, allow_pickle=True).item()
    train_data, val_data, test_data = get_data_splits(adata, split_name)
    return train_data, val_data, test_data, drug_feat_dict, adata.n_vars


def _parsed_times(adata):
    """Per-obs perturbation time in hours, as a float numpy array."""
    def parse_val(v):
        if isinstance(v, str):
            return float(v.split(';')[0])
        return float(v)
    return adata.obs['pert_time'].map(parse_val).astype(float).values


def _parsed_doses(adata):
    """Per-obs perturbation dose (raw units) as a float numpy array."""
    def parse_val(v):
        if isinstance(v, str):
            return float(v.split(';')[0])
        return float(v)
    return adata.obs['pert_dose'].map(parse_val).astype(float).values
