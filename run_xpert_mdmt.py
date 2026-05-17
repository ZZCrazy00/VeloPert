"""XPert baseline experiments on the same splits as VeloPert.

Splits are produced by velopert_utils.data_utils.get_data_splits so VeloPert and
XPert see identical train/test partitions. Within the train partition we carve a
10% validation set (seed=42) — the AnnData returned for `val` in time/dose splits
equals `test`, which we do not use.
"""
import argparse
import logging
import os
import sys

import numpy as np
import scanpy as sc
import torch
from scipy.stats import wasserstein_distance
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm

# Project + XPert on sys.path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from velopert_utils.data_utils import get_data_splits
from velopert_utils.paths import (
    DEFAULT_DATA_PATH,
    DEFAULT_DRUG_FEAT_PATH,
    LOGS_DIR,
    SAVED_MODELS_DIR,
    XPERT_ROOT,
    ensure_xpert_on_syspath,
)

ensure_xpert_on_syspath()
from datasets.MyDataset import MyDataset  # noqa: E402
from metrics import get_metrics_new  # noqa: E402
from models.model_XPert import XPertNet  # noqa: E402
from utils import mse_loss_ls_sum  # noqa: E402


def calculate_mmd(x: np.ndarray, y: np.ndarray, sigma: float = 1.0) -> float:
    n = min(x.shape[0], 500)
    x, y = x[:n], y[:n]
    dist_xx = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    dist_yy = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    dist_xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    XX = np.exp(-0.5 * dist_xx / sigma).mean()
    YY = np.exp(-0.5 * dist_yy / sigma).mean()
    XY = np.exp(-0.5 * dist_xy / sigma).mean()
    return XX + YY - 2 * XY


class XPertArgs:
    """Minimal namespace matching what XPertNet / MyDataset expect."""
    model = 'XPert'
    dataset = 'l1000_mdmt'
    drug_feat = 'morgan'
    mode = 'train'
    include_cell_idx = False
    pretrained_mode = 'global'
    output_attention = False
    wo_HG = False
    wo_atom = False
    wo_atom_HG = False
    wo_unimol = False
    wo_ppi = False
    use_gene_pos_emed = False


def build_xpert_config() -> dict:
    return {
        'model': {
            'ATTN': {
                'n_heads': 8,
                'attention_probs_dropout_prob': 0.1,
                'hidden_dropout_prob': 0.1,
                'cell_input_hidden_dropout_prob': 0.1,
                'drug_input_hidden_dropout_prob': 0.1,
                'topk_cell': 128,
                'topk_drug': 32,
                'sparse_flag': False,
                'hidden_size': 256,
                'trt_structure': 'CA+SA+SA+CA',
                'ctl_structure': 'SA+SA+SA+SA',
                'ppi_gene_vector_path': str(
                    XPERT_ROOT / 'processed_data' / 'PPI_gene_vector_128d.npy'
                ),
            },
            'HG': {
                'drug_hg_pretrained_embed_path': str(
                    XPERT_ROOT / 'HG_data' / 'saved_embedding' / 'HG_drug_embeddings.npy'
                ),
            },
        },
        'dataset': {
            'n_bins': 128,
            'gene_num': 978,
            'atom_num': 24,
            'max_atom_size': 122,
            'max_value': 15.002,
            'min_value': 0.0,
            'l1000': {
                'num_pert_dose': 10,
                'num_pert_time': 3,
                'num_cell_id': 240,
                'num_tissue_id': 21,
            },
        },
        'train': {
            'loss_weight': [1.0, 1.0, 1.0, 1.0],
            'init_epoch': 100,
        },
    }


def setup_logger(split_name: str) -> logging.Logger:
    log_dir = LOGS_DIR / "xpert_mdmt"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{split_name}.log"

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(split_name)


def split_train_val(train_all, val_ratio: float = 0.1, seed: int = 42):
    indices = np.arange(len(train_all))
    np.random.seed(seed)
    np.random.shuffle(indices)
    val_size = int(len(indices) * val_ratio)
    return train_all[indices[val_size:]], train_all[indices[:val_size]]


def train_and_test(split_name: str, args_input) -> None:
    device = torch.device(args_input.device if torch.cuda.is_available() else 'cpu')
    logger = setup_logger(split_name)
    logger.info(f"Starting XPert training on {split_name}")

    xpert_args = XPertArgs()
    config = build_xpert_config()

    logger.info("Loading data...")
    adata = sc.read_h5ad(args_input.data_path)
    drug_morgan = np.load(args_input.drug_feat_path, allow_pickle=True).item()

    # Shared split logic (identical to VeloPert).
    train_data_all, _, test_data = get_data_splits(adata, split_name)
    logger.info(f"{split_name}: Train(+val)={len(train_data_all)}, Test={len(test_data)}")

    train_data, val_data = split_train_val(train_data_all, val_ratio=0.1, seed=42)
    logger.info(f"Split sizes: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")

    train_dataset = MyDataset(train_data, drug_morgan, xpert_args, config, logger,
                              max_value=15.002, min_value=0.0)
    val_dataset = MyDataset(val_data, drug_morgan, xpert_args, config, logger,
                            max_value=15.002, min_value=0.0)
    test_dataset = MyDataset(test_data, drug_morgan, xpert_args, config, logger,
                             max_value=15.002, min_value=0.0)

    train_loader = DataLoader(train_dataset, batch_size=args_input.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args_input.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args_input.batch_size, shuffle=False)

    model = XPertNet(xpert_args, config, device, logger).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args_input.lr)

    save_dir = SAVED_MODELS_DIR / "xpert_mdmt"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"xpert_{split_name}_best.pth"

    logger.info(f"Starting training for {args_input.epochs} epochs")
    best_val_mse = float('inf')
    patience = 20
    counter = 0

    for epoch in range(args_input.epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for data in pbar:
            data = [d.to(device) if torch.is_tensor(d) else d for d in data]
            optimizer.zero_grad()
            trt_output, ctl_output, deg_output, trt_raw_data, ctl_raw_data, *_ = model(data)

            loss_mse = mse_loss_ls_sum(trt_output, trt_raw_data) / trt_raw_data.shape[0]
            loss_deg = mse_loss_ls_sum(deg_output, trt_raw_data - ctl_raw_data) / trt_raw_data.shape[0]
            loss = 0.5 * loss_mse + 0.5 * loss_deg
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / len(train_loader)

        model.eval()
        val_total_mse = 0.0
        with torch.no_grad():
            for data in val_loader:
                data = [d.to(device) if torch.is_tensor(d) else d for d in data]
                trt_output, _, _, trt_raw_data, _, *_ = model(data)
                val_total_mse += torch.mean((trt_output - trt_raw_data) ** 2).item()
        avg_val_mse = val_total_mse / len(val_loader)
        logger.info(f"Epoch {epoch+1}/{args_input.epochs}, "
                    f"Train Loss: {avg_loss:.4f}, Val MSE: {avg_val_mse:.4f}")

        if avg_val_mse < best_val_mse:
            best_val_mse = avg_val_mse
            torch.save(model.state_dict(), save_path)
            logger.info(f"New best model saved to {save_path}")
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs.")
                break

    logger.info("Starting final evaluation...")
    model.load_state_dict(torch.load(save_path))
    model.eval()

    all_trt_preds, all_trt_trues, all_ctl_trues = [], [], []
    with torch.no_grad():
        for data in tqdm(test_loader, desc="Testing"):
            data = [d.to(device) if torch.is_tensor(d) else d for d in data]
            _, _, deg_output, trt_raw_data, ctl_raw_data, *_ = model(data)
            all_trt_preds.append((deg_output + ctl_raw_data).cpu().numpy())
            all_trt_trues.append(trt_raw_data.cpu().numpy())
            all_ctl_trues.append(ctl_raw_data.cpu().numpy())

    all_trt_preds = np.vstack(all_trt_preds)
    all_trt_trues = np.vstack(all_trt_trues)
    all_ctl_trues = np.vstack(all_ctl_trues)

    metrics = get_metrics_new(all_trt_trues, all_trt_preds, all_ctl_trues)
    y_true_deg = all_trt_trues - all_ctl_trues
    y_pred_deg = all_trt_preds - all_ctl_trues

    metrics['R2'] = r2_score(all_trt_trues.flatten(), all_trt_preds.flatten())
    metrics['R2_deg'] = r2_score(y_true_deg.flatten(), y_pred_deg.flatten())
    metrics['MMD'] = calculate_mmd(all_trt_trues, all_trt_preds)
    w_dists = [wasserstein_distance(all_trt_trues[i], all_trt_preds[i])
               for i in range(min(len(all_trt_trues), 500))]
    metrics['Wasserstein'] = float(np.mean(w_dists))

    logger.info(f"\nXPert Final Test Results on {split_name}:")
    for k, v in metrics.items():
        if isinstance(v, (float, np.floating)):
            logger.info(f"{k}: {v:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, default='time_prognostic')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda:4')
    parser.add_argument('--data_path', type=str, default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--drug_feat_path', type=str, default=str(DEFAULT_DRUG_FEAT_PATH))
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    train_and_test(args.split, args)
