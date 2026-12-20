"""Evaluate a held-out split or predict every input row in order."""
import sys
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from velopert_models import MODEL_REGISTRY
from velopert_utils.data_utils import L1000Dataset, load_l1000_mdmt
from velopert_utils.metrics import evaluate_model
from velopert_utils.paths import inference_checkpoint


def load_model(args, gene_num, device):
    path = inference_checkpoint(args.split, args.tag, args.model_path)
    print(f"Loading {args.model} weights from {path}")
    model = MODEL_REGISTRY[args.model](
        gene_num, latent_dim=args.latent_dim, drug_feat_dim=1024,
        drug_dim=args.drug_dim, use_ode=args.use_ode, dec_time=args.dec_time,
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _, _, loader, gene_num = load_l1000_mdmt(
        args.data_path, args.drug_feat_path, split_name=args.split, batch_size=args.batch_size
    )
    model = load_model(args, gene_num, device)
    metrics = evaluate_model(model, loader, device)
    print(f"Results for {args.split}:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    return metrics


@torch.no_grad()
def predict(args):
    output = Path(args.output_path).expanduser()
    if output.suffix not in {".npy", ".h5ad"}:
        raise ValueError("--output_path must end in .npy or .h5ad")
    if output.resolve() in {Path(args.data_path).resolve(), Path(args.drug_feat_path).resolve()}:
        raise ValueError("Prediction output must differ from the input files")

    adata = sc.read_h5ad(args.data_path)
    if not adata.n_obs:
        raise ValueError("Prediction input is empty")
    features = np.load(args.drug_feat_path, allow_pickle=True).item()
    dataset = L1000Dataset(adata, features, include_target=False)
    if set(dataset.pert_indices).difference(features):
        raise ValueError("Missing drug features for one or more pert_idx values")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args, adata.n_vars, device)
    predictions = np.empty(adata.shape, dtype=np.float32)
    start = 0
    for batch in DataLoader(dataset, batch_size=args.batch_size, shuffle=False):
        pred, _, _ = model(*(batch[k].to(device) for k in ("x0", "drug_feat", "dose", "time")))
        predictions[start:start + len(pred)] = pred.cpu().numpy()
        start += len(pred)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".npy":
        np.save(output, predictions)
    else:
        sc.AnnData(X=predictions, obs=adata.obs.copy(), var=adata.var.copy()).write_h5ad(output)
    print(f"Saved predictions {predictions.shape} to {output}")


if __name__ == "__main__":
    from main import build_parser

    evaluate(build_parser().parse_args())
