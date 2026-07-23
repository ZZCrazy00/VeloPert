"""Shared evaluation helpers for VeloPert."""
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr, wasserstein_distance
from sklearn.metrics import r2_score


def calculate_mmd_gpu(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> float:
    """RBF-kernel MMD computed on GPU, capped at 500 samples per side for speed."""
    n = min(x.shape[0], 500)
    x, y = x[:n], y[:n]
    xx = torch.matmul(x, x.t())
    yy = torch.matmul(y, y.t())
    xy = torch.matmul(x, y.t())
    rx = xx.diag().unsqueeze(0).expand_as(xx)
    ry = yy.diag().unsqueeze(0).expand_as(yy)
    dxx = rx.t() + rx - 2.0 * xx
    dyy = ry.t() + ry - 2.0 * yy
    dxy = rx.t() + ry - 2.0 * xy
    XX = torch.exp(-0.5 * dxx / sigma).mean()
    YY = torch.exp(-0.5 * dyy / sigma).mean()
    XY = torch.exp(-0.5 * dxy / sigma).mean()
    return (XX + YY - 2.0 * XY).item()


def _mean_sample_corr(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    values = []
    corr_fn = pearsonr if kind == "pearson" else spearmanr
    for true_row, pred_row in zip(y_true, y_pred):
        if np.std(true_row) == 0 or np.std(pred_row) == 0:
            continue
        result = corr_fn(true_row, pred_row)
        corr = result.statistic if hasattr(result, "statistic") else result[0]
        if np.isfinite(corr):
            values.append(float(corr))
    return float(np.mean(values)) if values else float("nan")


def compute_metrics_gpu(all_trues: torch.Tensor,
                        all_preds: torch.Tensor,
                        all_x0s: torch.Tensor,
                        device=None) -> dict:
    """Compute the metric panel used by training and evaluation."""
    y_true_np = all_trues.cpu().numpy()
    y_pred_np = all_preds.cpu().numpy()
    x0_np = all_x0s.cpu().numpy()
    y_true_deg = y_true_np - x0_np
    y_pred_deg = y_pred_np - x0_np

    mse = float(np.mean((y_true_np - y_pred_np) ** 2))
    metrics = {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "Pearson": _mean_sample_corr(y_true_np, y_pred_np, "pearson"),
        "Pearson_deg": _mean_sample_corr(y_true_deg, y_pred_deg, "pearson"),
        "Spearman": _mean_sample_corr(y_true_np, y_pred_np, "spearman"),
        "Spearman_deg": _mean_sample_corr(y_true_deg, y_pred_deg, "spearman"),
        "R2": float(r2_score(y_true_np.flatten(), y_pred_np.flatten())),
        "R2_deg": float(r2_score(y_true_deg.flatten(), y_pred_deg.flatten())),
    }
    metrics['MMD'] = calculate_mmd_gpu(all_trues, all_preds)
    w_dists = [wasserstein_distance(y_true_np[i], y_pred_np[i])
               for i in range(min(len(y_true_np), 500))]
    metrics['Wasserstein'] = float(np.mean(w_dists))
    return metrics


def evaluate_model(model, loader, device) -> dict:
    """Run model on a dataloader and return the full metric panel."""
    model.eval()
    all_preds, all_trues, all_x0s = [], [], []
    with torch.no_grad():
        for batch in loader:
            x0 = batch['x0'].to(device)
            x_pred, _, _ = model(
                x0,
                batch['drug_feat'].to(device),
                batch['dose'].to(device),
                batch['time'].to(device),
            )
            all_preds.append(x_pred)
            all_trues.append(batch['x_target'].to(device))
            all_x0s.append(x0)

    all_preds = torch.cat(all_preds, dim=0)
    all_trues = torch.cat(all_trues, dim=0)
    all_x0s = torch.cat(all_x0s, dim=0)
    return compute_metrics_gpu(all_trues, all_preds, all_x0s, device)


def trajectory_consistency(traj: np.ndarray) -> dict:
    """Quantify how well-behaved a predicted trajectory is over time.

    traj: array [T, n_genes] of predicted expression at strictly increasing
    time points for ONE (drug, dose, cell) trajectory.

    Returns:
      - smoothness:  mean |second difference| over time (lower = smoother;
                     a high-frequency oscillating predictor blows this up).
      - monotone_frac: fraction of genes whose trajectory is monotone
                     (non-decreasing or non-increasing) — a soft proxy for
                     biologically plausible saturating dynamics.
    """
    traj = np.asarray(traj, dtype=float)
    if traj.shape[0] < 2:
        return {"smoothness": float("nan"), "monotone_frac": float("nan")}
    d1 = np.diff(traj, axis=0)
    monotone = (d1 >= 0).all(axis=0) | (d1 <= 0).all(axis=0)
    if traj.shape[0] < 3:
        return {"smoothness": float("nan"), "monotone_frac": float(np.mean(monotone))}
    second = np.diff(traj, n=2, axis=0)
    return {
        "smoothness": float(np.mean(np.abs(second))),
        "monotone_frac": float(np.mean(monotone)),
    }


def aggregate_trajectory_consistency(trajs) -> dict:
    """Mean trajectory_consistency over an iterable of [T, n_genes] arrays."""
    rows = [trajectory_consistency(t) for t in trajs]
    rows = [r for r in rows if not np.isnan(r["smoothness"])]
    if not rows:
        return {"smoothness": float("nan"), "monotone_frac": float("nan")}
    return {
        "smoothness": float(np.mean([r["smoothness"] for r in rows])),
        "monotone_frac": float(np.mean([r["monotone_frac"] for r in rows])),
    }


def format_metrics(metrics: dict) -> str:
    """Pretty multi-line string for printing/logging."""
    lines = []
    for k, v in metrics.items():
        if isinstance(v, (float, np.floating)):
            lines.append(f"{k}: {v:.4f}")
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines)
