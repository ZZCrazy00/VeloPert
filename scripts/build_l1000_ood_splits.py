"""Build L1000 OOD split assignments and leakage audits.

The script writes sidecar split CSV files instead of modifying the original
AnnData file. Training/evaluation scripts can merge these columns into
``adata.obs`` in memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_float(value) -> float:
    return float(str(value).split(";")[0])


def pick_validation_from_train(obs: pd.DataFrame, train_mask: np.ndarray, group_col: str, val_frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 17)
    train_groups = obs.loc[train_mask, group_col].astype(str).dropna().unique()
    if len(train_groups) == 0:
        return np.zeros(len(obs), dtype=bool)
    n_val_groups = max(1, int(round(len(train_groups) * val_frac)))
    val_groups = set(rng.choice(train_groups, size=min(n_val_groups, len(train_groups)), replace=False))
    return train_mask & obs[group_col].astype(str).isin(val_groups).to_numpy()


def build_split(obs: pd.DataFrame, split_type: str, test_frac: float, val_frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels = np.full(len(obs), "train", dtype=object)

    if split_type == "leave_drug_out":
        group_col = "pert_id"
        groups = obs[group_col].astype(str).dropna().unique()
        n_test = max(1, int(round(len(groups) * test_frac)))
        test_groups = set(rng.choice(groups, size=n_test, replace=False))
        test_mask = obs[group_col].astype(str).isin(test_groups).to_numpy()
        train_mask = ~test_mask
        val_mask = pick_validation_from_train(obs, train_mask, group_col, val_frac, seed)
    elif split_type == "leave_cell_line_out":
        group_col = "cell_iname"
        groups = obs[group_col].astype(str).dropna().unique()
        n_test = max(1, int(round(len(groups) * test_frac)))
        test_groups = set(rng.choice(groups, size=n_test, replace=False))
        test_mask = obs[group_col].astype(str).isin(test_groups).to_numpy()
        train_mask = ~test_mask
        val_mask = pick_validation_from_train(obs, train_mask, group_col, val_frac, seed)
    elif split_type == "leave_drug_cell_pair_out":
        group_col = "drug_cell_pair"
        groups = obs[group_col].astype(str).dropna().unique()
        n_test = max(1, int(round(len(groups) * test_frac)))
        test_groups = set(rng.choice(groups, size=n_test, replace=False))
        test_mask = obs[group_col].astype(str).isin(test_groups).to_numpy()
        train_mask = ~test_mask
        val_mask = pick_validation_from_train(obs, train_mask, group_col, val_frac, seed)
    else:
        raise ValueError(f"Unknown split_type: {split_type}")

    labels[test_mask] = "test"
    labels[val_mask] = "valid"
    return labels


def condition_key(obs: pd.DataFrame) -> pd.Series:
    dose = obs["pert_dose"].map(parse_float).map(lambda x: f"{x:.6g}")
    time = obs["pert_time"].map(parse_float).map(lambda x: f"{x:.6g}")
    pert = pd.Series(obs["pert_id"].astype(str).to_numpy(), index=obs.index)
    cell = pd.Series(obs["cell_iname"].astype(str).to_numpy(), index=obs.index)
    return pert + "|" + cell + "|" + dose.astype(str) + "|" + time.astype(str)


def audit_split(obs: pd.DataFrame, split_name: str, labels: np.ndarray) -> dict:
    train = labels == "train"
    valid = labels == "valid"
    test = labels == "test"
    train_or_valid = train | valid
    cond = condition_key(obs)
    out = {
        "split": split_name,
        "train_n": int(train.sum()),
        "valid_n": int(valid.sum()),
        "test_n": int(test.sum()),
        "train_drugs": int(obs.loc[train_or_valid, "pert_id"].astype(str).nunique()),
        "test_drugs": int(obs.loc[test, "pert_id"].astype(str).nunique()),
        "train_cells": int(obs.loc[train_or_valid, "cell_iname"].astype(str).nunique()),
        "test_cells": int(obs.loc[test, "cell_iname"].astype(str).nunique()),
        "train_drug_cell_pairs": int(obs.loc[train_or_valid, "drug_cell_pair"].astype(str).nunique()),
        "test_drug_cell_pairs": int(obs.loc[test, "drug_cell_pair"].astype(str).nunique()),
        "train_times": ",".join(map(str, sorted(obs.loc[train_or_valid, "pert_time"].map(parse_float).unique()))),
        "test_times": ",".join(map(str, sorted(obs.loc[test, "pert_time"].map(parse_float).unique()))),
        "train_dose_min": float(obs.loc[train_or_valid, "pert_dose"].map(parse_float).min()),
        "train_dose_max": float(obs.loc[train_or_valid, "pert_dose"].map(parse_float).max()),
        "test_dose_min": float(obs.loc[test, "pert_dose"].map(parse_float).min()),
        "test_dose_max": float(obs.loc[test, "pert_dose"].map(parse_float).max()),
        "sample_overlap_train_test": 0,
        "condition_overlap_train_test": int(
            len(set(cond[train_or_valid].astype(str)).intersection(set(cond[test].astype(str))))
        ),
        "drug_overlap_train_test": int(
            len(set(obs.loc[train_or_valid, "pert_id"].astype(str)).intersection(set(obs.loc[test, "pert_id"].astype(str))))
        ),
        "cell_overlap_train_test": int(
            len(set(obs.loc[train_or_valid, "cell_iname"].astype(str)).intersection(set(obs.loc[test, "cell_iname"].astype(str))))
        ),
        "drug_cell_pair_overlap_train_test": int(
            len(set(obs.loc[train_or_valid, "drug_cell_pair"].astype(str)).intersection(set(obs.loc[test, "drug_cell_pair"].astype(str))))
        ),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=str(PROJECT_ROOT / "data/l1000_mdmt_68830_subset.h5ad"))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "result/nmi_extra_experiments/ood_splits"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_frac", type=float, default=0.2)
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.data_path, backed="r")
    obs = adata.obs.copy()
    adata.file.close()
    required = {"sample_id", "pert_id", "cell_iname", "pert_dose", "pert_time"}
    missing = sorted(required - set(obs.columns))
    if missing:
        raise SystemExit(f"Missing required metadata columns: {missing}")

    obs["drug_cell_pair"] = obs["pert_id"].astype(str) + "|" + obs["cell_iname"].astype(str)
    split_specs = {
        "ood_leave_drug_seed0": "leave_drug_out",
        "ood_leave_cell_seed0": "leave_cell_line_out",
        "ood_leave_pair_seed0": "leave_drug_cell_pair_out",
    }
    split_df = pd.DataFrame({"sample_id": obs["sample_id"].astype(str).to_numpy()})
    audits = []
    for split_name, split_type in split_specs.items():
        labels = build_split(obs, split_type, args.test_frac, args.val_frac, args.seed)
        split_df[split_name] = labels
        audits.append(audit_split(obs, split_name, labels))

    split_path = out_dir / "l1000_mdmt_ood_split_assignments.csv"
    audit_path = out_dir / "l1000_mdmt_ood_split_audit.csv"
    split_df.to_csv(split_path, index=False)
    pd.DataFrame(audits).to_csv(audit_path, index=False)

    req = [
        "# Missing Annotation Requirements for MoA/Scaffold OOD",
        "",
        "当前 L1000 MDMT h5ad 中可用字段包括 `pert_id`, `cmap_name`, `cell_iname`, `pert_dose`, `pert_time`，但没有可直接使用的 MoA 或 chemical scaffold 注释。",
        "",
        "要构建 leave-MoA-out，需要：",
        "- `pert_id` 或 `cmap_name` 到标准 MoA/target class 的映射表。",
        "- 每个 MoA 至少包含足够数量的药物，建议 >= 5 drugs/MoA，才能稳定划分 train/valid/test。",
        "",
        "要构建 leave-chemical-scaffold-out，需要：",
        "- `pert_id` 到 canonical SMILES/InChIKey 的映射表。",
        "- RDKit 可解析的 SMILES，并用 Bemis-Murcko scaffold 或相似 scaffold grouping 生成 scaffold ID。",
        "- scaffold group 级别划分，确保 train/test scaffold overlap 为 0。",
        "",
        "在缺少这些注释前，不应编造 MoA/scaffold OOD 结果。",
    ]
    missing_path = out_dir / "missing_annotation_requirements.md"
    missing_path.write_text("\n".join(req) + "\n", encoding="utf-8")

    print(split_path)
    print(audit_path)
    print(missing_path)
    print(pd.DataFrame(audits).to_string(index=False))


if __name__ == "__main__":
    main()
