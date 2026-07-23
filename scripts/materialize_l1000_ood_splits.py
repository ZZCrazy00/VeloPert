"""Materialize sidecar L1000 OOD split assignments into an AnnData file.

The OOD split builder writes a compact CSV keyed by ``sample_id``. Existing
training scripts read split labels directly from ``adata.obs``, so this helper
creates a new h5ad with the OOD split columns added while leaving the source
h5ad untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import scanpy as sc


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default=str(PROJECT_ROOT / "data/l1000_mdmt_68830_subset.h5ad"))
    parser.add_argument(
        "--split_csv",
        default=str(PROJECT_ROOT / "result/nmi_extra_experiments/ood_splits/l1000_mdmt_ood_split_assignments.csv"),
    )
    parser.add_argument("--out_path", default=str(PROJECT_ROOT / "data/l1000_mdmt_68830_subset_with_ood_splits.h5ad"))
    args = parser.parse_args()

    data_path = Path(args.data_path)
    split_csv = Path(args.split_csv)
    out_path = Path(args.out_path)
    if data_path.resolve() == out_path.resolve():
        raise SystemExit("Refusing to overwrite the source h5ad. Use a different --out_path.")

    adata = sc.read_h5ad(data_path)
    splits = pd.read_csv(split_csv)
    if "sample_id" not in adata.obs.columns:
        raise SystemExit("Source h5ad is missing obs['sample_id'].")
    if "sample_id" not in splits.columns:
        raise SystemExit("Split CSV is missing sample_id.")

    split_cols = [c for c in splits.columns if c != "sample_id"]
    if not split_cols:
        raise SystemExit("No split columns found in split CSV.")

    split_indexed = splits.set_index("sample_id")
    obs_sample = adata.obs["sample_id"].astype(str)
    missing = sorted(set(obs_sample) - set(split_indexed.index))
    if missing:
        raise SystemExit(f"Split CSV is missing {len(missing)} sample_id values; first missing: {missing[:5]}")

    for col in split_cols:
        labels = obs_sample.map(split_indexed[col]).astype(str)
        bad = sorted(set(labels.unique()) - {"train", "valid", "test"})
        if bad:
            raise SystemExit(f"Unexpected labels in {col}: {bad}")
        adata.obs[col] = labels.to_numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path)
    print(out_path)
    print("Added split columns:", ", ".join(split_cols))


if __name__ == "__main__":
    main()
