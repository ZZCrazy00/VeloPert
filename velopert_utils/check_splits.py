"""Quick sanity-check: print sizes of each data split."""
import argparse
import os
import sys

import scanpy as sc

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from velopert_utils.data_utils import get_data_splits
from velopert_utils.paths import DEFAULT_DATA_PATH


def main(data_path: str = str(DEFAULT_DATA_PATH)) -> None:
    print(f"Loading data from {data_path}...")
    adata = sc.read_h5ad(data_path)

    for split_name in ['time_prognostic', 'time_diagnostic']:
        print(f"\n--- Analyzing Split: {split_name} ---")
        train, val, test = get_data_splits(adata.copy(), split_name)

        total = len(train) + len(val) + len(test)
        print(f"Total cells in split: {total}")
        print(f"Train: {len(train)} ({len(train)/total*100:.2f}%)")
        print(f"Val:   {len(val)} ({len(val)/total*100:.2f}%)")
        print(f"Test:  {len(test)} ({len(test)/total*100:.2f}%)")
        print(f"Unique drug-dose trajectories in original: "
              f"{adata.obs.groupby(['pert_id', 'pert_dose']).ngroups}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", nargs="?", default=str(DEFAULT_DATA_PATH))
    main(parser.parse_args().data_path)
