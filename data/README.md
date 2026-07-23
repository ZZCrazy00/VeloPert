# Data

Large datasets are not committed to this repository.

Expected local files:

- `l1000_mdmt_68830_subset.h5ad`
- `l1000_mdmt_68830_subset_with_ood_splits.h5ad`
- `all_drugs_idx2morgan.npy`
- `l1000_mdmt_268022_pretrain.h5ad` for optional pretraining

The default paths are defined in `velopert_utils/paths.py` and can be
overridden with CLI arguments or the `VELOP_DATA_PATH` and
`VELOP_DRUG_FEAT_PATH` environment variables.
