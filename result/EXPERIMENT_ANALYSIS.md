# VeloPert Experiment Analysis (Consolidated)

Sources: `result/result.xlsx`, `benchmarks/logs/SUMMARY_*.md`, optional `logs/xpert_mdmt/*.log`, `result/extrapolation.csv`, and `result/consolidated_results.csv`.

Metric of interest: **R²_deg** (degree-space R²); predict-control baseline ≈ 0.

## 1. L1000 SDST — 5-fold cold-cell

| Split | TranSiGen R²_deg | XPert R²_deg | VeloPert R²_deg |
|---|---|---|---|
| split_1 | 0.2850 | 0.4510 | 0.4619 |
| split_2 | 0.2930 | 0.4480 | 0.4605 |
| split_3 | 0.3090 | 0.4430 | 0.4594 |
| split_4 | 0.1880 | 0.4540 | 0.4649 |
| split_5 | 0.3540 | 0.4520 | 0.4606 |
| **mean ± std** | 0.2858 ± 0.0608 | 0.4496 ± 0.0043 | 0.4615 ± 0.0021 |

## 2. L1000 MDMT — 5-fold cold-cell

VeloPert: per-fold from clean recompute. TranSiGen / XPert: only aggregate available in `result.xlsx` (no per-fold). Per-fold XPert MDMT is the one outstanding gap.

| Split | VeloPert R²_deg | VeloPert Pearson_deg | VeloPert Wasserstein |
|---|---|---|---|
| split_1 | 0.5021 | 0.6894 | 0.0612 |
| split_2 | 0.5010 | 0.6862 | 0.0631 |
| split_3 | 0.5069 | 0.6912 | 0.0597 |
| split_4 | 0.5047 | 0.6916 | 0.0662 |
| split_5 | 0.4979 | 0.6907 | 0.0637 |
| **mean ± std** | 0.5025 ± 0.0035 | 0.6898 | 0.0628 |

**Aggregate (single-number) from `result.xlsx::mdmt`**:

| Model | R²_deg | Pearson | MMD | Wasserstein |
|---|---|---|---|---|
| TranSiGen | 0.2914 | 0.6354 | 0.0270 | 0.1712 |
| XPert | 0.4802 | 0.6884 | 0.0082 | 0.1222 |

## 3. Dose extrapolation (held-out high doses)

| Regime | VeloPert R²_deg | XPert R²_deg | Gap (V−X) | VeloPert Pearson_deg | XPert Pearson_deg |
|---|---|---|---|---|---|
| zero-shot | 0.3058 | 0.2465 | +0.0593 | 0.5590 | 0.4010 |
| few-10% | 0.3950 | 0.2352 | +0.1598 | 0.6060 | 0.3870 |
| few-20% | 0.4328 | 0.2449 | +0.1879 | 0.6280 | 0.3910 |
| few-30% | 0.4493 | 0.2654 | +0.1839 | 0.6390 | 0.4090 |
| few-40% | 0.4628 | 0.2638 | +0.1990 | 0.6490 | 0.4070 |
| few-50% | 0.4787 | 0.2847 | +0.1940 | 0.6570 | 0.4270 |

## 4. Time extrapolation (held-out 24h)

| Regime | VeloPert R²_deg | XPert R²_deg | Gap (V−X) | VeloPert Pearson_deg | XPert Pearson_deg |
|---|---|---|---|---|---|
| zero-shot | 0.0528 | 0.0528 | +0.0000 | 0.2160 | 0.2160 |
| few-10% | 0.1082 | 0.0721 | +0.0361 | 0.5060 | 0.2430 |
| few-20% | 0.2752 | 0.0937 | +0.1815 | 0.5570 | 0.2550 |
| few-30% | 0.3621 | 0.1208 | +0.2413 | 0.5880 | 0.2740 |
| few-40% | 0.4216 | 0.1335 | +0.2881 | 0.6130 | 0.2790 |
| few-50% | 0.4522 | 0.1587 | +0.2935 | 0.6280 | 0.2860 |

## 5. Outstanding gap

- **XPert MDMT 5-fold per-fold**: only aggregate available in `result.xlsx`. To enable paired statistics vs VeloPert MDMT, run `python run_xpert_mdmt.py --split split_{1..5}` and re-run this script.
