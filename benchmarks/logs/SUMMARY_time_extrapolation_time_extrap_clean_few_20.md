# Time extrapolation — time_extrap_clean_few_20

Seen times (h): [3.0, 6.0, 24.0] — held-out (h): [24.0]

## All test samples

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.3930 | 0.9172 | 0.2752 | 0.9610 | 0.5570 | 0.5050 | 0.0040 | 0.1447 |
| NearestSeenTime (static ceiling) | 0.3930 | 0.9172 | 0.2752 | 0.9610 | 0.5570 | 0.5050 | 0.0040 | 0.1447 |
| NoChange (x0) | 0.5440 | 0.8855 | -0.0025 | 0.9440 | nan | nan | 0.0082 | 0.0791 |

## High-signal subset (top 50%, n=1456)

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.5650 | 0.8849 | 0.3890 | 0.9440 | 0.6480 | 0.6030 | 0.0040 | 0.1671 |
| NearestSeenTime (static ceiling) | 0.5650 | 0.8849 | 0.3890 | 0.9440 | 0.6480 | 0.6030 | 0.0040 | 0.1671 |
| NoChange (x0) | 0.9300 | 0.8106 | -0.0053 | 0.9060 | nan | nan | 0.0139 | 0.1118 |

VeloPert trajectory consistency (1h–24h grid): smoothness=0.02843, monotone_frac=0.101
