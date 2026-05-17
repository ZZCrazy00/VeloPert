# Time extrapolation — time_extrap_clean

Seen times (h): [3.0, 6.0] — held-out (h): [24.0]

## All test samples

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.7070 | 0.8510 | -0.2892 | 0.9290 | 0.3240 | 0.2820 | 0.0052 | 0.1927 |
| NearestSeenTime (static ceiling) | 0.7100 | 0.8505 | -0.2938 | 0.9290 | 0.3200 | 0.2780 | 0.0092 | 0.1867 |
| NoChange (x0) | 0.5500 | 0.8841 | -0.0025 | 0.9440 | nan | nan | 0.0094 | 0.0757 |

## High-signal subset (top 50%, n=1820)

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 1.0030 | 0.7957 | -0.0727 | 0.9000 | 0.3660 | 0.3210 | 0.0048 | 0.2544 |
| NearestSeenTime (static ceiling) | 1.0100 | 0.7943 | -0.0801 | 0.9000 | 0.3560 | 0.3120 | 0.0093 | 0.2483 |
| NoChange (x0) | 0.9400 | 0.8085 | -0.0053 | 0.9050 | nan | nan | 0.0115 | 0.1166 |

VeloPert trajectory consistency (1h–24h grid): smoothness=0.00136, monotone_frac=0.660
