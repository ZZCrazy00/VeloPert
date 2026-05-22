# Time extrapolation — time_extrap_clean_few_50

Seen times (h): [3.0, 6.0, 24.0] — held-out (h): [24.0]

## All test samples

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.2990 | 0.9371 | 0.4522 | 0.9700 | 0.6280 | 0.5760 | 0.0040 | 0.0981 |
| NearestSeenTime (static ceiling) | 0.2990 | 0.9371 | 0.4522 | 0.9700 | 0.6280 | 0.5760 | 0.0040 | 0.0981 |
| NoChange (x0) | 0.5470 | 0.8849 | -0.0025 | 0.9440 | nan | nan | 0.0077 | 0.0764 |

## High-signal subset (top 50%, n=910)

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.4500 | 0.9084 | 0.5178 | 0.9550 | 0.7120 | 0.6710 | 0.0040 | 0.1244 |
| NearestSeenTime (static ceiling) | 0.4500 | 0.9084 | 0.5178 | 0.9550 | 0.7120 | 0.6710 | 0.0040 | 0.1244 |
| NoChange (x0) | 0.9380 | 0.8091 | -0.0052 | 0.9050 | nan | nan | 0.0123 | 0.1114 |

VeloPert trajectory consistency (1h–24h grid): smoothness=0.04143, monotone_frac=0.074
