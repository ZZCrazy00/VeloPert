# Time extrapolation — time_extrap_clean_few_40

Seen times (h): [3.0, 6.0, 24.0] — held-out (h): [24.0]

## All test samples

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.3100 | 0.9347 | 0.4216 | 0.9690 | 0.6130 | 0.5590 | 0.0040 | 0.1083 |
| NearestSeenTime (static ceiling) | 0.3100 | 0.9347 | 0.4216 | 0.9690 | 0.6130 | 0.5590 | 0.0040 | 0.1083 |
| NoChange (x0) | 0.5370 | 0.8869 | -0.0024 | 0.9450 | nan | nan | 0.0086 | 0.0790 |

## High-signal subset (top 50%, n=1092)

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.4640 | 0.9055 | 0.4921 | 0.9540 | 0.6970 | 0.6530 | 0.0040 | 0.1316 |
| NearestSeenTime (static ceiling) | 0.4640 | 0.9055 | 0.4921 | 0.9540 | 0.6970 | 0.6530 | 0.0040 | 0.1316 |
| NoChange (x0) | 0.9190 | 0.8130 | -0.0051 | 0.9070 | nan | nan | 0.0129 | 0.1084 |

VeloPert trajectory consistency (1h–24h grid): smoothness=0.04029, monotone_frac=0.076
