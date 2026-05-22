# Time extrapolation — time_extrap_clean_few_30

Seen times (h): [3.0, 6.0, 24.0] — held-out (h): [24.0]

## All test samples

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.3470 | 0.9271 | 0.3621 | 0.9650 | 0.5880 | 0.5360 | 0.0040 | 0.1204 |
| NearestSeenTime (static ceiling) | 0.3470 | 0.9271 | 0.3621 | 0.9650 | 0.5880 | 0.5360 | 0.0040 | 0.1204 |
| NoChange (x0) | 0.5450 | 0.8854 | -0.0025 | 0.9440 | nan | nan | 0.0097 | 0.0825 |

## High-signal subset (top 50%, n=1274)

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.5090 | 0.8965 | 0.4514 | 0.9500 | 0.6770 | 0.6330 | 0.0040 | 0.1434 |
| NearestSeenTime (static ceiling) | 0.5090 | 0.8965 | 0.4514 | 0.9500 | 0.6770 | 0.6330 | 0.0040 | 0.1434 |
| NoChange (x0) | 0.9330 | 0.8104 | -0.0053 | 0.9060 | nan | nan | 0.0124 | 0.1101 |

VeloPert trajectory consistency (1h–24h grid): smoothness=0.0309, monotone_frac=0.107
