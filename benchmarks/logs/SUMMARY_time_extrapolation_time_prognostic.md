# Time extrapolation — time_prognostic

Seen times (h): [3.0, 6.0] — held-out (h): [6.0, 24.0]

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-t (ours) | 0.5600 | 0.8828 | -0.3870 | 0.9450 | 0.3640 | 0.3020 | 0.0075 | 0.1737 |
| NearestSeenTime (static ceiling) | 0.5530 | 0.8842 | -0.3708 | 0.9460 | 0.3620 | 0.2990 | 0.0189 | 0.1835 |
| NoChange (x0) | 0.4040 | 0.9154 | -0.0005 | 0.9590 | nan | nan | 0.0211 | 0.0574 |

VeloPert trajectory consistency (1h–24h grid): smoothness=0.001365, monotone_frac=0.694
