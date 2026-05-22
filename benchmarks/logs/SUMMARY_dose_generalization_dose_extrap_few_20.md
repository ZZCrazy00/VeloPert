# Dose generalization — dose_extrap_few_20

#seen doses: 70 — #held-out doses: 40

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-dose (ours) | 0.2490 | 0.9497 | 0.4328 | 0.9750 | 0.6280 | 0.5650 | 0.0041 | 0.0832 |
| NearestSeenDose (static ceiling) | 0.2490 | 0.9497 | 0.4328 | 0.9750 | 0.6280 | 0.5650 | 0.0041 | 0.0832 |
| NoChange (x0) | 0.4390 | 0.9113 | -0.0004 | 0.9570 | nan | nan | 0.0133 | 0.0689 |

VeloPert dose-response consistency: smoothness=0.02887, monotone_frac=0.062
