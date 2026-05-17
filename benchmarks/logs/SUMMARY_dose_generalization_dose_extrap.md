# Dose generalization — dose_extrap

#seen doses: 49 — #held-out doses: 41

| Method | MSE | R2 | R2_deg | Pearson | Pearson_deg | Spearman_deg | MMD | Wasserstein |
|---|---|---|---|---|---|---|---|---|
| VeloPert @ true-dose (ours) | 0.3040 | 0.9385 | 0.3058 | 0.9700 | 0.5590 | 0.4960 | 0.0049 | 0.0988 |
| NearestSeenDose (static ceiling) | 0.3010 | 0.9391 | 0.3125 | 0.9710 | 0.5600 | 0.4960 | 0.0049 | 0.0968 |
| NoChange (x0) | 0.4380 | 0.9114 | -0.0004 | 0.9570 | nan | nan | 0.0136 | 0.0666 |

VeloPert dose-response consistency: smoothness=0.01742, monotone_frac=0.082
