# VeloPert — Results

Continuous time/dose generalization vs the static SOTA **XPert**.
Identical splits and data for both models (`velopert_utils.data_utils`).
Metric: **R²_deg** (degree-space R²; predict-control baseline ≈ 0).

## Dose generalization (`dose_extrap`: held-out high doses)

| setting | VeloPert | XPert |
|---|---|---|
| zero-shot | **0.306** | 0.246 |
| few-shot 20% | **0.433** | — |

VeloPert beats the static SOTA on dose extrapolation **even zero-shot**
(also better Pearson_deg 0.559 vs 0.401 and MMD 0.0049 vs 0.0080), and
improves further with few-shot anchoring.

## Few-shot continuous-time generalization (held-out 24h)

`pct` = fraction of target-horizon (24h) labels seen in training.

| pct | VeloPert | XPert | gap (V−X) |
|---|---|---|---|
| 10% | **0.096** | 0.072 | +0.02 |
| 20% | **0.275** | 0.094 | +0.18 |
| 30% | **0.362** | 0.121 | +0.24 |
| 40% | **0.422** | 0.134 | +0.29 |
| 50% | **0.452** | 0.159 | +0.29 |

With ≥10% target-horizon anchors VeloPert's continuous-time Neural ODE is
dramatically more data-efficient than the time-agnostic XPert: as anchor
data grows VeloPert improves steeply (0.10→0.45) while XPert stays flat
(0.07→0.16), widening the gap to +0.29. At 50% VeloPert (0.452) approaches
standard random-split quality (~0.50).

Figure: `benchmarks/figures/fig_results_bar.png`
