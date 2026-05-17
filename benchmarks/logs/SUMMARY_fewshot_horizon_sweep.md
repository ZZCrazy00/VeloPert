# Few-shot temporal-horizon sweep (clean 3-timepoint split, leave-24h-out)

Fraction of 24h samples leaked into training vs test performance.
All else identical (clean architecture, lr 1e-4, 150 ep, patience 20).

| % 24h in train | best Val MSE | R2 | R2_deg |
|---|---|---|---|
| 0% (pure zero-shot extrap) | 0.717 | 0.851 | -0.289 |
| 5%  | 0.611 | 0.874 | -0.094 |
| 10% | 0.495 | 0.897 | +0.096 |
| 20% | 0.395 | 0.917 | +0.275 |

Reference: A2 dose R2_deg=0.31; standard random split R2_deg~0.50.

Conclusion: not a model-capacity limitation. Pure zero-shot extrapolation
to an unseen horizon fails (R2_deg < 0, worse than predict-control), but the
model is highly data-efficient: ~7-8% target-time labels (R2_deg crosses 0)
turn it into a positive predictor; at 20% it approaches in-distribution
quality. Reframe as FEW-SHOT continuous-time generalization, not zero-shot.
