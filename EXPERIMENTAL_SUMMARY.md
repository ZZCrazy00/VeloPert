# VeloPert Experimental Results Summary

This file consolidates the current VeloPert experiment outputs. Detailed
per-fold and per-setting metrics are stored under `result/`.

## Generated Result Files

- `result/EXPERIMENT_ANALYSIS.md`: detailed consolidated analysis.
- `result/standard_5fold.csv`: standard MDMT/SDST 5-fold results.
- `result/extrapolation.csv`: dose/time extrapolation results.
- `result/all_experiments_long.csv`: tidy long-form metrics table.
- `result/consolidated_results.csv`: compact XPert vs VeloPert comparison.
- `result/comparison_charts.png`: comparison chart for extrapolation settings.

## Standard 5-fold Benchmarks

Metric: `R2_deg`.

| Benchmark | Model | Result |
|---|---|---:|
| MDMT | VeloPert | 0.5025 +/- 0.0035 |
| MDMT | XPert | 0.4802 |
| MDMT | TranSiGen | 0.2914 |
| SDST | VeloPert | 0.4615 +/- 0.0021 |
| SDST | XPert | 0.4496 +/- 0.0043 |
| SDST | TranSiGen | 0.2858 +/- 0.0608 |

Note: MDMT XPert/TranSiGen are aggregate values from `result.xlsx`; VeloPert
MDMT is per-fold recomputed from saved checkpoints.

## Dose Generalization

Held-out high-dose prediction. Metric: `R2_deg`.

| Setting | VeloPert | XPert | Gap |
|---|---:|---:|---:|
| zero-shot | 0.3058 | 0.2465 | +0.0593 |
| few-10% | 0.3950 | 0.2352 | +0.1598 |
| few-20% | 0.4328 | 0.2449 | +0.1879 |
| few-30% | 0.4493 | 0.2654 | +0.1839 |
| few-40% | 0.4628 | 0.2638 | +0.1990 |
| few-50% | 0.4787 | 0.2847 | +0.1940 |

## Time Generalization

Held-out 24h prediction. Metric: `R2_deg`.

| Setting | VeloPert | XPert | Gap |
|---|---:|---:|---:|
| zero-shot | 0.0528 | 0.0528 | +0.0000 |
| few-10% | 0.1082 | 0.0721 | +0.0361 |
| few-20% | 0.2752 | 0.0937 | +0.1815 |
| few-30% | 0.3621 | 0.1208 | +0.2413 |
| few-40% | 0.4216 | 0.1335 | +0.2881 |
| few-50% | 0.4522 | 0.1587 | +0.2935 |

## Interpretation

VeloPert is strongest in continuous dose/time generalization. It improves over
XPert on every few-shot dose/time setting, and reaches near standard-split
quality in the 50% time-anchor setting. The main remaining reporting gap is
paired per-fold XPert MDMT results; the current MDMT XPert number is aggregate
only.
