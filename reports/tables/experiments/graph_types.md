# Graph structures

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| pearson | 0.494 ± 0.019 | 0.492 ± 0.024 | 0.284 ± 0.018 | -0.008 | [-0.037, 0.022] | 0.609 | -0.0017 | 1.000 |
| mutual_info | 0.494 ± 0.019 | 0.488 ± 0.025 | 0.284 ± 0.018 | -0.008 | [-0.025, 0.010] | 0.413 | -0.0017 | 1.000 |
| full | 0.494 ± 0.024 | 0.490 ± 0.025 | 0.285 ± 0.018 | -0.008 | [-0.026, 0.011] | 0.443 | -0.0009 | 1.000 |
| rolling_corr | 0.481 ± 0.025 | 0.473 ± 0.030 | 0.291 ± 0.027 | -0.020 | [-0.050, 0.010] | 0.176 | +0.0047 | 0.704 |
