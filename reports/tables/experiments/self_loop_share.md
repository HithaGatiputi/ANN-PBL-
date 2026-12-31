# Self-loop share

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| self_loop_0.25 | 0.522 ± 0.026 | 0.505 ± 0.024 | 0.269 ± 0.017 | +0.020 | [-0.007, 0.047] | 0.156 | -0.0169 | 0.312 |
| self_loop_0.75 | 0.490 ± 0.015 | 0.487 ± 0.013 | 0.280 ± 0.025 | -0.012 | [-0.030, 0.009] | 0.221 | -0.0061 | 0.312 |
