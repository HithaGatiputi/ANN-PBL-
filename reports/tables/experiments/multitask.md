# Multi-task training

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| direction_vol_absret | 0.492 ± 0.036 | 0.469 ± 0.026 | 0.291 ± 0.029 | -0.009 | [-0.033, 0.013] | 0.421 | +0.0049 | 0.421 |
