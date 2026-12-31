# Macro timing rule

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| macro_original_rule | 0.502 ± 0.016 | 0.494 ± 0.018 | 0.285 ± 0.025 | +0.000 | [-0.010, 0.011] | 0.984 | -0.0013 | 0.984 |
