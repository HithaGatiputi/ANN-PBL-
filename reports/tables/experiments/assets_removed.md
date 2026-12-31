# Leave-one-asset-out

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| without_USD | 0.499 ± 0.032 | 0.479 ± 0.027 | 0.286 ± 0.031 | -0.002 | [-0.031, 0.024] | 0.894 | -0.0004 | 0.894 |
| without_Bonds | 0.516 ± 0.018 | 0.506 ± 0.026 | 0.262 ± 0.007 | +0.014 | [-0.015, 0.045] | 0.350 | -0.0236 | 0.813 |
| without_Equities | 0.523 ± 0.019 | 0.499 ± 0.015 | 0.271 ± 0.014 | +0.021 | [-0.016, 0.057] | 0.271 | -0.0150 | 0.813 |
| without_Oil | 0.524 ± 0.012 | 0.503 ± 0.029 | 0.263 ± 0.020 | +0.022 | [-0.007, 0.051] | 0.151 | -0.0233 | 0.604 |
