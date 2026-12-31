# Asset universe, added one at a time

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| Gold | 0.537 ± 0.014 | 0.513 ± 0.035 | 0.250 ± 0.001 | +0.035 | [-0.021, 0.090] | 0.234 | -0.0361 | 0.453 |
| Gold+USD | 0.534 ± 0.016 | 0.503 ± 0.027 | 0.253 ± 0.004 | +0.032 | [-0.018, 0.080] | 0.188 | -0.0334 | 0.453 |
| Gold+USD+Bonds | 0.548 ± 0.018 | 0.515 ± 0.030 | 0.267 ± 0.014 | +0.046 | [-0.002, 0.095] | 0.063 | -0.0194 | 0.252 |
| Gold+USD+Bonds+Equities | 0.524 ± 0.012 | 0.503 ± 0.029 | 0.263 ± 0.020 | +0.022 | [-0.007, 0.051] | 0.151 | -0.0233 | 0.453 |
