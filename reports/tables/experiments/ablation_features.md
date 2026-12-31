# Single reaction-feature ablation

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| without_latency | 0.503 ± 0.019 | 0.492 ± 0.014 | 0.286 ± 0.028 | +0.001 | [-0.001, 0.002] | 0.353 | -0.0005 | 1.000 |
| without_direction | 0.502 ± 0.019 | 0.487 ± 0.017 | 0.287 ± 0.029 | +0.001 | [-0.003, 0.004] | 0.716 | +0.0012 | 1.000 |
| without_magnitude | 0.514 ± 0.023 | 0.505 ± 0.018 | 0.283 ± 0.027 | +0.012 | [0.004, 0.021] | 0.002 | -0.0034 | 0.014 |
| without_volatility_change | 0.504 ± 0.020 | 0.490 ± 0.011 | 0.285 ± 0.027 | +0.002 | [-0.003, 0.008] | 0.402 | -0.0015 | 1.000 |
| without_time_to_peak | 0.505 ± 0.018 | 0.491 ± 0.008 | 0.287 ± 0.029 | +0.003 | [-0.002, 0.008] | 0.219 | +0.0007 | 1.000 |
| without_persistence | 0.505 ± 0.017 | 0.498 ± 0.018 | 0.286 ± 0.026 | +0.003 | [-0.006, 0.012] | 0.519 | +0.0004 | 1.000 |
| without_decay | 0.502 ± 0.017 | 0.495 ± 0.018 | 0.287 ± 0.027 | -0.000 | [-0.009, 0.009] | 0.926 | +0.0007 | 1.000 |
