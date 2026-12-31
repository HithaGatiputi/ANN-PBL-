# Reaction threshold sensitivity

Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples). Holm correction within this table.

| Variant | AUC | Macro F1 | Brier | ΔAUC (variant - full) | 95% CI | p | ΔBrier | Holm p |
|---|---|---|---|---|---|---|---|---|
| **full RC-DGNN** | 0.502 ± 0.018 | 0.489 ± 0.011 | 0.286 ± 0.028 |  |  |  |  |  |
| 2sigma | 0.508 ± 0.010 | 0.497 ± 0.013 | 0.278 ± 0.023 | +0.006 | [-0.006, 0.020] | 0.378 | -0.0083 | 1.000 |
| 2.5sigma | 0.500 ± 0.017 | 0.488 ± 0.012 | 0.286 ± 0.027 | -0.002 | [-0.007, 0.004] | 0.594 | +0.0003 | 1.000 |
| 3.5sigma | 0.503 ± 0.018 | 0.495 ± 0.013 | 0.286 ± 0.027 | +0.001 | [-0.005, 0.007] | 0.769 | -0.0001 | 1.000 |
| 4sigma | 0.502 ± 0.018 | 0.495 ± 0.016 | 0.286 ± 0.027 | +0.000 | [-0.005, 0.007] | 0.941 | +0.0001 | 1.000 |
| p95 | 0.508 ± 0.011 | 0.497 ± 0.017 | 0.278 ± 0.023 | +0.006 | [-0.007, 0.019] | 0.391 | -0.0084 | 1.000 |
| p99 | 0.507 ± 0.010 | 0.492 ± 0.012 | 0.277 ± 0.023 | +0.005 | [-0.005, 0.016] | 0.338 | -0.0089 | 1.000 |
| mad3 | 0.501 ± 0.018 | 0.493 ± 0.018 | 0.287 ± 0.027 | -0.001 | [-0.010, 0.009] | 0.860 | +0.0007 | 1.000 |

## Detected reactions

Percentile and MAD rules use the event's own two-hour pre-window of 5-minute returns.

| Rule | Abnormal reactions (test events) | Assets reacting per event | Events with none |
|---|---|---|---|
| 3sigma | 970 | 3.62 | 1.1% |
| 2sigma | 1182 | 4.41 | 0.4% |
| 2.5sigma | 1079 | 4.03 | 0.7% |
| 3.5sigma | 842 | 3.14 | 3.4% |
| 4sigma | 741 | 2.76 | 6.7% |
| p95 | 1208 | 4.51 | 0.0% |
| p99 | 1109 | 4.14 | 0.0% |
| mad3 | 1056 | 3.94 | 0.4% |
