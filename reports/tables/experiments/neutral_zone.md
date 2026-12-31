# Neutral-zone labels

Trained and evaluated only on samples outside the neutral zone, so sample sets differ. Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples).

| Configuration | n test | UP share | AUC | Macro F1 | Brier | AUC 95% CI |
|---|---|---|---|---|---|---|
| nz010 | 715 | 57.5% | 0.528 ± 0.032 | 0.509 ± 0.027 | 0.282 ± 0.029 | [0.473, 0.583] |
| nz025 | 632 | 56.5% | 0.518 ± 0.030 | 0.494 ± 0.016 | 0.282 ± 0.019 | [0.458, 0.579] |
| nz050 | 479 | 58.0% | 0.530 ± 0.025 | 0.504 ± 0.022 | 0.293 ± 0.018 | [0.451, 0.606] |
