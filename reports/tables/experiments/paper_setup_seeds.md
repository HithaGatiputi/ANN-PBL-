# The paper's RC-DGNN setup, five seeds

Unmodified code of the `hrithik2` branch with its published configuration (learning rate 0.0005, dropout 0.3, selection by validation macro F1, original macro rule, 20 Monte Carlo dropout passes at test time). Only the seed changes. Seed 42 is the paper's run and reproduces its published 0.5605. This check was added after the main results were known. Intervals: bootstrap over New York trading days.

| Seed | Best epoch | Validation macro F1 | Test AUC | Test Macro F1 | Test Brier |
|---|---|---|---|---|---|
| 42 | 7 | 0.557 | 0.561 | 0.521 | 0.247 |
| 43 | 15 | 0.547 | 0.497 | 0.482 | 0.261 |
| 44 | 9 | 0.520 | 0.536 | 0.514 | 0.248 |
| 45 | 6 | 0.534 | 0.542 | 0.523 | 0.247 |
| 46 | 7 | 0.532 | 0.516 | 0.496 | 0.250 |
| mean ± SD |  |  | 0.530 ± 0.025 | 0.507 ± 0.018 | 0.251 ± 0.006 |
| 95% CI of mean |  |  | [0.485, 0.574] | [0.472, 0.540] | [0.244, 0.258] |
