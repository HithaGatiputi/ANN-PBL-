# Samples with several releases close together

The saved predictions are scored on subsets; nothing was retrained. This is an exploratory check added after the main results. Intervals: 95% bootstrap over New York trading days. The categories overlap, except single versus other. Only calendar releases are counted, so unscheduled news is not covered. Releases in the predicted hour are never model inputs. Flags per sample: `data/processed/event_overlap.parquet`.

## Sample counts

| Samples | Train | Val | Test |
|---|---|---|---|
| All event samples | 1,259 | 268 | 268 |
| Single event, nothing else in any window | 471 | 94 | 96 |
| At least one other release (any part) | 788 | 174 | 172 |
| Other release in the same 5-minute bar | 426 | 92 | 85 |
| Later release before the cutoff | 172 | 45 | 49 |
| Earlier release in the two-hour pre-window | 246 | 52 | 55 |
| Release during the predicted hour | 190 | 40 | 41 |
| All non-event samples | 2,070 | 415 | 533 |
| Non-event, release during the predicted hour | 923 | 194 | 158 |
| Non-event, no release during the predicted hour | 1,147 | 221 | 375 |

## AUC by subset, main test split

| Test samples | n | UP share | RC-DGNN AUC | XGBoost AUC | Market LSTM AUC |
|---|---|---|---|---|---|
| All event samples | 268 | 53.0% | 0.490 [0.432, 0.548] | 0.478 [0.419, 0.534] | 0.520 [0.466, 0.574] |
| Single event, nothing else in any window | 96 | 58.3% | 0.505 [0.414, 0.603] | 0.468 [0.372, 0.563] | 0.463 [0.376, 0.553] |
| At least one other release (any part) | 172 | 50.0% | 0.471 [0.396, 0.542] | 0.479 [0.406, 0.543] | 0.552 [0.484, 0.623] |
| Other release in the same 5-minute bar | 85 | 47.1% | 0.502 [0.392, 0.608] | 0.466 [0.373, 0.563] | 0.473 [0.380, 0.569] |
| Later release before the cutoff | 49 | 44.9% | 0.516 [0.398, 0.637] | 0.443 [0.313, 0.575] | 0.628 [0.498, 0.752] |
| Earlier release in the two-hour pre-window | 55 | 54.5% | 0.374 [0.250, 0.497] | 0.453 [0.334, 0.571] | 0.669 [0.557, 0.769] |
| Release during the predicted hour | 41 | 46.3% | 0.542 [0.377, 0.698] | 0.462 [0.330, 0.594] | 0.568 [0.434, 0.695] |
| All non-event samples | 533 | 57.8% | 0.503 [0.440, 0.571] | 0.481 [0.414, 0.547] | 0.536 [0.461, 0.606] |
| Non-event, release during the predicted hour | 158 | 60.8% | 0.483 [0.386, 0.587] | 0.495 [0.388, 0.605] | 0.497 [0.393, 0.609] |
| Non-event, no release during the predicted hour | 375 | 56.5% | 0.517 [0.429, 0.608] | 0.484 [0.401, 0.569] | 0.557 [0.453, 0.651] |

## Single event minus samples with other releases

Holm correction within the table.

| Model | Single event | With other releases | Difference 95% CI | p | Holm p |
|---|---|---|---|---|---|
| rc_dgnn | 0.505 | 0.471 | [-0.084, 0.166] | 0.537 | 1.000 |
| market_lstm | 0.463 | 0.552 | [-0.203, 0.025] | 0.132 | 1.000 |
| market_event_lstm | 0.536 | 0.527 | [-0.094, 0.111] | 0.906 | 1.000 |
| static_gnn_lstm | 0.580 | 0.461 | [0.003, 0.232] | 0.045 | 0.720 |
| event_dynamic_gnn | 0.519 | 0.498 | [-0.064, 0.109] | 0.643 | 1.000 |
| gru | 0.540 | 0.506 | [-0.083, 0.155] | 0.571 | 1.000 |
| tcn | 0.513 | 0.502 | [-0.097, 0.128] | 0.857 | 1.000 |
| transformer | 0.549 | 0.502 | [-0.038, 0.133] | 0.264 | 1.000 |
| itransformer | 0.545 | 0.458 | [-0.037, 0.212] | 0.154 | 1.000 |
| gatv2_lstm | 0.564 | 0.498 | [-0.036, 0.163] | 0.200 | 1.000 |
| mtgnn | 0.528 | 0.547 | [-0.127, 0.091] | 0.721 | 1.000 |
| logistic | 0.519 | 0.537 | [-0.163, 0.136] | 0.821 | 1.000 |
| random_forest | 0.509 | 0.491 | [-0.114, 0.154] | 0.788 | 1.000 |
| xgboost | 0.468 | 0.479 | [-0.126, 0.107] | 0.862 | 1.000 |
| lightgbm | 0.513 | 0.505 | [-0.114, 0.126] | 0.889 | 1.000 |
| persistence | 0.467 | 0.472 | [-0.150, 0.136] | 0.954 | 1.000 |

## RC-DGNN minus each baseline, single-event samples only

Positive favours RC-DGNN. Holm correction within the table.

| Baseline | ΔAUC | 95% CI | p | Holm p |
|---|---|---|---|---|
| market_lstm | +0.041 | [-0.075, 0.154] | 0.468 | 1.000 |
| market_event_lstm | -0.031 | [-0.120, 0.068] | 0.550 | 1.000 |
| static_gnn_lstm | -0.075 | [-0.152, 0.003] | 0.067 | 1.000 |
| event_dynamic_gnn | -0.014 | [-0.090, 0.070] | 0.745 | 1.000 |
| gru | -0.035 | [-0.107, 0.038] | 0.335 | 1.000 |
| tcn | -0.008 | [-0.091, 0.082] | 0.864 | 1.000 |
| transformer | -0.044 | [-0.135, 0.049] | 0.363 | 1.000 |
| itransformer | -0.040 | [-0.123, 0.047] | 0.367 | 1.000 |
| gatv2_lstm | -0.059 | [-0.127, 0.011] | 0.100 | 1.000 |
| mtgnn | -0.023 | [-0.101, 0.057] | 0.593 | 1.000 |
| logistic | -0.014 | [-0.129, 0.114] | 0.828 | 1.000 |
| random_forest | -0.005 | [-0.099, 0.092] | 0.943 | 1.000 |
| xgboost | +0.037 | [-0.050, 0.133] | 0.408 | 1.000 |
| lightgbm | -0.008 | [-0.115, 0.105] | 0.913 | 1.000 |
| majority | +0.005 | [-0.086, 0.103] | 0.909 | 1.000 |
| persistence | +0.038 | [-0.106, 0.190] | 0.601 | 1.000 |
