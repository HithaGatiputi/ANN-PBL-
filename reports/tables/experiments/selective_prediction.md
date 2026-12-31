# Selective prediction

Samples are kept in order of |P(UP) - 0.5|. A useful confidence score makes error fall as coverage falls. AURC: area under the risk-coverage curve, lower is better.

| Model | 100%: error / AUC | 90%: error / AUC | 80%: error / AUC | 70%: error / AUC | 60%: error / AUC | AURC |
|---|---|---|---|---|---|---|
| rc_dgnn | 0.506 / 0.502 | 0.507 / 0.503 | 0.507 / 0.505 | 0.504 / 0.509 | 0.504 / 0.513 | 0.488 ± 0.040 |
| xgboost | 0.511 / 0.484 | 0.513 / 0.485 | 0.514 / 0.486 | 0.513 / 0.487 | 0.507 / 0.489 | 0.505 ± 0.017 |
| market_lstm | 0.469 / 0.533 | 0.466 / 0.534 | 0.463 / 0.536 | 0.455 / 0.541 | 0.451 / 0.536 | 0.448 ± 0.014 |
