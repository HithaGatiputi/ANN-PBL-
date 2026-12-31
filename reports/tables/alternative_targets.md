# Alternative targets: availability and class balance

| Target | train n | train UP | val n | val UP | test n | test UP | available or non-neutral |
|---|---|---|---|---|---|---|---|
| `y_h15` | 3329 | 52.8% | 683 | 49.0% | 801 | 53.6% | 100.0% |
| `y_h30` | 3328 | 52.0% | 683 | 48.0% | 801 | 56.1% | 100.0% |
| `y_h60` | 3329 | 51.5% | 683 | 48.0% | 801 | 56.2% | 100.0% |
| `y_h120` | 3177 | 50.9% | 655 | 49.6% | 773 | 58.3% | 95.7% |
| `y_h240` | 3135 | 51.0% | 646 | 53.3% | 735 | 58.5% | 93.8% |
| `y_common_h15` | 2989 | 52.7% | 618 | 47.9% | 709 | 54.4% | 89.7% |
| `y_nz010` | 2988 | 51.3% | 621 | 48.5% | 715 | 57.5% | 89.8% |
| `y_nz025` | 2516 | 51.6% | 530 | 47.9% | 632 | 56.5% | 76.4% |
| `y_nz050` | 1852 | 52.3% | 402 | 47.0% | 479 | 58.0% | 56.8% |

`y_common_h*` columns share one sample set (row shown for 15 min); use them to compare horizons.
Neutral share = 100% minus the last column for the `y_nz*` rows.
