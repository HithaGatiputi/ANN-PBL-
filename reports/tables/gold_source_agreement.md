# Independent gold source

## Dukascopy XAU/USD versus HistData XAU/USD

Minute closes are identical to 0.001 USD in 100.00% of 26,082 common minutes (2019: 21 days).
HistData and Dukascopy gold are therefore treated as one source; years not listed were not compared.

## COMEX gold futures (GC=F, hourly) versus HistData XAU/USD

Period 2024-12-30 to 2025-12-31; correlation of hourly returns 0.891.

| Comparison | n | Same direction | Same direction when abs(spot return) >= 5 bp |
|---|---|---|---|
| All common hours | 5,491 | 91.2% | 95.0% (n = 4,139) |
| Samples with a full-hour cutoff (test) | 125 | 91.2% | 94.3% (n = 105) |

Limits: futures and spot are different instruments, the front contract rolls, and only test samples whose cutoff falls
on the full hour are covered. This checks the labels; it is not a retraining on a second source.
