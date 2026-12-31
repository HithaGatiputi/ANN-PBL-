# Economic check (gross, main test period)

The price files hold bid quotes only, so spread and slippage cannot be estimated from the data. Results are
gross, with the break-even cost per round trip and a sensitivity to assumed costs. No profitability claim.
Entry: first price after the cutoff (open of the next 5-minute bar); exit: close at the 60-minute target.
A trade is skipped while the previous one is open. Position size: 1 unit of notional, no leverage, no financing.

Log returns, 267 trading days.

| Strategy | Band | Trades | Cum. return | Annualised | Sharpe | Sortino | Max drawdown | Turnover/yr | Win rate | Profit factor | Break-even cost (bp) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rc_dgnn (validation band) | ±0.044 | 293 | +2.2% | +2.1% | 0.39 | 0.65 | -4.0% | 553x | 50.5% | 1.07 | 0.76 |
| xgboost (validation band) | ±0.078 | 256 | -1.2% | -1.2% | -0.27 | -0.40 | -5.9% | 483x | 47.3% | 0.95 | -0.49 |
| market_lstm (validation band) | ±0.000 | 413 | +6.7% | +6.3% | 1.02 | 1.77 | -6.3% | 780x | 52.8% | 1.16 | 1.61 |
| persistence (last 60 min) | - | 413 | -10.1% | -9.6% | -1.76 | -2.22 | -10.3% | 780x | 46.0% | 0.79 | -2.46 |
| momentum (last 175 min) | - | 413 | -5.8% | -5.5% | -0.92 | -1.19 | -6.2% | 780x | 48.7% | 0.88 | -1.40 |
| always long in the same hours | - | 413 | +1.7% | +1.6% | 0.27 | 0.40 | -6.8% | 780x | 55.4% | 1.04 | 0.42 |
| buy and hold gold | - | 1 | +50.1% | +47.2% | 2.44 | 3.79 | -10.2% | ~0x | - | - | - |

RC-DGNN cumulative gross return, 95% bootstrap interval over trading days: [-8.3%, +13.5%].

## Cumulative return under assumed round-trip costs

The cost levels are assumptions, not estimates from our data.

| Strategy | 0 bp | 1 bp | 2 bp | 3 bp | 5 bp |
|---|---|---|---|---|---|
| rc_dgnn (validation band) | +2.2% | -0.7% | -3.6% | -6.6% | -12.4% |
| xgboost (validation band) | -1.2% | -3.8% | -6.4% | -8.9% | -14.0% |
| market_lstm (validation band) | +6.7% | +2.5% | -1.6% | -5.7% | -14.0% |
| persistence (last 60 min) | -10.1% | -14.3% | -18.4% | -22.5% | -30.8% |
| momentum (last 175 min) | -5.8% | -9.9% | -14.0% | -18.2% | -26.4% |
| always long in the same hours | +1.7% | -2.4% | -6.5% | -10.6% | -18.9% |
