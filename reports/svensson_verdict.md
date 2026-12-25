# Does Svensson Earn a Place in the Core Pipeline?

**Verdict: No. It fits the curve it is shown better, but predicts a tenor it has not seen worse, so Nelson-Siegel stays the core model.**

Sample: 2000-01-01 to 2026-09-17. Both models refit their decay parameters every day.

| Criterion | Nelson-Siegel | Svensson | Better |
| :--- | :---: | :---: | :--- |
| In-sample RMSE, mean of days | 5.84 bp | 2.84 bp | Svensson (it contains Nelson-Siegel) |
| Mean BIC (lower is better) | -56.00 | -65.82 | Svensson |
| Leave-one-out RMSE, mean | 10.33 bp | 34.40 bp | Nelson-Siegel |
| Leave-one-out RMSE, median | 8.86 bp | 11.49 bp | Svensson better on 32% of dates |
| 2s10s backtest Sharpe | -0.74 | -0.58 | see note |
| 2s5s10s backtest Sharpe | -1.16 | -0.48 | see note |

- **Leave-one-out** is computed on every tenth day. The decay parameters are re-estimated without the held-out tenor; the largest Svensson misses are at the ends of the curve, where it extrapolates.
- **Two-humped days** (Nelson-Siegel to Svensson fit): 2019-08-14: 2.69 to 1.42 bp; 2023-06-01: 17.23 to 4.59 bp.
- **Second curvature factor on release days** (fixed decay parameters, HAC): CPI t = 1.10, CORE_CPI t = 1.01, NFP t = 5.31, FOMC t = 1.54.
- **Backtest note**: synthetic CMT proxy with same-close fills and full-sample inputs, before interest on cash. It is not evidence for either curve model.
