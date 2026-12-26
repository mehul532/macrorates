# Milestone 14 Verdict: Machine Learning Baseline & Point-in-Time Evaluation Gate

**Author**: MacroRates Research Team  
**Git Commit**: `19c821c2aa6c9a18ae1caae82760577038af8a9e`  
**Run Mode**: `FULL_SAMPLE_EVALUATION` (Folds: 210)  
**Evaluated Sample**: 2009-02-17 to 2026-09-17 (4400 trading days)  
**Backend**: `sklearn` | **Seed**: `42`  

> [!IMPORTANT]
> **POINT-IN-TIME EVALUATION GATE & RESEARCH INTEGRITY DISCLOSURES**:
> 1. **Holdout Evaluation Gate Verdict**: The evaluated 4400-day sample is audited as **`DEVELOPMENT_EVIDENCE`**. The gate verdict is **`NOT_EVALUABLE`**. An event-covered, genuinely untouched holdout is unavailable; therefore, **NO MACRO-ALPHA VERDICT IS REPORTED**.
> 2. **Forecast vs. Trading Separation**: Yield curve and spread forecast accuracy (RMSE in basis points) are strictly separated from trading performance (Sharpe, Sortino, turnover, and PnL). Forecast evaluations assess econometric predictability; trading evaluations measure strategy execution under risk-budget constraints.
> 3. **Research Proxy & Par Yield Disclosure**: Trading net PnL, Sharpe ratios, and DV01 returns are a synthetic research proxy based on daily rebalancing of constant-maturity Treasury yields. Any executable profit claim requires historical tradable futures or cash bond prices, contract rolls, bid-ask spreads, and financing costs. [U.S. Treasury Daily Treasury Par Yield Curve Rates](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/) are indicative market quotes based on FRBNY composite closing quotes.
> 4. **Curve Provenance**: Yield curve forecasts for `DNS_Kalman_Macro` are tagged `COPIED_DNS_CURVE_FORECAST` regardless of overlay activity.
> 5. **Macro Data Coverage & Status**: The committed macro dataset (`data/processed/macro_surprises.parquet`) ends on 2026-04-10. During the evaluated test period (2009-02-17 to 2026-09-17), there were **961 calendar test events** and **961 observed decision origin events**. Therefore, `DNS + Kalman + Macro` is formally audited and categorized as **`VALID_MACRO_TEST`**.
> 6. **60% Exposure Control Finding**: The control model `DNS (60% Exposure Control)` produced a Net PnL of $1,552,671.70 (Sharpe: 0.26), while `DNS + Kalman + Macro` produced a Net PnL of $1,401,642.71 (Sharpe: 0.23), reflecting an active macroeconomic position overlay difference of -$151,028.99.
> 7. **Observational vs. Causal Attribution**: TreeSHAP and Gini feature rankings describe statistical feature associations within gradient-boosted decision trees. They are descriptive diagnostics, NOT proof of causal macroeconomic transmission mechanisms.
> 8. **Econometric Decomposition**: Traditional level-reconstruction models (Static NS, DNS Kalman) exhibit ~19.3 bp 2s10s spread RMSE driven predominantly by cross-sectional curve-fitting errors (~19.0 bp in spread space), which push spread forecasts into extreme values that saturate the $\pm 1.0$ signal clip. The diagnostic residual-preserving formulation addresses this cross-sectional bias, reducing spread RMSE from 19.31 bp to 3.92 bp and signal clipping from 88.6% to 0.0%.
> 9. **Annualization & Statistics Corrections**: Sharpe and Sortino ratios are annualized with $\sqrt{252}$ strictly on standard deviation ($(\mu \times 252) / (\sigma \times \sqrt{252}) = (\mu \times \sqrt{252}) / \sigma$). Hit rates are computed strictly over active trading days; zero-trading benchmarks (Random Walk, Cash Only) report `N/A`, avoiding false 100% hit rate claims.
> 10. **Benchmark Discipline**: Random Walk provides the unparameterized zero-increment curve forecasting benchmark. Cash-Only provides an unencumbered capital strategy benchmark. Models are evaluated on common out-of-sample test dates without retroactive tuning or artificial error multipliers.

---

## 1. Point-in-Time Evaluation Gate Verdict & Run Manifest

| Gate Field | Status / Value | Audit Interpretation |
| :--- | :---: | :--- |
| **Gate Verdict** | **`NOT_EVALUABLE`** | Formal point-in-time readiness gate determination |
| **Evaluation Tier** | **`DEVELOPMENT_EVIDENCE`** | Development evidence (not an untouched holdout) |
| **Macro-Alpha Verdict** | **`NONE (HOLD OUT NOT EVALUABLE - ALPHA CLAIMS BARRED)`** | Alpha claims strictly barred until holdout criteria are met |
| **Run Manifest SHA-256** | `e9493b06a887cd2a` | Immutable run manifest serialized at `reports/point_in_time_manifest.json` |

### Missing Data & Minimum Predeclared Sample Requirements
**Missing Data Reasons**:
- Contemporaneous consensus survey vintages timestamped strictly prior to release are not available across all target indicators.

**Predeclared Minimum Holdout Criteria**:
- **Minimum Holdout Trading Days**: $\ge 252$ trading days
- **Minimum Independent Releases**: $\ge 20$ releases across CPI, NFP, FOMC
- **Minimum Active Event Days**: $\ge 10$ days
- **Provenance Standard**: Unrevised first-release actuals with timestamped contemporaneous consensus vintages verifiably available strictly prior to decision cutoff.
- **Execution Proxy**: Historical tradable instrument prices, contract rolls, bid-ask spreads, and execution fees (indicative par yield changes are a research proxy).

### Event Coverage Table by Fold

<details><summary>All 210 folds</summary>

| Fold | Training Cutoff | Test Window | Independent Releases | Active Event Days | Missing Consensus or Timestamps | Nonzero Overlay Days |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 2009-02-13 | 2009-02-17 to 2009-03-17 | 4 | 1 | 2 | 1 |
| 1 | 2009-03-17 | 2009-03-18 to 2009-04-16 | 7 | 1 | 4 | 1 |
| 2 | 2009-04-16 | 2009-04-17 to 2009-05-15 | 3 | 1 | 0 | 1 |
| 3 | 2009-05-15 | 2009-05-18 to 2009-06-16 | 4 | 1 | 2 | 1 |
| 4 | 2009-06-16 | 2009-06-17 to 2009-07-16 | 7 | 1 | 4 | 1 |
| 5 | 2009-07-16 | 2009-07-17 to 2009-08-14 | 3 | 1 | 0 | 1 |
| 6 | 2009-08-14 | 2009-08-17 to 2009-09-15 | 4 | 1 | 2 | 1 |
| 7 | 2009-09-15 | 2009-09-16 to 2009-10-15 | 5 | 1 | 2 | 1 |
| 8 | 2009-10-15 | 2009-10-16 to 2009-11-16 | 5 | 1 | 2 | 1 |
| 9 | 2009-11-16 | 2009-11-17 to 2009-12-16 | 4 | 1 | 2 | 1 |
| 10 | 2009-12-16 | 2009-12-17 to 2010-01-19 | 7 | 1 | 4 | 1 |
| 11 | 2010-01-19 | 2010-01-20 to 2010-02-18 | 3 | 1 | 0 | 1 |
| 12 | 2010-02-18 | 2010-02-19 to 2010-03-19 | 7 | 1 | 4 | 1 |
| 13 | 2010-03-19 | 2010-03-22 to 2010-04-19 | 4 | 1 | 2 | 1 |
| 14 | 2010-04-19 | 2010-04-20 to 2010-05-18 | 3 | 1 | 0 | 1 |
| 15 | 2010-05-18 | 2010-05-19 to 2010-06-17 | 4 | 1 | 2 | 1 |
| 16 | 2010-06-17 | 2010-06-18 to 2010-07-19 | 7 | 1 | 4 | 1 |
| 17 | 2010-07-19 | 2010-07-20 to 2010-08-17 | 5 | 1 | 2 | 1 |
| 18 | 2010-08-17 | 2010-08-18 to 2010-09-16 | 2 | 1 | 0 | 1 |
| 19 | 2010-09-16 | 2010-09-17 to 2010-10-18 | 7 | 1 | 4 | 1 |
| 20 | 2010-10-18 | 2010-10-19 to 2010-11-17 | 3 | 1 | 0 | 1 |
| 21 | 2010-11-17 | 2010-11-18 to 2010-12-17 | 7 | 1 | 4 | 1 |
| 22 | 2010-12-17 | 2010-12-20 to 2011-01-19 | 4 | 1 | 2 | 1 |
| 23 | 2011-01-19 | 2011-01-20 to 2011-02-17 | 3 | 1 | 0 | 1 |
| 24 | 2011-02-17 | 2011-02-18 to 2011-03-21 | 7 | 1 | 4 | 1 |
| 25 | 2011-03-21 | 2011-03-22 to 2011-04-19 | 4 | 1 | 2 | 1 |
| 26 | 2011-04-19 | 2011-04-20 to 2011-05-19 | 5 | 1 | 2 | 1 |
| 27 | 2011-05-19 | 2011-05-20 to 2011-06-20 | 4 | 1 | 2 | 1 |
| 28 | 2011-06-20 | 2011-06-21 to 2011-07-20 | 5 | 1 | 2 | 1 |
| 29 | 2011-07-20 | 2011-07-21 to 2011-08-18 | 3 | 1 | 0 | 1 |
| 30 | 2011-08-18 | 2011-08-19 to 2011-09-19 | 6 | 1 | 4 | 1 |
| 31 | 2011-09-19 | 2011-09-20 to 2011-10-19 | 3 | 1 | 0 | 1 |
| 32 | 2011-10-19 | 2011-10-20 to 2011-11-18 | 7 | 1 | 4 | 1 |
| 33 | 2011-11-18 | 2011-11-21 to 2011-12-20 | 5 | 1 | 2 | 1 |
| 34 | 2011-12-20 | 2011-12-21 to 2012-01-23 | 4 | 1 | 2 | 1 |
| 35 | 2012-01-23 | 2012-01-24 to 2012-02-22 | 5 | 1 | 2 | 1 |
| 36 | 2012-02-22 | 2012-02-23 to 2012-03-22 | 5 | 1 | 2 | 1 |
| 37 | 2012-03-22 | 2012-03-23 to 2012-04-20 | 4 | 1 | 2 | 1 |
| 38 | 2012-04-20 | 2012-04-23 to 2012-05-21 | 5 | 1 | 0 | 1 |
| 39 | 2012-05-21 | 2012-05-22 to 2012-06-20 | 4 | 1 | 0 | 1 |
| 40 | 2012-06-20 | 2012-06-21 to 2012-07-20 | 5 | 1 | 0 | 1 |
| 41 | 2012-07-20 | 2012-07-23 to 2012-08-20 | 5 | 1 | 0 | 1 |
| 42 | 2012-08-20 | 2012-08-21 to 2012-09-19 | 5 | 1 | 0 | 1 |
| 43 | 2012-09-19 | 2012-09-20 to 2012-10-19 | 4 | 1 | 0 | 1 |
| 44 | 2012-10-19 | 2012-10-22 to 2012-11-21 | 5 | 1 | 0 | 1 |
| 45 | 2012-11-21 | 2012-11-23 to 2012-12-21 | 5 | 1 | 0 | 1 |
| 46 | 2012-12-21 | 2012-12-24 to 2013-01-24 | 4 | 2 | 0 | 2 |
| 47 | 2013-01-24 | 2013-01-25 to 2013-02-25 | 5 | 2 | 0 | 2 |
| 48 | 2013-02-25 | 2013-02-26 to 2013-03-26 | 5 | 2 | 0 | 2 |
| 49 | 2013-03-26 | 2013-03-27 to 2013-04-25 | 4 | 2 | 0 | 2 |
| 50 | 2013-04-25 | 2013-04-26 to 2013-05-24 | 5 | 2 | 0 | 2 |
| 51 | 2013-05-24 | 2013-05-28 to 2013-06-25 | 5 | 1 | 0 | 1 |
| 52 | 2013-06-25 | 2013-06-26 to 2013-07-25 | 4 | 2 | 0 | 2 |
| 53 | 2013-07-25 | 2013-07-26 to 2013-08-23 | 5 | 1 | 0 | 1 |
| 54 | 2013-08-23 | 2013-08-26 to 2013-09-24 | 5 | 2 | 0 | 2 |
| 55 | 2013-09-24 | 2013-09-25 to 2013-10-24 | 2 | 1 | 0 | 1 |
| 56 | 2013-10-24 | 2013-10-25 to 2013-11-25 | 7 | 2 | 0 | 2 |
| 57 | 2013-11-25 | 2013-11-26 to 2013-12-26 | 5 | 2 | 0 | 2 |
| 58 | 2013-12-26 | 2013-12-27 to 2014-01-28 | 4 | 1 | 0 | 1 |
| 59 | 2014-01-28 | 2014-01-29 to 2014-02-27 | 5 | 1 | 0 | 1 |
| 60 | 2014-02-27 | 2014-02-28 to 2014-03-28 | 5 | 2 | 0 | 2 |
| 61 | 2014-03-28 | 2014-03-31 to 2014-04-29 | 4 | 2 | 0 | 2 |
| 62 | 2014-04-29 | 2014-04-30 to 2014-05-29 | 5 | 2 | 0 | 2 |
| 63 | 2014-05-29 | 2014-05-30 to 2014-06-27 | 5 | 2 | 0 | 2 |
| 64 | 2014-06-27 | 2014-06-30 to 2014-07-29 | 4 | 2 | 0 | 2 |
| 65 | 2014-07-29 | 2014-07-30 to 2014-08-27 | 5 | 1 | 0 | 1 |
| 66 | 2014-08-27 | 2014-08-28 to 2014-09-26 | 5 | 2 | 0 | 2 |
| 67 | 2014-09-26 | 2014-09-29 to 2014-10-28 | 4 | 2 | 0 | 2 |
| 68 | 2014-10-28 | 2014-10-29 to 2014-11-28 | 5 | 2 | 0 | 2 |
| 69 | 2014-11-28 | 2014-12-01 to 2014-12-30 | 5 | 2 | 0 | 2 |
| 70 | 2014-12-30 | 2014-12-31 to 2015-01-30 | 5 | 2 | 0 | 2 |
| 71 | 2015-01-30 | 2015-02-02 to 2015-03-03 | 4 | 1 | 0 | 1 |
| 72 | 2015-03-03 | 2015-03-04 to 2015-04-01 | 5 | 2 | 0 | 2 |
| 73 | 2015-04-01 | 2015-04-02 to 2015-04-30 | 5 | 2 | 0 | 2 |
| 74 | 2015-04-30 | 2015-05-01 to 2015-06-01 | 4 | 2 | 0 | 2 |
| 75 | 2015-06-01 | 2015-06-02 to 2015-06-30 | 5 | 2 | 0 | 2 |
| 76 | 2015-06-30 | 2015-07-01 to 2015-07-30 | 5 | 1 | 0 | 1 |
| 77 | 2015-07-30 | 2015-07-31 to 2015-08-28 | 4 | 1 | 0 | 1 |
| 78 | 2015-08-28 | 2015-08-31 to 2015-09-29 | 5 | 2 | 0 | 2 |
| 79 | 2015-09-29 | 2015-09-30 to 2015-10-29 | 5 | 2 | 0 | 2 |
| 80 | 2015-10-29 | 2015-10-30 to 2015-12-01 | 4 | 2 | 0 | 2 |
| 81 | 2015-12-01 | 2015-12-02 to 2015-12-31 | 5 | 2 | 0 | 2 |
| 82 | 2015-12-31 | 2016-01-04 to 2016-02-02 | 5 | 2 | 0 | 2 |
| 83 | 2016-02-02 | 2016-02-03 to 2016-03-03 | 4 | 2 | 0 | 2 |
| 84 | 2016-03-03 | 2016-03-04 to 2016-04-04 | 7 | 3 | 0 | 3 |
| 85 | 2016-04-04 | 2016-04-05 to 2016-05-03 | 3 | 1 | 0 | 1 |
| 86 | 2016-05-03 | 2016-05-04 to 2016-06-02 | 4 | 1 | 0 | 1 |
| 87 | 2016-06-02 | 2016-06-03 to 2016-07-01 | 5 | 2 | 0 | 2 |
| 88 | 2016-07-01 | 2016-07-05 to 2016-08-02 | 5 | 2 | 0 | 2 |
| 89 | 2016-08-02 | 2016-08-03 to 2016-08-31 | 4 | 2 | 0 | 2 |
| 90 | 2016-08-31 | 2016-09-01 to 2016-09-30 | 5 | 2 | 0 | 2 |
| 91 | 2016-09-30 | 2016-10-03 to 2016-11-01 | 4 | 2 | 0 | 2 |
| 92 | 2016-11-01 | 2016-11-02 to 2016-12-02 | 5 | 2 | 0 | 2 |
| 93 | 2016-12-02 | 2016-12-05 to 2017-01-04 | 5 | 2 | 0 | 2 |
| 94 | 2017-01-04 | 2017-01-05 to 2017-02-03 | 5 | 1 | 0 | 1 |
| 95 | 2017-02-03 | 2017-02-06 to 2017-03-07 | 4 | 2 | 0 | 2 |
| 96 | 2017-03-07 | 2017-03-08 to 2017-04-05 | 5 | 1 | 0 | 1 |
| 97 | 2017-04-05 | 2017-04-06 to 2017-05-05 | 5 | 2 | 0 | 2 |
| 98 | 2017-05-05 | 2017-05-08 to 2017-06-06 | 6 | 3 | 0 | 3 |
| 99 | 2017-06-06 | 2017-06-07 to 2017-07-06 | 3 | 1 | 0 | 1 |
| 100 | 2017-07-06 | 2017-07-07 to 2017-08-04 | 5 | 2 | 0 | 2 |
| 101 | 2017-08-04 | 2017-08-07 to 2017-09-05 | 6 | 3 | 0 | 3 |
| 102 | 2017-09-05 | 2017-09-06 to 2017-10-04 | 3 | 1 | 0 | 1 |
| 103 | 2017-10-04 | 2017-10-05 to 2017-11-03 | 5 | 2 | 0 | 2 |
| 104 | 2017-11-03 | 2017-11-06 to 2017-12-05 | 4 | 2 | 0 | 2 |
| 105 | 2017-12-05 | 2017-12-06 to 2018-01-05 | 5 | 2 | 0 | 2 |
| 106 | 2018-01-05 | 2018-01-08 to 2018-02-06 | 7 | 3 | 0 | 3 |
| 107 | 2018-02-06 | 2018-02-07 to 2018-03-08 | 2 | 1 | 0 | 1 |
| 108 | 2018-03-08 | 2018-03-09 to 2018-04-09 | 7 | 2 | 0 | 2 |
| 109 | 2018-04-09 | 2018-04-10 to 2018-05-08 | 5 | 1 | 0 | 1 |
| 110 | 2018-05-08 | 2018-05-09 to 2018-06-07 | 4 | 2 | 0 | 2 |
| 111 | 2018-06-07 | 2018-06-08 to 2018-07-09 | 5 | 2 | 0 | 2 |
| 112 | 2018-07-09 | 2018-07-10 to 2018-08-07 | 5 | 1 | 0 | 1 |
| 113 | 2018-08-07 | 2018-08-08 to 2018-09-06 | 2 | 1 | 0 | 1 |
| 114 | 2018-09-06 | 2018-09-07 to 2018-10-05 | 5 | 2 | 0 | 2 |
| 115 | 2018-10-05 | 2018-10-09 to 2018-11-06 | 6 | 3 | 0 | 3 |
| 116 | 2018-11-06 | 2018-11-07 to 2018-12-10 | 5 | 2 | 0 | 2 |
| 117 | 2018-12-10 | 2018-12-11 to 2019-01-10 | 5 | 1 | 0 | 1 |
| 118 | 2019-01-10 | 2019-01-11 to 2019-02-11 | 5 | 1 | 0 | 1 |
| 119 | 2019-02-11 | 2019-02-12 to 2019-03-13 | 6 | 3 | 0 | 3 |
| 120 | 2019-03-13 | 2019-03-14 to 2019-04-11 | 5 | 2 | 0 | 2 |
| 121 | 2019-04-11 | 2019-04-12 to 2019-05-13 | 5 | 2 | 0 | 2 |
| 122 | 2019-05-13 | 2019-05-14 to 2019-06-12 | 2 | 1 | 0 | 1 |
| 123 | 2019-06-12 | 2019-06-13 to 2019-07-12 | 7 | 3 | 0 | 3 |
| 124 | 2019-07-12 | 2019-07-15 to 2019-08-12 | 3 | 0 | 0 | 0 |
| 125 | 2019-08-12 | 2019-08-13 to 2019-09-11 | 4 | 2 | 0 | 2 |
| 126 | 2019-09-11 | 2019-09-12 to 2019-10-10 | 5 | 2 | 0 | 2 |
| 127 | 2019-10-10 | 2019-10-11 to 2019-11-12 | 5 | 2 | 0 | 2 |
| 128 | 2019-11-12 | 2019-11-13 to 2019-12-12 | 7 | 3 | 0 | 3 |
| 129 | 2019-12-12 | 2019-12-13 to 2020-01-14 | 2 | 1 | 0 | 1 |
| 130 | 2020-01-14 | 2020-01-15 to 2020-02-13 | 5 | 1 | 0 | 1 |
| 131 | 2020-02-13 | 2020-02-14 to 2020-03-16 | 7 | 3 | 1 | 3 |
| 132 | 2020-03-16 | 2020-03-17 to 2020-04-15 | 5 | 2 | 1 | 2 |
| 133 | 2020-04-15 | 2020-04-16 to 2020-05-14 | 5 | 2 | 0 | 2 |
| 134 | 2020-05-14 | 2020-05-15 to 2020-06-15 | 5 | 2 | 0 | 2 |
| 135 | 2020-06-15 | 2020-06-16 to 2020-07-15 | 4 | 2 | 0 | 2 |
| 136 | 2020-07-15 | 2020-07-16 to 2020-08-13 | 5 | 2 | 0 | 2 |
| 137 | 2020-08-13 | 2020-08-14 to 2020-09-14 | 4 | 2 | 0 | 2 |
| 138 | 2020-09-14 | 2020-09-15 to 2020-10-14 | 5 | 2 | 0 | 2 |
| 139 | 2020-10-14 | 2020-10-15 to 2020-11-13 | 5 | 2 | 0 | 2 |
| 140 | 2020-11-13 | 2020-11-16 to 2020-12-15 | 4 | 2 | 0 | 2 |
| 141 | 2020-12-15 | 2020-12-16 to 2021-01-15 | 5 | 2 | 0 | 2 |
| 142 | 2021-01-15 | 2021-01-19 to 2021-02-17 | 5 | 2 | 0 | 2 |
| 143 | 2021-02-17 | 2021-02-18 to 2021-03-18 | 5 | 2 | 0 | 2 |
| 144 | 2021-03-18 | 2021-03-19 to 2021-04-16 | 4 | 2 | 0 | 2 |
| 145 | 2021-04-16 | 2021-04-19 to 2021-05-17 | 5 | 2 | 0 | 2 |
| 146 | 2021-05-17 | 2021-05-18 to 2021-06-16 | 4 | 2 | 0 | 2 |
| 147 | 2021-06-16 | 2021-06-17 to 2021-07-16 | 5 | 2 | 0 | 2 |
| 148 | 2021-07-16 | 2021-07-19 to 2021-08-16 | 5 | 2 | 0 | 2 |
| 149 | 2021-08-16 | 2021-08-17 to 2021-09-15 | 4 | 2 | 0 | 2 |
| 150 | 2021-09-15 | 2021-09-16 to 2021-10-15 | 5 | 2 | 0 | 2 |
| 151 | 2021-10-15 | 2021-10-18 to 2021-11-16 | 5 | 2 | 0 | 2 |
| 152 | 2021-11-16 | 2021-11-17 to 2021-12-16 | 5 | 1 | 0 | 1 |
| 153 | 2021-12-16 | 2021-12-17 to 2022-01-18 | 4 | 2 | 0 | 2 |
| 154 | 2022-01-18 | 2022-01-19 to 2022-02-16 | 5 | 2 | 0 | 2 |
| 155 | 2022-02-16 | 2022-02-17 to 2022-03-18 | 5 | 2 | 0 | 2 |
| 156 | 2022-03-18 | 2022-03-21 to 2022-04-19 | 4 | 2 | 0 | 2 |
| 157 | 2022-04-19 | 2022-04-20 to 2022-05-18 | 5 | 2 | 0 | 2 |
| 158 | 2022-05-18 | 2022-05-19 to 2022-06-17 | 5 | 2 | 0 | 2 |
| 159 | 2022-06-17 | 2022-06-21 to 2022-07-20 | 4 | 2 | 0 | 2 |
| 160 | 2022-07-20 | 2022-07-21 to 2022-08-18 | 5 | 2 | 0 | 2 |
| 161 | 2022-08-18 | 2022-08-19 to 2022-09-19 | 4 | 2 | 0 | 2 |
| 162 | 2022-09-19 | 2022-09-20 to 2022-10-19 | 5 | 2 | 0 | 2 |
| 163 | 2022-10-19 | 2022-10-20 to 2022-11-18 | 5 | 2 | 0 | 2 |
| 164 | 2022-11-18 | 2022-11-21 to 2022-12-20 | 5 | 2 | 0 | 2 |
| 165 | 2022-12-20 | 2022-12-21 to 2023-01-23 | 4 | 1 | 0 | 1 |
| 166 | 2023-01-23 | 2023-01-24 to 2023-02-22 | 5 | 2 | 0 | 2 |
| 167 | 2023-02-22 | 2023-02-23 to 2023-03-23 | 5 | 1 | 0 | 1 |
| 168 | 2023-03-23 | 2023-03-24 to 2023-04-21 | 4 | 2 | 0 | 2 |
| 169 | 2023-04-21 | 2023-04-24 to 2023-05-22 | 5 | 2 | 0 | 2 |
| 170 | 2023-05-22 | 2023-05-23 to 2023-06-22 | 5 | 2 | 0 | 2 |
| 171 | 2023-06-22 | 2023-06-23 to 2023-07-24 | 4 | 2 | 0 | 2 |
| 172 | 2023-07-24 | 2023-07-25 to 2023-08-22 | 5 | 2 | 0 | 2 |
| 173 | 2023-08-22 | 2023-08-23 to 2023-09-21 | 5 | 2 | 0 | 2 |
| 174 | 2023-09-21 | 2023-09-22 to 2023-10-23 | 4 | 2 | 0 | 2 |
| 175 | 2023-10-23 | 2023-10-24 to 2023-11-21 | 5 | 2 | 0 | 2 |
| 176 | 2023-11-21 | 2023-11-22 to 2023-12-21 | 5 | 1 | 0 | 1 |
| 177 | 2023-12-21 | 2023-12-22 to 2024-01-24 | 4 | 2 | 0 | 2 |
| 178 | 2024-01-24 | 2024-01-25 to 2024-02-23 | 5 | 2 | 0 | 2 |
| 179 | 2024-02-23 | 2024-02-26 to 2024-03-25 | 5 | 2 | 0 | 2 |
| 180 | 2024-03-25 | 2024-03-26 to 2024-04-24 | 4 | 2 | 0 | 2 |
| 181 | 2024-04-24 | 2024-04-25 to 2024-05-23 | 5 | 1 | 0 | 1 |
| 182 | 2024-05-23 | 2024-05-24 to 2024-06-25 | 5 | 2 | 0 | 2 |
| 183 | 2024-06-25 | 2024-06-26 to 2024-07-25 | 4 | 2 | 0 | 2 |
| 184 | 2024-07-25 | 2024-07-26 to 2024-08-23 | 5 | 2 | 0 | 2 |
| 185 | 2024-08-23 | 2024-08-26 to 2024-09-24 | 5 | 2 | 0 | 2 |
| 186 | 2024-09-24 | 2024-09-25 to 2024-10-24 | 4 | 2 | 0 | 2 |
| 187 | 2024-10-24 | 2024-10-25 to 2024-11-25 | 5 | 1 | 0 | 1 |
| 188 | 2024-11-25 | 2024-11-26 to 2024-12-26 | 5 | 1 | 0 | 1 |
| 189 | 2024-12-26 | 2024-12-27 to 2025-01-28 | 4 | 2 | 0 | 2 |
| 190 | 2025-01-28 | 2025-01-29 to 2025-02-27 | 5 | 2 | 0 | 2 |
| 191 | 2025-02-27 | 2025-02-28 to 2025-03-28 | 5 | 2 | 0 | 2 |
| 192 | 2025-03-28 | 2025-03-31 to 2025-04-29 | 4 | 2 | 0 | 2 |
| 193 | 2025-04-29 | 2025-04-30 to 2025-05-29 | 5 | 2 | 0 | 2 |
| 194 | 2025-05-29 | 2025-05-30 to 2025-06-30 | 5 | 2 | 0 | 2 |
| 195 | 2025-06-30 | 2025-07-01 to 2025-07-30 | 4 | 2 | 0 | 2 |
| 196 | 2025-07-30 | 2025-07-31 to 2025-08-28 | 5 | 2 | 0 | 2 |
| 197 | 2025-08-28 | 2025-08-29 to 2025-09-29 | 5 | 1 | 0 | 1 |
| 198 | 2025-09-29 | 2025-09-30 to 2025-10-29 | 2 | 1 | 0 | 1 |
| 199 | 2025-10-29 | 2025-10-30 to 2025-12-01 | 3 | 1 | 0 | 1 |
| 200 | 2025-12-01 | 2025-12-02 to 2025-12-31 | 6 | 2 | 1 | 2 |
| 201 | 2025-12-31 | 2026-01-02 to 2026-02-02 | 5 | 2 | 0 | 2 |
| 202 | 2026-02-02 | 2026-02-03 to 2026-03-04 | 4 | 2 | 0 | 2 |
| 203 | 2026-03-04 | 2026-03-05 to 2026-04-02 | 5 | 1 | 0 | 1 |
| 204 | 2026-04-02 | 2026-04-03 to 2026-05-01 | 4 | 2 | 0 | 2 |
| 205 | 2026-05-01 | 2026-05-04 to 2026-06-02 | 0 | 0 | 0 | 0 |
| 206 | 2026-06-02 | 2026-06-03 to 2026-07-02 | 0 | 0 | 0 | 0 |
| 207 | 2026-07-02 | 2026-07-06 to 2026-08-03 | 0 | 0 | 0 | 0 |
| 208 | 2026-08-03 | 2026-08-04 to 2026-09-01 | 0 | 0 | 0 | 0 |
| 209 | 2026-09-01 | 2026-09-02 to 2026-09-17 | 0 | 0 | 0 | 0 |

</details>

---

## 2. Run Provenance & Data Checksums

| Input Panel | SHA-256 Checksum (16-char) | Path |
| :--- | :--- | :--- |
| **Yield Panel** | `6c5f1abbb87b7697` | `data/processed/yield_panel.parquet` |
| **Factor Panel** | `6460af4dc1ef13cc` | `data/processed/factor_panel.parquet` |
| **Macro Surprises** | `e4b129dfcc2a1120` | `data/processed/macro_surprises.parquet` |

---

## 3. Macro Event Coverage Audit

| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **Total Training Events** | 35435 | Macro surprise releases available in training windows |
| **Calendar Test Window Events** | 961 | Releases occurring within calendar test dates |
| **Observed Decision Origin Events** | 961 | Total release events evaluated at decision origins |
| **Timestamp-Available Events** | 956 | Releases verified available prior to market close (<= 16:00 ET) |
| ↳ *Verified Timestamp Available* | 956 | Explicit timezone-verified timestamp <= 16:00 ET |
| ↳ *Legacy Date-Only Assumed* | 0 | Legacy date-only releases without intraday timestamp |
| **Post-Close Events** | 1 | Releases after 16:00 ET (unavailable for same-day decision) |
| **Rolled to Next Decision Events** | 5 | After-close releases rolled into subsequent decision origin |
| **Usable Surprise Events** | 880 | Releases with non-null numeric surprise |
| **Eligible Coefficient Events** | 862 | Releases with causal response beta estimated from training history ($N \ge 8$) |
| **Inadequate History Events** | 18 | Releases where indicator has insufficient training history ($N < 8$) |
| **Active Overlay Events** | 566 | Releases contributing nonzero macro position overlay |
| **Nonzero Macro Days in Test** | 336 | Evaluated decision days where macro overlay was non-zero |
| **Curve Forecast Provenance** | `COPIED_DNS_CURVE_FORECAST` | Independent provenance of yield curve predictions |
| **Macro Strategy Status** | `ACTIVE_OVERLAY` | Operational status of macro overlay strategy |
| **Audit Status** | `VALID_MACRO_TEST` | Formal audit determination for `DNS_Kalman_Macro` |

*Note: In the absence of test releases, DNS with macro surprise augmentation degenerates to baseline state dynamics scaled by prior event variance.*

---

## 4. Econometric Diagnostics & Error Decomposition

### Observable 2s10s Spread Forecast Error Decomposition ($e_s = u_{\text{factor}} + u_{\text{fit}}$)
*Exact mathematical decomposition in the observable 2s10s spread space, including the twice uncentered second cross moment:*

| Error Component | Symbol | Spread RMSE (bp) | Spread MSE (bp²) | Econometric Description |
| :--- | :---: | :---: | :---: | :--- |
| **Total Observable 2s10s Spread Error** | $e_s$ | **19.31 bp** | **372.84 bp²** | Actual observed spread minus forecast: $s_t - \hat{s}_t$ |
| **Factor-Driven Spread Dynamics Error** | $u_{\text{factor}}$ | 3.38 bp | 11.44 bp² | In-sample fitted spread minus forecast: $s_t^{\text{fit}} - \hat{s}_t$ |
| **Cross-Sectional Parametric Fit Error** | $u_{\text{fit}}$ | 18.98 bp | 360.28 bp² | Actual observed spread minus fitted spread: $s_t - s_t^{\text{fit}}$ |
| **Twice Uncentered Second Cross Moment** | $2 \times \mathbb{E}[u_{\text{factor}} \cdot u_{\text{fit}}]$ | — | 1.13 bp² | Second cross moment: $2 \times \frac{1}{N} \sum u_{\text{factor}} \cdot u_{\text{fit}}$ (distinct from centered covariance) |
| **Sum of Decomposition Components** | $\sum$ | — | **372.84 bp²** | Exact mathematical identity: MSE($u_{\text{factor}}$) + MSE($u_{\text{fit}}$) + $2 \times \mathbb{E}[u_{\text{factor}} \cdot u_{\text{fit}}]$ |

*Note*: As proven above, factor dynamics contribute 3.38 bp of spread error (comparable to Random Walk's 3.90 bp), while cross-sectional curve-fitting error is the dominant contributor (18.98 bp), demonstrating that spread forecast failure is driven predominantly by static parametric fitting error, not factor dynamics.

### Factor Dynamics Diagnostics (Factor-Coordinate Space)
*These diagnostics evaluate state variable forecasting in factor-coordinate space, distinct from observable 2s10s spread error decomposition:*

| Diagnostic Metric | Value (bp) | Description |
| :--- | :---: | :--- |
| **Contemporaneous NS Curve Fit RMSE** | 11.63 bp | Full-curve cross-sectional parametric fitting error ($y_t - \Lambda \beta_t$) |
| **Factor Random Walk Coordinate RMSE** | 10.25 bp | Factor-coordinate forecast error under factor random walk $\hat{\beta}_{t+1} = \beta_t$ |
| **Factor AR(1) Coordinate RMSE** | 10.29 bp | Factor-coordinate forecast error under AR(1) state dynamics |

### Residual-Preserving vs. Traditional Spread Forecast Comparison

| Formulation | Static NS Spread RMSE | DNS Kalman Spread RMSE | Impact on Signal Clipping |
| :--- | :---: | :---: | :---: |
| **Traditional (Level Reconstruct)** | 19.31 bp | 18.16 bp | 88.6% clipped |
| **Residual-Preserving Diagnostic** | 3.92 bp | 3.92 bp | 0.0% clipped |

### Signal Saturation & Clipping Breakdown

| Model | Saturation Bound | Raw Threshold Exceedance ($\ge 1.0$) (%) | Inherited DNS Clipping (%) | Additional Stage Clipping (%) | Final Position Saturation (%) | Mean Unclipped |Input| |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DNS_Kalman` | ±1.00 | 85.8% | 0.0% | 85.8% | 85.8% | 4.013 |
| `DNS_Kalman_Macro` | ±1.00 | 0.1% | 85.8% | 0.1% | 0.1% | 0.556 |
| `DNS_Kalman_Residual_Preserving` | ±1.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.069 |
| `DNS_Scaled_60` | ±0.60 | 0.0% | 85.8% | 0.0% | 85.8% | 0.555 |
| `GBM` | ±1.00 | 85.4% | 0.0% | 85.4% | 85.4% | 3.274 |
| `PCA_VAR` | ±1.00 | 47.0% | 0.0% | 47.0% | 47.0% | 1.187 |
| `Random_Walk` | ±1.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 |
| `Static_NS` | ±1.00 | 88.6% | 0.0% | 88.6% | 88.6% | 4.399 |
| `Static_NS_Residual_Preserving` | ±1.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.068 |

*Finding*: Traditional level-reconstruction models saturate the $\pm 1.0$ signal bounds due to cross-sectional curve-fitting bias entering the spread calculation. The residual-preserving formulation eliminates this bias, preserving the natural signal variation without clipping (0.0% clipped).

*Finding*: Trading PnL across traditional level-reconstruction models (Static NS: $932,753.26, DNS Kalman: $2,651,412.31) reflects their respective signal saturation profiles.

---

## 5. Feature Attribution Summary

- **Level ($\\Delta L_{t+1}$)**: Key features by empirical split impact: `dlevel_1d, dcurvature_1d, dslope_1d`
- **Slope ($\\Delta S_{t+1}$)**: Key features by empirical split impact: `dslope_1d, dlevel_1d, dslope_2d`
- **Curvature ($\\Delta C_{t+1}$)**: Key features by empirical split impact: `dcurvature_1d, dlevel_1d, dlevel_2d`

*Attribution Type*: `tree_shap` (Descriptive feature importance ranking within decision trees).

---

## 6. Common-Sample Out-of-Sample Performance Table

| Model / Forecast Method | Benchmark Role | Forecast Status | Sample Size (Days) | OOS Curve RMSE (bp) | 2Y Curve RMSE (bp) | 5Y Curve RMSE (bp) | 10Y Curve RMSE (bp) | 2s10s Spread RMSE (bp) | 2s5s10s Fly RMSE (bp) | Factor Forecast RMSE (bp) | Strategy Sharpe | Sortino Ratio | Max Drawdown (%) | Annual Turnover (lots) | Hit Rate (%) | PnL / DV01 ($) | PnL / Turnover ($/lot) | Gross PnL ($) | Trade Costs ($) | Roll Costs ($) | Trading Net PnL ($) | Cash Interest ($) | Collateral Net PnL ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Walk (Curve Benchmark) | Curve Benchmark | EVALUATED | 4,400 | 4.65 | 4.61 | 5.53 | 5.52 | 3.90 | 3.05 | 3.90 | N/A | N/A | 0.00 | 0.00 | N/A | 0.00 | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 2978444.26 | 2978444.26 |
| PCA / VAR(1) | Term Structure Factor Model | EVALUATED | 4,400 | 7.10 | 6.03 | 7.47 | 6.19 | 6.78 | 11.67 | 6.78 | 0.26 | 0.38 | -10.33 | 13910.90 | 46.67 | 224.49 | 9.24 | 3930038.30 | 1607707.00 | 77472.00 | 2244859.30 | 3594859.16 | 5839718.46 |
| AR(1) Baseline (Static NS) | AR(1) Baseline | EVALUATED | 4,400 | 12.46 | 10.32 | 14.93 | 11.85 | 19.31 | 28.13 | 19.31 | 0.09 | 0.13 | -18.15 | 2640.20 | 47.89 | 93.28 | 20.23 | 1339248.63 | 305131.38 | 101364.00 | 932753.26 | 3105990.64 | 4038743.90 |
| DNS + Kalman | Dynamic Term Structure Model | EVALUATED | 4,400 | 12.82 | 10.00 | 14.67 | 10.92 | 18.16 | 28.13 | 18.16 | 0.26 | 0.38 | -15.92 | 5810.50 | 48.59 | 265.14 | 26.13 | 3424304.68 | 671540.38 | 101352.00 | 2651412.31 | 3588492.75 | 6239905.06 |
| DNS + Kalman + Macro | Macro-Augmented DTSM | EVALUATED | 4,400 | 12.82 | 10.00 | 14.67 | 10.92 | 18.16 | 28.13 | 18.16 | 0.23 | 0.35 | -9.49 | 4040.20 | 48.20 | 140.16 | 19.87 | 1927351.71 | 466941.00 | 58768.00 | 1401642.71 | 3309057.50 | 4710700.21 |
| GBM | Machine Learning Baseline | EVALUATED | 4,400 | 12.91 | 9.95 | 13.42 | 8.56 | 15.14 | 28.11 | 15.14 | 0.18 | 0.26 | -17.55 | 5085.40 | 47.97 | 182.22 | 20.52 | 2510180.67 | 587742.69 | 100256.00 | 1822181.98 | 3309070.23 | 5131252.22 |
| DNS (60% Exposure Control) | Risk-Scaling Control (60% Exposure) | CONTROL (SCALED_DNS) | 4,400 | 12.82 | 10.00 | 14.67 | 10.92 | 18.16 | 28.13 | 18.16 | 0.26 | 0.38 | -9.29 | 3355.80 | 48.56 | 155.27 | 26.50 | 1999051.82 | 387844.12 | 58536.00 | 1552671.70 | 3339067.38 | 4891739.08 |
| Static NS (Residual-Preserving Diagnostic) | Diagnostic (Static NS Residual-Preserving) | DIAGNOSTIC | 4,400 | 4.69 | 4.67 | 5.56 | 5.54 | 3.92 | 3.05 | 3.92 | -0.28 | -0.40 | -1.47 | 457.60 | 46.02 | -25.80 | -32.29 | -198067.96 | 52860.00 | 7040.00 | -257967.96 | 2909591.23 | 2651623.27 |
| DNS + Kalman (Residual-Preserving Diagnostic) | Diagnostic (DNS Kalman Residual-Preserving) | DIAGNOSTIC | 4,400 | 4.69 | 4.67 | 5.56 | 5.54 | 3.92 | 3.05 | 3.92 | -0.29 | -0.41 | -1.41 | 323.60 | 46.68 | -26.38 | -46.69 | -219248.69 | 37365.62 | 7156.00 | -263770.31 | 2911831.67 | 2648061.35 |
| Cash Only (Strategy Benchmark) | Strategy Benchmark | BENCHMARK_ONLY | 4,400 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.00 | 0.00 | N/A | 0.00 | N/A | 0.00 | 0.00 | 0.00 | 0.00 | 2978444.26 | 2978444.26 |

---

## 7. Visual Diagnostics
- `reports/figures/gbm_shap_summary.png`: Displays top feature attribution drivers across Level, Slope, and Curvature.
- `reports/figures/gbm_feature_importance.png`: Aggregated feature importance across term-structure dimensions.
