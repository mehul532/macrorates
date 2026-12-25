# MacroRates: Macroeconomic Shocks, Dynamic Yield Curves, and Systematic Treasury Relative Value

[![tests](https://github.com/mehul532/macrorates/actions/workflows/tests.yml/badge.svg)](https://github.com/mehul532/macrorates/actions/workflows/tests.yml)

MacroRates studies how macroeconomic information propagates through the U.S. Treasury term structure. It compares statistical and structural yield-curve factor models, estimates latent dynamics with state-space methods, measures the term structure's response to macroeconomic shocks, and tests whether that response supports DV01-neutral Treasury relative-value strategies out of sample. So far it does not.

Treasury yields → term-structure estimation → latent Level/Slope/Curvature → state-space dynamics → macro shocks → curve response → relative-value signal → DV01-neutral trade → out-of-sample P&L + attribution

![Yield Curve Event Explorer Demo](reports/figures/yield_curve_event_explorer_demo.gif)

## Findings so far

Each figure below comes from a committed report in [`reports/`](reports/). The project makes no trading-profit claim.

| Question | What the committed reports show |
| :--- | :--- |
| How many factors drive the curve? | Three principal components explain 99.8% of the variance of yield levels and 92.0% of daily yield changes (2006–2026, 5,152 trading days). [`curve_summary_metrics.json`](reports/curve_summary_metrics.json) |
| Is Svensson worth two extra parameters? | It cuts in-sample fitting error from 5.84 to 2.84 bp, but predicts a tenor left out of the fit worse: 11.5 against 8.9 bp at the median (2000–2026). A few dates where its second hump runs off lift its mean to 34.4 bp, against 10.3 bp. Nelson–Siegel stays the core model; with the fixed decay used in the state-space model it fits to 10.5 bp. [`svensson_comparison_scorecard.json`](reports/svensson_comparison_scorecard.json) |
| Do state-space forecasts beat a random walk? | No. One-day-ahead RMSE is 5.3 bp for the random walk, 12.9 bp for two-step OLS + VAR(1) and 15.3 bp for the Kalman filter; the random walk also wins at 5 and 21 days. The model parameters are fitted on the full sample, and most of the gap is how closely three factors fit the curve, not how they are forecast. [`state_space_summary_metrics.json`](reports/state_space_summary_metrics.json) |
| Do macro surprises move the curve? | A one-standard-deviation CPI surprise moves the level factor by 1.17 bp on release day (HAC t = 3.3, 165 releases). One standard deviation is 0.13 percentage points of year-over-year CPI inflation, measured over the full sample. [`macro_summary_metrics.json`](reports/macro_summary_metrics.json) |
| Do the strategies make money? | Not measurably. Refitted every month over 4,400 trading days (2009–2026), five models trading the 2s10s spread have Sharpe ratios of 0.09 to 0.26 after costs, with a standard error of about 0.24. The Nelson–Siegel versions trade mostly their own misfit of the curve: with that taken out, their Sharpe ratios are −0.28 and −0.29. In the simpler backtest of [notebook 04](notebooks/04_systematic_relative_value_backtest.ipynb), one rule out of six ends above zero: a curvature z-score, at 0.43 with a standard error of about 0.22. [`walk_forward_metrics_scorecard.json`](reports/walk_forward_metrics_scorecard.json), [notebook 05](notebooks/05_walk_forward_regimes_and_robustness.ipynb) |
| Does the macro overlay add trading value? | No. In the same run its Sharpe ratio is 0.23, against 0.26 without it and 0.26 for a constant 60% position. It acted on 336 days. This is development evidence: the project's own gate also asks for survey values with verified timestamps and for tradable prices, which it does not have. [`ml_baseline_verdict.md`](reports/ml_baseline_verdict.md) |

The intraday futures study runs on a synthetic jump-diffusion generator rather than exchange data, so it tests the pipeline, not the market ([`intraday_verdict.md`](reports/intraday_verdict.md)).

---

## 1. Research Pipeline & Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   MacroRates Pipeline                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘
  [1] Market Data Ingestion
      ├── FRED Constant Maturity Treasury (CMT) Yields (DGS1MO - DGS30)
      ├── Fed Gürkaynak-Sack-Wright (GSW) Svensson Parametric Benchmark (Evaluation Only)
      └── Validation: Strict Gap Detection (Expected Holiday vs Discontinuity vs Unexpected)
                                   │
                                   ▼
  [2] Term-Structure Estimation & Parametric Curve Fitting
      ├── Diebold-Li Dynamic Nelson-Siegel (DNS) [Level, Slope, Curvature]
      ├── Svensson 6-Parameter Model (Curvature + Second Hump Factor)
      ├── Statistical Principal Component Analysis (PCA)
      └── Benchmark Comparison against GSW Ground Truth (Tracking Errors & Residuals)
                                   │
                                   ▼
  [3] State-Space Dynamics & Macroeconomic Shocks
      ├── Kalman Filter State-Space Estimation for Latent Yield Factors
      ├── Macro Nowcasting & Surprise Identification (CPI, NFP, FOMC / Fed Funds Surprises)
      └── Jordà Local Projections / Impulse Response Functions (IRFs)
                                   │
                                   ▼
  [4] Systematic Relative-Value Strategy & Execution
      ├── Curve Mispricing & Butterfly Dislocation Signals (2Y-5Y-10Y, 5Y-10Y-30Y)
      ├── Analytical DV01-Neutral Weighting & Duration Immunization
      ├── Synthetic Constant Maturity Treasury (CMT) DV01-Neutral Proxy
      └── Out-of-Sample Walk-Forward Backtesting & Risk Attribution
```

> [!NOTE]
> **Research integrity standards**:
> 1. **Synthetic CMT/DV01 Proxy vs. Executable Futures**:
>    The daily backtest engine (`src/macrorates/strategy/backtest.py`, `src/macrorates/backtest/walk_forward.py`) implements a **synthetic research proxy** using indicative Constant Maturity Treasury (CMT) closing quotes. CMT yields are built from indicative bid-side quotes taken near 3:30 PM ET and posted by about 6:00 PM ET, so they cannot be traded at that day's close. Live execution requires the dedicated CME futures execution model.
> 2. **Formal Forecast Protocol & Invalidation of Legacy Multipliers**:
>    Early scorecards used artificial scaling multipliers (`* 0.95`, etc.). They were withdrawn, and `walk_forward_metrics_scorecard.json` comes from a new run without them. Out-of-sample evaluation strictly enforces the `ForecastLedger` contract with genuine one-step rolling predictions, per-tenor observable curve RMSEs, and bit-for-bit invariance under future asymmetric perturbations.
> 3. **Observational vs. Causal Attribution**:
>    Machine learning TreeSHAP and Gini feature rankings represent statistical feature attributions within fitted decision trees. They are descriptive diagnostic metrics, not proofs of macroeconomic causal transmission mechanisms.
> 4. **Common-Sample Benchmark Discipline**:
>    Random Walk provides the unparameterized zero-increment curve benchmark. Cash-Only provides an unencumbered strategy capital benchmark ($0 turnover, $0 trading PnL, positive collateral interest).
> 5. **App Event Trade Display is Retrospective**:
>    The Streamlit Yield Curve Event Explorer (`app.py`) displays retrospective shock deformation on the day of high-profile macro announcements to visualize term-structure twists, NOT live execution fills.

---

## 2. Data Dictionary & Historical Discontinuities

### Constant Maturity Treasury (CMT) Yields vs. Raw Par Yields

It is crucial to distinguish between **Constant Maturity Treasury (CMT)** yields and **Raw Par Yields**:

- **Raw Par Yield**: The coupon rate at which a newly auctioned Treasury security would price exactly at par ($100 face value). These rates exist only on primary auction dates and only for the specific tenors issued by the Treasury.
- **Constant Maturity Treasury (CMT) Yield**: An interpolated par-equivalent yield calculated daily by the U.S. Department of the Treasury. The Treasury fits a curve through indicative bid-side quotes taken near 3:30 PM ET: a quasi-cubic Hermite spline until December 2021, a monotone convex curve since December 6, 2021. CMT yields reflect the theoretical yield of a security traded at par with *precisely* the fixed maturity specified (e.g., exactly 10.0 years) on every business day.

### Tenors, FRED Series, and Known Structural Discontinuities

| Tenor | FRED Series ID | Maturity ($\tau$) | Series Start | Known Discontinuities & Historical Context |
| :--- | :--- | :--- | :--- | :--- |
| **1-Month** | `DGS1MO` | $1/12 \approx 0.083$ yr | 2001-07-31 | Introduced in mid-2001 to reflect short-term cash management bill issuance. |
| **3-Month** | `DGS3MO` | $3/12 = 0.25$ yr | 1981-09-01 | Benchmark short-rate liquidity indicator. |
| **6-Month** | `DGS6MO` | $6/12 = 0.50$ yr | 1981-09-01 | Money market benchmark. |
| **1-Year** | `DGS1` | $1.0$ yr | 1962-01-02 | Uninterrupted post-1962 coverage. |
| **2-Year** | `DGS2` | $2.0$ yr | 1976-06-01 | Primary policy expectation anchor. |
| **3-Year** | `DGS3` | $3.0$ yr | 1962-01-02 | Benchmark intermediate tenor. |
| **5-Year** | `DGS5` | $5.0$ yr | 1962-01-02 | Intermediate liquidity anchor. |
| **7-Year** | `DGS7` | $7.0$ yr | 1969-07-01 | Interpolated intermediate belly tenor. |
| **10-Year**| `DGS10`| $10.0$ yr | 1962-01-02 | Global risk-free benchmark and duration anchor. |
| **20-Year**| `DGS20`| $20.0$ yr | 1993-10-01* | **Discontinued**: Dec 31, 1986 – Sep 30, 1993 (Treasury suspended 20Y bond). The series has no gap after that; new 20-year bonds were issued again from May 2020. |
| **30-Year**| `DGS30`| $30.0$ yr | 1977-02-15* | **Discontinued**: Feb 18, 2002 – Feb 9, 2006. The Treasury suspended 30-year bond issuance during federal budget surplus expectations. Reintroduced Feb 2006. |

### Federal Reserve Gürkaynak-Sack-Wright (GSW) Dataset

The Federal Reserve Board's GSW dataset (`feds200628.csv`) estimates daily zero-coupon yields, instantaneous forward rates, par yields, and 6-parameter Svensson functional parameters ($\beta_0, \beta_1, \beta_2, \beta_3, \tau_1, \tau_2$) from 1961 onward.

> [!IMPORTANT]
> **GSW is an Evaluation Benchmark, Not a Model Input**:
> In MacroRates, GSW parameters and zero yields are utilized strictly as an institutional ground-truth benchmark for out-of-sample grading and residual analysis of our own from-scratch Nelson-Siegel and state-space models.

---

## 3. Data Integrity & Missingness Classification Routine

Financial time-series research frequently falls victim to **silent forward-fill bias**, where missing dates (due to holidays, structural suspensions, or missing data) are filled forward, masking true market dynamics, causing spurious autocorrelation, and generating lookahead contamination.

MacroRates enforces strict gap detection that classifies every calendar date $t \in [T_{\text{start}}, T_{\text{end}}]$ into one of five mutually exclusive states:

1. **`TRADING_DAY`**: Valid market quote observed.
2. **`EXPECTED_HOLIDAY`**: Federal Reserve / SIFMA holiday (e.g. New Year's Day, Martin Luther King Jr. Day, Presidents' Day, Good Friday, Memorial Day, Juneteenth, Independence Day, Labor Day, Columbus Day, Veterans Day, Thanksgiving, Christmas Day, or national days of mourning).
3. **`SERIES_NOT_STARTED`**: Calendar date precedes the formal inception of the tenor series (e.g. DGS1MO prior to July 2001).
4. **`KNOWN_DISCONTINUITY`**: Statutorily documented Treasury issuance suspension (e.g. DGS30 between 2002-02-18 and 2006-02-09).
5. **`UNEXPECTED_GAP`**: A business day missing data with no authorized holiday or recognized structural suspension.

> [!CAUTION]
> **Zero Tolerance for Silent Forward-Fills**:
> A silent forward-fill across an unobserved date violates dataset integrity. The automated test suite executes smoke tests that deliberately inject unexpected gaps and forward-fills, failing immediately if detected.

---

## 4. Metadata Schema

The yield, GSW and macro-surprise panels in `data/processed/` are each accompanied by a metadata record (`.metadata.json`); the factor panel does not have one yet:

- `source`: Authoritative issuing entity (e.g., FRED, Federal Reserve Board).
- `retrieval_timestamp`: ISO 8601 UTC timestamp of data retrieval.
- `series`: List of identifiers and tenors.
- `units`: Measurement scale (e.g., `Percent per annum`).
- `frequency`: Sampling rate (e.g., `Business daily`).
- `first_observation`: Earliest available date in sample.
- `last_observation`: Most recent available date in sample.
- `missingness`: Comprehensive coverage audit (trading days, expected holidays, discontinuities, unexpected gaps).
- `transformation`: Explicit documentation of mathematical operations applied (e.g., none, basis point diffs).

---

## 5. Directory Layout

```
macrorates/
├── data/
│   ├── raw/
│   │   ├── fred/                # Raw FRED CMT CSV series (DGS1MO..DGS30)
│   │   ├── gsw/                 # Raw Federal Reserve GSW daily table
│   │   ├── macro/               # Consensus survey file goes here (not redistributed, no downloader)
│   │   └── futures/             # Empty: no futures prices are included
│   └── processed/
│       ├── yield_panel.parquet      # Harmonized, gap-checked CMT yield panel
│       ├── gsw_panel.parquet        # Cleaned GSW benchmark panel
│       ├── factor_panel.parquet     # Fitted NS, Kalman and PCA factors
│       ├── macro_surprises.parquet  # Economic release surprise panel
│       └── intraday_events/         # Cached event windows (provenance unverified; see intraday_verdict.md)
├── src/macrorates/              # The Python package
│   ├── curve/                   # Nelson-Siegel, Svensson, and PCA fitters
│   ├── state_space/             # Kalman filter, latent factor state-space estimation
│   ├── macro/                   # Macro surprises, local projections & dynamic factor model
│   ├── futures/                 # Contract roll methodology & duration/DV01
│   ├── strategy/                # Relative value signals & butterfly trades
│   ├── backtest/                # Walk-forward simulator, cost models & attribution
│   └── data/                    # Ingestion, gap detection, and metadata routines
├── notebooks/                   # Research walkthroughs with their results (07 and 08 need data you supply)
├── reports/                     # Performance summaries, factor attribution decks
├── scripts/                     # Command lines that rebuild the reports and figures
│   ├── generate_*_report.py     # Curve, state-space and macro metrics
│   ├── run_ml_baseline.py       # Walk-forward run, gradient boosting included, and its verdict
│   ├── run_svensson_empirical_evaluation.py
│   ├── run_intraday_event_study.py
│   └── estimate_state_space_models.py   # Regime-switching and Bayesian models
├── tests/                       # Pytest test suite (smoke tests, gap tests, regressions)
├── app.py                       # Interactive Streamlit "Yield Curve Event Explorer"
└── pyproject.toml
```

---

## 6. Quickstart & Installation

```bash
# Clone repository
git clone https://github.com/mehul532/macrorates.git
cd macrorates

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the package with test dependencies
pip install -e ".[dev]"

# Run the test suite (205 tests; 4 skip unless the local data caches or PyMC are present)
pytest

# Launch the interactive Streamlit Yield Curve Event Explorer
streamlit run app.py

# Rebuild a report, for example the walk-forward verdict (about 10 minutes; --quick only prints two folds)
python scripts/run_ml_baseline.py
```

---

## 7. Interactive Yield Curve Event Explorer (`app.py`)

The **Yield Curve Event Explorer** is an institutional single-screen dashboard enabling researchers and portfolio managers to inspect any macroeconomic release (CPI, Core CPI, Nonfarm Payrolls, Unemployment, FOMC Rate Decisions) and observe the end-to-end quantitative transmission mechanism:

$$\text{Macro Surprise } (S_{\text{ann}} / S_{\text{model}}) \longrightarrow \Delta\text{Yield Curve} \longrightarrow \Delta\text{Latent Factors } (L, S, C) \longrightarrow \text{DV01-Neutral Trade} \longrightarrow \text{P\&L Attribution}$$

### Key Features:
1. **Macro Announcement Shock**: Shows the consensus surprise ($S_{\text{ann}} = \frac{\text{Actual} - \text{Consensus}}{\hat{\sigma}}$), or a rolling model innovation ($S_{\text{model}}$) for releases without a survey value. In the committed panel $\hat{\sigma}$ is the full-sample standard deviation, so the sizes are descriptive, not what was known on the day.
2. **Term Structure Deformation**: Displays CMT market observations alongside fitted Nelson-Siegel smooth curves ($0.08\text{Y} \to 30\text{Y}$) before and after the event release, highlighting per-tenor basis-point shifts.
3. **Latent Dynamic Factors**: Decomposes the movement into Kalman-filtered Level, Slope, and Curvature shifts in basis points ($\Delta L, \Delta S, \Delta C$).
4. **Systematic Trade Construction**: Recommends integer futures contract allocations for 2s10s curve flattener/steepeners or 2s-5s-10s butterflies, checking that net DV01 stays within 5% of single-leg risk at fixed reference DV01s (\$38.38 ZT, \$45.18 ZF, \$85.23 ZN), not at the DV01 of that day's cheapest-to-deliver bond.
5. **Full P&L Attribution Chain**: Reconciles Gross Curve P&L, contract slippage, exchange fees, and cash interest.

### Curated Historical Presets:
Only four of the 143 FOMC rows have a non-zero surprise, each 25 bp, so every FOMC miss shows as ±5.98$\sigma$.

- **June 15, 2022**: Fed 75bp Shock Hike (+5.98$\sigma$ surprise). The 2-year fell 25 bp and the 10-year 16 bp, so 2s10s steepened by 9 bp and the flattener shown (-262 ZT / +118 ZN) lost money.
- **May 12, 2021**: CPI Inflation Breakout (+4.58$\sigma$ surprise). The 5-year rose 7 bp and the 10-year 5 bp while the 2-year stood still, so 2s10s steepened by 5 bp and the flattener shown lost money.
- **September 18, 2024**: Fed 50bp Jumbo Rate Cut (-5.98$\sigma$ dovish surprise). The 3-month fell 11 bp, but the 2-year rose 2 bp and the 10-year 5 bp; 2s10s steepened by 3 bp, in favour of the steepener shown.
- **June 5, 2020**: Post-Lockdown Jobs Rebound (+14.22$\sigma$ surprise). The 2-year rose 3 bp and the 10-year 9 bp, a 6 bp bear steepening against the flattener shown.

---

## 8. Research integrity standards

MacroRates implements rigorous research integrity standards to eliminate causal leakage, lookahead bias, and false equivalence:

1. **Formal Forecast Contracts & Zero Multipliers**:
   - Replaced unprincipled error scaling multipliers (`* 0.95`, `* 0.88`, etc.) with strict `ForecastRecord` and `ForecastLedger` tracking.
   - Unavailable or failed models strictly record `status=UNAVAILABLE` and cannot acquire numeric RMSE.
2. **True Rolling One-Step Forecasts & Canonical Tenors**:
   - Canonical 11-tenor mapping with boundary-safe origin-to-target evaluation ($t \to t+1$).
   - The walk-forward harness re-estimates the Kalman and state-space parameters inside each training window, with bounded diagonal VAR(1) transition priors. The state-space report in the findings table uses full-sample parameters.
3. **Point-in-Time Macro Surprises & Expanding Betas**:
   - Separated consensus announcement surprises ($S_{\text{ann}}$) from rolling model innovations ($S_{\text{model}}$).
   - The published panel divides each series by one constant, its full-sample standard deviation. That sets the unit of the event study, not its t-statistics. `python -m macrorates.macro.macro_surprises --from-panel` rebuilds the panel from the releases saved in it.
   - The walk-forward harness estimates macro betas on its training window only.
4. **Causal Machine Learning Factor Forecaster**:
   - Gradient-Boosted Model (GBM) with explicit backend selection (`sklearn`, `lightgbm`, `xgboost`).
   - Causal training slices with target maturity cutoff discipline; evaluated against true term structure targets with zero-increment predictor matching the Random Walk benchmark.
5. **Causal Strategy Accounting & Execution Timing**:
   - Reconciled portfolio signs: steepener signal $\to$ long short-end / short long-end.
   - Continuous daily trade ledger with initial entry costs at $t_0$, exact quarterly roll charges once per contract cycle (eliminating repeated day 20–27 charges), and unbundled cash collateral interest.
6. **End-to-End Invariance Tests & Auditable Provenance**:
   - Bit-for-bit invariance under future asymmetric tenor and macro perturbations (`tests/test_integrity_e2e.py`).
   - Independent ledger-based scoring reconciliation matching baseline tables.
   - Comprehensive Common-Sample Comparison Table including Random Walk (curve benchmark), AR(1) baseline, PCA/VAR, DNS+Kalman, DNS+Kalman+macro, GBM, and Cash-Only (strategy benchmark).
   - Git commit hash, run mode, seed, and data SHA-256 checksums embedded in the extended walk-forward scorecard.
