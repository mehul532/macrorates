"""
Known-answer tests.

Each test compares one calculation with an independent one (a closed form, a sum done by hand, or the
same run with later data changed), so a wrong sign, a missing term or a look ahead fails here.
"""

import json

import numpy as np
import pandas as pd
import pytest

from macrorates.backtest.walk_forward import WalkForwardConfig, WalkForwardHarness
from macrorates.curve.nelson_siegel import nelson_siegel_loadings
from macrorates.futures.futures_analytics import (
    TREASURY_FUTURES_SPECS,
    DeliverableBond,
    calculate_contract_dv01_and_duration,
    calculate_conversion_factor,
)
from macrorates.macro.macro_surprises import MacroRegressionEngine, SurpriseEngine
from macrorates.model.ml_baseline import FactorFeatureEngineer
from macrorates.state_space.state_space import KalmanFilterSmoother
from macrorates.strategy.backtest import RelativeValueBacktestEngine
from macrorates.strategy.portfolio import allocate_2s10s_spread
from macrorates.strategy.signals import compute_dns_factor_signals, compute_slope_zscore_signals


def test_filter_smoother_and_likelihood_match_the_joint_gaussian():
    """States and quotes are jointly normal, so conditioning that one big normal gives the exact answer."""
    rng = np.random.default_rng(0)
    tenors, days, k = np.array([0.5, 2.0, 5.0, 10.0]), 6, 3
    mu = np.array([4.0, -1.0, 0.5])
    A = np.array([[0.95, 0.02, 0.0], [0.01, 0.9, 0.03], [0.0, -0.05, 0.8]])
    Q, R = np.diag([0.04, 0.09, 0.16]), np.diag([0.01, 0.02, 0.03, 0.04])
    load = nelson_siegel_loadings(tenors, 0.7308)
    quotes = load @ mu + rng.normal(0, 0.5, (days, len(tenors)))
    quotes[2, 1] = np.nan
    quotes[3] = np.nan

    cov = np.zeros((days * k, days * k))
    var = np.eye(k) * 10.0
    for s in range(days):
        block = var
        for t in range(s, days):
            cov[t * k:(t + 1) * k, s * k:(s + 1) * k] = block
            cov[s * k:(s + 1) * k, t * k:(t + 1) * k] = block.T
            block = A @ block
        var = A @ var @ A.T + Q
    H = np.kron(np.eye(days), load)
    quote_cov = H @ cov @ H.T + np.kron(np.eye(days), R)
    gap = (quotes - load @ mu).ravel()

    def states_given(last_day):
        seen = [i for i in range((last_day + 1) * len(tenors)) if not np.isnan(gap[i])]
        gain = cov @ H[seen].T @ np.linalg.inv(quote_cov[np.ix_(seen, seen)])
        return (np.tile(mu, days) + gain @ gap[seen]).reshape(days, k)

    res = KalmanFilterSmoother(tenors, 0.7308, mu, A, Q, R).filter_and_smooth(quotes)
    cols = ["level", "slope", "curvature"]
    filtered = np.array([states_given(t)[t] for t in range(days)])
    np.testing.assert_allclose(res.filtered_states[cols], filtered, atol=1e-8)
    np.testing.assert_allclose(res.smoothed_states[cols], states_given(days - 1), atol=1e-8)

    seen = np.flatnonzero(~np.isnan(gap))
    block = quote_cov[np.ix_(seen, seen)]
    loglik = -0.5 * (len(seen) * np.log(2 * np.pi) + np.linalg.slogdet(block)[1] + gap[seen] @ np.linalg.solve(block, gap[seen]))
    assert res.log_likelihood == pytest.approx(loglik, abs=1e-6)


def test_release_above_consensus_is_a_positive_surprise():
    releases = pd.DataFrame({"actual": [0.5, 0.1, 0.4], "forecast": [0.3, 0.2, 0.1]})
    raw, z, _ = SurpriseEngine.compute_announcement_surprise(releases)
    assert raw.tolist() == pytest.approx([0.2, -0.1, 0.3])
    assert z[2] > 0 > z[1]


def test_model_forecast_ignores_the_release_it_predicts():
    actual = 2.0 + 0.1 * np.random.default_rng(1).normal(size=30).cumsum()

    def forecast_of_last(values):
        error, _, _ = SurpriseEngine.compute_model_surprise(pd.DataFrame({"actual": values}), model_type="ar1")
        return values[-1] - error.iloc[-1]

    changed = actual.copy()
    changed[-1] += 1.0
    assert forecast_of_last(changed) == pytest.approx(forecast_of_last(actual), abs=1e-12)


def _ols_with_newey_west(y, X, lags):
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    u = y - X @ beta
    g = X * u[:, None]
    meat = g.T @ g
    for lag in range(1, lags + 1):
        c = g[lag:].T @ g[:-lag]
        meat += (1 - lag / (lags + 1)) * (c + c.T)
    plain = np.sqrt(np.diag(bread) * (u @ u) / (len(y) - X.shape[1]))
    return beta, np.sqrt(np.diag(bread @ meat @ bread)), plain


def test_contemporaneous_errors_are_newey_west():
    rng = np.random.default_rng(3)
    x, e = np.zeros(400), np.zeros(400)
    for t in range(1, 400):
        x[t], e[t] = 0.8 * x[t - 1] + rng.normal(), 0.8 * e[t - 1] + rng.normal()
    y = 1.0 + 0.5 * x + e
    beta, hac, plain = _ols_with_newey_west(y, np.column_stack([np.ones(400), x]), 5)
    assert hac[1] > 1.3 * plain[1], "the sample must tell the two apart"
    res = MacroRegressionEngine.run_contemporaneous_regression(pd.DataFrame({"d": y, "s": x}), "d", "s", maxlags=5)
    assert (res["beta"], res["hac_se"]) == pytest.approx((beta[1], hac[1]), abs=6e-4)


def test_headline_cpi_response_recomputed_by_hand():
    """The README's 1.17 bp, from the committed panels, without the project's regression code."""
    factors = pd.read_parquet("data/processed/factor_panel.parquet")[["date", "kf_level"]].sort_values("date").reset_index(drop=True)
    macro = pd.read_parquet("data/processed/macro_surprises.parquet")
    level = factors["kf_level"].to_numpy() * 100.0
    row_of = {d: i for i, d in enumerate(factors["date"])}
    cpi = macro[(macro["indicator"] == "CPI") & macro["surprise_ann"].notna() & macro["date"].isin(row_of)]
    i = np.array([row_of[d] for d in cpi["date"]])
    X = np.column_stack([np.ones(len(i)), cpi["surprise_ann"], level[i - 1] - level[i - 2], level[i - 2] - level[i - 3]])
    beta, hac, _ = _ols_with_newey_west(level[i] - level[i - 1], X, 1)

    res = MacroRegressionEngine.run_local_projections(factors, macro, "CPI", "kf_level", "surprise_ann", horizons=[0]).iloc[0]
    with open("reports/macro_summary_metrics.json", encoding="utf-8") as f:
        printed = json.load(f)["cpi_irf_announcement"][0]
    for r in (res, printed):
        assert (r["beta"], r["hac_se"]) == pytest.approx((beta[1], hac[1]), abs=6e-4)
        assert r["n_obs"] == len(i)


def test_dns_signal_bets_on_a_steeper_curve_when_the_slope_factor_is_high():
    two, ten = nelson_siegel_loadings(np.array([2.0, 10.0]), 0.7308)
    assert ten[1] < two[1], "a higher slope factor means a flatter 2s10s"
    factors = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=61),
        "kf_slope": np.r_[np.tile([-1.0, -1.2], 30), 1.0],
        "kf_curvature": 0.0,
    })
    signal = compute_dns_factor_signals(factors)["signal_2s10s_dns"].iloc[-1]
    assert signal > 0.5
    trade = allocate_2s10s_spread(signal=signal, target_dv01=10_000.0)
    assert trade["n_zt"] > 0 > trade["n_zn"]


def test_zscore_signals_ignore_later_days():
    rng = np.random.default_rng(5)
    walk = rng.normal(0, 0.05, (200, 3)).cumsum(axis=0) + [2.0, 3.0, 4.0]
    yields = pd.DataFrame(walk, columns=["DGS2", "DGS5", "DGS10"], index=pd.bdate_range("2023-01-02", periods=200))
    later = yields.copy()
    later.iloc[150:] += [1.5, -0.7, 0.2]
    a, b = (compute_slope_zscore_signals(y.rename_axis("date").reset_index()).iloc[:150] for y in (yields, later))
    signals = [c for c in a if c.startswith("signal")]
    assert signals
    np.testing.assert_allclose(a[signals], b[signals], atol=1e-12)


def test_idle_cash_earns_one_day_of_act_360_interest():
    dates = pd.to_datetime(["2024-03-05", "2024-03-06"])
    no_position = pd.DataFrame({"n_zt": [0, 0], "n_zn": [0, 0]}, index=dates)
    yields = pd.DataFrame({"DGS2": 4.0, "DGS10": 4.0, "DGS3MO": 3.6}, index=dates)
    res = RelativeValueBacktestEngine(initial_capital=1_000_000.0).run_strategy("Cash", no_position, yields)
    assert res.pnl_components["cash_interest"].sum() == pytest.approx(1_000_000.0 * 0.036 / 360)


def test_release_after_the_close_counts_for_the_next_trading_day():
    days = pd.bdate_range("2024-03-04", periods=5)
    releases = pd.DataFrame({
        "date": [days[1], days[1]],
        "timestamp": ["2024-03-05 14:00:00", "2024-03-05 17:00:00"],
        "indicator": ["FOMC", "FOMC"],
    })
    out = FactorFeatureEngineer.align_macro_events_to_decisions(releases, days)
    assert out["effective_decision_date"].tolist() == [days[1], days[2]]


def test_forecasts_ignore_later_quotes_in_the_same_test_window():
    yields = pd.read_parquet("data/processed/yield_panel.parquet").iloc[-400:].reset_index(drop=True)
    factors = pd.read_parquet("data/processed/factor_panel.parquet").iloc[-400:].reset_index(drop=True)
    macro = pd.read_parquet("data/processed/macro_surprises.parquet")
    cut = yields["date"].iloc[252 + 20]
    later = yields.copy()
    for n, tenor in enumerate(c for c in yields if c.startswith("DGS")):
        later.loc[later["date"] >= cut, tenor] += 0.1 * (n + 1)

    def forecasts_before_the_cut(y):
        cfg = WalkForwardConfig(train_window_days=252, refit_frequency_days=42)
        ledger = WalkForwardHarness(y, factors, macro, config=cfg).run_walk_forward_evaluation(max_folds=1)["forecast_ledger"].to_dataframe()
        ledger = ledger[(ledger["target_type"] == "yield_curve") & (pd.to_datetime(ledger["origin_timestamp"]) < cut)]
        return ledger.set_index(["model_id", "target_timestamp", "target_name"])["forecast"].astype(float)

    a, b = forecasts_before_the_cut(yields), forecasts_before_the_cut(later)
    assert {"Random_Walk", "PCA_VAR", "Static_NS", "DNS_Kalman"} <= set(a.dropna().index.get_level_values("model_id"))
    pd.testing.assert_series_equal(a, b, check_exact=False, rtol=0, atol=1e-12)


def test_conversion_factor_between_quarters_by_hand():
    # CME formula for a 6% note with 10 years 3 months left: 1.03**-0.5 * 1.03 - 0.03 / 2
    assert calculate_conversion_factor(0.06, "2034-06-01", "2024-03-01", "ZN") == round(1.03**0.5 - 0.015, 4)
    # ZN rounds 10 years 5 months down to 10 years 3 months
    down = [calculate_conversion_factor(0.04, maturity, "2024-03-01", "ZN") for maturity in ("2034-06-01", "2034-08-01")]
    assert down[0] == down[1]


def test_contract_dv01_is_the_bond_dv01_divided_by_its_conversion_factor():
    note = DeliverableBond("TEST", 0.04, "2034-05-15", 98.0, 0.0425)
    spec = TREASURY_FUTURES_SPECS["ZN"]
    own, _ = calculate_contract_dv01_and_duration(note, 1.0, spec, as_of_date="2024-06-01")
    per_contract, _ = calculate_contract_dv01_and_duration(note, 0.8, spec, as_of_date="2024-06-01")
    assert per_contract == pytest.approx(own / 0.8, abs=2e-3)
