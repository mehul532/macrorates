"""
Unit tests for Streamlit App (app.py) data loading, curve smoothing, and event logic.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import (
    load_app_data,
    fit_smooth_curve,
    ICONIC_PRESETS,
    MATURITIES,
    TENOR_COLS,
)
from macrorates.strategy.portfolio import allocate_2s10s_spread, allocate_2s5s10s_butterfly

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_data_loading():
    """Verify load_app_data returns non-empty processed datasets."""
    yield_df, factor_df, macro_df = load_app_data()
    assert len(yield_df) > 1000
    assert len(factor_df) > 1000
    assert len(macro_df) > 500
    assert "DGS10" in yield_df.columns
    assert "kf_slope" in factor_df.columns
    assert "surprise_ann" in macro_df.columns


def test_smooth_curve_fitting():
    """Verify Nelson-Siegel smooth curve interpolates yields smoothly across tenors."""
    sample_yields = np.array([5.2, 5.0, 4.8, 4.5, 4.2, 4.0, 3.9, 3.8, 3.7, 3.9, 4.0])
    dense_taus = np.linspace(0.1, 30.0, 50)
    
    smooth = fit_smooth_curve(sample_yields, MATURITIES, dense_taus)
    assert len(smooth) == 50
    assert not np.isnan(smooth).any()
    # Check bounds reasonable
    assert np.all(smooth > 2.0) and np.all(smooth < 7.0)


def test_iconic_presets_exist_in_data():
    """Verify all curated iconic event dates exist in macro_surprises dataset."""
    _, _, macro_df = load_app_data()
    macro_df["date_str"] = macro_df["date"].dt.strftime("%Y-%m-%d")
    
    for preset_name, info in ICONIC_PRESETS.items():
        sub = macro_df[(macro_df["indicator"] == info["indicator"]) & (macro_df["date_str"] == info["date"])]
        assert len(sub) > 0, f"Preset {preset_name} date {info['date']} not found in data!"


def test_preset_names_quote_the_surprise_in_the_data():
    """A sigma written into a preset's name or label must be the one in the committed panel."""
    _, _, macro_df = load_app_data()
    for name, info in ICONIC_PRESETS.items():
        row = macro_df[(macro_df["indicator"] == info["indicator"]) & (macro_df["date"] == info["date"])].iloc[0]
        for quoted in re.findall(r"([+-]\d+\.\d+)σ", name + info["label"]):
            assert float(quoted) == pytest.approx(row["surprise_ann"], abs=0.05), name


def test_event_trade_dv01_neutrality():
    """Verify event trades triggered by app are confirmed DV01-neutral within 5%."""
    # 2s10s spread
    trade_spread = allocate_2s10s_spread(signal=1.0, target_dv01=10_000.0)
    assert trade_spread["is_dv01_neutral"] is True
    assert trade_spread["residual_pct_of_leg"] < 5.0
    
    # 2s5s10s fly
    trade_fly = allocate_2s5s10s_butterfly(signal=1.0, target_dv01=10_000.0)
    assert trade_fly["is_dv01_neutral"] is True
    assert trade_fly["residual_pct_of_leg"] < 5.0


@pytest.mark.parametrize(
    "release, before, after",
    [
        ("2022-06-15", "2022-06-14", "2022-06-15"),  # ordinary day
        ("2020-11-12", "2020-11-10", "2020-11-12"),  # day after Veterans Day
        ("2020-04-10", "2020-04-09", "2020-04-13"),  # CPI on Good Friday
        ("2020-03-15", "2020-03-13", "2020-03-16"),  # Sunday rate cut
    ],
)
def test_event_window_brackets_the_release(release, before, after):
    """The 'before' close precedes the release, the 'after' close follows it, and both are quoted."""
    from app import closes_around_event

    yield_df, _, _ = load_app_data()
    window = closes_around_event(yield_df, pd.Timestamp(release))
    assert window == (pd.Timestamp(before), pd.Timestamp(after))
    assert yield_df.loc[list(window), TENOR_COLS].notna().all().all()


def test_app_renders_a_release_next_to_a_holiday():
    """Selecting CPI of 12 November 2020 (the day after Veterans Day) used to raise."""
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.selectbox[1].select("CPI").run()
    at.sidebar.selectbox[2].select("2020-11-12").run()
    assert not at.exception


@pytest.mark.parametrize("preset", ["May 12, 2021", "June 5, 2020"])
def test_curve_diagnosis_agrees_with_the_observed_curve(preset):
    """On both dates the 10-year rose more than the 2-year: a bear steepening, not a flattening."""
    yield_df, _, _ = load_app_data()
    name = next(k for k in ICONIC_PRESETS if k.startswith(preset))
    day = yield_df.index.get_loc(pd.Timestamp(ICONIC_PRESETS[name]["date"]))
    move = yield_df.iloc[day] - yield_df.iloc[day - 1]
    assert move["DGS10"] > move["DGS2"] >= 0

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.selectbox[0].select(name).run()
    assert "Bear Steepening" in at.info[0].value


def test_app_entry_costs_match_the_backtest_engine():
    """ZT and ZF tick at $7.8125 and ZN at $15.625; the app must charge what the engine charges."""
    from app import entry_costs
    from macrorates.strategy.backtest import SyntheticDV01Backtest

    trade = allocate_2s5s10s_butterfly(signal=1.0, target_dv01=10_000.0)
    day = pd.date_range("2024-01-02", periods=2, freq="B")
    lots = pd.DataFrame({k: trade[k] for k in ("n_zt", "n_zf", "n_zn")}, index=day)
    flat = pd.DataFrame({"DGS2": 4.0, "DGS5": 4.0, "DGS10": 4.0}, index=day)
    engine = SyntheticDV01Backtest().run_strategy("entry", lots, flat)
    assert sum(entry_costs(trade)) == pytest.approx(engine.trade_ledger.total_trade_costs())
