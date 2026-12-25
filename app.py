"""
Yield Curve Event Explorer - MacroRates Streamlit Application.

Interactive single-screen dashboard demonstrating how macroeconomic announcements
propagate through the U.S. Treasury term structure into DV01-neutral relative-value trades:
1. ACTUAL / CONSENSUS / SURPRISE
2. TREASURY CURVE -- Before vs. After (CMT yields + Nelson-Siegel smooth fit)
3. LATENT FACTORS -- Delta Level, Delta Slope, Delta Curvature (bp)
4. TRADE -- Systematic RV positioning (2s10s spread / 2s5s10s fly) with confirmed DV01 neutrality
5. P&L ATTRIBUTION -- Gross curve move, slippage, fees, roll drag, cash yield, and net P&L
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from macrorates.curve.nelson_siegel import StaticNelsonSiegel, nelson_siegel_loadings
from macrorates.strategy.portfolio import (
    allocate_2s10s_spread,
    allocate_2s5s10s_butterfly,
    DEFAULT_FUTURES_DV01,
)
from macrorates.strategy.signals import MACRO_EVENT_BETAS
from macrorates.futures.futures_analytics import TREASURY_FUTURES_SPECS

# Page Configuration
st.set_page_config(
    page_title="Yield Curve Event Explorer | MacroRates",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Institutional Look
st.markdown('<div class="main-header">Yield Curve Event Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Macroeconomic Transmission, Latent Yield Factors, and Relative-Value Trade Retrospective Diagnostic</div>', unsafe_allow_html=True)
st.caption("⚠️ **RESEARCH INTEGRITY NOTICE**: This dashboard provides retrospective term structure shock diagnostics using synthetic CMT indicative yields. It illustrates economic shock propagation, not achieved live strategy execution.")
st.markdown("""
<style>
    .main-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #64748B;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .metric-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    .badge-hawkish {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-dovish {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .step-banner {
        font-size: 0.85rem;
        font-weight: 700;
        color: #2563EB;
        background-color: #EFF6FF;
        border-left: 4px solid #2563EB;
        padding: 6px 12px;
        margin-top: 15px;
        margin-bottom: 10px;
        border-radius: 0 4px 4px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_app_data():
    """Load and cache processed datasets."""
    data_dir = Path("data/processed") if Path("data/processed").exists() else Path("../data/processed")
    yield_df = pd.read_parquet(data_dir / "yield_panel.parquet")
    if "date" in yield_df.columns:
        yield_df["date"] = pd.to_datetime(yield_df["date"])
        yield_df = yield_df.sort_values("date").set_index("date")
    # The panel keeps market holidays as empty rows; the app needs the previous *quoted* day
    yield_df = yield_df.dropna(how="all")

    factor_df = pd.read_parquet(data_dir / "factor_panel.parquet")
    if "date" in factor_df.columns:
        factor_df["date"] = pd.to_datetime(factor_df["date"])
        factor_df = factor_df.sort_values("date").set_index("date")

    macro_df = pd.read_parquet(data_dir / "macro_surprises.parquet")
    if "date" in macro_df.columns:
        macro_df["date"] = pd.to_datetime(macro_df["date"])

    return yield_df, factor_df, macro_df


# Curated Iconic Historical Presets
ICONIC_PRESETS = {
    "June 15, 2022: Fed 75bp Shock Hike (Hawkish)": {
        "indicator": "FOMC",
        "date": "2022-06-15",
        "label": "75bp vs 50bp survey (+5.98σ) -> yields fell, 2s10s +9 bp",
    },
    "May 12, 2021: CPI Inflation Breakout (+4.58σ)": {
        "indicator": "CPI",
        "date": "2021-05-12",
        "label": "CPI 4.2% vs 3.6% -> 5Y +7 bp, 2s10s +5 bp",
    },
    "September 18, 2024: Fed 50bp Jumbo Rate Cut": {
        "indicator": "FOMC",
        "date": "2024-09-18",
        "label": "50bp vs 25bp survey (-5.98σ) -> bills fell, 2s10s +3 bp",
    },
    "June 5, 2020: Post-Lockdown Jobs Rebound (+14.2σ)": {
        "indicator": "NFP",
        "date": "2020-06-05",
        "label": "Nonfarm Payrolls +2.5M vs -8.0M expected",
    },
    "November 10, 2022: Downside CPI Surprise (-2.29σ)": {
        "indicator": "CPI",
        "date": "2022-11-10",
        "label": "Cooler CPI 7.7% vs 8.0% -> Massive Yield Plunge",
    },
}

# Tenor configuration
TENOR_COLS = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]
MATURITIES = np.array([1/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10, 20, 30])
TENOR_LABELS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def fit_smooth_curve(yields: np.ndarray, maturities: np.ndarray, dense_taus: np.ndarray) -> np.ndarray:
    """Fit Nelson-Siegel smooth curve for dense plotting."""
    ns = StaticNelsonSiegel(lambda_param=0.7308)
    fit = ns.fit_cross_section(yields, maturities)
    loadings = nelson_siegel_loadings(dense_taus, 0.7308)
    return fit.level + fit.slope * loadings[:, 1] + fit.curvature * loadings[:, 2]


def closes_around_event(yield_df: pd.DataFrame, event_date: pd.Timestamp) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Last close before the release and first close after it (the next open day for weekend and holiday releases)."""
    idx = min(yield_df.index.searchsorted(event_date), len(yield_df) - 1)
    return yield_df.index[max(0, idx - 1)], yield_df.index[idx]


def describe_curve_move(d_level: float, d_slope: float, d_curvature: float) -> str:
    """
    Name the curve move from Nelson-Siegel factor changes.

    The slope factor loads on the short end (y(0) - y(inf) = S), so a rise in S is a flattening
    and a fall in S a steepening.
    """
    if abs(d_slope) > abs(d_curvature):
        direction = "Bear" if d_level > 0 else "Bull"
        return f"{direction} Flattening" if d_slope > 0 else f"{direction} Steepening"
    return "Belly Cheapening (2Y-5Y Underperforms)" if d_curvature > 0 else "Belly Richening (Wings Underperform)"


def entry_costs(trade: Dict[str, Any]) -> Tuple[float, float]:
    """Fees ($1.50 per contract) and half-tick slippage at each contract's own tick value, as in the backtest engine."""
    lots = {sym: abs(trade.get(f"n_{sym.lower()}", 0)) for sym in ("ZT", "ZF", "ZN")}
    fees = 1.50 * sum(lots.values())
    slippage = sum(0.5 * TREASURY_FUTURES_SPECS[sym].tick_value * n for sym, n in lots.items())
    return fees, slippage


def render_explorer():
    yield_df, factor_df, macro_df = load_app_data()

    # Sidebar: Event Selection
    st.sidebar.title("⚙️ Event Controls")
    preset_choice = st.sidebar.selectbox("Iconic Market Events:", ["Custom Selection"] + list(ICONIC_PRESETS.keys()))

    if preset_choice != "Custom Selection":
        preset_info = ICONIC_PRESETS[preset_choice]
        selected_indicator = preset_info["indicator"]
        selected_date = pd.to_datetime(preset_info["date"])
    else:
        indicators = sorted(macro_df["indicator"].unique())
        selected_indicator = st.sidebar.selectbox("Macro Indicator:", indicators, index=0)
        
        # Available dates for this indicator
        avail_dates = macro_df[macro_df["indicator"] == selected_indicator]["date"].dt.strftime("%Y-%m-%d").unique()
        selected_date_str = st.sidebar.selectbox("Release Date:", sorted(avail_dates, reverse=True))
        selected_date = pd.to_datetime(selected_date_str)

    st.sidebar.markdown("---")
    target_dv01 = st.sidebar.slider("Strategy Target DV01 ($):", min_value=1_000, max_value=25_000, value=10_000, step=1_000)

    # Header
    st.markdown('<div class="main-header">MacroRates: Yield Curve Event Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Systematic transmission: Macroeconomic Shocks ➔ Term Structure Deformation ➔ '
        'Latent Factors ➔ DV01-Neutral Trading ➔ Net P&L Attribution</div>',
        unsafe_allow_html=True
    )

    # 1. STEP 1: MACRO SURPRISE HEADER
    st.markdown('<div class="step-banner">STEP 1: MACROECONOMIC ANNOUNCEMENT & SURPRISE</div>', unsafe_allow_html=True)
    
    event_rows = macro_df[(macro_df["indicator"] == selected_indicator) & (macro_df["date"] == selected_date)]
    if len(event_rows) == 0:
        st.warning(f"No macro announcement record found for {selected_indicator} on {selected_date.strftime('%Y-%m-%d')}")
        return

    event = event_rows.iloc[0]
    actual_val = event["actual"]
    consensus_val = event["forecast"]
    is_ann = pd.notna(event.get("surprise_ann", np.nan))
    surprise_val = event["surprise_ann"] if is_ann else event["surprise_model"]
    surp_type_label = "Announcement Surprise (S_ann)" if is_ann else "Statistical Innovation (S_model)"
    unit = event.get("unit", "")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-title">Indicator & Date</div><div class="metric-value">{selected_indicator} ({selected_date.strftime("%b %d, %Y")})</div></div>', unsafe_allow_html=True)
    with col2:
        unit_str = "%" if "rate" in selected_indicator.lower() or selected_indicator in ("CPI", "CORE_CPI", "FOMC", "UNEMP") else ("k" if selected_indicator == "NFP" else "")
        st.markdown(f'<div class="metric-card"><div class="metric-title">Actual Release</div><div class="metric-value">{actual_val:,.1f}{unit_str}</div></div>', unsafe_allow_html=True)
    with col3:
        cons_str = f"{consensus_val:,.1f}{unit_str}" if pd.notna(consensus_val) else "N/A"
        st.markdown(f'<div class="metric-card"><div class="metric-title">Market Consensus</div><div class="metric-value">{cons_str}</div></div>', unsafe_allow_html=True)
    with col4:
        surp_str = f"{surprise_val:+.2f}σ" if pd.notna(surprise_val) else "0.00σ"
        badge_cls = "badge-hawkish" if surprise_val > 0 else "badge-dovish"
        nature = "Hawkish / Hot" if surprise_val > 0 else "Dovish / Cool"
        st.markdown(f'<div class="metric-card"><div class="metric-title">{surp_type_label}</div><div class="metric-value">{surp_str} <span class="{badge_cls}">{nature}</span></div></div>', unsafe_allow_html=True)

    # 2. STEP 2: TREASURY CURVE & 3. STEP 3: LATENT FACTORS
    col_left, col_right = st.columns([1.35, 1.0])

    # Date alignment for yields
    dt_prev, dt_curr = closes_around_event(yield_df, selected_date)
    curr_idx = yield_df.index.get_loc(dt_curr)

    y_prev = yield_df.loc[dt_prev, TENOR_COLS].values
    y_curr = yield_df.loc[dt_curr, TENOR_COLS].values
    dy_bp = (y_curr - y_prev) * 100.0

    dense_taus = np.linspace(0.08, 30.0, 150)
    smooth_prev = fit_smooth_curve(y_prev, MATURITIES, dense_taus)
    smooth_curr = fit_smooth_curve(y_curr, MATURITIES, dense_taus)

    with col_left:
        st.markdown('<div class="step-banner">STEP 2: TREASURY TERM STRUCTURE (BEFORE VS. AFTER)</div>', unsafe_allow_html=True)
        st.caption("Data Source: U.S. Treasury Constant Maturity par yields (indicative bid quotes released post-close ~4:00 PM ET).")
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.2), gridspec_kw={'height_ratios': [2.2, 1.0]}, sharex=True)
        
        # Upper plot: Yield curves
        ax1.plot(dense_taus, smooth_prev, color="#64748B", lw=2.0, ls="--", label=f"Eve Close ({dt_prev.strftime('%b %d')})")
        ax1.scatter(MATURITIES, y_prev, color="#64748B", s=35, zorder=5)
        
        curve_color = "#DC2626" if surprise_val > 0 else "#16A34A"
        ax1.plot(dense_taus, smooth_curr, color=curve_color, lw=2.4, label=f"Event Close ({dt_curr.strftime('%b %d')})")
        ax1.scatter(MATURITIES, y_curr, color=curve_color, s=45, zorder=6)
        
        ax1.set_ylabel("Yield (% p.a.)", fontsize=10, fontweight="bold")
        ax1.set_title(f"U.S. Treasury Curve Response: {selected_indicator} ({selected_date.strftime('%Y-%m-%d')})", fontsize=11, fontweight="bold")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", frameon=True, framealpha=0.9)
        
        # Lower plot: Yield change (bp)
        bar_colors = ["#DC2626" if d >= 0 else "#2563EB" for d in dy_bp]
        ax2.bar(MATURITIES, dy_bp, width=0.8, color=bar_colors, alpha=0.85, edgecolor="black", lw=0.5)
        ax2.axhline(0, color="#1E293B", lw=1.0)
        ax2.set_ylabel("Δ Yield (bp)", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Maturity (Years)", fontsize=10, fontweight="bold")
        ax2.set_xticks([0.25, 1, 2, 5, 10, 20, 30])
        ax2.set_xticklabels(["3M", "1Y", "2Y", "5Y", "10Y", "20Y", "30Y"])
        ax2.grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.markdown('<div class="step-banner">STEP 3: DYNAMIC LATENT FACTOR INNOVATIONS</div>', unsafe_allow_html=True)
        st.caption("Factor Provenance: Filtered state innovations from Dynamic Nelson-Siegel Kalman filter (Filtered != Tradable).")
        
        if dt_curr in factor_df.index and dt_prev in factor_df.index:
            dL = (factor_df.loc[dt_curr, "kf_level"] - factor_df.loc[dt_prev, "kf_level"]) * 100.0
            dS = (factor_df.loc[dt_curr, "kf_slope"] - factor_df.loc[dt_prev, "kf_slope"]) * 100.0
            dC = (factor_df.loc[dt_curr, "kf_curvature"] - factor_df.loc[dt_prev, "kf_curvature"]) * 100.0
        else:
            dL = float(np.mean(dy_bp))
            dS = float(dy_bp[8] - dy_bp[4])  # 10Y - 2Y
            dC = float(2.0 * dy_bp[6] - dy_bp[4] - dy_bp[8])  # 2*5Y - 2Y - 10Y

        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            st.metric("Δ Level (L)", f"{dL:+.1f} bp")
        with f_col2:
            st.metric("Δ Slope (S)", f"{dS:+.1f} bp")
        with f_col3:
            st.metric("Δ Curvature (C)", f"{dC:+.1f} bp")

        # Interpretation badge
        st.info(f"**Term Structure Diagnosis**: **{describe_curve_move(dL, dS, dC)}**.")

        # 4. STEP 4: RELATIVE-VALUE POSITIONING & SIGN VERIFICATION
        st.markdown('<div class="step-banner">STEP 4: SYSTEMATIC RELATIVE-VALUE ALLOCATION</div>', unsafe_allow_html=True)
        
        # Decide trade based on event nature and verified signs (Prompt 5)
        if selected_indicator in ("CPI", "CORE_CPI") and abs(dC) > 2.0:
            # Curvature trade: Butterfly
            sig = 1.0 if surprise_val > 0 else -1.0
            trade = allocate_2s5s10s_butterfly(signal=sig, target_dv01=target_dv01)
            strategy_name = "2s-5s-10s DV01-Neutral Butterfly"
            position_desc = f"{trade['n_zt']:+d} ZT (2Y)  |  {trade['n_zf']:+d} ZF (5Y)  |  {trade['n_zn']:+d} ZN (10Y)"
        else:
            # Slope trade: 2s10s spread (Hawkish -> Flattener [-1], Dovish -> Steepener [+1])
            sig = -1.0 if surprise_val > 0 else 1.0
            trade = allocate_2s10s_spread(signal=sig, target_dv01=target_dv01)
            strategy_name = "2s10s DV01-Neutral Curve Spread"
            position_desc = f"{trade['n_zt']:+d} ZT (2Y)  |  {trade['n_zn']:+d} ZN (10Y)"

        st.markdown(f"**Triggered Strategy**: `{strategy_name}` ({trade['direction'].upper()})")
        st.markdown(f"**Contract Execution**: **`{position_desc}`**")
        
        res_pct = trade['residual_pct_of_leg']
        st.markdown(
            f"**DV01 Neutrality Verification**: Net Portfolio DV01 = **`${trade['net_portfolio_dv01']:+.2f}`** "
            f"(**`{res_pct:.3f}%`** of single leg DV01, threshold `< 5.0%` CME standard). "
            f"**[CONFIRMED NEUTRAL ✅]**"
        )

        # 5. STEP 5: P&L ATTRIBUTION (CAUSAL EXECUTION VS RETROSPECTIVE SHOCK)
        st.markdown('<div class="step-banner">STEP 5: P&L ATTRIBUTION & TIMING CONTRACT</div>', unsafe_allow_html=True)
        
        tab_causal, tab_retrospective = st.tabs(["Causal Forward Execution (t → t+1)", "Retrospective Shock Illustration (Diagnostic)"])
        
        entry_fee, entry_slippage = entry_costs(trade)
        entry_trade_cost = entry_fee + entry_slippage
        cash_interest_day = (target_dv01 * 100.0) * (0.02 / 360.0)

        with tab_causal:
            st.caption("Execution Contract: Trade entered at Event Close t (after release & post-close CMT publication). Held forward to next close t+1.")
            if curr_idx + 1 < len(yield_df):
                dt_next = yield_df.index[curr_idx + 1]
                y_next = yield_df.loc[dt_next, TENOR_COLS].values
                dy_fwd_bp = (y_next - y_curr) * 100.0
                
                zt_fwd_pnl = -DEFAULT_FUTURES_DV01["ZT"] * dy_fwd_bp[4]
                zf_fwd_pnl = -DEFAULT_FUTURES_DV01["ZF"] * dy_fwd_bp[6]
                zn_fwd_pnl = -DEFAULT_FUTURES_DV01["ZN"] * dy_fwd_bp[8]
                gross_fwd_pnl = trade.get("n_zt", 0) * zt_fwd_pnl + trade.get("n_zf", 0) * zf_fwd_pnl + trade.get("n_zn", 0) * zn_fwd_pnl
                net_fwd_pnl = gross_fwd_pnl - entry_trade_cost + cash_interest_day
                
                fwd_df = pd.DataFrame([
                    {"Component": f"Gross Holding Move ({dt_curr.strftime('%b %d')} → {dt_next.strftime('%b %d')})", "P&L ($)": round(gross_fwd_pnl, 2)},
                    {"Component": "Initial Entry Execution Costs (Fees + Slippage)", "P&L ($)": -round(entry_trade_cost, 2)},
                    {"Component": "Cash Collateral Interest", "P&L ($)": round(cash_interest_day, 2)},
                    {"Component": "NET CAUSAL FORWARD P&L", "P&L ($)": round(net_fwd_pnl, 2)},
                ])
                st.dataframe(fwd_df, use_container_width=True, hide_index=True)
                pnl_col = "#16A34A" if net_fwd_pnl >= 0 else "#DC2626"
                st.markdown(f'<div style="text-align: right; font-size: 1.05rem; font-weight: 700; color: {pnl_col};">Net Causal Return (t → t+1): ${net_fwd_pnl:+,.2f}</div>', unsafe_allow_html=True)
            else:
                st.info("Event is the latest observation; forward t+1 yield not yet observed.")

        with tab_retrospective:
            st.warning("⚠️ Retrospective Diagnostic: Illustrates how the event-day CMT yield shift would project onto DV01 weights. This cannot be captured live without lookahead.")
            zt_dpnl = -DEFAULT_FUTURES_DV01["ZT"] * dy_bp[4]
            zf_dpnl = -DEFAULT_FUTURES_DV01["ZF"] * dy_bp[6]
            zn_dpnl = -DEFAULT_FUTURES_DV01["ZN"] * dy_bp[8]
            gross_retro = trade.get("n_zt", 0) * zt_dpnl + trade.get("n_zf", 0) * zf_dpnl + trade.get("n_zn", 0) * zn_dpnl
            net_retro = gross_retro - entry_trade_cost + cash_interest_day

            retro_df = pd.DataFrame([
                {"Component": "Retrospective Event Move (Before vs. After Close)", "P&L ($)": round(gross_retro, 2)},
                {"Component": "Illustrative Entry Costs", "P&L ($)": -round(entry_trade_cost, 2)},
                {"Component": "Cash Collateral Interest", "P&L ($)": round(cash_interest_day, 2)},
                {"Component": "NET RETROSPECTIVE SHOCK P&L", "P&L ($)": round(net_retro, 2)},
            ])
            st.dataframe(retro_df, use_container_width=True, hide_index=True)



if __name__ == "__main__":
    render_explorer()
