"""
Indian Equity Portfolio Analytics Dashboard
Redesigned light, fluid Streamlit frontend.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from data_fetcher import fetch_price_history, fetch_benchmark, validate_tickers
from risk_metrics import (
    daily_returns, summary_table, portfolio_returns,
    annualized_return, annualized_volatility, sharpe_ratio,
    max_drawdown, correlation_matrix, INDIA_RISK_FREE_RATE,
)

st.set_page_config(
    page_title="EquityFlow | Indian Portfolio Analytics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ITC.NS"]

# ---------------------------------------------------------------------------
# Visual system
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --bg: #f6faf9;
    --surface: rgba(255,255,255,0.88);
    --surface-solid: #ffffff;
    --primary: #3f7c78;
    --primary-dark: #285f5b;
    --primary-soft: #e7f3f1;
    --blue: #6e9fc1;
    --lavender: #9b91c7;
    --peach: #dca77b;
    --danger: #c96f74;
    --text: #1e3433;
    --muted: #708381;
    --border: rgba(73, 122, 118, 0.13);
    --shadow: 0 10px 35px rgba(42, 88, 84, 0.07);
}

html { scroll-behavior: smooth; }

.stApp {
    background:
        radial-gradient(circle at 8% 4%, rgba(191, 229, 220, .36), transparent 27%),
        radial-gradient(circle at 94% 12%, rgba(210, 224, 241, .42), transparent 26%),
        linear-gradient(145deg, #f9fcfb 0%, #f3f8f7 55%, #f8fafc 100%);
    color: var(--text);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -0.035em;
}

p, div, label, input, textarea, button {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: rgba(249, 252, 251, 0.94);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.3rem;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    letter-spacing: -0.025em;
}

[data-testid="stSidebar"] hr {
    border-color: var(--border);
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 2.3rem 2.5rem;
    margin-bottom: 1.7rem;
    border-radius: 28px;
    background:
        linear-gradient(120deg, rgba(255,255,255,.94), rgba(235,247,244,.88));
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    animation: fadeUp .65s ease-out both;
}

.hero::after {
    content: "";
    position: absolute;
    width: 270px;
    height: 270px;
    right: -70px;
    top: -105px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(102,171,161,.22), rgba(130,169,207,.13));
    filter: blur(2px);
}

.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    padding: .42rem .75rem;
    border-radius: 999px;
    background: var(--primary-soft);
    color: var(--primary-dark);
    font-size: .77rem;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
    margin-bottom: .9rem;
}

.hero h1 {
    position: relative;
    z-index: 1;
    margin: 0;
    max-width: 760px;
    font-size: clamp(2.1rem, 4vw, 3.5rem);
    line-height: 1.04;
}

.hero p {
    position: relative;
    z-index: 1;
    max-width: 720px;
    margin: .9rem 0 0;
    color: var(--muted);
    font-size: 1.05rem;
    line-height: 1.65;
}

.section-head {
    margin: 2.2rem 0 1rem;
    animation: fadeUp .55s ease-out both;
}

.section-head h2 {
    font-size: 1.42rem;
    margin: 0 0 .25rem;
}

.section-head p {
    margin: 0;
    color: var(--muted);
    font-size: .9rem;
}

.kpi-card {
    min-height: 150px;
    padding: 1.3rem 1.35rem;
    border-radius: 22px;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: 0 7px 25px rgba(42, 88, 84, .055);
    backdrop-filter: blur(10px);
    transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
    animation: fadeUp .55s ease-out both;
}

.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 14px 34px rgba(42, 88, 84, .10);
    border-color: rgba(63, 124, 120, .25);
}

.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1rem;
}

.kpi-label {
    color: var(--muted);
    font-size: .84rem;
    font-weight: 600;
}

.kpi-icon {
    width: 36px;
    height: 36px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: var(--primary-soft);
    font-size: 1rem;
}

.kpi-value {
    color: var(--text);
    font-family: 'Manrope', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -.045em;
}

.kpi-note {
    margin-top: .35rem;
    color: var(--muted);
    font-size: .75rem;
}

.chart-card {
    padding: .5rem .7rem .25rem;
    margin-bottom: 1rem;
    border-radius: 24px;
    background: rgba(255,255,255,.72);
    border: 1px solid var(--border);
    box-shadow: 0 8px 28px rgba(42, 88, 84, .05);
    animation: fadeUp .65s ease-out both;
}

.empty-state {
    text-align: center;
    padding: 4.5rem 2rem;
    border-radius: 28px;
    background: rgba(255,255,255,.72);
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
    animation: fadeUp .65s ease-out both;
}

.empty-icon {
    width: 72px;
    height: 72px;
    display: grid;
    place-items: center;
    margin: 0 auto 1.1rem;
    border-radius: 22px;
    background: linear-gradient(135deg, #e1f1ed, #edf3fa);
    font-size: 2rem;
}

.empty-state h3 {
    margin-bottom: .4rem;
    font-size: 1.35rem;
}

.empty-state p {
    max-width: 530px;
    margin: auto;
    color: var(--muted);
    line-height: 1.65;
}

.sidebar-brand {
    padding: .4rem 0 1rem;
}

.sidebar-brand strong {
    font-family: 'Manrope', sans-serif;
    font-size: 1.25rem;
    color: var(--text);
}

.sidebar-brand span {
    display: block;
    margin-top: .25rem;
    color: var(--muted);
    font-size: .8rem;
}

.stButton > button {
    border: 0 !important;
    border-radius: 14px !important;
    background: linear-gradient(135deg, #4f8e88, #39746f) !important;
    color: white !important;
    font-weight: 700 !important;
    min-height: 48px;
    box-shadow: 0 7px 20px rgba(63, 124, 120, .19);
    transition: transform .2s ease, box-shadow .2s ease !important;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 11px 25px rgba(63, 124, 120, .26);
}

.stTextArea textarea,
.stNumberInput input,
[data-baseweb="select"] > div {
    border-radius: 12px !important;
    border-color: var(--border) !important;
    background: rgba(255,255,255,.85) !important;
}

[data-testid="stDataFrame"] {
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid var(--border);
}

[data-testid="stAlert"] {
    border-radius: 16px;
}

div[data-testid="stRadio"] > div {
    gap: .45rem;
}


/* ------------------------------------------------------------------
   Sidebar readability + polish fix
   ------------------------------------------------------------------ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f7fbfa 0%, #eef7f5 100%) !important;
    border-right: 1px solid rgba(63, 124, 120, 0.16) !important;
    box-shadow: 8px 0 30px rgba(42, 88, 84, 0.05);
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.4rem 1.15rem 2rem !important;
}

/* Force readable dark text throughout the sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #203c39 !important;
}

[data-testid="stSidebar"] .sidebar-brand {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(63, 124, 120, 0.13);
    border-radius: 18px;
    padding: 1rem 1rem .9rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 7px 24px rgba(42, 88, 84, 0.055);
}

[data-testid="stSidebar"] .sidebar-brand strong {
    color: #234c48 !important;
    font-size: 1.3rem;
}

[data-testid="stSidebar"] .sidebar-brand span {
    color: #6b817e !important;
    margin-top: .3rem;
}

/* Field labels */
[data-testid="stSidebar"] label p {
    color: #395b58 !important;
    font-weight: 650 !important;
    font-size: .86rem !important;
}

/* Text area */
[data-testid="stSidebar"] textarea {
    background: #ffffff !important;
    color: #203c39 !important;
    -webkit-text-fill-color: #203c39 !important;
    border: 1px solid rgba(63, 124, 120, 0.20) !important;
    border-radius: 14px !important;
    caret-color: #3f7c78 !important;
    box-shadow: 0 4px 15px rgba(42, 88, 84, 0.035) !important;
}

[data-testid="stSidebar"] textarea:focus {
    border-color: #609892 !important;
    box-shadow: 0 0 0 3px rgba(79, 142, 136, .12) !important;
}

[data-testid="stSidebar"] textarea::placeholder {
    color: #849693 !important;
    opacity: 1 !important;
}

/* Select box */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid rgba(63, 124, 120, 0.20) !important;
    color: #203c39 !important;
    border-radius: 14px !important;
    min-height: 46px;
}

[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: #203c39 !important;
    -webkit-text-fill-color: #203c39 !important;
}

/* Number input */
[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
    background: #ffffff !important;
    color: #203c39 !important;
    -webkit-text-fill-color: #203c39 !important;
    border-color: rgba(63, 124, 120, 0.20) !important;
}

[data-testid="stSidebar"] [data-testid="stNumberInput"] button {
    background: #e8f3f1 !important;
    border-color: rgba(63, 124, 120, 0.14) !important;
}

[data-testid="stSidebar"] [data-testid="stNumberInput"] button svg {
    fill: #315f5b !important;
    color: #315f5b !important;
}

/* Radio controls */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    background: rgba(255,255,255,.66);
    border: 1px solid rgba(63, 124, 120, 0.12);
    padding: .55rem .7rem;
    border-radius: 14px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: .2rem 0;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #294b48 !important;
}

/* Dividers */
[data-testid="stSidebar"] hr {
    border-color: rgba(63, 124, 120, 0.14) !important;
    margin: 1.35rem 0 !important;
}

/* Sidebar headings */
[data-testid="stSidebar"] h2 {
    font-size: 1.35rem !important;
    margin-bottom: .9rem !important;
}

[data-testid="stSidebar"] h3 {
    font-size: 1.05rem !important;
    margin-bottom: .25rem !important;
}

/* Main CTA */
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #568f89, #356e69) !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border-radius: 14px !important;
    min-height: 50px !important;
    box-shadow: 0 8px 22px rgba(53, 110, 105, .20) !important;
}

[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span,
[data-testid="stSidebar"] .stButton > button div {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Slider text and track */
[data-testid="stSidebar"] [data-testid="stSlider"] {
    padding-bottom: .35rem;
}

[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background-color: #4f8e88 !important;
}

/* Sidebar caption */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #718582 !important;
}

/* Hide the default sidebar collapse control visual clutter only on wide screens */
@media (min-width: 900px) {
    [data-testid="stSidebar"] {
        min-width: 290px !important;
        width: 290px !important;
    }
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 800px) {
    .hero { padding: 1.6rem; border-radius: 22px; }
    .block-container { padding-top: 1rem; }
}
</style>
""", unsafe_allow_html=True)


def section_header(title, subtitle):
    st.markdown(
        f"""<div class="section-head">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def kpi_card(label, value, icon, note):
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon">{icon}</span>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def apply_chart_style(fig, height=430):
    fig.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=38, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="DM Sans", color="#526866"),
        hoverlabel=dict(
            bgcolor="white",
            font_size=13,
            font_family="DM Sans",
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            linecolor="rgba(73,122,118,.10)",
        ),
        yaxis=dict(
            gridcolor="rgba(73,122,118,.08)",
            zeroline=False,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="eyebrow">🌿 Portfolio intelligence</div>
    <h1>See your investments with greater clarity.</h1>
    <p>Explore the risk, return and diversification of your NSE equity portfolio,
    benchmarked against the Nifty 50 in one calm, intuitive workspace.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <strong>🌿 EquityFlow</strong>
        <span>Indian portfolio analytics</span>
    </div>
    """, unsafe_allow_html=True)

    st.header("Portfolio setup")

    ticker_input = st.text_area(
        "NSE tickers",
        value=", ".join(DEFAULT_TICKERS),
        height=95,
        help="Enter comma-separated Yahoo Finance symbols using the .NS suffix.",
    )
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

    period = st.selectbox(
        "History period",
        ["6mo", "1y", "2y", "5y"],
        index=2,
    )

    risk_free_rate = st.number_input(
        "Annual risk-free rate",
        min_value=0.0,
        max_value=0.20,
        value=INDIA_RISK_FREE_RATE,
        step=0.001,
        format="%.3f",
        help="Used to calculate the Sharpe ratio.",
    )

    st.divider()
    st.subheader("Portfolio weights")
    st.caption("Start equal-weighted or create your own allocation.")

    weight_mode = st.radio(
        "Weighting method",
        ["Equal weight", "Custom weight"],
        horizontal=False,
        label_visibility="collapsed",
    )

    custom_weights = {}
    if weight_mode == "Custom weight" and tickers:
        for t in tickers:
            default_val = round(100 / len(tickers))
            custom_weights[t] = st.slider(
                t.replace(".NS", ""),
                0,
                100,
                int(default_val),
                key=f"w_{t}",
            )

    st.write("")
    run_button = st.button(
        "Analyze portfolio  →",
        type="primary",
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
if run_button or "prices" in st.session_state:

    if run_button:
        with st.spinner("Gathering market data and building your analysis..."):
            prices = fetch_price_history(tickers, period=period)
            benchmark = fetch_benchmark(period=period)
            fetched, failed = validate_tickers(prices, tickers)
            st.session_state["prices"] = prices[fetched] if fetched else pd.DataFrame()
            st.session_state["benchmark"] = benchmark
            st.session_state["failed"] = failed
            st.session_state["fetched"] = fetched

    prices = st.session_state.get("prices", pd.DataFrame())
    benchmark = st.session_state.get("benchmark", pd.Series(dtype=float))
    failed = st.session_state.get("failed", [])
    fetched = st.session_state.get("fetched", [])

    if failed:
        st.warning(f"Could not fetch: {', '.join(failed)}. Check the ticker symbols and try again.")

    if prices.empty:
        st.error("No valid price data was found. Check your ticker list and try again.")
        st.stop()

    if weight_mode == "Custom weight" and custom_weights:
        total = sum(custom_weights.get(t, 0) for t in fetched)
        weights = (
            {t: custom_weights.get(t, 0) / total for t in fetched}
            if total > 0
            else {t: 1 / len(fetched) for t in fetched}
        )
    else:
        weights = {t: 1 / len(fetched) for t in fetched}

    rets = daily_returns(prices)
    port_rets = portfolio_returns(rets, weights)
    port_cumulative = (1 + port_rets).cumprod()
    bench_rets = benchmark.pct_change().dropna()
    bench_cumulative = (1 + bench_rets).cumprod()

    # KPI overview
    section_header(
        "Portfolio overview",
        "A quick snapshot of your portfolio's historical risk and return profile.",
    )

    ann_return = annualized_return(port_rets)
    ann_vol = annualized_volatility(port_rets)
    sharpe = sharpe_ratio(port_rets, risk_free_rate)
    max_dd = max_drawdown(port_cumulative)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Annualized return", f"{ann_return*100:.2f}%", "↗", "Compounded yearly performance")
    with c2:
        kpi_card("Annualized volatility", f"{ann_vol*100:.2f}%", "≈", "Historical price variability")
    with c3:
        kpi_card("Sharpe ratio", f"{sharpe:.2f}", "✦", "Return earned per unit of risk")
    with c4:
        kpi_card("Maximum drawdown", f"{max_dd*100:.2f}%", "↘", "Largest historical peak-to-trough fall")

    # Performance
    section_header(
        "Growth over time",
        "Compare the cumulative growth of ₹1 invested in your portfolio against the Nifty 50.",
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=port_cumulative.index,
        y=port_cumulative.values,
        name="Your portfolio",
        mode="lines",
        line=dict(width=3, color="#4f8e88", shape="spline", smoothing=0.65),
        fill="tozeroy",
        fillcolor="rgba(79,142,136,.07)",
    ))
    if not bench_cumulative.empty:
        fig.add_trace(go.Scatter(
            x=bench_cumulative.index,
            y=bench_cumulative.values,
            name="Nifty 50",
            mode="lines",
            line=dict(width=2, color="#83a8c3", dash="dot", shape="spline", smoothing=0.55),
        ))

    fig.update_layout(
        hovermode="x unified",
        yaxis_title="Growth of ₹1 invested",
        xaxis_title=None,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    apply_chart_style(fig, 450)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

    # Drawdown
    section_header(
        "Drawdown journey",
        "Understand how far the portfolio fell from previous peaks during difficult periods.",
    )

    running_max = port_cumulative.cummax()
    drawdown_series = (port_cumulative - running_max) / running_max

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=drawdown_series.index,
        y=drawdown_series.values * 100,
        name="Drawdown",
        mode="lines",
        fill="tozeroy",
        line=dict(width=2.3, color="#c97d7f", shape="spline", smoothing=0.55),
        fillcolor="rgba(201,125,127,.12)",
    ))
    fig_dd.update_layout(
        yaxis_title="Drawdown (%)",
        xaxis_title=None,
        showlegend=False,
        hovermode="x unified",
    )
    apply_chart_style(fig_dd, 380)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.plotly_chart(fig_dd, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

    # Stock metrics
    section_header(
        "Stock-level risk metrics",
        "See how each holding contributes to the overall risk and return characteristics of your portfolio.",
    )

    summary = summary_table(prices, benchmark, risk_free_rate)
    display = summary.copy()
    display["Annualized Return"] = (display["Annualized Return"] * 100).round(2).astype(str) + "%"
    display["Annualized Volatility"] = (display["Annualized Volatility"] * 100).round(2).astype(str) + "%"
    display["Max Drawdown"] = (display["Max Drawdown"] * 100).round(2).astype(str) + "%"
    display["Sharpe Ratio"] = display["Sharpe Ratio"].round(2)
    display["Beta (vs Nifty 50)"] = display["Beta (vs Nifty 50)"].round(2)
    st.dataframe(display, use_container_width=True)

    # Diversification
    section_header(
        "Diversification map",
        "Lower correlation between holdings can help reduce concentration risk.",
    )

    corr = correlation_matrix(rets)
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale=[
            [0.0, "#dcebf3"],
            [0.5, "#f9fbfa"],
            [1.0, "#78aaa4"],
        ],
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(coloraxis_colorbar=dict(title="Correlation"))
    apply_chart_style(fig_corr, 450)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.plotly_chart(fig_corr, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

    # Allocation
    section_header(
        "Portfolio allocation",
        "A visual breakdown of how your capital is distributed across current holdings.",
    )

    weights_df = pd.DataFrame({
        "Ticker": [ticker.replace(".NS", "") for ticker in weights.keys()],
        "Weight": list(weights.values()),
    })

    fig_pie = px.pie(
        weights_df,
        names="Ticker",
        values="Weight",
        hole=0.64,
        color_discrete_sequence=[
            "#4f8e88", "#7da7c2", "#9d94c6",
            "#d4a27e", "#8eb99d", "#b9a6c8",
            "#72a9a3", "#a7bfd0",
        ],
    )
    fig_pie.update_traces(
        textposition="outside",
        textinfo="label+percent",
        marker=dict(line=dict(color="#ffffff", width=3)),
        hovertemplate="<b>%{label}</b><br>%{percent}<extra></extra>",
    )
    fig_pie.update_layout(
        showlegend=False,
        annotations=[dict(
            text="<b>Portfolio</b><br><span style='font-size:12px'>allocation</span>",
            x=0.5, y=0.5,
            font=dict(size=17, color="#405957"),
            showarrow=False,
        )],
    )
    apply_chart_style(fig_pie, 470)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">📈</div>
        <h3>Your portfolio story starts here.</h3>
        <p>Choose your NSE holdings, time horizon and weighting method in the sidebar,
        then run the analysis to explore performance, risk and diversification.</p>
    </div>
    """, unsafe_allow_html=True)
