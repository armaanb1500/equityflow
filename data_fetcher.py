"""
data_fetcher.py
Handles fetching historical price data for Indian equities using yfinance.
NSE tickers on Yahoo Finance need a '.NS' suffix (e.g., RELIANCE.NS, TCS.NS).
BSE tickers use '.BO' suffix.
"""

import yfinance as yf
import pandas as pd
import streamlit as st


NIFTY50_TICKER = "^NSEI"  # Nifty 50 index, used as market benchmark for beta


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    """
    Fetch adjusted close price history for a list of tickers.

    Args:
        tickers: list of Yahoo Finance tickers, e.g. ["RELIANCE.NS", "TCS.NS"]
        period: yfinance period string, e.g. "1y", "2y", "5y", "max"

    Returns:
        DataFrame indexed by date, one column per ticker, adjusted close prices.
        Tickers that fail to fetch are silently dropped (and reported by the caller).
    """
    if not tickers:
        return pd.DataFrame()

    raw = yf.download(
        tickers,
        period=period,
        auto_adjust=True,   # gives back-adjusted "Close" directly
        progress=False,
        group_by="ticker",
    )

    if raw.empty:
        return pd.DataFrame()

    # yfinance returns a MultiIndex column structure when given multiple tickers,
    # and a flat structure for a single ticker. Normalize both to a single
    # DataFrame of Close prices, one column per ticker.
    if len(tickers) == 1:
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        prices = close.to_frame(name=tickers[0])
    else:
        prices = pd.DataFrame({t: raw[t]["Close"] for t in tickers if t in raw.columns.get_level_values(0)})

    prices = prices.dropna(how="all")
    return prices


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_benchmark(period: str = "2y") -> pd.Series:
    """Fetch Nifty 50 index closing prices, used to compute beta."""
    data = yf.download(NIFTY50_TICKER, period=period, auto_adjust=True, progress=False)
    if data.empty:
        return pd.Series(dtype=float)

    close = data["Close"]
    # Depending on yfinance version, data["Close"] can come back as a Series
    # or as a single-column DataFrame (e.g. MultiIndex columns even for one
    # ticker). Normalize to a plain Series either way before renaming.
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    close = close.rename("NIFTY50")
    return close


def validate_tickers(prices: pd.DataFrame, requested: list[str]) -> tuple[list[str], list[str]]:
    """Split requested tickers into (successfully fetched, failed)."""
    fetched = [t for t in requested if t in prices.columns and prices[t].notna().sum() > 0]
    failed = [t for t in requested if t not in fetched]
    return fetched, failed
