"""
risk_metrics.py
Core financial risk/return calculations: returns, volatility, Sharpe ratio,
max drawdown, beta vs benchmark, and portfolio-level aggregation.

Kept dependency-free (only pandas/numpy) so it can be unit-tested without
needing network access or Streamlit.
"""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
INDIA_RISK_FREE_RATE = 0.071  # approx 10Y Indian G-Sec yield; override via UI if desired


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily percentage returns from a price DataFrame."""
    return prices.pct_change().dropna(how="all")


def annualized_return(returns: pd.Series) -> float:
    """Compound annual growth rate implied by a daily returns series."""
    cumulative = (1 + returns.dropna()).prod()
    n_years = len(returns.dropna()) / TRADING_DAYS_PER_YEAR
    if n_years <= 0:
        return np.nan
    return cumulative ** (1 / n_years) - 1


def annualized_volatility(returns: pd.Series) -> float:
    """Annualized standard deviation of daily returns."""
    return returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = INDIA_RISK_FREE_RATE) -> float:
    """
    Annualized Sharpe ratio: (annualized return - risk free rate) / annualized volatility.
    """
    ann_ret = annualized_return(returns)
    ann_vol = annualized_volatility(returns)
    if ann_vol == 0 or np.isnan(ann_vol):
        return np.nan
    return (ann_ret - risk_free_rate) / ann_vol


def max_drawdown(prices: pd.Series) -> float:
    """
    Maximum peak-to-trough decline over the period, expressed as a negative fraction
    (e.g. -0.32 means a 32% drawdown from peak).
    """
    cumulative = prices / prices.iloc[0]
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()


def beta(asset_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """
    Beta of an asset relative to a benchmark: cov(asset, benchmark) / var(benchmark).
    Measures sensitivity to market moves (beta > 1 = more volatile than market).
    """
    aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 2:
        return np.nan
    covariance = aligned.cov().iloc[0, 1]
    market_var = aligned.iloc[:, 1].var()
    if market_var == 0:
        return np.nan
    return covariance / market_var


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """
    Weighted combination of individual asset returns into a single portfolio return series.
    `weights` should map ticker -> fraction of portfolio (should sum to ~1.0).
    """
    aligned_weights = pd.Series(weights).reindex(returns.columns).fillna(0)
    return (returns * aligned_weights).sum(axis=1)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pairwise correlation of daily returns across tickers, for diversification analysis."""
    return returns.corr()


def summary_table(prices: pd.DataFrame, benchmark_prices: pd.Series,
                   risk_free_rate: float = INDIA_RISK_FREE_RATE) -> pd.DataFrame:
    """
    Build a per-ticker summary table: annualized return, volatility, Sharpe, max drawdown, beta.
    """
    rets = daily_returns(prices)
    bench_rets = benchmark_prices.pct_change().dropna()

    rows = []
    for ticker in prices.columns:
        series_prices = prices[ticker].dropna()
        series_rets = rets[ticker].dropna()
        if len(series_rets) < 2:
            continue
        rows.append({
            "Ticker": ticker,
            "Annualized Return": annualized_return(series_rets),
            "Annualized Volatility": annualized_volatility(series_rets),
            "Sharpe Ratio": sharpe_ratio(series_rets, risk_free_rate),
            "Max Drawdown": max_drawdown(series_prices),
            "Beta (vs Nifty 50)": beta(series_rets, bench_rets),
        })
    return pd.DataFrame(rows).set_index("Ticker")
