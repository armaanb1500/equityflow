# Indian Equity Portfolio Analytics Dashboard

An interactive dashboard for analyzing risk and return of NSE-listed equities,
benchmarked against the Nifty 50. Built with Python, yfinance, and Streamlit.

## Features
- Pulls live/historical price data for any NSE-listed stock (via Yahoo Finance)
- Computes per-stock and portfolio-level metrics:
  - Annualized return & volatility
  - Sharpe ratio
  - Maximum drawdown
  - Beta vs Nifty 50
- Cumulative performance chart vs Nifty 50
- Drawdown chart over time
- Correlation matrix for diversification analysis
- Custom or equal-weighted portfolio allocation, adjustable via sliders

## Project Structure
```
equity_dashboard/
├── app.py              # Streamlit UI and orchestration
├── data_fetcher.py      # yfinance data pulling, caching
├── risk_metrics.py       # Pure financial calculations (no network deps, unit-testable)
├── requirements.txt
└── README.md
```

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Usage
1. Enter NSE tickers in the sidebar, comma-separated, with the `.NS` suffix
   (e.g. `RELIANCE.NS, TCS.NS, HDFCBANK.NS`).
2. Pick a history period (6mo to 5y).
3. Choose equal weighting or set custom weights per stock.
4. Click **Run Analysis**.

## Deploying for free (to put a live link on your resume/GitHub)
1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click "New app", point it at your repo and `app.py`.
4. Deploy — you'll get a public URL like `yourapp.streamlit.app`.

## Notes on data
- Tickers must match Yahoo Finance's format: NSE stocks use a `.NS` suffix
  (e.g. `INFY.NS`), BSE stocks use `.BO`.
- The Nifty 50 index is fetched as `^NSEI` for benchmark comparison.
- Risk-free rate defaults to an approximate 10-year Indian G-Sec yield (7.1%),
  but is adjustable in the sidebar.

## Possible extensions (good for a "v2" resume bullet)
- Add a news-sentiment overlay (headline sentiment vs price movement)
- Add Monte Carlo simulation for future portfolio value distributions
- Add sector-wise exposure breakdown and sector correlation
- Support SIP-style periodic investment backtesting instead of lump sum
