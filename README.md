# Portfolio Analyzer

[![CI](https://github.com/Vishwapat/stock-market-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishwapat/stock-market-dashboard/actions/workflows/ci.yml)

Enter what a portfolio holds, for example 40% XEQT, 20% ZAG and a few stocks, and see how it actually
behaved: growth, worst drop, risk and diversification, measured against the TSX or the S&P 500.
Works with any US or Canadian ticker.

**Live demo:** [Open on Streamlit](https://stock-market-dashboard-b8yxfqbmw8yjd3gmcyiah6.streamlit.app/)
(the free host sleeps when idle, so the first load can take a few seconds)

Case study: [vishwapat.vercel.app/projects/stock-market-dashboard](https://vishwapat.vercel.app/projects/stock-market-dashboard)

## What it measures

| Metric | What it tells you |
| --- | --- |
| Total return and CAGR | How much the portfolio grew, and the steady yearly rate that matches it |
| Volatility | How bumpy the ride was, annualized from daily returns |
| Max drawdown | The largest fall from a peak, the number investors actually feel |
| Sharpe ratio | Return above a risk free rate for each unit of risk |
| Beta and R squared | How closely it follows the benchmark, from a linear regression of daily returns |
| Correlation heatmap | Whether the holdings really diversify each other |

Every metric is shown next to the same number for the benchmark, so the result has context.

## Project layout

```
app.py                       Streamlit screen only, no math
portfolio_analyzer/
  analytics.py               pure functions: returns, CAGR, volatility, drawdown, Sharpe, beta
  data.py                    the only module that calls the network (yfinance)
  charts.py                  correlation heatmap (matplotlib)
tests/                       24 pytest tests on known inputs, no network needed
```

Keeping the math in pure functions means every number on screen is covered by a test that runs
in about a second, without downloading anything.

## Method and limits

- Daily closes adjusted for splits and dividends.
- Weights are rebalanced daily. A buy and hold portfolio would drift as prices move.
- US and Canadian holdings are combined in their own currencies; currency moves are not modelled.
- Past performance does not predict future results. Educational tool, not advice.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest
streamlit run app.py
```

## Stack

Python, Streamlit, pandas, NumPy, scikit-learn, matplotlib, yfinance, pytest, Ruff, GitHub Actions

## License

[MIT](LICENSE)
