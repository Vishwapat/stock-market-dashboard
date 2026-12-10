# Stock Market Dashboard

An interactive dashboard for exploring price trends, volatility and momentum for any US or
Canadian stock ticker, built with Python and Streamlit.

**Live demo:** [stock-market-dashboard on Streamlit](https://stock-market-dashboard-b8yxfqbmw8yjd3gmcyiah6.streamlit.app/)
(the free host sleeps when idle, so the first load can take a few seconds)

## Features

- Live price data for any ticker through yfinance
- Moving average overlays (20, 50, 100 and 200 day)
- Daily returns chart with gains and losses coloured separately
- Annualized rolling volatility
- Linear regression trend line with its slope and R squared score

## Stack

Python, Streamlit, yfinance, pandas, NumPy, scikit-learn, matplotlib

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## License

[MIT](LICENSE)
