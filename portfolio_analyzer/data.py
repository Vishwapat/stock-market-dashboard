"""Price download. The only module that touches the network."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

BENCHMARKS = {
    "S&P/TSX Composite (Canada)": "^GSPTSE",
    "S&P 500 (US)": "^GSPC",
}

PERIODS = {"1 year": "1y", "3 years": "3y", "5 years": "5y", "10 years": "10y"}


class PriceDataError(RuntimeError):
    """Raised when prices cannot be loaded for the requested tickers."""


def tidy_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Reduce a yfinance download to one adjusted close column per ticker."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    close = close.reindex(columns=tickers)
    return close.dropna(axis=1, how="all")


def load_prices(tickers: list[str], period: str) -> pd.DataFrame:
    """Adjusted daily closes (dividends reinvested) for every ticker, aligned by date."""
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False, group_by="column", threads=True)
    close = tidy_close(raw, tickers)
    missing = [t for t in tickers if t not in close.columns]
    if missing:
        raise PriceDataError(
            "No price data for " + ", ".join(missing) + ". Canadian listings need .TO, for example RY.TO."
        )
    close = close.dropna(how="any")
    if len(close) < 30:
        raise PriceDataError("Not enough shared trading history. Try a longer period or different tickers.")
    return close
