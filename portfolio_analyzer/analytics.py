"""Portfolio math. Pure functions on pandas objects, no network, no Streamlit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

TRADING_DAYS = 252
MAX_HOLDINGS = 10


class HoldingsError(ValueError):
    """Raised when the holdings table cannot be turned into a portfolio."""


def parse_holdings(rows: list[dict]) -> dict[str, float]:
    """Turn editor rows of {ticker, weight} into weights that sum to 1."""
    weights: dict[str, float] = {}
    for row in rows:
        ticker = str(row.get("ticker") or "").strip().upper()
        raw = row.get("weight")
        if not ticker and (raw is None or pd.isna(raw)):
            continue
        if not ticker:
            raise HoldingsError("Every row with a weight needs a ticker.")
        if raw is None or pd.isna(raw):
            raise HoldingsError(f"{ticker} needs a weight.")
        weight = float(raw)
        if weight < 0:
            raise HoldingsError(f"{ticker} has a negative weight. Short positions are not supported.")
        if weight == 0:
            continue
        weights[ticker] = weights.get(ticker, 0.0) + weight

    if not weights:
        raise HoldingsError("Add at least one ticker with a weight above zero.")
    if len(weights) > MAX_HOLDINGS:
        raise HoldingsError(f"Use {MAX_HOLDINGS} holdings or fewer.")

    total = sum(weights.values())
    return {ticker: weight / total for ticker, weight in weights.items()}


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns, dropping the first row and any day with a gap."""
    return prices.pct_change().dropna(how="any")


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Daily portfolio return with weights reset every day (a rebalanced portfolio)."""
    w = pd.Series(weights)[returns.columns]
    return (returns * w).sum(axis=1).rename("Portfolio")


def growth_of(returns: pd.Series, start: float = 10_000) -> pd.Series:
    """Value of `start` dollars invested at the beginning of the series."""
    return start * (1 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """How far below its previous peak the investment is on each day (0 to -1)."""
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def total_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate."""
    years = len(returns) / TRADING_DAYS
    if years == 0:
        return 0.0
    return float((1 + total_return(returns)) ** (1 / years) - 1)


def annualized_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown(returns).min())


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualized excess return per unit of volatility."""
    vol = annualized_volatility(returns)
    if vol == 0 or np.isnan(vol):
        return float("nan")
    daily_rf = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
    excess = returns - daily_rf
    return float(excess.mean() * TRADING_DAYS / vol)


@dataclass(frozen=True)
class BetaResult:
    beta: float
    r_squared: float


def beta_to(returns: pd.Series, benchmark: pd.Series) -> BetaResult:
    """Regress portfolio returns on benchmark returns. Beta is the slope."""
    joined = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    if len(joined) < 20:
        return BetaResult(float("nan"), float("nan"))
    x = joined.iloc[:, 1].to_numpy().reshape(-1, 1)
    y = joined.iloc[:, 0].to_numpy()
    model = LinearRegression().fit(x, y)
    return BetaResult(float(model.coef_[0]), float(model.score(x, y)))


def summarize(returns: pd.Series, risk_free_rate: float = 0.0) -> dict[str, float]:
    return {
        "Total return": total_return(returns),
        "Annual return (CAGR)": cagr(returns),
        "Volatility": annualized_volatility(returns),
        "Max drawdown": max_drawdown(returns),
        "Sharpe ratio": sharpe_ratio(returns, risk_free_rate),
    }


def holdings_table(returns: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """One row per holding with its weight and stand alone risk and return."""
    rows = []
    for ticker in returns.columns:
        r = returns[ticker]
        rows.append(
            {
                "Ticker": ticker,
                "Weight": weights[ticker],
                "Total return": total_return(r),
                "Volatility": annualized_volatility(r),
                "Max drawdown": max_drawdown(r),
            }
        )
    return pd.DataFrame(rows).sort_values("Weight", ascending=False).reset_index(drop=True)
