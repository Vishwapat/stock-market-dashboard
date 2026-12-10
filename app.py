"""Portfolio Analyzer: Streamlit front end. All math lives in portfolio_analyzer/."""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from portfolio_analyzer import analytics as a
from portfolio_analyzer.charts import correlation_heatmap
from portfolio_analyzer.data import BENCHMARKS, PERIODS, PriceDataError, load_prices

st.set_page_config(page_title="Portfolio Analyzer", page_icon="assets/icon.png", layout="wide")

DEFAULT_HOLDINGS = pd.DataFrame(
    {
        "ticker": ["XEQT.TO", "RY.TO", "SHOP.TO", "AAPL", "ZAG.TO"],
        "weight": [40.0, 15.0, 10.0, 15.0, 20.0],
    }
)


@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def cached_prices(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    return load_prices(list(tickers), period)


def pct(value: float, digits: int = 1) -> str:
    return "n/a" if pd.isna(value) else f"{value * 100:.{digits}f}%"


st.title("Portfolio Analyzer")
st.caption(
    "Enter what a portfolio holds and see how it actually behaved: growth, worst drop, risk and "
    "diversification, measured against a market benchmark."
)

left, right = st.columns([3, 2])
with left:
    st.subheader("Holdings")
    edited = st.data_editor(
        DEFAULT_HOLDINGS,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", help="Canadian listings end in .TO, e.g. RY.TO"),
            "weight": st.column_config.NumberColumn("Weight", min_value=0.0, help="Any units; they are scaled to 100%"),
        },
        key="holdings",
    )
with right:
    st.subheader("Settings")
    benchmark_name = st.selectbox("Benchmark", list(BENCHMARKS))
    period_name = st.selectbox("Period", list(PERIODS), index=2)
    risk_free = (
        st.number_input(
            "Risk free rate (%)",
            min_value=0.0,
            max_value=15.0,
            value=3.0,
            step=0.25,
            help="Used for the Sharpe ratio. Roughly what a GIC or T-bill pays.",
        )
        / 100
    )

try:
    weights = a.parse_holdings(edited.to_dict("records"))
except a.HoldingsError as err:
    st.warning(str(err))
    st.stop()

benchmark = BENCHMARKS[benchmark_name]
tickers = tuple(weights) + (benchmark,)
try:
    prices = cached_prices(tickers, PERIODS[period_name])
except PriceDataError as err:
    st.error(str(err))
    st.stop()
except Exception:  # network or upstream API failures
    st.error("Price data is unavailable right now. Please try again in a minute.")
    st.stop()

returns = a.daily_returns(prices)
asset_returns = returns[list(weights)]
port = a.portfolio_returns(asset_returns, weights)
bench = returns[benchmark].rename(benchmark_name)

port_stats = a.summarize(port, risk_free)
bench_stats = a.summarize(bench, risk_free)
beta = a.beta_to(port, bench)

start, end = returns.index[0].date(), returns.index[-1].date()
st.divider()
st.subheader(f"Results, {start:%b %Y} to {end:%b %Y}")

cols = st.columns(len(port_stats) + 1)
for col, (name, value) in zip(cols, port_stats.items(), strict=False):
    bench_value = bench_stats[name]
    if name == "Sharpe ratio":
        shown = "n/a" if pd.isna(value) else f"{value:.2f}"
        col.metric(name, shown, f"{value - bench_value:+.2f} vs benchmark")
    else:
        col.metric(
            name,
            pct(value),
            f"{(value - bench_value) * 100:+.1f} pts vs benchmark",
            delta_color="inverse" if name == "Volatility" else "normal",
        )
cols[-1].metric(
    "Beta",
    "n/a" if pd.isna(beta.beta) else f"{beta.beta:.2f}",
    help="How much the portfolio moves when the benchmark moves 1%. "
    f"R squared {beta.r_squared:.2f} says how much of the movement the benchmark explains.",
)

st.markdown("#### Growth of $10,000")
growth = pd.concat([a.growth_of(port).rename("Portfolio"), a.growth_of(bench)], axis=1)
st.line_chart(growth, y_label="Value ($)")

st.markdown("#### Drawdown: how far below its last peak")
dd = pd.concat([a.drawdown(port).rename("Portfolio"), a.drawdown(bench)], axis=1) * 100
st.area_chart(dd, y_label="Below peak (%)")
st.caption(
    f"The worst drop was {pct(port_stats['Max drawdown'])} for the portfolio and "
    f"{pct(bench_stats['Max drawdown'])} for the benchmark."
)

h_left, h_right = st.columns([3, 2])
with h_left:
    st.markdown("#### Each holding on its own")
    table = a.holdings_table(asset_returns, weights)
    st.dataframe(
        table.style.format({c: "{:.1%}" for c in ["Weight", "Total return", "Volatility", "Max drawdown"]}),
        hide_index=True,
        width="stretch",
    )
with h_right:
    if len(weights) > 1:
        st.markdown("#### Diversification")
        st.caption("Correlation of daily returns. Lower numbers mean better diversification.")
        fig = correlation_heatmap(asset_returns)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
        plt.close(fig)
        st.image(buf)

with st.expander("How to read these numbers"):
    st.markdown(
        """
- **Total return**: the gain or loss over the whole period, with dividends reinvested.
- **Annual return (CAGR)**: the steady yearly rate that would give the same result.
- **Volatility**: how much daily returns swing, scaled to a year. Higher means a bumpier ride.
- **Max drawdown**: the largest fall from a peak to a later low. It is the number people actually feel.
- **Sharpe ratio**: return above the risk free rate for each unit of volatility. Higher is better.
- **Beta**: sensitivity to the benchmark. 1.0 moves with the market, 0.5 moves half as much.
- **Correlation**: 1.0 means two holdings move together, near 0 means they do not, which is what diversifies.
        """
    )

with st.expander("Method and limits"):
    st.markdown(
        """
- Prices are daily closes adjusted for splits and dividends, from Yahoo Finance through `yfinance`.
- Weights are reset every day (a rebalanced portfolio). A buy and hold portfolio drifts as prices move.
- US and Canadian listings are combined in their own currencies. Currency moves are not included.
- Past performance does not predict future results. This is an educational tool, not advice.
        """
    )

st.divider()
st.caption(
    "Built by [Vishwa Patel](https://vishwapat.vercel.app). "
    "[Source on GitHub](https://github.com/Vishwapat/stock-market-dashboard)."
)
