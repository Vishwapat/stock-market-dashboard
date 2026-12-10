import math

import numpy as np
import pandas as pd
import pytest

from portfolio_analyzer import analytics as a

DAYS = pd.bdate_range("2024-01-01", periods=252)


def series(values, name="X"):
    return pd.Series(values, index=DAYS[: len(values)], name=name)


class TestParseHoldings:
    def test_normalizes_to_one(self):
        weights = a.parse_holdings([{"ticker": "aapl", "weight": 30}, {"ticker": "RY.TO", "weight": 70}])
        assert weights == pytest.approx({"AAPL": 0.3, "RY.TO": 0.7})

    def test_merges_duplicates_and_skips_blank_rows(self):
        rows = [
            {"ticker": "XEQT.TO", "weight": 1},
            {"ticker": " xeqt.to ", "weight": 1},
            {"ticker": "", "weight": None},
        ]
        assert a.parse_holdings(rows) == {"XEQT.TO": 1.0}

    @pytest.mark.parametrize(
        "rows, message",
        [
            ([], "at least one"),
            ([{"ticker": "AAPL", "weight": -5}], "negative"),
            ([{"ticker": "", "weight": 10}], "needs a ticker"),
            ([{"ticker": "AAPL", "weight": None}], "needs a weight"),
            ([{"ticker": f"T{i}", "weight": 1} for i in range(11)], "10 holdings"),
        ],
    )
    def test_rejects_bad_tables(self, rows, message):
        with pytest.raises(a.HoldingsError, match=message):
            a.parse_holdings(rows)


class TestReturns:
    def test_portfolio_return_is_weighted_average(self):
        returns = pd.DataFrame({"A": [0.10, -0.02], "B": [0.00, 0.04]}, index=DAYS[:2])
        result = a.portfolio_returns(returns, {"A": 0.25, "B": 0.75})
        assert result.tolist() == pytest.approx([0.025, 0.025])

    def test_growth_of_compounds(self):
        assert a.growth_of(series([0.10, 0.10])).iloc[-1] == pytest.approx(12_100)

    def test_total_return(self):
        assert a.total_return(series([0.5, -0.5])) == pytest.approx(-0.25)


class TestRisk:
    def test_cagr_of_one_year_equals_total_return(self):
        daily = (1.08) ** (1 / 252) - 1
        assert a.cagr(series([daily] * 252)) == pytest.approx(0.08)

    def test_volatility_of_flat_returns_is_zero(self):
        assert a.annualized_volatility(series([0.001] * 50)) == pytest.approx(0.0)

    def test_volatility_is_annualized(self):
        r = series([0.01, -0.01] * 50)
        assert a.annualized_volatility(r) == pytest.approx(r.std() * math.sqrt(252))

    def test_max_drawdown(self):
        # up 50%, down to 75 (from peak 150 that is -50%), recover
        r = series([0.5, -0.5, 0.2])
        assert a.max_drawdown(r) == pytest.approx(-0.5)

    def test_drawdown_counts_a_loss_on_day_one(self):
        assert a.max_drawdown(series([-0.1, 0.05])) == pytest.approx(-0.1)

    def test_sharpe_is_nan_without_volatility(self):
        assert math.isnan(a.sharpe_ratio(series([0.0] * 30)))

    def test_sharpe_sign_follows_excess_return(self):
        rng = np.random.default_rng(0)
        good = series(rng.normal(0.001, 0.01, 252))
        assert a.sharpe_ratio(good, 0.0) > a.sharpe_ratio(good, 0.5)


class TestBeta:
    def test_recovers_known_beta(self):
        rng = np.random.default_rng(1)
        bench = series(rng.normal(0, 0.01, 252), "Bench")
        port = 1.5 * bench + series(rng.normal(0, 0.001, 252))
        result = a.beta_to(port, bench)
        assert result.beta == pytest.approx(1.5, abs=0.05)
        assert result.r_squared > 0.95

    def test_needs_enough_overlap(self):
        assert math.isnan(a.beta_to(series([0.01] * 5), series([0.02] * 5)).beta)


def test_holdings_table_sorted_by_weight():
    returns = pd.DataFrame({"A": [0.01, 0.02, -0.01], "B": [0.0, 0.01, 0.0]}, index=DAYS[:3])
    table = a.holdings_table(returns, {"A": 0.2, "B": 0.8})
    assert table["Ticker"].tolist() == ["B", "A"]
    assert set(table.columns) == {"Ticker", "Weight", "Total return", "Volatility", "Max drawdown"}
