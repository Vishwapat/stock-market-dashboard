import pandas as pd

from portfolio_analyzer.data import tidy_close


def test_tidy_close_multi_ticker():
    idx = pd.bdate_range("2024-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["AAPL", "RY.TO"]])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    close = tidy_close(raw, ["AAPL", "RY.TO"])
    assert close.columns.tolist() == ["AAPL", "RY.TO"]


def test_tidy_close_single_ticker_flat_columns():
    idx = pd.bdate_range("2024-01-01", periods=3)
    raw = pd.DataFrame({"Close": [1.0, 2.0, 3.0], "Open": [1.0, 2.0, 3.0]}, index=idx)
    close = tidy_close(raw, ["AAPL"])
    assert close.columns.tolist() == ["AAPL"]


def test_tidy_close_drops_unknown_ticker():
    idx = pd.bdate_range("2024-01-01", periods=3)
    cols = pd.MultiIndex.from_product([["Close"], ["AAPL", "FAKE"]])
    raw = pd.DataFrame(1.0, index=idx, columns=cols)
    raw[("Close", "FAKE")] = float("nan")
    assert tidy_close(raw, ["AAPL", "FAKE"]).columns.tolist() == ["AAPL"]


def test_tidy_close_empty():
    assert tidy_close(pd.DataFrame(), ["AAPL"]).empty
