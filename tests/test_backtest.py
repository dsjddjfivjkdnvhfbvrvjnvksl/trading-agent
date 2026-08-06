import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import performance_metrics, run_backtest


def test_signal_is_shifted_to_prevent_same_bar_lookahead():
    index = pd.date_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 110.0, 99.0, 108.9], index=index)
    signal = pd.Series([1.0, -1.0, 1.0, 0.0], index=index)
    results, _ = run_backtest(close, signal)
    assert results["position"].tolist() == [0.0, 1.0, -1.0, 1.0]
    assert results["strategy_return"].iloc[1] == pytest.approx(0.10)
    assert results["strategy_return"].iloc[2] == pytest.approx(0.10)


def test_transaction_cost_applies_to_turnover():
    index = pd.date_range("2024-01-01", periods=3)
    results, _ = run_backtest(pd.Series([100, 100, 100], index=index), pd.Series([1, -1, 0], index=index), 10)
    assert results["strategy_return"].iloc[1] == pytest.approx(-0.001)
    assert results["strategy_return"].iloc[2] == pytest.approx(-0.002)


def test_metrics_have_expected_values():
    metrics = performance_metrics(pd.Series([0.01, -0.01, 0.02, 0.0]), periods_per_year=4)
    assert set(metrics) == {"sharpe_ratio", "cagr", "max_drawdown", "win_rate", "total_return"}
    assert metrics["max_drawdown"] == pytest.approx(-0.01)
    assert metrics["win_rate"] == pytest.approx(2 / 3)
    assert np.isfinite(metrics["sharpe_ratio"])


def test_start_cutoff_keeps_prior_signal_for_first_oos_bar():
    index = pd.date_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 110.0, 99.0, 108.9], index=index)
    signal = pd.Series([1.0, -1.0, 1.0, 0.0], index=index)
    results, _ = run_backtest(close, signal, start=index[1])
    assert list(results.index) == [index[2], index[3]]
    # Bar 2 still uses signal from bar 1 even though metrics start after bar 1.
    assert results["position"].iloc[0] == pytest.approx(-1.0)
    assert results["strategy_return"].iloc[0] == pytest.approx(0.10)
