import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import performance_metrics, run_backtest
from src.cli import default_periods_per_year
from src.model.train import train_classifier
from src.features.pipeline import build_feature_matrix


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


def test_nan_signal_holes_do_not_stretch_returns():
    index = pd.date_range("2024-01-01", periods=5)
    close = pd.Series([100.0, 101.0, 103.0, 102.0, 104.0], index=index)
    signal = pd.Series([1.0, np.nan, 1.0, 0.0, 0.0], index=index)
    results, _ = run_backtest(close, signal)
    # Gap day stays in the series as flat; returns remain single-bar.
    assert len(results) == 5
    assert results["asset_return"].iloc[2] == pytest.approx(103 / 101 - 1)
    assert results["position"].iloc[2] == pytest.approx(0.0)


def test_crypto_default_periods_per_year():
    assert default_periods_per_year("crypto") == 365
    assert default_periods_per_year("us_stocks") == 252
    assert default_periods_per_year("forex") == 252


def test_train_embargo_purges_horizon_overlap(tmp_path):
    index = pd.date_range("2020-01-01", periods=200, freq="B")
    close = pd.Series(100 + np.arange(200) * 0.05 + np.sin(np.arange(200)), index=index)
    prices = pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1000,
        },
        index=index,
    )
    horizon = 5
    features, labels = build_feature_matrix(prices, horizon=horizon)
    metrics = train_classifier(features, labels, tmp_path / "m.joblib", horizon=horizon, test_fraction=0.2)
    assert metrics["purged_rows"] == horizon
    split = int(len(features) * 0.8)
    # Forward label window from last train row must not reach the first test row.
    last_train_pos = split - horizon - 1
    assert last_train_pos + horizon < split
    assert metrics["train_rows"] == last_train_pos + 1
