"""Regression: near-random OOS accuracy must not produce heroic backtest Sharpe."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.features.pipeline import build_feature_matrix
from src.model.predict import load_artifact, predict_probabilities
from src.model.train import train_classifier
from src.strategy.signal_strategy import probabilities_to_positions


def _random_walk_prices(rows: int = 500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2020-01-01", periods=rows, freq="B")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, rows))), index=index)
    return pd.DataFrame(
        {
            "open": close.shift().fillna(close.iloc[0]),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1000, 5000, rows),
        },
        index=index,
    )


def test_oos_backtest_is_consistent_with_near_random_accuracy(tmp_path: Path):
    prices = _random_walk_prices()
    features, labels = build_feature_matrix(prices)
    artifact_path = tmp_path / "model.joblib"
    train_metrics = train_classifier(features, labels, artifact_path)

    # Holdout accuracy on a pure random walk should be near chance.
    assert 0.35 <= train_metrics["accuracy"] <= 0.65

    artifact = load_artifact(artifact_path)
    train_end = artifact["metadata"]["train_end"]
    # Predict on unlabeled-inclusive features so signal index covers the price series.
    features_full, _ = build_feature_matrix(prices, include_unlabeled=True)
    probabilities = predict_probabilities(features_full, artifact)
    signals = probabilities_to_positions(probabilities)

    # Including the training window reproduces the original red-flag pattern:
    # memorized labels + shifted positions => absurd Sharpe on in-sample bars.
    _, contaminated = run_backtest(prices["close"], signals, transaction_cost_bps=5)
    assert contaminated["sharpe_ratio"] > 3

    _, oos = run_backtest(prices["close"], signals, transaction_cost_bps=5, start=train_end)
    # After excluding train rows, metrics should no longer look like free alpha.
    assert oos["sharpe_ratio"] < 2
    assert oos["total_return"] < 1.0
