import numpy as np
import pandas as pd

from src.features.pipeline import build_feature_matrix


def sample_prices(rows=140):
    index = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = pd.Series(100 + np.arange(rows) * 0.1 + np.sin(np.arange(rows)), index=index)
    return pd.DataFrame({"open": close - .2, "high": close + 1, "low": close - 1, "close": close, "volume": 1000 + np.arange(rows)}, index=index)


def test_feature_matrix_has_forward_label_and_no_missing_values():
    prices = sample_prices()
    features, labels = build_feature_matrix(prices, horizon=3)
    assert not features.isna().any().any()
    expected = (prices["close"].shift(-3) / prices["close"] - 1).gt(0).astype("int8")
    pd.testing.assert_series_equal(labels, expected.loc[labels.index].rename("target"))
    assert labels.index.max() == prices.index[-4]


def test_features_are_causal():
    prices = sample_prices()
    before, _ = build_feature_matrix(prices)
    changed = prices.copy()
    changed.loc[changed.index[-1], "close"] *= 2
    after, _ = build_feature_matrix(changed)
    cutoff = changed.index[-2]
    pd.testing.assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff])
