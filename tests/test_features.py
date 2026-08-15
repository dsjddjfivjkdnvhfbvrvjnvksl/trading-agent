import numpy as np
import pandas as pd

from src.features.pipeline import build_feature_matrix


def sample_prices(rows=140, volume=None):
    index = pd.date_range("2020-01-01", periods=rows, freq="D")
    close = pd.Series(100 + np.arange(rows) * 0.1 + np.sin(np.arange(rows)), index=index)
    if volume is None:
        volume = 1000 + np.arange(rows)
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": volume,
        },
        index=index,
    )


def test_feature_matrix_has_forward_label_and_no_missing_values():
    prices = sample_prices()
    features, labels = build_feature_matrix(prices, horizon=3)
    assert not features.isna().any().any()
    expected = (prices["close"].shift(-3) / prices["close"] - 1).gt(0).astype("Int8")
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


def test_zero_volume_assets_still_produce_features():
    """Forex-style zero volume must not wipe the entire feature matrix."""
    prices = sample_prices(volume=0)
    features, labels = build_feature_matrix(prices, horizon=1)
    with_volume, _ = build_feature_matrix(sample_prices(), horizon=1)
    # Zero-volume FX must retain roughly the same row count as equity data.
    assert len(features) == len(with_volume)
    assert len(features) >= 80
    assert len(labels) == len(features)
    assert (features["volume_change"] == 0).all()


def test_include_unlabeled_keeps_nan_tail_labels():
    prices = sample_prices(rows=120)
    features, labels = build_feature_matrix(prices, horizon=3, include_unlabeled=True)
    assert labels.isna().sum() == 3
    assert features.index[-1] == prices.index[-1]
