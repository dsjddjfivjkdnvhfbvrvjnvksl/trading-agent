from __future__ import annotations

import pandas as pd

from .indicators import build_indicators


def build_feature_matrix(
    ohlcv: pd.DataFrame, horizon: int = 1, include_unlabeled: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """Return causal features and a next-horizon positive-return label."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    features = build_indicators(ohlcv)
    future_return = ohlcv["close"].shift(-horizon) / ohlcv["close"] - 1
    label = future_return.gt(0).astype("int8").rename("target")
    valid = features.notna().all(axis=1)
    if not include_unlabeled:
        valid &= future_return.notna()
    return features.loc[valid], label.loc[valid]
