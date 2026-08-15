from __future__ import annotations

import pandas as pd

from .indicators import build_indicators


def build_feature_matrix(
    ohlcv: pd.DataFrame, horizon: int = 1, include_unlabeled: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """Return causal features and a next-horizon positive-return label.

    When ``include_unlabeled`` is True, the last ``horizon`` rows keep features
    but labels are NA (never coerced to 0).
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    features = build_indicators(ohlcv)
    future_return = ohlcv["close"].shift(-horizon) / ohlcv["close"] - 1
    # Keep NA on the unlabeled tail; do not map NA future returns to class 0.
    label = future_return.gt(0).where(future_return.notna()).astype("Int8").rename("target")
    valid = features.notna().all(axis=1)
    if not include_unlabeled:
        valid &= future_return.notna()
    return features.loc[valid], label.loc[valid]
