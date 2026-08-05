from __future__ import annotations

import numpy as np
import pandas as pd


def probabilities_to_positions(
    probabilities: pd.Series, long_threshold: float = 0.55, short_threshold: float = 0.45
) -> pd.Series:
    """Convert positive-class probability to long/flat/short positions."""
    if not 0 <= short_threshold < long_threshold <= 1:
        raise ValueError("thresholds must satisfy 0 <= short < long <= 1")
    values = np.select(
        [probabilities >= long_threshold, probabilities <= short_threshold], [1.0, -1.0], default=0.0
    )
    return pd.Series(values, index=probabilities.index, name="signal")
