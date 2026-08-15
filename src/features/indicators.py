from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    result = 100 - (100 / (1 + relative_strength))
    return result.fillna(100.0).where(gain.ne(0), 0.0)


def _volume_change(volume: pd.Series) -> pd.Series:
    """Causal volume change; zero when volume is mostly missing/zero (e.g. FX)."""
    if volume.empty or float(volume.max()) <= 0 or (volume == 0).mean() > 0.5:
        return pd.Series(0.0, index=volume.index, dtype=float)
    change = volume.replace(0, np.nan).pct_change()
    return change.fillna(0.0)


def build_indicators(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Create causal indicators; every row uses only current/past observations."""
    close = ohlcv["close"]
    result = pd.DataFrame(index=ohlcv.index)
    result["return_1d"] = close.pct_change()
    result["return_5d"] = close.pct_change(5)
    result["return_20d"] = close.pct_change(20)
    result["sma_10_ratio"] = close / close.rolling(10).mean() - 1
    result["sma_20_ratio"] = close / close.rolling(20).mean() - 1
    result["sma_50_ratio"] = close / close.rolling(50).mean() - 1
    result["volatility_10d"] = result["return_1d"].rolling(10).std()
    result["volatility_20d"] = result["return_1d"].rolling(20).std()
    result["rsi_14"] = rsi(close, 14) / 100.0
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    result["macd_ratio"] = macd / close
    result["macd_signal_ratio"] = macd.ewm(span=9, adjust=False).mean() / close
    result["range_ratio"] = (ohlcv["high"] - ohlcv["low"]) / close
    result["volume_change"] = _volume_change(ohlcv["volume"])
    return result.replace([np.inf, -np.inf], np.nan)
