from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import time

import pandas as pd
import yfinance as yf

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
_MAX_DOWNLOAD_ATTEMPTS = 3


def _safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ticker)


def normalize_ohlcv(data: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Convert yfinance output to a clean, lower-case OHLCV DataFrame."""
    if data.empty:
        raise ValueError("No market data was returned")
    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        if ticker and ticker in frame.columns.get_level_values(-1):
            frame = frame.xs(ticker, axis=1, level=-1)
        else:
            frame.columns = frame.columns.get_level_values(0)
    frame.columns = [str(c).lower().replace(" ", "_") for c in frame.columns]
    missing = set(OHLCV_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Market data is missing columns: {', '.join(sorted(missing))}")
    frame = frame[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    frame.index.name = "date"
    return frame.sort_index().loc[lambda x: ~x.index.duplicated(keep="last")].dropna(subset=["close"])


def _cache_end_token(end: str | None) -> str:
    """Bucket open-ended downloads by UTC calendar day so 'latest' refreshes daily."""
    if end:
        return end
    return date.today().isoformat()


def load_ohlcv(
    ticker: str,
    start: str,
    end: str | None = None,
    interval: str = "1d",
    cache_dir: str | Path = "data/cache",
    refresh: bool = False,
) -> pd.DataFrame:
    """Fetch adjusted OHLCV from Yahoo Finance, caching each request as parquet."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = f"{_safe_name(ticker)}_{start}_{_cache_end_token(end)}_{interval}.parquet"
    path = cache / key
    if path.exists() and not refresh:
        return normalize_ohlcv(pd.read_parquet(path), ticker)

    last_error: Exception | None = None
    for attempt in range(1, _MAX_DOWNLOAD_ATTEMPTS + 1):
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                progress=False,
                actions=False,
                threads=False,
            )
            frame = normalize_ohlcv(raw, ticker)
            frame.to_parquet(path)
            return frame
        except Exception as exc:  # noqa: BLE001 — surface a clear final error
            last_error = exc
            if attempt < _MAX_DOWNLOAD_ATTEMPTS:
                time.sleep(0.5 * attempt)

    raise RuntimeError(
        f"Failed to download OHLCV for {ticker} ({start} → {end or 'latest'}) "
        f"after {_MAX_DOWNLOAD_ATTEMPTS} attempts: {last_error}"
    ) from last_error
