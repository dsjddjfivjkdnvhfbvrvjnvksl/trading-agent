# Multi-Asset ML Trading Agent — Architecture Plan

## Scope
Multi-asset trading agent covering US stocks, Indian stocks, forex, and crypto.
ML-based signal generation, with a backtesting engine to validate strategies
on historical data before any live/paper trading. Python stack.

## Asset universes & data sources
- US stocks: yfinance (e.g. AAPL, MSFT, SPY)
- Indian stocks: yfinance with `.NS` suffix (e.g. RELIANCE.NS, TCS.NS)
- Forex: yfinance FX pairs (e.g. EURUSD=X, USDINR=X)
- Crypto: yfinance or ccxt (e.g. BTC-USD, ETH-USD)

All four map to a common OHLCV schema so downstream code is asset-agnostic.

## Directory layout
```
trading-agent/
  src/
    data/
      loader.py        # fetch OHLCV per asset class, cache to parquet
      universe.py       # ticker lists per asset class, from config/
    features/
      indicators.py     # RSI, MACD, moving averages, volatility, returns
      pipeline.py        # builds the feature matrix + label (next-period direction)
    model/
      train.py           # trains a classifier (LightGBM/sklearn) per asset class
      predict.py         # loads trained model, produces signal per bar
    strategy/
      signal_strategy.py # converts model probability -> long/flat/short position
    backtest/
      engine.py           # vectorized backtester: PnL, Sharpe, max drawdown, win rate
      report.py           # prints/saves a performance report
    cli.py                # `python -m src.cli train|backtest --asset-class=... --ticker=...`
  config/
    universe.yaml         # ticker lists per asset class
  tests/
    test_features.py
    test_backtest.py
  requirements.txt
  README.md
```

## Behavior
- `train`: pulls historical data for a ticker, builds features + labels
  (next N-day return direction), trains a classifier, saves model artifact.
- `backtest`: loads a trained model, generates signals over historical data,
  runs the vectorized backtest, reports Sharpe ratio, CAGR, max drawdown,
  win rate, and equity curve (saved as CSV/PNG).
- No live order execution in this v1 — backtesting/paper-analysis only.

## Non-goals (v1)
- No live broker integration / real order placement.
- No hyperparameter tuning automation (keep model config simple/explicit).
- No real-time streaming data.

## Implementation notes (post-review)
- Models are trained **per ticker** (artifact under `artifacts/models/<asset-class>/`), not one shared model per asset class.
- Crypto data uses yfinance (`BTC-USD`, etc.); ccxt is deferred.
- Leakage controls: causal features, next-bar position shift, OOS `train_end` cutoff, and a horizon embargo at the train/test boundary.
- Zero-volume series (typical FX) keep `volume_change=0` so training does not collapse.

## Handoff
- Codex CLI: implement this plan fully — real, working code, not stubs.
  Runnable via `pip install -r requirements.txt` then the CLI commands above.
- Cursor CLI: review Codex's implementation against this plan afterward —
  correctness of backtest math, data leakage in features/labels, and
  code quality — and refine directly in this repo.
