# Multi-Asset ML Trading Agent

A research-only Python trading pipeline for US and Indian stocks, forex, and crypto. It downloads adjusted OHLCV data from Yahoo Finance, caches it as parquet, creates causal technical features, trains a scikit-learn classifier, and runs a vectorized long/flat/short backtest.

It does **not** place orders or connect to a broker. Results are hypothetical and are not investment advice.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ticker membership is configured in `config/universe.yaml`. Yahoo conventions are used: Indian listings end in `.NS`, forex pairs end in `=X`, and crypto uses symbols such as `BTC-USD`.

## Train

Train a model for a US stock using daily data and a one-day direction target:

```bash
python -m src.cli train --asset-class us_stocks --ticker AAPL \
  --start 2015-01-01 --end 2024-01-01 --horizon 1
```

Other concrete examples:

```bash
python -m src.cli train --asset-class indian_stocks --ticker RELIANCE.NS --start 2015-01-01
python -m src.cli train --asset-class forex --ticker EURUSD=X --start 2015-01-01
python -m src.cli train --asset-class crypto --ticker BTC-USD --start 2018-01-01
```

Training uses a chronological 80/20 split by default and writes a model under `artifacts/models/<asset-class>/`. Use `--test-fraction 0.25` to change the holdout. Cached downloads live in `data/cache`; pass `--refresh` to download again.

## Backtest

Backtest the saved AAPL model over a chosen period:

```bash
python -m src.cli backtest --asset-class us_stocks --ticker AAPL \
  --start 2020-01-01 --end 2025-01-01 \
  --long-threshold 0.55 --short-threshold 0.45 \
  --transaction-cost-bps 5
```

The command prints Sharpe ratio, CAGR, maximum drawdown, win rate, and total return. It saves the equity series as CSV, an equity plot as PNG, and metrics as JSON under `artifacts/reports/`.

By default, backtest metrics start strictly after the model’s chronological training cutoff (`train_end` stored in the artifact). That prevents in-sample memorization from inflating Sharpe. Pass `--include-insample` only for debugging.

Features at bar *t* only use data available through that close. The generated position is applied starting at bar *t+1*, avoiding same-bar lookahead. Transaction costs are charged on absolute position turnover; changing directly from long to short incurs twice the one-way rate. Annualization defaults to **365** periods for crypto and **252** otherwise; override with `--periods-per-year`.

Training purges the last `--horizon` rows before the holdout so forward labels cannot peek into the test window. Open-ended downloads (`--end` omitted) refresh the parquet cache once per UTC day. Forex pairs with zero Yahoo volume keep a zero `volume_change` feature instead of dropping every row.

## Tests

```bash
pytest -q
python -m src.cli --help
```

This v1 deliberately excludes live execution, streaming data, and automated hyperparameter tuning.
