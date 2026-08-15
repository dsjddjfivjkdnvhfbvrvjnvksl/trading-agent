from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import warnings

from src.backtest.engine import run_backtest
from src.backtest.report import print_report, save_report
from src.data.loader import load_ohlcv
from src.data.universe import ASSET_CLASSES, load_universe, validate_ticker
from src.features.pipeline import build_feature_matrix
from src.model.predict import load_artifact, predict_probabilities
from src.model.train import train_classifier
from src.strategy.signal_strategy import probabilities_to_positions


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def default_periods_per_year(asset_class: str) -> int:
    """Crypto trades every calendar day; equity/FX use the ~252 trading-day year."""
    return 365 if asset_class == "crypto" else 252


def artifact_path(model_dir: str, asset_class: str, ticker: str) -> Path:
    return Path(model_dir) / asset_class / f"{_slug(ticker)}.joblib"


def common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--asset-class", required=True, choices=ASSET_CLASSES)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--universe", default="config/universe.yaml")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and backtest multi-asset ML signals")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="train and save a classifier")
    common_args(train)
    train.add_argument("--horizon", type=int, default=1)
    train.add_argument("--test-fraction", type=float, default=0.2)
    train.add_argument("--model-dir", default="artifacts/models")
    backtest = subparsers.add_parser("backtest", help="backtest a saved classifier")
    common_args(backtest)
    backtest.add_argument("--model-dir", default="artifacts/models")
    backtest.add_argument("--output-dir", default="artifacts/reports")
    backtest.add_argument("--long-threshold", type=float, default=0.55)
    backtest.add_argument("--short-threshold", type=float, default=0.45)
    backtest.add_argument("--transaction-cost-bps", type=float, default=5.0)
    backtest.add_argument(
        "--periods-per-year",
        type=int,
        default=None,
        help="annualization periods (default: 365 for crypto, 252 otherwise)",
    )
    backtest.add_argument(
        "--include-insample",
        action="store_true",
        help="include the model training window in backtest metrics (inflates results)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    validate_ticker(args.asset_class, args.ticker, load_universe(args.universe))
    prices = load_ohlcv(args.ticker, args.start, args.end, args.interval, args.cache_dir, args.refresh)
    path = artifact_path(args.model_dir, args.asset_class, args.ticker)
    if args.command == "train":
        if args.horizon != 1:
            warnings.warn(
                "horizon>1 labels multi-day direction while the daily signal strategy "
                "holds only one bar; prefer --horizon 1 for consistent objectives",
                UserWarning,
                stacklevel=1,
            )
        features, labels = build_feature_matrix(prices, args.horizon)
        metrics = train_classifier(
            features,
            labels,
            path,
            args.test_fraction,
            metadata={
                "asset_class": args.asset_class,
                "ticker": args.ticker,
                "horizon": args.horizon,
            },
            horizon=args.horizon,
        )
        print(json.dumps(metrics, indent=2))
        print(f"Saved model: {path}")
        return 0
    artifact = load_artifact(path)
    expected = artifact["metadata"]
    if expected.get("ticker") not in (None, args.ticker) or expected.get("asset_class") not in (None, args.asset_class):
        raise ValueError("Model artifact metadata does not match the requested ticker and asset class")
    features, _ = build_feature_matrix(prices, int(expected.get("horizon", 1)), include_unlabeled=True)
    probabilities = predict_probabilities(features, artifact)
    signals = probabilities_to_positions(probabilities, args.long_threshold, args.short_threshold)
    # Default: score only after the chronological train cutoff so memorized
    # in-sample labels cannot inflate Sharpe / total return.
    oos_start = None if args.include_insample else expected.get("train_end")
    if oos_start is None and not args.include_insample:
        print("Warning: model artifact lacks train_end; backtest includes the full sample")
    periods = args.periods_per_year or default_periods_per_year(args.asset_class)
    results, metrics = run_backtest(
        prices["close"], signals, args.transaction_cost_bps, periods, start=oos_start,
    )
    print_report(metrics)
    stem = f"{args.asset_class}_{_slug(args.ticker)}"
    paths = save_report(results.join(probabilities), metrics, args.output_dir, stem)
    print("Saved: " + ", ".join(str(path) for path in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
