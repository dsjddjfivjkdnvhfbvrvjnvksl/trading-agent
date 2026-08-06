from __future__ import annotations

import math

import pandas as pd


def performance_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    returns = returns.dropna()
    if returns.empty:
        raise ValueError("Cannot calculate metrics for an empty return series")
    equity = (1 + returns).cumprod()
    years = len(returns) / periods_per_year
    total = float(equity.iloc[-1])
    cagr = total ** (1 / years) - 1 if years > 0 and total > 0 else -1.0
    std = returns.std(ddof=1)
    sharpe = math.sqrt(periods_per_year) * returns.mean() / std if std > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    active = returns.ne(0)
    win_rate = returns[active].gt(0).mean() if active.any() else 0.0
    return {
        "sharpe_ratio": float(sharpe), "cagr": float(cagr),
        "max_drawdown": float(drawdown.min()), "win_rate": float(win_rate),
        "total_return": total - 1,
    }


def run_backtest(
    close: pd.Series,
    signals: pd.Series,
    transaction_cost_bps: float = 0.0,
    periods_per_year: int = 252,
    start: pd.Timestamp | str | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Vectorized close-to-close backtest; signals become positions next bar.

    When ``start`` is set, full-history positions are still computed (so the first
    evaluated bar can inherit the prior signal), but metrics and the returned
    equity curve are restricted to bars strictly after ``start``. Use this to
    exclude the model training window and avoid in-sample contamination.
    """
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative")
    aligned = pd.concat([close.rename("close"), signals.rename("signal")], axis=1).dropna()
    if len(aligned) < 2:
        raise ValueError("At least two aligned price/signal rows are required")
    aligned["asset_return"] = aligned["close"].pct_change().fillna(0.0)
    aligned["position"] = aligned["signal"].shift(1).fillna(0.0)
    aligned["turnover"] = aligned["position"].diff().abs().fillna(aligned["position"].abs())
    aligned["cost"] = aligned["turnover"] * transaction_cost_bps / 10_000
    aligned["strategy_return"] = aligned["position"] * aligned["asset_return"] - aligned["cost"]
    evaluated = aligned
    if start is not None:
        evaluated = aligned.loc[aligned.index > pd.Timestamp(start)]
        if evaluated.empty:
            raise ValueError("No backtest rows remain after applying start cutoff")
    evaluated = evaluated.copy()
    evaluated["equity"] = (1 + evaluated["strategy_return"]).cumprod()
    return evaluated, performance_metrics(evaluated["strategy_return"], periods_per_year)
