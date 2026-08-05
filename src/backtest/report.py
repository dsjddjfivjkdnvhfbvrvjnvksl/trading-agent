from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def print_report(metrics: dict[str, float]) -> None:
    print("Backtest performance")
    print(f"  Sharpe ratio: {metrics['sharpe_ratio']:.3f}")
    print(f"  CAGR:         {metrics['cagr']:.2%}")
    print(f"  Max drawdown: {metrics['max_drawdown']:.2%}")
    print(f"  Win rate:     {metrics['win_rate']:.2%}")
    print(f"  Total return: {metrics['total_return']:.2%}")


def save_report(results: pd.DataFrame, metrics: dict[str, float], output_dir: str | Path, stem: str) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path, png_path, json_path = output / f"{stem}_equity.csv", output / f"{stem}_equity.png", output / f"{stem}_metrics.json"
    results.to_csv(csv_path)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    figure, axis = plt.subplots(figsize=(10, 5))
    results["equity"].plot(ax=axis, title=f"{stem} equity curve")
    axis.set_ylabel("Growth of $1")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(png_path, dpi=150)
    plt.close(figure)
    return {"csv": csv_path, "png": png_path, "metrics": json_path}
