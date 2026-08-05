from __future__ import annotations

from pathlib import Path

import yaml

ASSET_CLASSES = ("us_stocks", "indian_stocks", "forex", "crypto")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "universe.yaml"


def load_universe(path: str | Path = DEFAULT_CONFIG) -> dict[str, list[str]]:
    """Load and validate asset-class ticker lists from YAML."""
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    unknown = set(raw) - set(ASSET_CLASSES)
    if unknown:
        raise ValueError(f"Unknown asset classes: {', '.join(sorted(unknown))}")
    universe: dict[str, list[str]] = {}
    for asset_class in ASSET_CLASSES:
        values = raw.get(asset_class, [])
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError(f"{asset_class} must be a list of ticker strings")
        universe[asset_class] = values
    return universe


def validate_ticker(asset_class: str, ticker: str, universe: dict[str, list[str]]) -> None:
    if asset_class not in ASSET_CLASSES:
        raise ValueError(f"asset_class must be one of {', '.join(ASSET_CLASSES)}")
    if ticker not in universe[asset_class]:
        allowed = ", ".join(universe[asset_class]) or "(none configured)"
        raise ValueError(f"Ticker {ticker!r} is not in {asset_class}; configured: {allowed}")
