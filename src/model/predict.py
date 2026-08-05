from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


def load_artifact(path: str | Path) -> dict:
    artifact = joblib.load(path)
    required = {"model", "feature_columns", "metadata"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError(f"Invalid model artifact at {path}")
    return artifact


def predict_probabilities(features: pd.DataFrame, artifact: dict) -> pd.Series:
    columns = artifact["feature_columns"]
    missing = set(columns) - set(features.columns)
    if missing:
        raise ValueError(f"Missing model features: {', '.join(sorted(missing))}")
    values = artifact["model"].predict_proba(features[columns])[:, 1]
    return pd.Series(values, index=features.index, name="probability")
