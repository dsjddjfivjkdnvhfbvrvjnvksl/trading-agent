from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


def train_classifier(
    features: pd.DataFrame,
    labels: pd.Series,
    artifact_path: str | Path,
    test_fraction: float = 0.2,
    random_state: int = 42,
    metadata: dict[str, Any] | None = None,
) -> dict[str, float | int]:
    """Chronologically train/evaluate a classifier and persist its artifact."""
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5")
    if len(features) < 100:
        raise ValueError(f"At least 100 feature rows are required; got {len(features)}")
    split = int(len(features) * (1 - test_fraction))
    x_train, x_test = features.iloc[:split], features.iloc[split:]
    y_train, y_test = labels.iloc[:split], labels.iloc[split:]
    if y_train.nunique() < 2:
        raise ValueError("Training labels contain only one class")
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
        l2_regularization=0.1, random_state=random_state,
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics: dict[str, float | int] = {
        "train_rows": len(x_train), "test_rows": len(x_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)) if y_test.nunique() == 2 else float("nan"),
    }
    artifact = {"model": model, "feature_columns": list(features.columns), "metadata": metadata or {}}
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return metrics
