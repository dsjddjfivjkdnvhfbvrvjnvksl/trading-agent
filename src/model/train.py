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
    horizon: int = 1,
) -> dict[str, float | int]:
    """Chronologically train/evaluate a classifier and persist its artifact.

    The last ``horizon`` training rows are purged so labels that depend on
    prices inside the test window never enter the training objective.
    """
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if len(features) < 100:
        raise ValueError(f"At least 100 feature rows are required; got {len(features)}")
    split = int(len(features) * (1 - test_fraction))
    train_end = max(split - horizon, 1)
    x_train, x_test = features.iloc[:train_end], features.iloc[split:]
    y_train, y_test = labels.iloc[:train_end], labels.iloc[split:]
    if len(x_train) < 50:
        raise ValueError(
            f"Horizon embargo left only {len(x_train)} training rows; "
            "use more history or a smaller horizon"
        )
    if y_train.nunique() < 2:
        raise ValueError("Training labels contain only one class")
    # Labels may be nullable Int8; sklearn needs a dense integer vector.
    y_train_fit = y_train.astype(int)
    y_test_eval = y_test.astype(int)
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
        l2_regularization=1.0, min_samples_leaf=20,
        random_state=random_state,
    )
    model.fit(x_train, y_train_fit)
    train_probabilities = model.predict_proba(x_train)[:, 1]
    probabilities = model.predict_proba(x_test)[:, 1]
    train_predictions = (train_probabilities >= 0.5).astype(int)
    predictions = (probabilities >= 0.5).astype(int)
    metrics: dict[str, float | int] = {
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "purged_rows": split - train_end,
        "train_accuracy": float(accuracy_score(y_train_fit, train_predictions)),
        "accuracy": float(accuracy_score(y_test_eval, predictions)),
        "roc_auc": float(roc_auc_score(y_test_eval, probabilities)) if y_test_eval.nunique() == 2 else float("nan"),
    }
    saved_metadata = dict(metadata or {})
    saved_metadata.setdefault("horizon", horizon)
    saved_metadata["train_end"] = _timestamp(x_train.index[-1])
    saved_metadata["test_start"] = _timestamp(x_test.index[0])
    artifact = {
        "model": model,
        "feature_columns": list(features.columns),
        "metadata": saved_metadata,
    }
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return metrics


def _timestamp(value: Any) -> str:
    return str(pd.Timestamp(value))
