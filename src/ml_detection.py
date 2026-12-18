"""Machine Learning anomaly detection using Isolation Forest."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DEFAULT_FEATURE_COLUMNS: list[str] = ["quantity", "unit_price", "total_amount"]


def prepare_ml_features(
    df: pd.DataFrame, feature_columns: Optional[list[str]] = None
) -> tuple[pd.DataFrame, list[str]]:
    """Select and impute numeric features for Isolation Forest.

    Args:
        df: Input transactions DataFrame.
        feature_columns: Candidate numeric feature columns.

    Returns:
        Tuple of ``(imputed_features_df, used_feature_columns)``.

    Raises:
        ValueError: If ``df`` is empty or no valid feature columns exist.
    """
    if df.empty:
        raise ValueError("Cannot prepare ML features from an empty DataFrame.")

    candidates = (
        feature_columns if feature_columns is not None else DEFAULT_FEATURE_COLUMNS
    )
    used_cols = [col for col in candidates if col in df.columns]
    if not used_cols:
        raise ValueError(
            f"None of the requested feature columns {candidates} exist in DataFrame."
        )

    features = df[used_cols].apply(pd.to_numeric, errors="coerce")
    for col in used_cols:
        median = features[col].median()
        fill_value = 0.0 if pd.isna(median) else float(median)
        features[col] = features[col].fillna(fill_value)

    return features, used_cols


def train_isolation_forest(
    features: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
    n_estimators: int = 100,
) -> tuple[IsolationForest, StandardScaler]:
    """Scale features and fit an Isolation Forest model."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    model.fit(scaled)
    return model, scaler


def predict_isolation_forest(
    df: pd.DataFrame,
    feature_columns: Optional[list[str]] = None,
    contamination: float = 0.05,
    random_state: int = 42,
    n_estimators: int = 100,
) -> pd.DataFrame:
    """Run Isolation Forest anomaly detection on transactions.

    Args:
        df: Input transactions DataFrame.
        feature_columns: Numeric feature columns to use.
        contamination: Expected proportion of anomalies in the dataset.
        random_state: Random seed for reproducibility.
        n_estimators: Number of trees in the Isolation Forest.

    Returns:
        Copy of ``df`` with ``iforest_prediction`` (-1/1),
        ``is_ml_anomaly`` (bool), ``iforest_raw_score``, and
        ``ml_anomaly_score`` (normalized 0..1 where 1 is most anomalous).
    """
    result = df.copy()
    if result.empty:
        result["iforest_prediction"] = pd.Series(dtype=int)
        result["is_ml_anomaly"] = pd.Series(dtype=bool)
        result["iforest_raw_score"] = pd.Series(dtype=float)
        result["ml_anomaly_score"] = pd.Series(dtype=float)
        return result

    features, _ = prepare_ml_features(result, feature_columns=feature_columns)
    model, scaler = train_isolation_forest(
        features,
        contamination=contamination,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    scaled = scaler.transform(features)

    predictions = model.predict(scaled)
    raw_scores = model.decision_function(scaled)

    # Invert raw decision_function (lower = more anomalous) into [0, 1]
    min_score = float(np.min(raw_scores))
    max_score = float(np.max(raw_scores))
    if np.isclose(max_score, min_score):
        normalized = np.zeros_like(raw_scores, dtype=float)
    else:
        normalized = (max_score - raw_scores) / (max_score - min_score)

    result["iforest_prediction"] = predictions.astype(int)
    result["is_ml_anomaly"] = result["iforest_prediction"] == -1
    result["iforest_raw_score"] = raw_scores.astype(float)
    result["ml_anomaly_score"] = np.clip(normalized, 0.0, 1.0).astype(float)
    return result
