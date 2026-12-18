"""Statistical anomaly detection methods (Z-score and IQR)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_STAT_COLUMNS: list[str] = ["total_amount", "quantity", "unit_price"]


def detect_zscore_anomalies(
    series: pd.Series, threshold: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    """Detect outliers in a numeric Series using Z-score.

    Args:
        series: Numeric input Series.
        threshold: Absolute Z-score threshold above which values are flagged.

    Returns:
        Tuple of ``(is_anomaly, z_scores)`` Series aligned with ``series.index``.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()

    if len(valid) < 2:
        zeros = pd.Series(0.0, index=series.index, dtype=float)
        falses = pd.Series(False, index=series.index, dtype=bool)
        return falses, zeros

    std = float(valid.std(ddof=0))
    if std == 0.0 or np.isnan(std):
        zeros = pd.Series(0.0, index=series.index, dtype=float)
        falses = pd.Series(False, index=series.index, dtype=bool)
        return falses, zeros

    mean = float(valid.mean())
    z_scores = ((numeric - mean) / std).fillna(0.0)
    is_anomaly = z_scores.abs() > threshold
    return is_anomaly.astype(bool), z_scores.astype(float)


def detect_iqr_anomalies(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Detect outliers in a numeric Series using the Interquartile Range (IQR).

    Args:
        series: Numeric input Series.
        factor: Multiplier applied to IQR to define lower/upper fences.

    Returns:
        Boolean Series indicating whether each value falls outside the IQR fences.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()

    if len(valid) < 4:
        return pd.Series(False, index=series.index, dtype=bool)

    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1

    if iqr == 0.0 or np.isnan(iqr):
        return pd.Series(False, index=series.index, dtype=bool)

    lower_bound = q1 - factor * iqr
    upper_bound = q3 + factor * iqr
    is_anomaly = (numeric < lower_bound) | (numeric > upper_bound)
    return is_anomaly.fillna(False).astype(bool)


def run_statistical_detection(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    z_threshold: float = 3.0,
    iqr_factor: float = 1.5,
) -> pd.DataFrame:
    """Apply Z-score and IQR anomaly detection across selected numeric columns.

    Args:
        df: Input transactions DataFrame.
        columns: Numeric columns to analyze. Defaults to
            ``["total_amount", "quantity", "unit_price"]``.
        z_threshold: Z-score threshold for anomaly flagging.
        iqr_factor: IQR fence multiplier.

    Returns:
        Copy of ``df`` augmented with per-column statistical flags,
        ``is_stat_anomaly``, and ``stat_anomaly_score`` (0..1).
    """
    result = df.copy()
    target_cols = [
        col
        for col in (columns if columns is not None else DEFAULT_STAT_COLUMNS)
        if col in result.columns
    ]

    if result.empty or not target_cols:
        result["is_stat_anomaly"] = pd.Series(False, index=result.index, dtype=bool)
        result["stat_anomaly_score"] = pd.Series(0.0, index=result.index, dtype=float)
        return result

    any_stat_anomaly = pd.Series(False, index=result.index, dtype=bool)
    max_abs_z = pd.Series(0.0, index=result.index, dtype=float)

    for col in target_cols:
        is_z, z_scores = detect_zscore_anomalies(result[col], threshold=z_threshold)
        is_iqr = detect_iqr_anomalies(result[col], factor=iqr_factor)

        result[f"{col}_zscore"] = z_scores
        result[f"{col}_is_zscore_anomaly"] = is_z
        result[f"{col}_is_iqr_anomaly"] = is_iqr

        any_stat_anomaly = any_stat_anomaly | is_z | is_iqr
        max_abs_z = np.maximum(max_abs_z, z_scores.abs())

    result["is_stat_anomaly"] = any_stat_anomaly
    # Normalize max |z| into [0, 1] relative to 2 * z_threshold
    scale = max(z_threshold * 2.0, 1e-9)
    result["stat_anomaly_score"] = (max_abs_z / scale).clip(0.0, 1.0)
    return result
