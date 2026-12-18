"""Anomaly scoring, classification, and human-readable explanation generation."""

from __future__ import annotations

import pandas as pd


def compute_composite_score(df: pd.DataFrame) -> pd.Series:
    """Compute a 0..100 composite anomaly score per transaction.

    Combines data-quality error flag (weight 30), statistical anomaly score
    (weight 30), and Isolation Forest ML anomaly score (weight 40).
    """
    if df.empty:
        return pd.Series(dtype=float)

    quality_component = (
        df["has_quality_error"].astype(float)
        if "has_quality_error" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    stat_component = (
        pd.to_numeric(df["stat_anomaly_score"], errors="coerce").fillna(0.0)
        if "stat_anomaly_score" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    ml_component = (
        pd.to_numeric(df["ml_anomaly_score"], errors="coerce").fillna(0.0)
        if "ml_anomaly_score" in df.columns
        else pd.Series(0.0, index=df.index)
    )

    score = 30.0 * quality_component + 30.0 * stat_component + 40.0 * ml_component
    return score.clip(0.0, 100.0).round(2)


def classify_severity(score: float, is_anomaly: bool = True) -> str:
    """Map an anomaly score (0..100) and flag to a severity level."""
    if not is_anomaly and score <= 0.0:
        return "Normal"
    if score >= 75.0:
        return "Critical"
    if score >= 50.0:
        return "High"
    if score >= 25.0:
        return "Medium"
    if is_anomaly or score > 0.0:
        return "Low"
    return "Normal"


def _safe_bool(value: object) -> bool:
    """Convert a scalar value to bool, treating NaN/None as False."""
    if value is None or pd.isna(value):
        return False
    return bool(value)


def classify_anomaly_type(row: pd.Series) -> str:
    """Classify the primary anomaly category for a transaction row."""
    has_quality = _safe_bool(row.get("has_quality_error", False))
    is_stat = _safe_bool(row.get("is_stat_anomaly", False))
    is_ml = _safe_bool(row.get("is_ml_anomaly", False))

    active = []
    if has_quality:
        active.append("Data Quality Error")
    if is_stat:
        active.append("Statistical Anomaly")
    if is_ml:
        active.append("ML Anomaly")

    if not active:
        return "Normal"
    if len(active) == 1:
        return active[0]
    if set(active) == {"Statistical Anomaly", "ML Anomaly"}:
        return "Statistical & ML Anomaly"
    return "Multiple Anomalies"


def explain_transaction(row: pd.Series) -> str:
    """Generate a human-readable explanation for why a transaction was flagged."""
    reasons: list[str] = []

    if _safe_bool(row.get("has_quality_error", False)):
        q_reasons = str(row.get("quality_error_reasons", "")).strip()
        if q_reasons and q_reasons != "None":
            reasons.append(f"Data quality issue(s): {q_reasons}")
        else:
            reasons.append("Data quality error detected")

    stat_details: list[str] = []
    for col in ("total_amount", "quantity", "unit_price"):
        is_z = _safe_bool(row.get(f"{col}_is_zscore_anomaly", False))
        is_iqr = _safe_bool(row.get(f"{col}_is_iqr_anomaly", False))
        if is_z or is_iqr:
            methods = []
            if is_z:
                z_val = row.get(f"{col}_zscore", 0.0)
                z_num = 0.0 if pd.isna(z_val) else float(z_val)
                methods.append(f"Z-score={z_num:.2f}")
            if is_iqr:
                methods.append("IQR outlier")
            stat_details.append(f"{col} ({', '.join(methods)})")

    if stat_details:
        reasons.append("Statistical outlier in " + "; ".join(stat_details))
    elif _safe_bool(row.get("is_stat_anomaly", False)):
        reasons.append("Statistical outlier detected")

    if _safe_bool(row.get("is_ml_anomaly", False)):
        raw_ml = row.get("ml_anomaly_score", 0.0)
        ml_score = 0.0 if pd.isna(raw_ml) else float(raw_ml)
        reasons.append(
            f"Isolation Forest anomaly (ML score={ml_score:.2f})"
        )

    if not reasons:
        return "No anomaly detected"
    return " | ".join(reasons)


def classify_and_explain(df: pd.DataFrame) -> pd.DataFrame:
    """Assign composite anomaly scores, severity, types, and explanations.

    Args:
        df: DataFrame containing outputs from data validation, statistical
            detection, and ML detection.

    Returns:
        Copy of ``df`` with ``is_anomaly``, ``anomaly_score``,
        ``severity_level``, ``anomaly_type``, and ``explanation``.
    """
    result = df.copy()
    if result.empty:
        result["is_anomaly"] = pd.Series(dtype=bool)
        result["anomaly_score"] = pd.Series(dtype=float)
        result["severity_level"] = pd.Series(dtype=object)
        result["anomaly_type"] = pd.Series(dtype=object)
        result["explanation"] = pd.Series(dtype=object)
        return result

    has_quality = (
        result["has_quality_error"].astype(bool)
        if "has_quality_error" in result.columns
        else pd.Series(False, index=result.index)
    )
    is_stat = (
        result["is_stat_anomaly"].astype(bool)
        if "is_stat_anomaly" in result.columns
        else pd.Series(False, index=result.index)
    )
    is_ml = (
        result["is_ml_anomaly"].astype(bool)
        if "is_ml_anomaly" in result.columns
        else pd.Series(False, index=result.index)
    )

    result["is_anomaly"] = has_quality | is_stat | is_ml
    result["anomaly_score"] = compute_composite_score(result)
    result["severity_level"] = [
        classify_severity(float(score), bool(flag))
        for score, flag in zip(result["anomaly_score"], result["is_anomaly"])
    ]
    result["anomaly_type"] = result.apply(classify_anomaly_type, axis=1)
    result["explanation"] = result.apply(explain_transaction, axis=1)
    return result
