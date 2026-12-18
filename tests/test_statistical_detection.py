"""Tests for statistical anomaly detection methods (Z-score and IQR)."""

import pandas as pd

from src.statistical_detection import (
    detect_iqr_anomalies,
    detect_zscore_anomalies,
    run_statistical_detection,
)


def test_detect_zscore_anomalies_flags_extreme_outlier():
    series = pd.Series([10.0] * 15 + [500.0])
    is_anom, z_scores = detect_zscore_anomalies(series, threshold=3.0)
    assert bool(is_anom.iloc[-1]) is True
    assert not is_anom.iloc[:-1].any()
    assert z_scores.iloc[-1] > 3.0


def test_detect_zscore_handles_constant_series():
    series = pd.Series([42.0, 42.0, 42.0, 42.0])
    is_anom, z_scores = detect_zscore_anomalies(series)
    assert not is_anom.any()
    assert (z_scores == 0.0).all()


def test_detect_iqr_anomalies_flags_outlier():
    series = pd.Series([10, 12, 11, 13, 12, 11, 10, 12, 100])
    is_anom = detect_iqr_anomalies(series, factor=1.5)
    assert bool(is_anom.iloc[-1]) is True
    assert not is_anom.iloc[:-1].any()


def test_run_statistical_detection_adds_expected_columns(sample_mixed_transactions):
    result = run_statistical_detection(sample_mixed_transactions)
    assert "is_stat_anomaly" in result.columns
    assert "stat_anomaly_score" in result.columns
    assert result["stat_anomaly_score"].between(0.0, 1.0).all()
    # The extreme 100000.0 transaction at the end should be flagged
    assert bool(result["is_stat_anomaly"].iloc[-1]) is True


def test_run_statistical_detection_empty_dataframe():
    empty_df = pd.DataFrame(columns=["total_amount", "quantity", "unit_price"])
    result = run_statistical_detection(empty_df)
    assert result.empty
    assert "is_stat_anomaly" in result.columns
    assert "stat_anomaly_score" in result.columns
