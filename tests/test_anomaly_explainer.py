"""Tests for anomaly scoring, severity classification, and explanations."""

import pandas as pd

from src.anomaly_explainer import (
    classify_and_explain,
    classify_anomaly_type,
    classify_severity,
)


def test_classify_severity_levels():
    assert classify_severity(0.0, is_anomaly=False) == "Normal"
    assert classify_severity(10.0, is_anomaly=True) == "Low"
    assert classify_severity(30.0, is_anomaly=True) == "Medium"
    assert classify_severity(60.0, is_anomaly=True) == "High"
    assert classify_severity(85.0, is_anomaly=True) == "Critical"


def test_classify_anomaly_type_categories():
    assert classify_anomaly_type(pd.Series({})) == "Normal"
    assert (
        classify_anomaly_type(pd.Series({"has_quality_error": True}))
        == "Data Quality Error"
    )
    assert (
        classify_anomaly_type(pd.Series({"is_stat_anomaly": True, "is_ml_anomaly": True}))
        == "Statistical & ML Anomaly"
    )
    assert (
        classify_anomaly_type(
            pd.Series({"has_quality_error": True, "is_stat_anomaly": True})
        )
        == "Multiple Anomalies"
    )


def test_classify_and_explain_generates_scores_and_explanations():
    df = pd.DataFrame(
        [
            {
                "has_quality_error": False,
                "quality_error_reasons": "None",
                "is_stat_anomaly": False,
                "stat_anomaly_score": 0.0,
                "is_ml_anomaly": False,
                "ml_anomaly_score": 0.0,
            },
            {
                "has_quality_error": True,
                "quality_error_reasons": "non_positive_quantity",
                "is_stat_anomaly": True,
                "stat_anomaly_score": 0.8,
                "total_amount_is_zscore_anomaly": True,
                "total_amount_zscore": 4.25,
                "total_amount_is_iqr_anomaly": True,
                "is_ml_anomaly": True,
                "ml_anomaly_score": 0.95,
            },
        ]
    )

    explained = classify_and_explain(df)
    assert not bool(explained.loc[0, "is_anomaly"])
    assert explained.loc[0, "severity_level"] == "Normal"
    assert explained.loc[0, "explanation"] == "No anomaly detected"

    assert bool(explained.loc[1, "is_anomaly"])
    assert explained.loc[1, "anomaly_score"] > 75.0
    assert explained.loc[1, "severity_level"] == "Critical"
    assert explained.loc[1, "anomaly_type"] == "Multiple Anomalies"
    assert "non_positive_quantity" in explained.loc[1, "explanation"]
    assert "Z-score=4.25" in explained.loc[1, "explanation"]
    assert "Isolation Forest anomaly" in explained.loc[1, "explanation"]
