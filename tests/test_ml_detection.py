"""Tests for Isolation Forest ML anomaly detection."""

import pandas as pd
import pytest

from src.ml_detection import predict_isolation_forest, prepare_ml_features


def test_prepare_ml_features_imputes_missing_values():
    df = pd.DataFrame(
        {
            "quantity": [1.0, None, 3.0],
            "unit_price": [10.0, 20.0, 30.0],
            "total_amount": [10.0, 40.0, None],
        }
    )
    features, used_cols = prepare_ml_features(df)
    assert used_cols == ["quantity", "unit_price", "total_amount"]
    assert not features.isna().any().any()
    assert features.loc[1, "quantity"] == 2.0


def test_prepare_ml_features_raises_on_empty_or_missing_cols():
    with pytest.raises(ValueError):
        prepare_ml_features(pd.DataFrame())

    with pytest.raises(ValueError):
        prepare_ml_features(pd.DataFrame({"unrelated": [1, 2, 3]}))


def test_predict_isolation_forest_detects_extreme_outlier(sample_mixed_transactions):
    result = predict_isolation_forest(
        sample_mixed_transactions, contamination=0.05, random_state=42
    )
    assert {"iforest_prediction", "is_ml_anomaly", "iforest_raw_score", "ml_anomaly_score"}.issubset(
        result.columns
    )
    assert result["ml_anomaly_score"].between(0.0, 1.0).all()
    assert set(result["iforest_prediction"].unique()).issubset({-1, 1})
    # The extreme 100000.0 transaction at the end should be flagged by Isolation Forest
    assert bool(result["is_ml_anomaly"].iloc[-1]) is True


def test_predict_isolation_forest_empty_dataframe():
    empty_df = pd.DataFrame(columns=["quantity", "unit_price", "total_amount"])
    result = predict_isolation_forest(empty_df)
    assert result.empty
    assert "is_ml_anomaly" in result.columns
