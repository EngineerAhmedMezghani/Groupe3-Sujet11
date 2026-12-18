"""End-to-end tests for data loading and pipeline execution."""

import json

import pandas as pd
import pytest

from src.data_loader import load_transactions
from src.pipeline import PipelineConfig, run_pipeline, run_pipeline_on_dataframe


def test_load_transactions_errors(tmp_path):
    missing_file = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        load_transactions(missing_file)

    bad_ext = tmp_path / "data.txt"
    bad_ext.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_transactions(bad_ext)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("transaction_id,total_amount\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_transactions(empty_csv)


def test_run_pipeline_on_dataframe_end_to_end(sample_mixed_transactions):
    cfg = PipelineConfig(contamination=0.1, random_state=42)
    results_df, summary = run_pipeline_on_dataframe(
        sample_mixed_transactions, config=cfg
    )

    assert len(results_df) == len(sample_mixed_transactions)
    for col in (
        "has_quality_error",
        "is_stat_anomaly",
        "is_ml_anomaly",
        "is_anomaly",
        "anomaly_score",
        "severity_level",
        "anomaly_type",
        "explanation",
    ):
        assert col in results_df.columns

    assert summary["total_transactions"] == len(sample_mixed_transactions)
    assert summary["total_anomalies"] >= 3
    assert 0.0 < summary["anomaly_rate"] <= 1.0


def test_run_pipeline_writes_output_files(tmp_path, sample_mixed_transactions):
    input_csv = tmp_path / "transactions.csv"
    output_dir = tmp_path / "outputs"
    sample_mixed_transactions.to_csv(input_csv, index=False)

    results_df, summary = run_pipeline(input_csv, output_dir=output_dir)

    classified_csv = output_dir / "classified_transactions.csv"
    anomalies_csv = output_dir / "anomalies_only.csv"
    summary_json = output_dir / "pipeline_summary.json"

    assert classified_csv.exists()
    assert anomalies_csv.exists()
    assert summary_json.exists()

    loaded_classified = pd.read_csv(classified_csv)
    assert len(loaded_classified) == len(results_df)

    loaded_anomalies = pd.read_csv(anomalies_csv)
    assert len(loaded_anomalies) == summary["total_anomalies"]

    loaded_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert loaded_summary["total_transactions"] == summary["total_transactions"]
