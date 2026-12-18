"""End-to-end anomaly detection pipeline execution and output generation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from src.anomaly_explainer import classify_and_explain
from src.data_loader import load_transactions, preprocess_transactions
from src.data_validation import detect_quality_issues, summarize_quality_report
from src.ml_detection import DEFAULT_FEATURE_COLUMNS, predict_isolation_forest
from src.statistical_detection import DEFAULT_STAT_COLUMNS, run_statistical_detection


@dataclass
class PipelineConfig:
    """Configuration parameters for the anomaly detection pipeline."""

    contamination: float = 0.05
    z_threshold: float = 3.0
    iqr_factor: float = 1.5
    amount_tolerance: float = 0.01
    random_state: int = 42
    n_estimators: int = 100
    stat_columns: list[str] = field(default_factory=lambda: list(DEFAULT_STAT_COLUMNS))
    ml_feature_columns: list[str] = field(
        default_factory=lambda: list(DEFAULT_FEATURE_COLUMNS)
    )


def build_pipeline_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build an aggregated summary dictionary from pipeline results."""
    total = int(len(df))
    total_anomalies = (
        int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else 0
    )
    anomaly_rate = round(total_anomalies / total, 4) if total > 0 else 0.0

    by_type = (
        {str(k): int(v) for k, v in df["anomaly_type"].value_counts().items()}
        if "anomaly_type" in df.columns
        else {}
    )
    by_severity = (
        {str(k): int(v) for k, v in df["severity_level"].value_counts().items()}
        if "severity_level" in df.columns
        else {}
    )

    return {
        "total_transactions": total,
        "total_anomalies": total_anomalies,
        "anomaly_rate": anomaly_rate,
        "quality_report": summarize_quality_report(df),
        "anomalies_by_type": by_type,
        "anomalies_by_severity": by_severity,
    }


def run_pipeline_on_dataframe(
    df: pd.DataFrame, config: Optional[PipelineConfig] = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full anomaly detection pipeline on an in-memory DataFrame.

    Steps:
    1. Preprocessing & feature derivation
    2. Data quality validation
    3. Statistical anomaly detection (Z-score & IQR)
    4. Machine Learning anomaly detection (Isolation Forest)
    5. Composite scoring, classification, and explanation generation
    """
    cfg = config or PipelineConfig()

    processed = preprocess_transactions(df)
    validated = detect_quality_issues(
        processed, amount_tolerance=cfg.amount_tolerance
    )
    stat_detected = run_statistical_detection(
        validated,
        columns=cfg.stat_columns,
        z_threshold=cfg.z_threshold,
        iqr_factor=cfg.iqr_factor,
    )
    ml_detected = predict_isolation_forest(
        stat_detected,
        feature_columns=cfg.ml_feature_columns,
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_estimators=cfg.n_estimators,
    )
    final_df = classify_and_explain(ml_detected)
    summary = build_pipeline_summary(final_df)
    return final_df, summary


def save_pipeline_outputs(
    df: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: Union[str, Path] = "outputs",
) -> dict[str, Path]:
    """Write classified transactions, anomalies-only CSV, and JSON summary."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    classified_path = out_path / "classified_transactions.csv"
    anomalies_path = out_path / "anomalies_only.csv"
    summary_path = out_path / "pipeline_summary.json"

    df.to_csv(classified_path, index=False)

    anomalies_df = (
        df[df["is_anomaly"]] if "is_anomaly" in df.columns else df.iloc[0:0]
    )
    anomalies_df.to_csv(anomalies_path, index=False)

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return {
        "classified_transactions": classified_path,
        "anomalies_only": anomalies_path,
        "pipeline_summary": summary_path,
    }


def run_pipeline(
    input_path: Union[str, Path],
    output_dir: Union[str, Path] = "outputs",
    config: Optional[PipelineConfig] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load transactions from CSV, run the pipeline, and persist outputs."""
    raw_df = load_transactions(input_path)
    results_df, summary = run_pipeline_on_dataframe(raw_df, config=config)
    save_pipeline_outputs(results_df, summary, output_dir=output_dir)
    return results_df, summary


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for running the anomaly detection pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Commercial Transaction Anomaly Detection pipeline."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input commercial transactions CSV file.",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Directory where output files will be saved (default: outputs).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Expected anomaly proportion for Isolation Forest (default: 0.05).",
    )
    args = parser.parse_args(argv)

    cfg = PipelineConfig(contamination=args.contamination)
    _, summary = run_pipeline(args.input, output_dir=args.output, config=cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
