"""Tests for data quality validation rules."""

import pandas as pd

from src.data_validation import (
    detect_quality_issues,
    summarize_quality_report,
    validate_schema,
)


def test_validate_schema_detects_missing_columns():
    df = pd.DataFrame({"transaction_id": ["T1"], "quantity": [2]})
    missing = validate_schema(df)
    assert "transaction_date" in missing
    assert "total_amount" in missing
    assert "transaction_id" not in missing


def test_detect_quality_issues_clean_data(sample_clean_transactions):
    validated = detect_quality_issues(sample_clean_transactions)
    assert not validated["has_quality_error"].any()
    assert (validated["quality_error_reasons"] == "None").all()


def test_detect_quality_issues_flags_all_error_types():
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-01-01",
                "customer_id": "C1",
                "product_id": "P1",
                "quantity": 2,
                "unit_price": 10.0,
                "total_amount": 20.0,
            },
            {
                "transaction_id": "T1",  # duplicate
                "transaction_date": "bad-date",  # invalid date
                "customer_id": "",  # missing required
                "product_id": "P2",
                "quantity": 0,  # non-positive quantity
                "unit_price": -5.0,  # non-positive price
                "total_amount": -10.0,  # negative total & mismatch (0 * -5 != -10)
            },
        ]
    )

    validated = detect_quality_issues(df)
    assert validated.loc[0, "has_quality_error"]
    assert validated.loc[0, "err_duplicate_id"]
    assert not validated.loc[0, "err_missing_required"]
    assert validated.loc[1, "has_quality_error"]
    assert validated.loc[1, "err_missing_required"]
    assert validated.loc[1, "err_duplicate_id"]
    assert validated.loc[1, "err_non_positive_quantity"]
    assert validated.loc[1, "err_non_positive_price"]
    assert validated.loc[1, "err_negative_total"]
    assert validated.loc[1, "err_invalid_date"]
    assert validated.loc[1, "err_amount_mismatch"]

    report = summarize_quality_report(validated)
    assert report["total_rows"] == 2
    assert report["rows_with_quality_errors"] == 2
    assert report["err_duplicate_id"] == 2


def test_detect_quality_issues_empty_dataframe():
    empty_df = pd.DataFrame(
        columns=["transaction_id", "transaction_date", "quantity", "unit_price", "total_amount"]
    )
    validated = detect_quality_issues(empty_df)
    assert validated.empty
    assert "has_quality_error" in validated.columns
