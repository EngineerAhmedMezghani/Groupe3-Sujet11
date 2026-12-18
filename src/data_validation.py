"""Data quality validation rules for commercial transactions."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.data_loader import REQUIRED_COLUMNS


def validate_schema(
    df: pd.DataFrame, required_columns: Optional[list[str]] = None
) -> list[str]:
    """Return a list of required columns missing from the DataFrame."""
    expected = required_columns if required_columns is not None else REQUIRED_COLUMNS
    return [col for col in expected if col not in df.columns]


def _is_missing_series(series: pd.Series) -> pd.Series:
    """Check for NaN/None or blank string values in a Series."""
    is_na = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        is_blank = series.astype(str).str.strip().eq("")
        return is_na | is_blank
    return is_na


def detect_quality_issues(
    df: pd.DataFrame, amount_tolerance: float = 0.01
) -> pd.DataFrame:
    """Identify data-quality errors on each transaction row.

    Checks performed (when relevant columns are present):
    - Missing required fields
    - Duplicate transaction IDs
    - Non-positive quantity (<= 0)
    - Non-positive unit price (<= 0)
    - Negative total amount (< 0)
    - Invalid or unparseable transaction date
    - Total amount mismatch against quantity * unit_price

    Args:
        df: Preprocessed transactions DataFrame.
        amount_tolerance: Maximum allowed absolute difference between
            ``total_amount`` and ``quantity * unit_price``.

    Returns:
        Copy of ``df`` with boolean error flags, ``has_quality_error``,
        and ``quality_error_reasons``.
    """
    result = df.copy()
    n = len(result)

    present_required = [col for col in REQUIRED_COLUMNS if col in result.columns]
    if present_required:
        missing_mask = pd.Series(False, index=result.index)
        for col in present_required:
            missing_mask = missing_mask | _is_missing_series(result[col])
        result["err_missing_required"] = missing_mask
    else:
        result["err_missing_required"] = pd.Series(False, index=result.index)

    if "transaction_id" in result.columns:
        non_null_ids = result["transaction_id"].notna()
        dup_mask = result["transaction_id"].duplicated(keep=False) & non_null_ids
        result["err_duplicate_id"] = dup_mask
    else:
        result["err_duplicate_id"] = pd.Series(False, index=result.index)

    if "quantity" in result.columns:
        qty = pd.to_numeric(result["quantity"], errors="coerce")
        result["err_non_positive_quantity"] = qty.notna() & (qty <= 0)
    else:
        result["err_non_positive_quantity"] = pd.Series(False, index=result.index)

    if "unit_price" in result.columns:
        price = pd.to_numeric(result["unit_price"], errors="coerce")
        result["err_non_positive_price"] = price.notna() & (price <= 0)
    else:
        result["err_non_positive_price"] = pd.Series(False, index=result.index)

    if "total_amount" in result.columns:
        total = pd.to_numeric(result["total_amount"], errors="coerce")
        result["err_negative_total"] = total.notna() & (total < 0)
    else:
        result["err_negative_total"] = pd.Series(False, index=result.index)

    if "transaction_date" in result.columns:
        parsed_dates = pd.to_datetime(result["transaction_date"], errors="coerce")
        result["err_invalid_date"] = parsed_dates.isna()
    else:
        result["err_invalid_date"] = pd.Series(False, index=result.index)

    if {"quantity", "unit_price", "total_amount"}.issubset(result.columns):
        qty = pd.to_numeric(result["quantity"], errors="coerce")
        price = pd.to_numeric(result["unit_price"], errors="coerce")
        total = pd.to_numeric(result["total_amount"], errors="coerce")
        valid_nums = qty.notna() & price.notna() & total.notna()
        mismatch = (total - (qty * price)).abs() > amount_tolerance
        result["err_amount_mismatch"] = valid_nums & mismatch
    else:
        result["err_amount_mismatch"] = pd.Series(False, index=result.index)

    error_labels = {
        "err_missing_required": "missing_required_field",
        "err_duplicate_id": "duplicate_transaction_id",
        "err_non_positive_quantity": "non_positive_quantity",
        "err_non_positive_price": "non_positive_unit_price",
        "err_negative_total": "negative_total_amount",
        "err_invalid_date": "invalid_transaction_date",
        "err_amount_mismatch": "amount_calculation_mismatch",
    }

    if n == 0:
        result["has_quality_error"] = pd.Series(dtype=bool)
        result["quality_error_reasons"] = pd.Series(dtype=object)
        return result

    flag_cols = list(error_labels.keys())
    result["has_quality_error"] = result[flag_cols].any(axis=1)

    reasons: list[str] = []
    for idx in result.index:
        row_reasons = [
            label for col, label in error_labels.items() if bool(result.at[idx, col])
        ]
        reasons.append(", ".join(row_reasons) if row_reasons else "None")
    result["quality_error_reasons"] = reasons

    return result


def summarize_quality_report(df: pd.DataFrame) -> dict[str, int]:
    """Summarize data-quality error counts from a validated DataFrame."""
    error_cols = [
        "err_missing_required",
        "err_duplicate_id",
        "err_non_positive_quantity",
        "err_non_positive_price",
        "err_negative_total",
        "err_invalid_date",
        "err_amount_mismatch",
    ]
    summary: dict[str, int] = {
        "total_rows": int(len(df)),
        "rows_with_quality_errors": int(df["has_quality_error"].sum())
        if "has_quality_error" in df.columns
        else 0,
    }
    for col in error_cols:
        summary[col] = int(df[col].sum()) if col in df.columns else 0
    return summary
