"""Data loading and preprocessing utilities for commercial transactions."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "transaction_id",
    "transaction_date",
    "customer_id",
    "product_id",
    "quantity",
    "unit_price",
    "total_amount",
]

NUMERIC_COLUMNS: list[str] = [
    "quantity",
    "unit_price",
    "total_amount",
    "discount",
]


def load_transactions(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load commercial transactions from a CSV file.

    Args:
        file_path: Path to the input CSV file.

    Returns:
        Raw transactions DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a CSV or contains no rows.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Transaction file not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Unsupported file format '{path.suffix}'. Expected a .csv file.")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Transaction file is empty: {path}")

    return df


def preprocess_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types, strip strings, and compute derived transaction features.

    Args:
        df: Raw transactions DataFrame.

    Returns:
        Preprocessed copy of the DataFrame.
    """
    processed = df.copy()

    for col in processed.select_dtypes(include=["object", "string"]).columns:
        processed[col] = processed[col].apply(
            lambda val: val.strip() if isinstance(val, str) else val
        )

    if "transaction_date" in processed.columns:
        processed["transaction_date"] = pd.to_datetime(
            processed["transaction_date"], errors="coerce"
        )
        processed["day_of_week"] = processed["transaction_date"].dt.day_of_week
        processed["is_weekend"] = processed["day_of_week"].isin([5, 6])

    for col in NUMERIC_COLUMNS:
        if col in processed.columns:
            processed[col] = pd.to_numeric(processed[col], errors="coerce")

    if {"quantity", "unit_price"}.issubset(processed.columns):
        processed["expected_total"] = processed["quantity"] * processed["unit_price"]
        if "total_amount" in processed.columns:
            processed["amount_discrepancy"] = (
                processed["total_amount"] - processed["expected_total"]
            ).abs()

    return processed
