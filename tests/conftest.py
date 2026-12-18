"""Shared pytest fixtures for the anomaly detection test suite."""

import pandas as pd
import pytest


@pytest.fixture
def sample_clean_transactions() -> pd.DataFrame:
    """Return a clean DataFrame of normal commercial transactions."""
    rows = []
    for i in range(1, 21):
        qty = (i % 4) + 1
        price = 10.0 + (i % 5) * 5.0
        rows.append(
            {
                "transaction_id": f"TXN-{i:03d}",
                "transaction_date": f"2026-01-{i:02d}",
                "customer_id": f"CUST-{(i % 5) + 1:02d}",
                "product_id": f"PROD-{(i % 3) + 1:02d}",
                "quantity": qty,
                "unit_price": price,
                "total_amount": round(qty * price, 2),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_mixed_transactions(sample_clean_transactions: pd.DataFrame) -> pd.DataFrame:
    """Return transactions containing quality errors and statistical/ML outliers."""
    df = sample_clean_transactions.copy()
    anomalies = pd.DataFrame(
        [
            {
                "transaction_id": "TXN-001",  # duplicate ID
                "transaction_date": "2026-01-21",
                "customer_id": "CUST-01",
                "product_id": "PROD-01",
                "quantity": -2,  # non-positive quantity
                "unit_price": 20.0,
                "total_amount": -40.0,  # negative total
            },
            {
                "transaction_id": "TXN-022",
                "transaction_date": "not-a-date",  # invalid date
                "customer_id": "CUST-02",
                "product_id": "PROD-02",
                "quantity": 2,
                "unit_price": 25.0,
                "total_amount": 99.0,  # mismatch with 2 * 25.0
            },
            {
                "transaction_id": "TXN-023",
                "transaction_date": "2026-01-23",
                "customer_id": "CUST-03",
                "product_id": "PROD-03",
                "quantity": 500,  # extreme outlier
                "unit_price": 200.0,
                "total_amount": 100000.0,
            },
        ]
    )
    return pd.concat([df, anomalies], ignore_index=True)
