"""Day 04 — incremental feature frame with follow-up constraints."""

from __future__ import annotations

import pandas as pd

AS_OF = pd.Timestamp("2025-03-10")

USERS = pd.DataFrame(
    {
        "user_id": [1, 2, 3, 4],
        "country": ["ES", "PL", "ES", "RO"],
        "created_at": pd.to_datetime(
            ["2025-01-01", "2025-01-15", "2025-02-01", "2025-02-10"]
        ),
    }
)

TRANSACTIONS = pd.DataFrame(
    {
        "txn_id": ["t1", "t2", "t3", "t4", "t5", "t6", "t7"],
        "user_id": [1, 1, 2, 2, 3, 1, 3],
        "amount": [10.0, 10.0, 50.0, 20.0, 5.0, 100.0, 5.0],
        "currency": ["EUR", "EUR", "PLN", "PLN", "EUR", "USD", "EUR"],
        "merchant_id": ["m1", "m1", "m2", "m3", "m1", "m4", "m1"],
        "created_at": pd.to_datetime(
            [
                "2025-03-01 10:00:00",
                "2025-03-01 10:03:00",
                "2025-03-02 12:00:00",
                "2025-03-02 13:00:00",
                "2025-03-03 09:00:00",
                "2025-03-04 18:00:00",
                "2025-03-05 11:00:00",
            ]
        ),
    }
)

FX_RATES = pd.DataFrame(
    {
        "currency": ["EUR", "PLN", "USD"],
        "to_eur": [1.0, 0.23, 0.92],
    }
)


def feature_frame(
    users: pd.DataFrame,
    transactions: pd.DataFrame,
    as_of: pd.Timestamp = AS_OF,
) -> pd.DataFrame:
    """Per-user features. Extend with pipeline helpers as constraints arrive."""
    raise NotImplementedError


def drop_near_duplicates(
    transactions: pd.DataFrame, window_minutes: int = 5
) -> pd.DataFrame:
    raise NotImplementedError


def amounts_to_eur(
    transactions: pd.DataFrame, fx_rates: pd.DataFrame
) -> pd.DataFrame:
    raise NotImplementedError


if __name__ == "__main__":
    print(USERS.shape, TRANSACTIONS.shape, FX_RATES.shape)
