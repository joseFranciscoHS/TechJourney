"""Day 10 — short warm-up only."""

from __future__ import annotations

import pandas as pd

USERS = pd.DataFrame(
    {
        "user_id": [1, 2, 3],
        "country": ["ES", "PL", "ES"],
    }
)

TRANSACTIONS = pd.DataFrame(
    {
        "txn_id": ["t1", "t2", "t3", "t4"],
        "user_id": [1, 1, 2, 3],
        "amount": [10.0, 15.0, 40.0, None],
        "currency": ["EUR", None, "PLN", "EUR"],
        "created_at": pd.to_datetime(
            [
                "2025-06-01 10:00:00",
                "2025-06-01 10:04:00",
                "2025-06-02 11:00:00",
                "2025-06-03 12:00:00",
            ]
        ),
    }
)


def spend_by_country(
    users: pd.DataFrame, transactions: pd.DataFrame
) -> pd.DataFrame:
    raise NotImplementedError


if __name__ == "__main__":
    print(USERS)
    print(TRANSACTIONS)
