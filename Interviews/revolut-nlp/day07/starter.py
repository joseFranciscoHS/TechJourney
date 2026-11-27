"""Day 07 — full mock with GenAI narration allowed."""

from __future__ import annotations

import pandas as pd

USERS = pd.DataFrame(
    {
        "user_id": [1, 2, 3, 4, 5],
        "country": ["ES", "ES", "PL", "PL", "RO"],
        "plan": ["standard", "metal", "standard", "premium", "standard"],
    }
)

MERCHANTS = pd.DataFrame(
    {
        "merchant_id": ["m1", "m2", "m3", "m4"],
        "merchant_name": ["Cafe", "Airline", "Grocer", "Unknown"],
        "mcc": ["5812", "3000", "5411", None],
    }
)

TRANSACTIONS = pd.DataFrame(
    {
        "txn_id": [f"t{i}" for i in range(1, 11)],
        "user_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 1],
        "merchant_id": ["m1", "m1", "m2", "m3", "m3", "m2", "m1", None, "m4", "m2"],
        "amount": [4.5, 4.5, 200.0, 30.0, 12.0, 180.0, 8.0, 50.0, 3.0, 90.0],
        "currency": ["EUR", "EUR", "EUR", "EUR", "PLN", "PLN", "EUR", "EUR", "RON", "EUR"],
        "created_at": pd.to_datetime(
            [
                "2025-04-01 08:00:00",
                "2025-04-01 08:02:00",
                "2025-04-01 12:00:00",
                "2025-04-02 09:00:00",
                "2025-04-02 10:00:00",
                "2025-04-03 11:00:00",
                "2025-04-03 15:00:00",
                "2025-04-04 16:00:00",
                "2025-04-04 17:00:00",
                "2025-04-05 18:00:00",
            ]
        ),
    }
)


def merchant_spend_summary(
    transactions: pd.DataFrame, merchants: pd.DataFrame
) -> pd.DataFrame:
    raise NotImplementedError


def join_quality_report(
    users: pd.DataFrame,
    transactions: pd.DataFrame,
    merchants: pd.DataFrame,
) -> dict:
    raise NotImplementedError


def top_merchant_by_country(
    users: pd.DataFrame,
    transactions: pd.DataFrame,
    merchants: pd.DataFrame,
) -> pd.DataFrame:
    raise NotImplementedError


if __name__ == "__main__":
    print(USERS.shape, MERCHANTS.shape, TRANSACTIONS.shape)
