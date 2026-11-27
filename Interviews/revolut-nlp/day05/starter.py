"""Day 05 — business rules: near-duplicates and multi-currency."""

from __future__ import annotations

import pandas as pd

USERS = pd.DataFrame(
    {
        "user_id": [1, 2, 3],
        "created_at": pd.to_datetime(
            ["2025-03-01 00:00:00", "2025-03-02 00:00:00", "2025-03-05 00:00:00"]
        ),
    }
)

TRANSACTIONS = pd.DataFrame(
    {
        "txn_id": ["a", "b", "c", "d", "e", "f"],
        "user_id": [1, 1, 1, 2, 2, 3],
        "amount": [25.0, 25.0, 40.0, 10.0, None, 15.0],
        "currency": ["EUR", "EUR", "USD", "PLN", "PLN", "GBP"],
        "created_at": pd.to_datetime(
            [
                "2025-03-01 10:00:00",
                "2025-03-01 10:04:00",
                "2025-03-03 12:00:00",
                "2025-03-02 08:00:00",
                "2025-03-04 08:00:00",
                "2025-03-06 09:00:00",
            ]
        ),
    }
)

FX_RATES = pd.DataFrame(
    {
        "currency": ["EUR", "USD", "PLN"],
        "to_eur": [1.0, 0.92, 0.23],
    }
)


def dedupe_payments(
    transactions: pd.DataFrame, window_minutes: int = 5
) -> pd.DataFrame:
    """Apply your stated near-duplicate rule. Document which row you keep."""
    raise NotImplementedError


def normalized_spend(
    transactions: pd.DataFrame, fx_rates: pd.DataFrame
) -> pd.DataFrame:
    """Add amount_eur; apply your missing-FX policy."""
    raise NotImplementedError


def user_spend_eur_after_rules(
    users: pd.DataFrame,
    transactions: pd.DataFrame,
    fx_rates: pd.DataFrame,
) -> pd.DataFrame:
    raise NotImplementedError


if __name__ == "__main__":
    print(TRANSACTIONS)
