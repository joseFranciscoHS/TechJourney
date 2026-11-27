"""Day 08 — full mock, docs only (no GenAI)."""

from __future__ import annotations

import pandas as pd

ACCOUNTS = pd.DataFrame(
    {
        "account_id": ["A1", "A2", "A3"],
        "user_id": [1, 1, 2],
        "currency": ["EUR", "USD", "EUR"],
    }
)

TRANSFERS = pd.DataFrame(
    {
        "transfer_id": ["x1", "x2", "x3", "x4", "x5", "x6"],
        "from_account": ["A1", "A2", "A1", "A3", "A1", "A2"],
        "to_account": ["A2", "A1", "A3", "A1", "A1", "A3"],
        "amount": [100.0, 40.0, 25.0, 10.0, 5.0, 60.0],
        "currency": ["EUR", "USD", "EUR", "EUR", "EUR", "USD"],
        "created_at": pd.to_datetime(
            [
                "2025-05-01 10:00:00",
                "2025-05-01 11:00:00",
                "2025-05-02 09:00:00",
                "2025-05-02 15:00:00",
                "2025-05-03 08:00:00",
                "2025-05-03 20:00:00",
            ]
        ),
    }
)

FX_QUOTES = pd.DataFrame(
    {
        "currency": ["EUR", "USD", "USD", "GBP"],
        "to_eur": [1.0, 0.92, 0.91, 1.17],
        "quoted_at": pd.to_datetime(
            [
                "2025-05-01 00:00:00",
                "2025-04-28 00:00:00",  # stale relative to some transfers
                "2025-05-03 00:00:00",
                "2025-05-01 00:00:00",
            ]
        ),
    }
)


def net_volume_by_account(transfers: pd.DataFrame) -> pd.DataFrame:
    """Inbound minus outbound per account. Define self-transfer behavior."""
    raise NotImplementedError


def flag_fx_issues(
    transfers: pd.DataFrame, fx_quotes: pd.DataFrame, max_age_days: int = 1
) -> pd.DataFrame:
    raise NotImplementedError


def daily_net_flow(transfers: pd.DataFrame, account_id: str) -> pd.DataFrame:
    raise NotImplementedError


if __name__ == "__main__":
    print(ACCOUNTS.shape, TRANSFERS.shape, FX_QUOTES.shape)
