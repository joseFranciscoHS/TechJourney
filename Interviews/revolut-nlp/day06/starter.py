"""Day 06 — join + average by country with dicts only (no pandas)."""

from __future__ import annotations

USERS = [
    {"user_id": 1, "country": "ES", "income": 40000},
    {"user_id": 2, "country": "PL", "income": 28000},
    {"user_id": 3, "country": "ES", "income": 52000},
    {"user_id": 4, "country": "RO", "income": 22000},
]

TRANSACTIONS = [
    {"txn_id": "t1", "user_id": 1, "amount": 10.0},
    {"txn_id": "t2", "user_id": 1, "amount": 30.0},
    {"txn_id": "t3", "user_id": 2, "amount": 50.0},
    {"txn_id": "t4", "user_id": 2, "amount": None},
    {"txn_id": "t5", "user_id": 3, "amount": 5.0},
]


def avg_amount_by_country(
    users: list[dict], transactions: list[dict]
) -> dict[str, float]:
    """Return mapping country -> average transaction amount.

    No pandas. State null and empty-country behavior.
    """
    raise NotImplementedError


def avg_income_by_country(users: list[dict]) -> dict[str, float]:
    """Optional alternate prompt from reports: avg income by country via dicts."""
    raise NotImplementedError


if __name__ == "__main__":
    print(len(USERS), len(TRANSACTIONS))
    # print(avg_amount_by_country(USERS, TRANSACTIONS))
