"""Day 01 diagnostic — pandas live coding starter.

Work here during Block A. Do not look at notes.md until after the grill.
"""

from __future__ import annotations

import pandas as pd

FX = pd.DataFrame(
    {
        "currency": ["EUR", "PLN", "USD"],
        "rate": [1.0, 0.23, 0.92],
    }
)

USERS = pd.DataFrame(
    {
        "user_id": [1, 2, 3, 4],
        "country": ["ES", "PL", "ES", "RO"],
        "created_at": pd.to_datetime(
            [
                "2025-01-01",
                "2025-01-15",
                "2025-02-01",
                "2025-02-10",
            ]
        ),
    }
)

TRANSACTIONS = pd.DataFrame(
    {
        "txn_id": ["t1", "t2", "t3", "t4", "t5", "t6"],
        "user_id": [1, 1, 2, 2, 3, 1],
        "amount": [10.0, 10.0, 50.0, None, 5.0, 20.0],
        "currency": ["EUR", "EUR", "PLN", "PLN", None, "EUR"],
        "merchant_id": ["m1", "m1", "m2", "m2", "m3", "m4"],
        "created_at": pd.to_datetime(
            [
                "2025-03-01 10:00:00",
                "2025-03-01 10:03:00",  # near-duplicate of t1
                "2025-03-02 12:00:00",
                "2025-03-02 13:00:00",
                "2025-03-03 09:00:00",
                "2025-03-04 18:00:00",
            ]
        ),
    }
)


def spend_by_country(users: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Return country, txn_count, total_amount.

    Define and state your join type and null-handling rules.
    """
    # null rule: drop txns missing amount or currency before FX / aggregation
    clean_transactions = transactions.dropna(subset=["amount", "currency"]).copy()
    # map currency -> FX rate by label (not by row position)
    rate = clean_transactions["currency"].map(FX.set_index("currency")["rate"])
    assert rate.isna().sum() == 0  # every remaining currency must exist in FX
    clean_transactions["amount"] = clean_transactions["amount"] * rate  # convert amounts into EUR
    # left join: keep every user/country even if they have zero spend
    joined = users.merge(clean_transactions, on="user_id", how="left")
    # per country: sum converted amounts; count txn_id rows (NaN txn_id => 0 for users with no txns)
    grouped = joined.groupby("country").agg({"amount": "sum", "txn_id": "count"}).reset_index()
    grouped.rename(columns={"txn_id": "txn_count", "amount": "total_amount"}, inplace=True)

    assert set(grouped["country"]) == set(users["country"])  # left join preserved all countries
    assert isinstance(grouped["total_amount"].iloc[0], float)  # spend column is numeric float
    # every cleaned txn was counted exactly once across countries
    assert grouped["txn_count"].sum() == clean_transactions["txn_id"].nunique()
    return grouped  # columns: country, txn_count, total_amount


def flag_near_duplicates(transactions: pd.DataFrame, window_minutes: int = 5) -> pd.DataFrame:
    """Optional follow-up: mark near-duplicate payments.

    Same user_id, same amount, within window_minutes.
    """
    df = transactions.copy()  # work on a copy so we don't mutate the caller's frame
    df["near_duplicate"] = False  # default: every txn is kept until proven duplicate
    window = pd.Timedelta(minutes=window_minutes)  # compare timestamps against this duration

    # groupby yields (group_key, group_df); "_" discards the key we don't need
    for _, group in df.groupby(
        ["user_id", "amount", "merchant_id", "currency"],  # same identity => candidate duplicates
        dropna=False,  # keep NaN amount/currency rows in their own groups
    ):
        ordered = group.sort_values("created_at")  # chronological order for window checks
        times = ordered["created_at"]  # timestamp series aligned with ordered rows
        idxs = ordered.index.to_list()  # original df index labels for safe .loc writes
        i = 0  # anchor: first non-duplicate in the current chain
        while i < len(idxs) - 1:  # need a next row to compare against
            # times are ascending, so later - earlier is a non-negative Timedelta
            if times.iloc[i + 1] - times.iloc[i] <= window:  # next txn is inside the window
                df.loc[idxs[i + 1], "near_duplicate"] = True  # flag the immediate neighbor
                j = i + 2  # scan further rows still tied to the same anchor i
                while j < len(idxs):  # walk forward until the group ends
                    if times.iloc[j] - times.iloc[i] <= window:  # still within window of anchor
                        df.loc[idxs[j], "near_duplicate"] = True  # flag this later duplicate
                        j += 1  # keep checking the next row
                    else:
                        break  # gap too large; stop the duplicate chain for this anchor
                i = j  # jump past the flagged block; next unflagged row becomes the new anchor
            else:
                i += 1  # no near-dup; advance anchor by one row

    # keep non-duplicates only, then drop the helper column before returning
    return df[~df["near_duplicate"]].drop(columns=["near_duplicate"])


if __name__ == "__main__":
    print("users", USERS.shape)
    print("transactions", TRANSACTIONS.shape)
    print(spend_by_country(USERS, TRANSACTIONS))
    print(flag_near_duplicates(TRANSACTIONS))
    print(spend_by_country(USERS, flag_near_duplicates(TRANSACTIONS)))


"""
Get transactions count and total by country.
SELECT 
u.country, 
COALESCE(SUM(t.amount), 0), 
COALESCE(COUNT(t.txn_id), 0) FROM transactions t
LEFT JOIN users u ON t.user_id = u.user_id
GROUP BY u.country
"""

"""
Get transactions count and total by country excluding null currencies.
WITH cleaned_transactions AS (
    SELECT * FROM transactions WHERE currency IS NOT NULL
)
SELECT 
u.country, 
COALESCE(SUM(t.amount), 0), 
COALESCE(COUNT(t.txn_id), 0) 
FROM users u
LEFT JOIN cleaned_transactions t ON u.user_id = t.user_id
GROUP BY u.country
"""
