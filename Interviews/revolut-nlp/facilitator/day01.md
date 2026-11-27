# Day 01 facilitator

## Pass bar

- Asks grain / join type / null amount policy before coding
- Working `spend_by_country` with stated join
- Mentions row-count check after merge
- SQL: distinguishes inner vs left; filter placement effect

## Sample pandas sketch

```python
def spend_by_country(users, transactions):
    t = transactions.dropna(subset=["amount"])  # state this
    m = users.merge(t, on="user_id", how="left")
    out = (
        m.groupby("country", as_index=False)
        .agg(txn_count=("txn_id", "count"), total_amount=("amount", "sum"))
    )
    return out
```

Near-duplicates: sort by user/amount/time; flag if delta ≤ 5 min for same user+amount; keep first.

## SQL traps

- `currency IS NOT NULL` before left join drops txn rows; after join with `WHERE` can turn left join into inner on currency.
- Users with no txns: left join + `count(txn_id)` vs `count(*)`.

## Score cues

Flag silence while GenAI writes; invented columns; no verification.
