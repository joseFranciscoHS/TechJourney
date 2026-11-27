# Day 01 — Diagnostic

**Time:** Block A ~45 min · Block B ~30 min  
**AI:** Block A allowed (narrate). Block B closed-book.

Lessons (self-contained, simple to senior):

- [lesson_pandas.md](lesson_pandas.md) for Block A: grain, joins, nulls, FX, near-duplicates.
- [lesson_sql.md](lesson_sql.md) for Block B: joins, NULLs, the left-join `WHERE` trap, fan-out, latest-row-per-group.

Then use `starter.py` for the grill.

## Schema sketch (drawing tool)

Imagine the interviewer draws:

**users**

| column | type | notes |
| --- | --- | --- |
| user_id | int | PK |
| country | str | ISO country code |
| created_at | datetime | signup |

**transactions**

| column | type | notes |
| --- | --- | --- |
| txn_id | str | PK |
| user_id | int | FK → users |
| amount | float | always positive when present |
| currency | str | may be null |
| merchant_id | str | may be null |
| created_at | datetime | event time UTC |

Grain: one row in `transactions` is one settled card payment.

## Block A — pandas

1. Ask clarifying questions before coding.
2. Implement `spend_by_country(users, transactions)` → DataFrame with `country`, `txn_count`, `total_amount`.
3. Follow-ups the interviewer may add (do not pre-solve all; absorb one at a time):
   - Inner join vs left join: what happens to users with no spend?
   - Rows with null `currency`
   - Near-duplicate payments: same `user_id`, same `amount`, within 5 minutes

Verify: row counts before/after merge, nulls, a one-row hand check.

## Block B — SQL (same tables)

Speak the grain and join cardinality, then write SQL (as text is fine).

1. Total spend and txn count per country (users with no txns included or excluded — state which).
2. How does filtering `currency IS NOT NULL` before vs after a left join change the user count?

## After the session

Fill `notes.md` and a row in `../PROGRESS.md`.
