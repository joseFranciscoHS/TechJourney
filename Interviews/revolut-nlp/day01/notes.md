# Day 01 notes

Filled after the grill (2026-10-02).

## Clarifying questions I asked

- Spend by user nationality vs currency?
- Null handling for amount / currency / country?
- FX standardization vs summing mixed currencies?
- How to define near-duplicates (keys + window)?
- Does `merchant_id` participate in the duplicate key?

## Approach (Block A)

- Left join `users` → cleaned transactions (keep all countries).
- Drop null `amount` and null `currency` before FX.
- Convert to EUR via FX map; assert no unknown currencies remain.
- Near-duplicates: same `user_id`, `amount`, `currency`, `merchant_id`; tumbling window from kept original; code used `<= 5 minutes` (verbal rule was strictly `< 5`).
- Dedupe as a pipeline step: `spend_by_country(users, flag_near_duplicates(txns))`.
- Final sample result: ES 30.0 / 2, PL 11.5 / 1, RO 0.0 / 0.

## Edge cases I checked / missed

- Checked: all countries preserved; cleaned txn count assert; hand check ES.
- Missed initially: assert vs raw txn count (null amount dropped).
- Missed initially: SQL join direction (`transactions` left `users` keeps txns, not countries).
- Watch: unknown currency not in FX table; `<=` vs `<` window; wire dedupe into documented pipeline.

## SQL answers (Block B)

```sql
-- Q1: all countries, zero-fill spend
SELECT
  u.country,
  COALESCE(SUM(t.amount), 0) AS total_amount,
  COUNT(t.txn_id) AS txn_count
FROM users u
LEFT JOIN transactions t ON u.user_id = t.user_id
GROUP BY u.country;

-- Q2: filter currency before join to preserve users with no qualifying txns
WITH clean_transactions AS (
  SELECT * FROM transactions WHERE currency IS NOT NULL
)
SELECT
  u.country,
  COALESCE(SUM(t.amount), 0) AS total_amount,
  COUNT(t.txn_id) AS txn_count
FROM users u
LEFT JOIN clean_transactions t ON u.user_id = t.user_id
GROUP BY u.country;
```

Outer `WHERE t.currency IS NOT NULL` after a left join acts like an inner join and can drop RO / unmatched users.

## Interviewer flags

- Strong clarifying questions and FX reasoning.
- SQL join side and SELECT/GROUP BY mismatch (`user_id` vs `country`) needed correction.
- Align window inequality with the spoken rule.

## Redo

- One timed SQL-only drill: left join from the entity you want to keep; filter-before-join vs WHERE.
- Decide and document `<` vs `<=` for the 5-minute window; add a unit case at exactly 5 minutes.
