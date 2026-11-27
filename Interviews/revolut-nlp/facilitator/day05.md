# Day 05 facilitator

## Force a spoken rule before code

Example acceptable rule: same user_id + amount + currency, keep earliest txn_id, drop others within 5 minutes.

GBP missing from FX_RATES → quarantine or drop; candidate must say which.

## SQL first-week spend

```sql
SELECT u.user_id
FROM users u
JOIN transactions t ON t.user_id = u.user_id
WHERE t.created_at >= u.created_at
  AND t.created_at < u.created_at + INTERVAL '7' DAY
  AND t.amount IS NOT NULL
GROUP BY u.user_id
HAVING SUM(t.amount) > :X;
```

Probe timezone and inclusive bounds.
