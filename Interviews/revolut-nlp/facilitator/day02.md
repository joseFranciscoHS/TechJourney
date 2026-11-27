# Day 02 facilitator

## Pass bar

- States wide grain: user × date
- melt of spend_* (+ optional login); pivot round-trip awareness
- SQL: defines active; window or self-join for rolling 7d; states user-day grain

## Melt check

After melting three spend cols: 4 users×dates rows × 3 = 12 spend rows if all kept including nulls.

## SQL sketch

```sql
-- user-day activity then rolling distinct users (dialect-flexible sketch)
WITH daily AS (
  SELECT user_id, DATE(created_at) AS d, SUM(amount) AS spend
  FROM transactions
  WHERE amount > 0
  GROUP BY 1, 2
)
SELECT d, SUM(spend) OVER (
  ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
) AS spend_7d
FROM (SELECT d, SUM(spend) AS spend FROM daily GROUP BY 1) x;
```

Adjust if they need distinct users in window (harder: may need distinct explosion or approximate).
