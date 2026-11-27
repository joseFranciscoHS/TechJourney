# Day 02 — Reshape and windows

**Time:** Block A ~45 min · Block B ~30 min  
**AI:** Block A allowed (narrate). Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_pandas.md](lesson_pandas.md): Block A: wide vs long, melt/pivot, dates, dtypes, round trips
- [lesson_sql.md](lesson_sql.md): Block B: window functions, rolling 7-day metrics
- [lesson_sql_patterns.md](lesson_sql_patterns.md): Block B extra: month-over-month, nth purchase, consecutive growth, cumulative reset, ledger SQL

## Schema sketch

**daily_metrics** (wide): one row per `user_id` × `metric_date`, with columns `spend_eur`, `spend_usd`, `spend_gbp`, `login_count`.

**events** (long alternative): `user_id`, `event_date`, `metric`, `value`.

## Block A — pandas

1. State the grain of the wide table.
2. Implement `wide_to_long(daily_metrics)` using melt (or equivalent) → long frame with columns `user_id`, `metric_date`, `currency_or_metric`, `value`.
3. Implement `long_to_wide(events)` using pivot.
4. Parse any string timestamps; fix dtypes.
5. Follow-up: compute spend per user-day across currencies after melt (define how nulls count).

Verify: row count after melt = users × dates × melted columns (for non-null policy you choose).

## Block B — SQL

Tables: `users(user_id, created_at)`, `transactions(user_id, amount, created_at)`.

1. Rolling 7-day active users or rolling 7-day spend. State the grain (user-day vs calendar-day).
2. What does “active” mean if a user has a refund (negative amount)? Define it before writing the query.

## After the session

Fill `notes.md`, `../PROGRESS.md`, and optionally `../reference/sql-windows.md`.
