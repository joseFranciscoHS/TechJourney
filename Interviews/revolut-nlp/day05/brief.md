# Day 05 — Business rules and SQL metrics

**Time:** Block A ~45 min · Block B ~30 min  
**AI:** Block A allowed (narrate). Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_pandas.md](lesson_pandas.md): Block A: business rules, dedupe, FX policy, time zones
- [lesson_sql.md](lesson_sql.md): Block B: cohorts, retention, KPIs, suspicious activity
- [lesson_nlp_foundations.md](lesson_nlp_foundations.md): Study: text to numbers, embeddings, NLP metrics

## Block A — pandas

You must **define the business rule out loud before coding**.

1. Near-duplicate payments: propose a rule (keys, time window, which row to keep). Implement `dedupe_payments(transactions, rule) -> DataFrame` plus a column or report of how many rows were dropped.
2. Multi-currency: convert to EUR with `FX_RATES`; decide policy for missing FX (drop vs quarantine). Implement `normalized_spend(transactions, fx_rates)`.
3. Combined: `user_spend_eur_after_rules(users, transactions, fx_rates)` returning per-user EUR spend after your rules.

Edge cases to discuss: timezone on `created_at`, amount nulls, same timestamp ties.

## Block B — SQL metric

Tables: `users(user_id, created_at)`, `transactions(user_id, amount, created_at)`.

Define and query: users who spent more than X in their first 7 days after signup.

State:

- inclusive day boundaries
- timezone assumption
- null amounts
- whether signup day is day 0

Optional second metric: week-1 retention (define “retained”).

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally extend `../reference/sql-windows.md`.
