# Day 04 — Incremental coding and ML fundamentals

**Time:** Block A ~45–60 min · Block B ~30 min  
**AI:** Block A allowed (narrate). Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_pandas.md](lesson_pandas.md): Block A: feature frames, pipelines, rule-based labeling
- [lesson_ml_fundamentals.md](lesson_ml_fundamentals.md): Block B: bias/variance, L1/L2, metrics, leakage
- [lesson_deep_learning_fundamentals.md](lesson_deep_learning_fundamentals.md): Study: neural nets, backprop, optimizers
- [lesson_stats_core.md](lesson_stats_core.md): Study: distributions, intervals, tests, skewed data

## Block A — pandas (incremental)

Start from the Day 01-style users/transactions frame in `starter.py`.

Task 1: `feature_frame(users, transactions)` with per-user features:

- `txn_count`
- `total_amount` (null amounts excluded; say so)
- `avg_amount`
- `n_currencies`
- `days_since_signup` at a fixed `as_of` timestamp

Then absorb constraints one at a time (interviewer adds; redesign without a full rewrite if possible):

1. Exclude near-duplicates (same user, same amount, within 5 minutes) before aggregating.
2. Convert all amounts to EUR using a rates table; drop rows with unknown currency.
3. Add `pct_spend_top_merchant` per user.
4. Users with zero remaining txns must still appear with zeros / nulls you justify.

Prefer function boundaries so each constraint is a pipeline step.

## Block B — ML fundamentals (spoken)

Answer out loud:

1. Bias vs variance: what does each look like on a fraud model?
2. L1 vs L2: effect on weights; when you prefer each.
3. Metric for rare fraud: accuracy vs precision/recall vs PR-AUC. Pick one and defend it.
4. Leakage: interviewer describes a feature “hours_until_chargeback”. Catch it and explain why.

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally `../reference/ml-fundamentals.md`.
