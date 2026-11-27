# Day 03 — Data quality and Bayes

**Time:** Block A ~45 min · Block B ~30 min  
**AI:** Block A allowed (narrate). Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_pandas.md](lesson_pandas.md): Block A: data-quality checks and reports
- [lesson_bayes.md](lesson_bayes.md): Block B: Bayes, base rates, PPV
- [lesson_probability_foundations.md](lesson_probability_foundations.md): Block B foundation: probability, expectation, entropy, puzzles
- [lesson_consensus_leave_one_out.md](lesson_consensus_leave_one_out.md): Block A2: votes, consensus, leave-one-out agreement, ties, minimum support

## Block A — pandas

Implement `data_quality_report(df) -> dict` (or a small DataFrame of findings) that checks at least:

- null counts per column
- duplicate primary keys (`txn_id`)
- duplicate logical rows
- impossible amounts (negative, zero if your rule forbids it)
- mixed or null currencies
- dtype surprises (amount stored as string)

Return something an analyst can act on. Say what you would do next for each finding (drop, impute, quarantine).

Follow-up: call the report on a merged users×transactions frame and explain which issues are join artifacts.

## Block A2 — votes, consensus and leave-one-out (priority for the real email)

Read [lesson_consensus_leave_one_out.md](lesson_consensus_leave_one_out.md) first. Then implement the stubs in `starter.py` (`VOTES`: one row = one vote from one assessor on one job):

1. `clean_votes`, then `votes_per_job_and_assessor`.
2. `majority_per_job` (ties are NaN, not the first label).
3. `loo_consensus` and `assessor_agreement`: an assessor's own vote must not count in the consensus it is scored against.
4. Edge cases: one-vote jobs, ties, NaN labels, assessors with one job (`min_scored`).

Say the grain first, draw the job x assessor grid in a notes file or paper, and check one job by hand. If time is short, do this before the data-quality report.

## Block B — Bayes (spoken, closed-book)

Fraud base rate: 1 in 1,000 transactions is fraud.  
A model flags fraud with:

- true positive rate (recall) = 90%
- false positive rate = 5%

A transaction is flagged. What is P(fraud | flagged)? Compute it. Explain the base-rate mistake in one sentence.

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally `../reference/bayes-and-binomial.md`.
