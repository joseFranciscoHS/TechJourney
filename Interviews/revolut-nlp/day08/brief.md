# Day 08 — Full mock without AI + seniority story

**Time:** Block A 45 min timed · Block B ~30 min  
**AI:** Block A **docs only** (pandas docs / cheatsheet). No GenAI. Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_pandas.md](lesson_pandas.md): Block A: ledger nets, as-of joins, daily flow
- [lesson_project_story.md](lesson_project_story.md): Block B: project story, HR screen, stakeholder communication
- [lesson_product_sense_cases.md](lesson_product_sense_cases.md): Study: metric-drop diagnosis and business cases
- [lesson_production_ml.md](lesson_production_ml.md): Study: productionising models and LLM features

## Block A — full mock (new schema, no GenAI)

Build these tables yourself in a scratch file (a new schema, so you cannot lean on Day 03 or Day 07 code):

- `votes(job_id, assessor_id, label, voted_at)`: one row = one vote
- `gold(job_id, true_label)`: audited truth, available for only some jobs

Incremental tasks (4, as in the real session):

1. Per-assessor accuracy against `gold`, with the number of gold jobs each rate is based on.
2. Per-assessor agreement with the leave-one-out consensus; compare it with accuracy against `gold` and say when they differ.
3. Order votes by `voted_at`: for each vote, the consensus of only the votes that came before it (no look-ahead). Say why this matters.
4. Weekly agreement per assessor to spot drift; handle weeks with very few votes.

Edge cases to put in your data: one-vote jobs, ties, NaN labels, an assessor with one job, a job with no gold.

Same scoring as the real interview: clarifying questions, grain, verification, maintainable functions.

The old `starter.py` (`accounts`, `transfers`, `fx_quotes`: net volume, stale FX flag, daily net flow) stays as optional extra practice, in particular for as-of joins.

## Block B — project / seniority

Prepare **one** owned story. In session, answer only what you personally did.

Interviewer probes:

- Problem and constraint
- Your technical decisions (and rejected options)
- Metric and result (numbers)
- What broke in production or evaluation
- What you would redo

Keep to ~5 minutes, then take follow-ups.

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally `../reference/project-story.md`.
