# Day 07 — Full mock with GenAI + support-bot design

**Time:** Block A 45 min timed · Block B ~35 min  
**AI:** Block A **required practice with GenAI open** — narrate every prompt. Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_pandas.md](lesson_pandas.md): Block A: multi-table joins, join QA, top-N, GenAI narration
- [lesson_rag_support_bot.md](lesson_rag_support_bot.md): Block B: support bot / RAG design
- [lesson_data_modeling.md](lesson_data_modeling.md): Study: warehouse and star-schema modeling
- [lesson_llm_applications.md](lesson_llm_applications.md): Study: copilots, tool calling, guardrails, cost

## Block A — full mock (timed)

Treat this as the real Revolut hour.

1. 2 min: brief intro (say your name and one relevant project line).
2. Interviewer sketches schema. Use the votes world from the real email (build the tables yourself in a scratch file, 10 to 20 rows with deliberate edge cases: a one-vote job, a tie, a NaN label, an assessor with one job):
   - `votes(job_id, assessor_id, label, voted_at)`: one row = one vote
   - `assessors(assessor_id, team, joined_at)`
   - `jobs(job_id, category, created_at)`
3. Incremental tasks (unlock next only when current works; there are 4, as in the real session):
   - Task 1: votes per job and per assessor, with data-quality flags (NaN labels, duplicate votes, orphan ids after joins)
   - Task 2: majority label per job (ties are not guessed), plus share of jobs with a single vote
   - Task 3: per-assessor agreement with the leave-one-out consensus (own vote excluded)
   - Task 4: minimum support, and agreement broken down by `category` or `team`
4. Open the drawing tool and sketch the job x assessor grid while you explain Task 3.
5. Narrate every GenAI prompt. Reject anything you cannot explain, say its complexity, verify merges and one row by hand.

Timer: stop at 45 minutes and summarize what works and what you would finish next. Two clean tasks beat four rushed ones.

The older `starter.py` (users, merchants, transactions: merchant summary, join flags, top merchant per country) stays as optional extra practice.

## Block B — NLP role: support bot / RAG

Design Revolut-style customer support assistance:

- What is retrieved (help center, product plan pages, account state tools)?
- When must the bot abstain and escalate to a human?
- Failure modes: hallucinated policy, stale article, wrong product plan
- Offline vs online evaluation: how you measure resolution without rewarding confident nonsense
- Latency and grounding constraints

Name failure modes before architecture.

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally `../reference/support-bot-rag.md`.
