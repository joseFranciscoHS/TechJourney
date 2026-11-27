# Day 10 — Dress rehearsal

**Time:** ~60–75 min total  
**AI:** Block A as in the real email (allowed, narrated). Rapid-fire closed-book. No new topics.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_interview_playbook.md](lesson_interview_playbook.md): Whole session: first minute, verification, rapid-fire frames, checklist template
- [lesson_nlp_llm_rapid_fire.md](lesson_nlp_llm_rapid_fire.md): Rapid-fire NLP/LLM questions and diagnosis cases

## Block A — short pandas warm-up (~20 min)

Use `starter.py` (compact users/transactions). Deliver a working `spend_by_country` with one follow-up (null currency **or** near-duplicates). Focus on narration and verification, not novelty.

Then, ~10 min: re-do Day 03's `loo_consensus` from a blank file while narrating and sketching the job x assessor grid in a drawing tool.

## Block B — rapid-fire (~25 min)

Answer briefly (2–4 minutes each):

1. SQL: rolling 7-day active users — grain + sketch of window query.
2. Metric choice: rare fraud — what you optimize and why.
3. NLP eval: one offline and one online measure for a support bot; abstain rule in one sentence.
4. Project story: 3-minute version with one number and one production lesson.

## Closing — personal on-screen checklist

Write your own checklist into `notes.md` and copy a clean version to `../reference/onscreen-checklist.md`. Include at least:

- clarifying question + grain
- function boundary before coding
- verify merge counts / nulls
- GenAI: state goal → prompt → reject unknowns → hand-check a row
- leave time to summarize
- drawing tool: sketch the data (job x assessor grid, vote counts) while narrating, before coding
- bias check: is any row counted in the number it is compared to (leave-one-out)?
- edge cases named early: one-vote jobs, ties, NaN, tiny samples
- say the complexity of any pasted code

## After the session

Update `../PROGRESS.md`. Do not open new study topics.
