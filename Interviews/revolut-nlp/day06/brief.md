# Day 06 — Dict aggregation and ML system design

**Time:** Block A ~40 min · Block B ~35 min  
**AI:** Block A allowed for docs only if stuck; prefer no GenAI for the dict drill. Block B closed-book.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_python_dicts.md](lesson_python_dicts.md): Block A: dict aggregation, joins by index, complexity
- [lesson_strings_and_stdlib.md](lesson_strings_and_stdlib.md): Block A extra: strings, hash maps, standard library
- [lesson_fraud_system_design.md](lesson_fraud_system_design.md): Block B: fraud system design and adapting the frame
- [lesson_transformers_and_llms.md](lesson_transformers_and_llms.md): Study: attention, transformers, LLM training and decoding

## Block A — plain Python (no pandas for the aggregation)

`starter.py` gives list-of-dicts for users and transactions (and a join key).

1. Join by `user_id` using loops / dicts (build an index).
2. Compute average income **or** average transaction amount by `country` using dictionaries only — no `pandas`, no `groupby`.
3. Speak time complexity of your approach.
4. Handle countries with no transactions and null amounts explicitly.

## Block B — system design (fraud or credit)

Pick **card fraud detection** unless the interviewer redirects to credit default.

Structure aloud: clarify → data/labels → features → model → evaluation → production → risks.

You must define before diving into models:

- label definition and delayed feedback
- class imbalance strategy
- latency budget
- what you monitor after launch

Interviewer stops you if there is no label definition or no monitoring.

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally `../reference/fraud-design.md`.
