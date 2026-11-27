# Agent guide: Revolut NLP interview prep

Private 10-day prep for the Revolut Data Scientist (NLP Deep Learning Engineer) loop. Live under [`Interviews/revolut-nlp/`](.).

## Session protocol

1. Open that day’s `brief.md` only when the candidate is ready to start.
2. Coding days: work in `starter.py`. Synthetic tables live in Python (repo gitignore drops `*.csv` / `data/`).
3. Block A (pandas): GenAI and docs allowed. Candidate must state the goal before prompting, type the core themselves, and verify on a hand-checkable row.
4. Block B (SQL, stats, ML, design, NLP, seniority): closed-book unless the brief says otherwise.
5. After the session: fill `notes.md` and, when useful, a short file under `reference/`. Update `PROGRESS.md`. Do not write solutions into `brief.md` or `starter.py` before the grill.

## Layout

- `README.md` — 10-day index and competency map
- `PROGRESS.md` — attempts, failures, redo list
- `requirements.txt` — pandas, numpy
- `day01/` … `day10/` — `brief.md`, optional `starter.py`, post-session `notes.md`
- `dayNN/lesson_*.md` — self-contained teaching lessons (simple to senior). They never reference `starter.py`, `brief.md` or `facilitator/`, and use their own example data
- `reference/` — crib sheets written after closed-book blocks
- `facilitator/` — interviewer keys only; do not open before attempting that day

## Do not

- Put this workstream in DWMRI, Portfolio, or the AI Engineering course clone
- Pre-fill `notes.md` with answers
- Skip Block A to revise theory when time is short
