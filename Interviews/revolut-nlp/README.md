# Revolut NLP interview prep

Ten-day grill for the scheduled pandas live-coding hour and the rest of the Revolut data-scientist loop (SQL, statistics, ML fundamentals, system design, NLP role round, project story).

About **55%** of time is live coding. About **45%** is the other competencies at interview depth.

## Competency map

| Area | Bar |
| --- | --- |
| Live coding | Restate task, name table grain, write a function, check row counts / nulls / duplicates, absorb follow-ups |
| SQL | Joins, window functions, metric definitions, null and timezone assumptions |
| Statistics | Bayes with base rates, binomial MLE spoken with a short derivation |
| ML fundamentals | Bias/variance, L1 vs L2, precision/recall for rare events, leakage |
| ML system design | Fraud or credit: labels, imbalance, latency, monitoring |
| NLP role | Support bot / RAG: retrieve, abstain, evaluate resolution |
| Seniority | One owned project story with metrics and production failure |

## What the real email asks for (priority)

The scheduled Problem Solving Interview is one pandas-style hour on CoderPad: up to 4 incremental tasks about assessors voting on jobs (consensus, leave-one-out agreement, one-vote jobs, NaN, tiny samples), with a drawing tool and GenAI allowed. Two clean tasks pass; quality beats speed.

Must do, Block A only (about 7 sessions): Day 02, Day 03 (including the new [consensus lesson](day03/lesson_consensus_leave_one_out.md)), Day 04, Day 05, Day 07, Day 08, Day 10. First redo the two Day 01 items in `PROGRESS.md`.

Compressed to 5 days: Day 03 (with consensus), Day 04 A, Day 07 A, Day 08 A, Day 10. Do not drop the two mocks.

Optional for this round (still useful for later rounds in the loop): Day 06 fraud design, Day 07 Block B (RAG), Day 09, the SQL blocks, and the study lessons on deep learning, transformers, LLM applications and production ML. Keep Day 06's dict lesson: a plain-Python leave-one-out with `defaultdict(Counter)` is allowed and plausible.

## Day index

| Day | Block A | Block B |
| --- | --- | --- |
| [01](day01/) | Diagnostic: transactions schema, pandas | SQL joins on the same tables |
| [02](day02/) | Reshape: melt / pivot, dtypes, time | SQL rolling 7-day window |
| [03](day03/) | Data-quality function + votes / leave-one-out consensus | Bayes + base-rate mistake |
| [04](day04/) | Incremental constraints on a frame | ML fundamentals + leakage |
| [05](day05/) | Near-duplicates, multi-currency | SQL retention / first-week spend |
| [06](day06/) | Dict aggregation (no pandas) | Fraud or credit system design |
| [07](day07/) | Full mock with GenAI narration | Support-bot / RAG design |
| [08](day08/) | Full mock, docs only | Project / seniority story |
| [09](day09/) | Binomial MLE + Bayes (spoken) | Easy algo buffer (tree / list) |
| [10](day10/) | Short pandas warm-up | Rapid-fire + on-screen checklist |

## Lessons (34 self-contained files)

Each day folder has lessons that teach the day's topics from zero to senior/lead level, with their own example data, real outputs, warnings, practice problems with solutions, a spoken script and a cheat sheet. They never depend on `starter.py` or `brief.md`. Each lesson has three levels: Level 1 foundations, Level 2 working practitioner, Level 3 senior / lead.

| Day | Lessons |
| --- | --- |
| 01 | [pandas](day01/lesson_pandas.md), [SQL](day01/lesson_sql.md) |
| 02 | [pandas](day02/lesson_pandas.md), [SQL windows](day02/lesson_sql.md), [SQL patterns](day02/lesson_sql_patterns.md) |
| 03 | [data quality](day03/lesson_pandas.md), [consensus and leave-one-out](day03/lesson_consensus_leave_one_out.md), [Bayes](day03/lesson_bayes.md), [probability](day03/lesson_probability_foundations.md) |
| 04 | [features and labeling](day04/lesson_pandas.md), [ML fundamentals](day04/lesson_ml_fundamentals.md), [deep learning](day04/lesson_deep_learning_fundamentals.md), [core statistics](day04/lesson_stats_core.md) |
| 05 | [business rules](day05/lesson_pandas.md), [SQL cohorts and KPIs](day05/lesson_sql.md), [NLP foundations](day05/lesson_nlp_foundations.md) |
| 06 | [dicts](day06/lesson_python_dicts.md), [strings and stdlib](day06/lesson_strings_and_stdlib.md), [fraud design](day06/lesson_fraud_system_design.md), [transformers and LLMs](day06/lesson_transformers_and_llms.md) |
| 07 | [joins and top-N](day07/lesson_pandas.md), [RAG support bot](day07/lesson_rag_support_bot.md), [data modeling](day07/lesson_data_modeling.md), [LLM applications](day07/lesson_llm_applications.md) |
| 08 | [ledger and as-of joins](day08/lesson_pandas.md), [project story](day08/lesson_project_story.md), [product sense](day08/lesson_product_sense_cases.md), [production ML](day08/lesson_production_ml.md) |
| 09 | [MLE and Bayes](day09/lesson_stats_mle.md), [A/B testing](day09/lesson_ab_testing.md), [bot evaluation](day09/lesson_bot_evaluation.md), [algorithms](day09/lesson_algorithms.md) |
| 10 | [interview playbook](day10/lesson_interview_playbook.md), [NLP/LLM rapid-fire](day10/lesson_nlp_llm_rapid_fire.md) |

Heaviest reading days: 04, 06, 07 and 08. The "Study" lessons (deep learning, core statistics, NLP foundations, transformers, data modeling, LLM applications, product sense, production ML) are not tied to a drill, so you can read them earlier or later in the 10 days.

### Job description and interview guide map

| What they ask for | Where it is taught |
| --- | --- |
| Deep learning in NLP and LLMs | Day 04 deep learning, Day 05 NLP foundations, Day 06 transformers and LLMs |
| Assistants, chatbots, copilots | Day 07 RAG and LLM applications, Day 09 bot evaluation |
| Python and SQL | Days 01 to 08 pandas, SQL, dict and string lessons |
| Production tools | Day 08 production ML |
| Probability and statistics | Day 03 probability and Bayes, Day 04 core statistics, Day 09 MLE and A/B testing |
| Diagnosing problems, productionising research | Day 08 product sense, production ML, project story |
| Communication with Product Owners | Day 08 project story (stakeholder section), Day 10 playbook |
| SQL window and retention questions (Interview Query list) | Day 01 SQL, Day 02 SQL and SQL patterns, Day 05 SQL |
| Data modeling (warehouse design) | Day 07 data modeling |
| A/B testing and experiment validity | Day 09 A/B testing |
| Assessor votes, consensus, leave-one-out agreement (the email) | Day 03 consensus lesson, Day 07 and 08 mocks, Day 10 re-do |
| Strings, hash maps, tree and list algorithms | Day 06 strings and stdlib, Day 09 algorithms |

## Setup

```bash
cd Interviews/revolut-nlp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run a day

1. Read the day's lessons (links are at the top of `dayNN/brief.md`), then `dayNN/brief.md`.
2. Implement in `dayNN/starter.py` when present.
3. Debrief into `dayNN/notes.md` and `PROGRESS.md`.
4. Prefer Block A if the day is short.

Facilitator keys for the interviewer live under [`facilitator/`](facilitator/). Do not open a day’s key before you attempt that day.
