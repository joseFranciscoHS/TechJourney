# Lesson: the interview playbook (first minute, verification, pacing, pushback, wrap-up)

This lesson is self-contained. It teaches no new data-science topic. It teaches how to behave during a live coding or Q&A interview so that what you already know shows up. Every output below was produced by running the code with pandas 3.0 and the Python standard library.

**Who it is for:** you, the day before or the week of the interview, when you are nervous. It starts from "what do I say in the first minute" and ends with how a senior or lead person paces a 45-minute hour, handles pushback and summarizes for a non-technical listener.

**Example world:** a cinema chain with a membership app. There are `members` (people with an account and a country) and `tickets` (each time someone buys a ticket, possibly in a different currency). The tables are tiny on purpose so you can check everything by hand.

Optional further reading (the lessons that teach the content behind the answer frames): [rolling windows in SQL](../day02/lesson_sql.md), [ML fundamentals and rare-event metrics](../day04/lesson_ml_fundamentals.md), [bot evaluation](../day09/lesson_bot_evaluation.md), [the project story](../day08/lesson_project_story.md), [strings and the standard library](../day06/lesson_strings_and_stdlib.md), [A/B testing](../day09/lesson_ab_testing.md). You do not need to open any of them to use this lesson.

## Why this gets asked

Interviewers rarely fail a candidate for forgetting a function name. They fail candidates for visible habits: starting to type before the task is clear, producing a number nobody checked, going silent when stuck, arguing when challenged, or ending the hour without saying what is done. Those are exactly the habits a team fears when it imagines working with you.

A strong session sounds like this: "Let me restate the task. One row in tickets is one purchase, and I want one row per country. Three questions: which currency do you want the answer in, what should I do with tickets that have no currency, and should countries with no tickets appear? I will write one function that returns the table plus a small audit of what I dropped, then check the row counts. If you are happy with that I will start."

The same hour also includes surprises: rapid-fire questions, an assistant that you may or may not be allowed to use, and a library you have never touched. This lesson gives you a script for each.

## Glossary

- **Grain:** what one row of a table represents. "One row per purchase", "one row per country per day".
- **Clarifying question:** a question whose answer would change your code. "Which currency?" is clarifying. "Is this hard?" is not.
- **Function boundary:** the line between "inputs come in" and "a result goes out". A function with a clear boundary takes DataFrames as arguments, returns a new DataFrame, and does not change its arguments.
- **Pure function:** same inputs give the same output, and nothing outside the function is modified.
- **Mutation:** changing an object in place (for example adding a column to a DataFrame you were given). The caller sees the change, often without wanting it.
- **Audit counters:** small numbers you report next to a result: rows dropped, nulls found, duplicates removed.
- **Fan-out:** a join that repeats rows of one table because the key is not unique on the other side. Sums are then counted more than once.
- **Orphan:** a row whose foreign key matches nothing in the other table.
- **Time-boxing:** deciding in advance how long you will spend on a task and moving on when the time is up.
- **Hand-check:** computing one output value yourself from the raw rows and comparing it to the code's value.
- **Abstain rule:** the condition under which an assistant says "I cannot answer, let me hand you to a person" instead of guessing.
- **Base rate:** how common something is overall. Fraud at 0.5% of transactions has a base rate of 0.005.
- **p-value:** the probability, assuming the null hypothesis is true, of seeing a result at least as extreme as the one observed. It is not the probability that the null hypothesis is true.
- **Dialect:** the flavour of SQL (SQLite, PostgreSQL, BigQuery, MySQL, T-SQL). Date functions and some syntax differ between them.

---

## The data used in this lesson

```python
import numpy as np
import pandas as pd

members = pd.DataFrame(
    {
        "member_id": [1, 2, 3, 4],
        "country": ["ES", "ES", "PT", "PL"],
    }
)

tickets = pd.DataFrame(
    {
        "ticket_id": ["t1", "t2", "t3", "t4", "t4", "t5", "t6"],
        "member_id": [1, 1, 2, 3, 3, 9, 2],
        "amount": [10.0, 12.0, 8.0, 40.0, 40.0, 7.0, 9.0],
        "currency": ["EUR", "EUR", "EUR", "PLN", "PLN", "EUR", None],
    }
)

fx_to_eur = {"EUR": 1.0, "PLN": 0.23}

print(members)
print(tickets)
print(members.shape, tickets.shape)
```

<!-- output -->
```text
   member_id country
0          1      ES
1          2      ES
2          3      PT
3          4      PL
  ticket_id  member_id  amount currency
0        t1          1    10.0      EUR
1        t2          1    12.0      EUR
2        t3          2     8.0      EUR
3        t4          3    40.0      PLN
4        t4          3    40.0      PLN
5        t5          9     7.0      EUR
6        t6          2     9.0      NaN
(4, 2) (7, 4)
```

Read it the way you would in the interview. `members` has 4 rows, one per member. `tickets` has 7 rows, but `t4` appears twice with identical values (a duplicate), `t5` belongs to member 9 who is not in `members` (an orphan), and `t6` has no currency (a null). Nobody told you that. You find it by looking, and the habits below are how you look quickly.

---

# Level 1: Foundations

Goal: spend the first minute well, and write code in pieces that can be checked.

## 1.1 The first-minute script

The first minute decides how the rest of the hour feels. You do four things, in this order, out loud:

1. **Restate the task** in one sentence, in your own words.
2. **Name the grains**: what one row means in each input and what one row means in the output.
3. **Ask three clarifying questions**, the ones whose answers change the code.
4. **State the plan** in two or three steps, then ask "does that match what you had in mind?"

Why three questions? One feels like you did not look at the data. Ten feels like stalling. Three that change the code show judgment. Good default categories: units and currency, how to treat missing values and duplicates, and which rows must appear even with no activity (a left versus inner decision).

Here is the script, filled in for the task "give me spend per country":

| Step | What you say |
| --- | --- |
| Restate | "You want total ticket spend per country, from members and tickets." |
| Grains | "tickets is one row per purchase. members is one row per member. The output is one row per country." |
| Q1 | "Which currency should the totals be in, and do we have rates?" |
| Q2 | "Some tickets have no currency and some are repeated. Drop, flag, or guess?" |
| Q3 | "Should a country with zero tickets appear with 0?" |
| Plan | "Dedupe tickets by id, convert to EUR, join to members from the members side, group by country, and report what I dropped. Sound right?" |

To say "name the grains" with evidence, use a tiny helper that proves what a row means. It is the code version of the second step.

```python
def describe_grain(df, key, name):
    """Print rows, distinct keys, and duplicate keys. Does not modify df."""
    n_rows = len(df)
    n_keys = df[key].nunique()
    dup_rows = int(df.duplicated(subset=[key], keep=False).sum())
    print(f"{name}: {n_rows} rows, {n_keys} distinct {key}, {dup_rows} rows share a {key}")

describe_grain(members, "member_id", "members")
describe_grain(tickets, "ticket_id", "tickets")
```

<!-- output -->
```text
members: 4 rows, 4 distinct member_id, 0 rows share a member_id
tickets: 7 rows, 6 distinct ticket_id, 2 rows share a ticket_id
```

The output confirms what you saw: `members` is clean at one row per `member_id`, while `tickets` has two rows that share a `ticket_id`. If you had assumed "one row per ticket" without checking, a plain sum would count `t4` twice. Say the discovery out loud: "ticket_id is not unique, so I need a dedupe rule before summing."

**Notes**

- Ask questions in the tone of someone planning, not someone worried. "I will assume X unless you tell me otherwise" is a question that also saves time.
- If the interviewer answers "your call", that is permission. Say your choice and write it as a comment so you cannot forget it.
- Write the answers to your three questions on the screen (a comment at the top of the file). It becomes your spec and your summary at the end.

## 1.2 The function-boundary habit

Before writing logic, write the signature and the docstring. This takes ten seconds and gives you a place to test from.

```python
def spend_by_country(members, tickets, fx_to_eur):
    """Return (result, audit).

    result: one row per country, columns country and spend_eur.
    audit:  dict of counters for rows dropped or flagged.
    Does not modify its inputs.
    """
    audit = {}
    t = tickets.drop_duplicates(subset=["ticket_id"])
    audit["duplicates_removed"] = len(tickets) - len(t)

    known_member = t["member_id"].isin(members["member_id"])
    audit["orphan_tickets"] = int((~known_member).sum())
    t = t[known_member]

    rate = t["currency"].map(fx_to_eur)
    audit["unknown_currency"] = int(rate.isna().sum())
    t = t.assign(amount_eur=t["amount"] * rate).dropna(subset=["amount_eur"])

    per_member = t.groupby("member_id", as_index=False)["amount_eur"].sum()
    joined = members.merge(per_member, on="member_id", how="left", validate="one_to_one")
    joined["amount_eur"] = joined["amount_eur"].fillna(0.0)
    result = (
        joined.groupby("country", as_index=False)["amount_eur"].sum()
        .rename(columns={"amount_eur": "spend_eur"})
        .sort_values("country", ignore_index=True)
    )
    return result, audit

result, audit = spend_by_country(members, tickets, fx_to_eur)
print(result)
print(audit)
```

<!-- output -->
```text
  country  spend_eur
0      ES       30.0
1      PL        0.0
2      PT        9.2
{'duplicates_removed': 1, 'orphan_tickets': 1, 'unknown_currency': 1}
```

Hand-check with the raw rows. Spain has members 1 and 2. Member 1 bought `t1` (10) and `t2` (12), member 2 bought `t3` (8) and `t6`, which has no currency and so is excluded and counted. That gives 30 for ES. Portugal has member 3 with `t4`, 40 PLN times 0.23 is 9.2, counted once because the duplicate was removed. Poland has no tickets and appears as 0 because we started from `members`. The audit says one duplicate, one orphan and one unknown currency, which matches the three oddities we found in the data.

Notice the three boundaries. Inputs are arguments, outputs are returned (never printed inside), and the audit travels with the result so you can speak to it.

A second small example: the function can be called twice and gives the same answer, because it does not change `tickets`.

```python
before = tickets.copy()
r1, a1 = spend_by_country(members, tickets, fx_to_eur)
r2, a2 = spend_by_country(members, tickets, fx_to_eur)
print(r1.equals(r2), a1 == a2)
print("inputs unchanged:", tickets.equals(before))
```

<!-- output -->
```text
True True
inputs unchanged: True
```

**Notes**

- Return data, do not print inside the function. Printing is for the caller.
- Split "clean", "join" and "aggregate" into separate small functions once the function grows past about 20 lines. Each can then be checked alone.
- When the interviewer adds a follow-up ("now exclude refunds"), a function boundary means you change one place.

## Level 1 self-check

- Can you say the four steps of the first minute in order without looking?
- Can you say what grain each of your inputs and your output has?
- Can you name three kinds of clarifying question (units, missing and duplicate handling, which rows must appear)?
- Can you write a signature and a docstring before any logic?
- Does your function return its result instead of printing it?

---

# Level 2: Working practitioner

Goal: verify before you speak, answer the four rapid-fire questions with a frame, use a GenAI assistant safely, and survive an online assessment and an assistant-free coding hour.

## 2.1 The verification checklist and a reusable `check_frame`

Four checks, in this order. They take under a minute and catch most mistakes:

1. **Row counts:** how many rows in, how many out, and does the difference have a reason?
2. **Nulls:** which columns have nulls, and are they expected?
3. **Duplicates:** is the key unique where it should be?
4. **One hand-checked row:** compute one output value from the raw rows.

Here is a helper you can type from memory in under a minute. It returns findings instead of raising, so you can run it on every intermediate frame.

```python
def check_frame(df, key=None, name="frame", expected_rows=None, not_null=()):
    """Return a list of findings about df. Does not modify df."""
    findings = [f"{name}: {len(df)} rows x {df.shape[1]} cols"]
    if expected_rows is not None and len(df) != expected_rows:
        findings.append(f"  FAIL row count: expected {expected_rows}, got {len(df)}")
    null_counts = df.isna().sum()
    for col, n in null_counts[null_counts > 0].items():
        tag = "FAIL" if col in not_null else "note"
        findings.append(f"  {tag} nulls: {col} has {n}")
    for col in not_null:
        if col not in null_counts.index:
            findings.append(f"  FAIL missing column: {col}")
    if key is not None:
        keys = [key] if isinstance(key, str) else list(key)
        n_dup = int(df.duplicated(subset=keys, keep=False).sum())
        if n_dup:
            findings.append(f"  FAIL duplicate key {keys}: {n_dup} rows share a key")
    n_full = int(df.duplicated().sum())
    if n_full:
        findings.append(f"  note fully duplicated rows: {n_full}")
    return findings

for line in check_frame(tickets, key="ticket_id", name="tickets", not_null=["amount"]):
    print(line)
for line in check_frame(result, key="country", name="result", expected_rows=members["country"].nunique()):
    print(line)
```

<!-- output -->
```text
tickets: 7 rows x 4 cols
  note nulls: currency has 1
  FAIL duplicate key ['ticket_id']: 2 rows share a key
  note fully duplicated rows: 1
result: 3 rows x 2 cols
```

The input table is flagged for a duplicate key, a null currency and one fully duplicated row, and the result passes. A passing check does not prove correctness. It proves the cheap things are fine, which lets you spend your attention on the hard ones.

Now the same helper catching a bug you will really make: a join that fans out. Suppose someone adds a second table with one row per member per month and joins it without thinking.

```python
loyalty = pd.DataFrame(
    {
        "member_id": [1, 1, 1, 2, 3],
        "month": ["2026-01", "2026-02", "2026-03", "2026-01", "2026-01"],
        "points": [5, 7, 3, 4, 9],
    }
)

bad = members.merge(loyalty, on="member_id", how="left")
for line in check_frame(bad, key="member_id", name="members+loyalty", expected_rows=len(members)):
    print(line)
print(bad)
```

<!-- output -->
```text
members+loyalty: 6 rows x 4 cols
  FAIL row count: expected 4, got 6
  note nulls: month has 1
  note nulls: points has 1
  FAIL duplicate key ['member_id']: 3 rows share a key
   member_id country    month  points
0          1      ES  2026-01     5.0
1          1      ES  2026-02     7.0
2          1      ES  2026-03     3.0
3          2      ES  2026-01     4.0
4          3      PT  2026-01     9.0
5          4      PL      NaN     NaN
```

Four members went in and six rows came out, because member 1 has three loyalty rows. The checker prints the row-count failure and the duplicate key. If you then summed any member-level column, member 1 would count three times.

The fourth step is the hand-check. Pick one output row, trace it back to the raw rows, and compare.

```python
raw = tickets.drop_duplicates("ticket_id")
hand = raw.loc[raw["ticket_id"].eq("t4"), "amount"].iloc[0] * fx_to_eur["PLN"]
code = result.loc[result["country"].eq("PT"), "spend_eur"].iloc[0]
print("hand:", round(hand, 2), "code:", round(code, 2), "match:", bool(np.isclose(hand, code)))
```

<!-- output -->
```text
hand: 9.2 code: 9.2 match: True
```

Say it aloud while you do it: "Portugal has one member with one ticket, 40 PLN. At 0.23 that is 9.2. The code agrees."

**Notes**

- Use `np.isclose` for floats, never `==`.
- Pick the hand-check row to be an odd one: a member with a null, or a country with several members. Checking the easy row proves little.
- Keep `check_frame` returning a list. You can later turn findings into `assert` statements if the interviewer wants tests.

## 2.2 Answer frames for the four rapid-fire questions

Rapid-fire questions are closed-book, 2-4 minutes each. A frame is a skeleton you fill in, so nerves cannot make you forget a part. Each frame below has a model answer. Each links to the lesson that teaches the content, as optional further reading.

### Frame 1: "Rolling 7-day active users" (SQL)

Further reading: [window functions and rolling windows](../day02/lesson_sql.md).

Frame: **grain, calendar, window, distinct, sketch, edge cases.**

Model answer: "The output grain is one row per calendar day: for day D, the number of distinct users with at least one event between D minus 6 and D inclusive. Counting distinct users over a window is the catch: `COUNT(DISTINCT ...)` is not allowed as a window function in several dialects, so I do not use a row-based window over events. Instead I build a calendar table, so days with no events still appear, and join each calendar day to the events in its seven-day range, then `COUNT(DISTINCT user_id)` grouped by day. Edge cases: the first six days have a shorter history, and a user with several events in the range counts once. I would state the dialect. In PostgreSQL the date arithmetic is `d - 6`, in SQLite it is `date(d, '-6 day')`, in BigQuery `DATE_SUB(d, INTERVAL 6 DAY)`."

Here it is on a small table, in SQLite.

```sql
CREATE TABLE activity (user_id INTEGER, day TEXT);
INSERT INTO activity VALUES
 (1,'2026-03-01'),(2,'2026-03-01'),(1,'2026-03-02'),(1,'2026-03-02'),
 (3,'2026-03-04'),(2,'2026-03-08'),(4,'2026-03-08'),(1,'2026-03-10');

WITH RECURSIVE cal(d) AS (
  SELECT '2026-03-01'
  UNION ALL
  SELECT date(d, '+1 day') FROM cal WHERE d < '2026-03-10'
)
SELECT cal.d AS day, COUNT(DISTINCT a.user_id) AS active_7d
FROM cal
LEFT JOIN activity a
  ON a.day BETWEEN date(cal.d, '-6 day') AND cal.d
GROUP BY cal.d
ORDER BY cal.d;
```

<!-- output -->
```text
day         active_7d
----------  ---------
2026-03-01  2
2026-03-02  2
2026-03-03  2
2026-03-04  3
2026-03-05  3
2026-03-06  3
2026-03-07  3
2026-03-08  4
2026-03-09  3
2026-03-10  4
```

Hand-check one day: on 2026-03-08 the range is 03-02 to 03-08. Users in that range: 1 (03-02), 3 (03-04), 2 and 4 (03-08), so four distinct users, which is the number in the table. On 03-10 the range is 03-04 to 03-10: users 3, 2, 4 and 1, again four. On 03-01 only users 1 and 2 exist, so two. The user 1 rows on 03-02 appear twice in the data and still count once, because of `DISTINCT`.

### Frame 2: "Which metric for rare fraud?"

Further reading: [rare-event metrics, thresholds and calibration](../day04/lesson_ml_fundamentals.md).

Frame: **base rate, why accuracy fails, the precision-recall pair, threshold tied to cost, what you would report.**

Model answer: "Fraud is rare, so I start with the base rate. If it is 0.5%, a model that says 'not fraud' for everything is 99.5% accurate and useless, so accuracy is out. I look at precision, which is the share of flagged transactions that are really fraud, and recall, the share of fraud we catch, and I summarize across thresholds with PR-AUC rather than ROC-AUC, because ROC-AUC can look good when negatives dominate. The operating point is a business decision: what a missed fraud costs, what a false alert costs in review time and customer friction, and how many alerts the review team can handle. So I would report recall at a fixed review capacity, for example the recall when we alert on the top 1% of transactions, and confirm it on a time-based holdout, because fraud patterns change."

```python
rng = np.random.default_rng(0)
n = 20_000
is_fraud = rng.random(n) < 0.005
score = np.where(is_fraud, rng.beta(5, 2, n), rng.beta(2, 5, n))

print("fraud rate:", round(is_fraud.mean(), 4), "fraud count:", int(is_fraud.sum()))
print("accuracy of 'never fraud':", round(1 - is_fraud.mean(), 4))

for thr in [0.5, 0.7, 0.85]:
    flagged = score >= thr
    tp = int((flagged & is_fraud).sum())
    precision = tp / max(int(flagged.sum()), 1)
    recall = tp / int(is_fraud.sum())
    print(f"thr={thr}: flagged={int(flagged.sum())}, precision={precision:.3f}, recall={recall:.3f}")

k = int(0.01 * n)
top = np.argsort(-score)[:k]
print("alerts at top 1%:", k, "recall:", round(is_fraud[top].sum() / is_fraud.sum(), 3))
```

<!-- output -->
```text
fraud rate: 0.0052 fraud count: 103
accuracy of 'never fraud': 0.9948
thr=0.5: flagged=2233, precision=0.042, recall=0.903
thr=0.7: flagged=285, precision=0.242, recall=0.670
thr=0.85: flagged=28, precision=0.750, recall=0.204
alerts at top 1%: 200 recall: 0.583
```

The scores are synthetic (one beta distribution for fraud, one for normal), so the numbers illustrate the pattern and say nothing about real fraud data. The pattern is the point: raising the threshold trades recall for precision, and fixing the number of alerts gives a single recall figure the team can plan around.

### Frame 3: "One offline and one online measure for a support bot, and the abstain rule"

Further reading: [bot evaluation: offline and online](../day09/lesson_bot_evaluation.md).

Frame: **offline measure, online measure, why they can disagree, abstain rule in one sentence.**

Model answer: "Offline, on a labelled set of past questions, I would measure recall@k of retrieval, meaning whether the right help article is in the top k passages, and whether answers are grounded, meaning supported by the retrieved text. Online, I would measure resolution without re-contact: the share of conversations where the customer did not come back about the same issue within, say, seven days, plus the escalation rate. They can disagree: offline recall can be high while customers still re-contact because the answer was correct but not actionable, or because they were never shown the right article. Abstain rule, in one sentence: answer only when the best retrieved passage clears a tuned similarity threshold and the draft is supported by that passage, otherwise hand over to a human."

A small illustration of tuning the abstain threshold on a labelled validation set. Each row is a question the bot could answer: its retrieval score and whether the answer would have been correct.

```python
rng = np.random.default_rng(1)
m = 400
correct = rng.random(m) < 0.7
sim = np.where(correct, rng.normal(0.65, 0.15, m), rng.normal(0.40, 0.15, m)).clip(0, 1)
val = pd.DataFrame({"sim": sim, "correct": correct})

rows = []
for thr in [0.3, 0.45, 0.55, 0.65]:
    answered = val[val["sim"] >= thr]
    rows.append(
        {
            "threshold": thr,
            "answer_rate": round(len(answered) / len(val), 3),
            "accuracy_when_answered": round(answered["correct"].mean(), 3),
        }
    )
print(pd.DataFrame(rows))
```

<!-- output -->
```text
   threshold  answer_rate  accuracy_when_answered
0       0.30        0.907                   0.799
1       0.45        0.750                   0.877
2       0.55        0.560                   0.951
3       0.65        0.362                   0.986
```

Reading the table: as the threshold rises the bot answers less often and is right more often when it does answer. The choice depends on what a wrong answer costs compared with a human handover. Say that trade-off, not a magic number. These data are synthetic.

### Frame 4: "Give me the 3-minute version of a project"

Further reading: [the project story](../day08/lesson_project_story.md).

Frame: **problem and why it mattered, constraint, decision and the option you rejected, one number, one production lesson, what you would redo.**

At a normal speaking pace (commonly cited as 130 to 160 words per minute, so treat it as approximate) three minutes is about 400-480 words. Below, the count and the estimate are printed by the code. Check the length of a draft with code instead of guessing. Below is a fictional model story.

```python
story = """
Our support team handled about 40 thousand tickets a month and the biggest queue was card-block requests that agents answered with near-identical replies.
The goal was to draft those replies automatically without ever sending a wrong instruction about a blocked card.
Before choosing anything, I read two hundred past conversations with one of the agents, and I learned that most of the variation was in the opening sentence, not in the instructions.
That told me the instructions could be templated and that the risk sat in picking the right template.
I also learned that about one ticket in ten mixed two requests, such as blocking a card and asking about a refund, and I decided those would always go to a person.
The constraint was that every reply had to be traceable to an approved help article, and review time was limited to two agents.
I compared three options: a keyword rule set, a fine-tuned classifier that picked a template, and retrieval plus a language model that drafts from the article.
I rejected the language model first. It read well in demos but I could not show that it never invented a step, and nobody could audit it.
We shipped the classifier plus templates, and used retrieval only to suggest the article to the agent.
For the first two weeks the drafts were shown only to agents, who could edit or discard them, and nothing was sent automatically.
I chose that on purpose: a wrong draft costs an agent ten seconds, while a wrong message to a customer about a blocked card is a real incident.
I explained the choice to the product owner as a staged rollout with a clear exit: if acceptance stayed above seventy percent, we would widen it.
The number: on a held-out month, the classifier picked the right template for 91 percent of tickets, and agents accepted the draft without edits for 74 percent.
Median handling time on those tickets fell from about six minutes to about four, measured on a two-week canary against a control group.
The production lesson: two weeks after launch accuracy dropped for one language because a new help article changed wording, and our monitoring only tracked latency, so we found out from agents.
I owned the investigation, traced it to the wording change, and retrained the classifier on the new articles within a week.
We then added a weekly check of accuracy per language and per template, with an alert on a drop.
If I redid it I would build that monitoring before launch, and I would label a small evaluation set for the rarest templates, which were underrepresented in my validation data.
"""
words = len(story.split())
print("words:", words, "minutes at 150 wpm:", round(words / 150, 2))
```

<!-- output -->
```text
words: 443 minutes at 150 wpm: 2.95
```

The story is a made-up example to show the shape, not a claim about any real system. Use your own project, with your own numbers, and say honestly what was your work and what was the team's.

**Notes**

- One number is enough. A story with five numbers and no decision is a report.
- The "rejected option" is what shows seniority. Name it and give the reason.
- The "production lesson" must be a failure or a surprise, said without drama.

## 2.3 The GenAI protocol

Your invitation may say an AI assistant is allowed for part of the session, as long as you narrate. Treat the assistant as a fast junior colleague who is confident and sometimes wrong. The protocol has four steps. Say each one aloud.

1. **Goal.** State what you want in your own words before prompting: "I need spend per country in EUR, one row per country, countries with no tickets shown as zero."
2. **Prompt.** Give it the grain, the columns, the rules for nulls and duplicates, and the output shape. A prompt that names the grain gets better code.
3. **Reject unknowns.** Read the output. Any function, argument or behaviour you cannot explain, or have not seen, you check or remove. Do not paste it and hope.
4. **Hand-check.** Run it on the tiny table and compare one row to your own calculation.

Here is step 3 in action. Suppose an assistant returns this line. You have never seen the `keep_first` argument.

```python
# raises
tickets.drop_duplicates(subset=["ticket_id"], keep_first=True)
```

<!-- output -->
```text
TypeError: DataFrame.drop_duplicates() got an unexpected keyword argument 'keep_first'
```

The call fails because `drop_duplicates` has no such argument; the real argument is `keep` with values `"first"`, `"last"` or `False`. You would not have known without reading it, which is the point: running the code and reading the error is the check. If it had silently worked, you would still be responsible for it.

A subtler case. This line from an assistant runs without error and looks reasonable.

```python
ai_version = (
    tickets.merge(members, on="member_id", how="inner")
    .groupby("country", as_index=False)["amount"]
    .sum()
)
print(ai_version)
```

<!-- output -->
```text
  country  amount
0      ES    39.0
1      PT    80.0
```

The output has no PL row (the inner join drops members without tickets), the PT amount is the raw 40 + 40 = 80 PLN counted twice with no conversion, and `t6` with its unknown currency is included in ES. Three rules from your protocol would have caught this: "reject unknowns" (what does inner do to PL?), the first-minute grains (ticket_id is not unique), and the hand-check (PT should be 9.2 EUR). The fix is to ask the assistant with the rules spelled out, or to write the function yourself and use the assistant for syntax.

**Notes**

- Narrate: "I am prompting for the groupby, I will check the join myself."
- Never paste output you cannot explain. If asked "why this argument?" and you do not know, that is the worst moment to find out.
- Use the assistant for boilerplate and syntax. Keep the decisions (grain, join direction, null policy) for yourself.

## 2.4 The online assessment (HackerRank-style): tactics

The online test described by candidates for this kind of role is commonly reported as two SQL questions and seven statistics or A/B-testing questions, usually multiple choice for the statistics part. I cannot know the exact format, length or scoring on your day, so check the instructions screen first: total time, whether you can go back to questions, and whether wrong answers cost points. Everything below depends on those three facts.

### Time-boxing

Decide a budget before you start, and stick to it. Suppose the total is 90 minutes (an assumption for this example; use your real number), keep 10 percent in reserve for review, and let a SQL question weigh three statistics questions.

```python
def time_plan(total_minutes, n_sql=2, n_stats=7, sql_weight=3, reserve=0.10):
    work = total_minutes * (1 - reserve)
    unit = work / (n_sql * sql_weight + n_stats)
    return {
        "reserve_min": round(total_minutes * reserve, 1),
        "per_sql_min": round(unit * sql_weight, 1),
        "per_stats_min": round(unit, 1),
    }

plan = time_plan(90)
print(plan)
spent = plan["reserve_min"] + 2 * plan["per_sql_min"] + 7 * plan["per_stats_min"]
print("total allocated:", round(spent, 1), "(about 90, the small gap is rounding)")
```

<!-- output -->
```text
{'reserve_min': 9.0, 'per_sql_min': 18.7, 'per_stats_min': 6.2}
total allocated: 89.8 (about 90, the small gap is rounding)
```

Rules that go with the plan: if you are at 1.5 times the budget for a question, write down your best answer, flag it and move on. A flagged answer you came back to beats an unanswered question you never reached. Do the questions you are surest of first if the platform lets you reorder. If it does not, still do not spend 25 minutes on question 3.

### Stating the SQL dialect

If the platform asks you to pick a language or database, pick the one you know best and say so in a comment on the first line, for example `-- PostgreSQL syntax`. If you do not know which engine will run your query, write conservative SQL (standard joins, `COALESCE`, `CASE`, `ROW_NUMBER`) and avoid dialect-specific date shortcuts. If a date function is unavoidable, write a one-line comment with the alternative for another dialect. When there is a visible sample table, run the query on it and compare one row by hand, as in 2.1.

### Eliminating wrong multiple-choice answers on statistics

Multiple choice is the one place where you can score without fully solving. Cross out options that are wrong for a reason you can name, then choose among what is left. Typical reasons to cross out an option:

- It says the p-value is the probability that the null hypothesis is true, or that the alternative is true.
- It says "not significant" means "no effect" (absence of evidence is not evidence of absence, especially with a small sample).
- It uses the wrong direction (a larger sample gives a wider interval; more variance needs a larger sample, not a smaller one).
- It says a 95% confidence interval means "95% probability the true value is in this interval" for this one interval. The standard frequentist reading is about the procedure: 95% of intervals built this way would cover the true value.
- It uses a word like "always" or "proves" about a probabilistic result.
- It reports a percentage-point change as a percentage change or the reverse.

Worked example. Control converts 200 of 4000 users (5.0%), treatment 248 of 4000 (6.2%). A question offers four statements. Compute the quantities first, then eliminate.

```python
import math

x_c, n_c = 200, 4000
x_t, n_t = 248, 4000
p_c, p_t = x_c / n_c, x_t / n_t

p_pool = (x_c + x_t) / (n_c + n_t)
se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
z = (p_t - p_c) / se_pool
p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

se_unpooled = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
ci = (p_t - p_c - 1.96 * se_unpooled, p_t - p_c + 1.96 * se_unpooled)

print("rates:", p_c, p_t)
print("absolute lift (pp):", round((p_t - p_c) * 100, 2), "relative lift:", round(p_t / p_c - 1, 3))
print("z:", round(z, 3), "p-value:", round(p_value, 4))
print("95% CI for the difference:", tuple(round(v, 4) for v in ci))
```

<!-- output -->
```text
rates: 0.05 0.062
absolute lift (pp): 1.2 relative lift: 0.24
z: 2.334 p-value: 0.0196
95% CI for the difference: (0.0019, 0.0221)
```

The options and verdicts:

- A. "There is a 1.96% chance that the null hypothesis is true." Cross out. It confuses the p-value with the probability of the null.
- B. "The result is significant at the 5% level but not at the 1% level." Consistent with the numbers: the p-value is about 0.02, below 0.05 and above 0.01.
- C. "The 95% confidence interval for the difference excludes zero." Consistent: the interval printed is above zero at both ends.
- D. "The treatment raised conversion by 1.2%." Ambiguous: the lift is 1.2 percentage points, which is a 24% relative lift. If another option says "1.2 percentage points", prefer it.

If the question says "choose all that apply", B and C hold here, and D is the one to read twice. If it says "choose one", look for the option with the more precise wording. The pooled test and the unpooled interval can differ slightly in edge cases; at this sample size they agree on the conclusion.

**Notes**

- Never leave a question blank if wrong answers are not penalized. If they are, guess only after eliminating at least one option.
- Write the formula you intend to use before computing. It stops arithmetic slips from becoming conceptual ones.
- For A/B questions ask yourself three things: what is the unit of randomization, what is the metric and its direction, and is the sample size or duration adequate. A fuller treatment is in [the A/B testing lesson](../day09/lesson_ab_testing.md) (optional).

## 2.5 Coding without an AI assistant, and surprise questions about less common libraries

Some parts of the loop are assistant-free. You lose autocomplete from the assistant, not your ability. Three habits replace it.

1. **Say what you want in a plain sentence, then find the tool.** "I need the next value in each group" leads to `groupby().shift(-1)`. Name the operation before you name the function.
2. **Use the interpreter as your documentation.** `dir()`, `help()` and `inspect.signature` work in any live session and are normal to use during a coding interview. Ask whether you may; most interviewers are glad to see it.
3. **Fall back to the standard library.** Many "less common library" questions are about `collections`, `itertools`, `heapq`, `bisect`, `statistics`, `difflib` or `re`. See [strings and the standard library](../day06/lesson_strings_and_stdlib.md) for a tour (optional).

If the interviewer asks about a library you have not used, say so first, then reason out loud. A script:

"I have not used that one. From the name I would expect it to do X. I would check the signature and the docstring to confirm the arguments, and try it on a three-row example before trusting it."

Then do the check. This is what it looks like for three real standard-library tools, treating them as if they were unfamiliar.

```python
import bisect
import difflib
import inspect
import statistics

print(inspect.signature(difflib.get_close_matches))
print(inspect.signature(bisect.bisect_left))
print([name for name in dir(statistics.NormalDist) if not name.startswith("_")][:8])
```

<!-- output -->
```text
(word, possibilities, n=3, cutoff=0.6)
(a, x, lo=0, hi=None, *, key=None)
['cdf', 'from_samples', 'inv_cdf', 'mean', 'median', 'mode', 'overlap', 'pdf']
```

The signatures tell you the argument names and defaults, and `dir` shows what an object can do. Now try one on a three-row example before trusting it.

```python
print(difflib.get_close_matches("revoult", ["revolut", "revenue", "result"], n=2, cutoff=0.6))

breaks = [10, 20, 30]
print([bisect.bisect_left(breaks, v) for v in [5, 10, 25, 99]])

nd = statistics.NormalDist(mu=0, sigma=1)
print(round(nd.cdf(1.96), 4), round(nd.inv_cdf(0.975), 3))
```

<!-- output -->
```text
['revolut', 'result']
[0, 0, 2, 3]
0.975 1.96
```

Reading the output tells you what each does: `get_close_matches` returns the closest strings above a similarity cutoff, best first; `bisect_left` returns the insertion position in a sorted list, which can be used to bucket values; `NormalDist.cdf` and `inv_cdf` give the normal probability and quantile. The same discipline works for pandas methods you do not remember.

```python
print(inspect.signature(pd.Series.nlargest))
print(inspect.signature(pd.DataFrame.drop_duplicates))
print(pd.Series([5, 1, 9, 3]).nlargest(2).to_dict())
```

<!-- output -->
```text
(self, n: 'int' = 5, keep: "Literal['first', 'last', 'all']" = 'first') -> 'Series'
(self, subset: 'Hashable | Iterable[Hashable] | None' = None, *, keep: 'DropKeep' = 'first', inplace: 'bool' = False, ignore_index: 'bool' = False) -> 'DataFrame | None'
{2: 9, 0: 5}
```

**Notes**

- It is acceptable to say "I do not remember the exact argument name, let me look". It is not acceptable to guess and move on without running.
- When you must write something unfamiliar, write the smallest example first and print it.
- If the interviewer wants you to avoid docs entirely, say what you would check and write the simplest version you know you can defend (a loop, a dictionary) and note the faster alternative.

## 2.6 Warnings

### Warning 1: coding before clarifying

Wrong: jump into code at the first sentence of the task. The task was "spend per country".

```python
rushed = (
    tickets.merge(members, on="member_id", how="left")
    .groupby("country")["amount"]
    .sum()
)
print(rushed)
```

<!-- output -->
```text
country
ES    39.0
PT    80.0
Name: amount, dtype: float64
```

The output shows ES as 39.0, which wrongly includes the ticket with no currency, and PT as 80.0: the 40 PLN ticket appears twice (duplicate) and is treated as 40 euros each. Countries are missing for the orphan ticket (it silently drops out of the groupby because its country is null). Two questions in the first minute ("which currency?" and "are ticket ids unique?") would have prevented both errors.

Why it is wrong: you answered a question nobody asked, with a number nobody can trust. Fix: do the first-minute script, then write the function from 1.2.

### Warning 2: mutating inputs

Wrong: a helper that adds a column to the DataFrame it was given.

```python
def add_eur_bad(df, fx):
    df["amount_eur"] = df["amount"] * df["currency"].map(fx)
    return df["amount_eur"].sum()

demo = tickets.copy()
print("columns before:", list(demo.columns))
total = add_eur_bad(demo, fx_to_eur)
print("columns after: ", list(demo.columns))
print("total:", total)
```

<!-- output -->
```text
columns before: ['ticket_id', 'member_id', 'amount', 'currency']
columns after:  ['ticket_id', 'member_id', 'amount', 'currency', 'amount_eur']
total: 55.400000000000006
```

The caller's `demo` now has an extra column it never asked for. If the interviewer's next step reuses `demo`, the new column can collide with a merge, or be summed by accident. Nothing here failed, which is why this is dangerous.

Why it is wrong: pandas assigns a column to the same object you passed in, so the caller sees it. Fix: return a new frame with `assign`, or copy at the top of the function.

```python
def add_eur_good(df, fx):
    out = df.assign(amount_eur=df["amount"] * df["currency"].map(fx))
    return out["amount_eur"].sum()

demo2 = tickets.copy()
print(add_eur_good(demo2, fx_to_eur), list(demo2.columns))
```

<!-- output -->
```text
55.400000000000006 ['ticket_id', 'member_id', 'amount', 'currency']
```

### Warning 3: silent assumptions

Wrong: drop the awkward rows without saying so.

```python
silent = tickets.drop_duplicates("ticket_id").dropna(subset=["currency"])
silent_total = silent["amount"].sum()
print("total with silent drops:", silent_total)
print("rows in:", len(tickets), "rows used:", len(silent))
```

<!-- output -->
```text
total with silent drops: 77.0
rows in: 7 rows used: 5
```

The code is fine, but the number (a sum of raw amounts in mixed currencies, with one row quietly gone) is presented with no explanation. The interviewer cannot tell whether you saw the duplicate, the null and the currency mix, or got lucky.

Why it is wrong: each drop is a decision about someone's money, and it changes the result. Fix: make each assumption a counter or a comment and say it aloud: "I removed 1 duplicate and 1 ticket with no currency, and I am assuming the null-currency ticket is not EUR by default. Tell me if you want a different rule." The `audit` dictionary from 1.2 does this.

## Level 2 self-check

- Can you type `check_frame` or an equivalent, and say its four checks?
- Can you give the grain and the SQL sketch for rolling 7-day distinct active users, and say why a calendar table is needed?
- Can you name, in one sentence each, the fraud metric, the offline and online bot measures, and the abstain rule?
- Can you state the four steps of the GenAI protocol and apply "reject unknowns" to a line you have not seen?
- Can you cross out two wrong options in a multiple-choice p-value question and justify each?

---

# Level 3: Senior / Lead

Goal: run the whole hour, not just the code. Pace it, recover from being stuck, stay steady under pushback, admit gaps usefully, translate for the listener and close with a summary.

## 3.1 Time management across a 45-minute hour

A 45-minute coding hour is short. Seniors spend a visible share of it on things that are not typing. A plan with minute marks gives you something to look at when you feel lost. The plan below is a suggestion, not a rule. If your session is longer, scale every line proportionally.

```python
plan = pd.DataFrame(
    [
        ("0-3", 3, "First minute script, clarify, state the plan"),
        ("3-6", 3, "Inspect tables: shapes, grains, nulls, duplicates (say what you see)"),
        ("6-10", 4, "Write the function signature and the simplest correct version"),
        ("10-22", 12, "Core logic, run early and often on the tiny table"),
        ("22-27", 5, "Verify: row counts, nulls, duplicates, one hand-checked row"),
        ("27-37", 10, "Follow-up requirement (null currency or near-duplicates)"),
        ("37-41", 4, "Re-verify after the change, tidy names, add one test"),
        ("41-45", 4, "Summary: works, untested, next step. Leave this block alone"),
    ],
    columns=["minutes", "length", "activity"],
)
print(plan.to_string(index=False))
print("total length:", plan["length"].sum())
assert plan["length"].sum() == 45
```

<!-- output -->
```text
minutes  length                                                             activity
    0-3       3                         First minute script, clarify, state the plan
    3-6       3 Inspect tables: shapes, grains, nulls, duplicates (say what you see)
   6-10       4        Write the function signature and the simplest correct version
  10-22      12                    Core logic, run early and often on the tiny table
  22-27       5          Verify: row counts, nulls, duplicates, one hand-checked row
  27-37      10             Follow-up requirement (null currency or near-duplicates)
  37-41       4                 Re-verify after the change, tidy names, add one test
  41-45       4          Summary: works, untested, next step. Leave this block alone
total length: 45
```

Two rules protect the plan. First, the summary block is not negotiable: if you reach minute 41 mid-bug, stop, revert to the last working version if you can and summarize honestly. Second, run the code early. Code that runs at minute 10 can be corrected; code that is first run at minute 30 is a surprise.

The ranges only describe a pace. When the interviewer interrupts with a question, answer fully; they are not stealing your time, they are showing you what they care about. Adjust the later blocks, and do not drop the verification block.

## 3.2 Recovering when you are stuck

Everyone gets stuck. What the interviewer evaluates is the next 60 seconds. Use a ladder, and say the rung you are on.

1. **Say it plainly.** "I am stuck on how to get the latest ticket per member."
2. **Shrink the problem.** "Let me try it for one member by hand." Then print that member's rows.
3. **Check the data, not the code.** Print the frame, its dtypes and `head()`. Many stuck moments are a dtype or a key that is not what you thought.
4. **Simplify the approach.** "A loop over members would be correct, if slow. I will write that first and then improve it."
5. **Offer two options and ask.** "I can sort and take the last row per group, or use a window function. Do you have a preference?" Asking is not failing.
6. **Ask for a nudge, specifically.** "Would you remind me the argument that keeps all rows in a merge?" is fine. "I do not know what to do" is not specific enough.

Scripts you can say word for word:

- "I am going to take thirty seconds in silence to read the error, and then tell you what I think it means."
- "I have two hypotheses for why the count is wrong. One, the join key is not unique. Two, nulls are dropped. I will test the first because it is quicker."
- "I am not sure of the exact function name. The operation I want is 'shift within each group', so I will check the docs."

A runnable example of rungs 2 and 3: the totals look too high and you cannot see why. Shrink to one member and print the rows.

```python
suspect = tickets.merge(members, on="member_id", how="left")
print(suspect.groupby("member_id")["amount"].sum().head(3))

one = suspect[suspect["member_id"].eq(3)]
print(one)
print(one.duplicated(subset=["ticket_id"], keep=False).sum(), "rows share a ticket_id for member 3")
```

<!-- output -->
```text
member_id
1    22.0
2    17.0
3    80.0
Name: amount, dtype: float64
  ticket_id  member_id  amount currency country
3        t4          3    40.0      PLN      PT
4        t4          3    40.0      PLN      PT
2 rows share a ticket_id for member 3
```

Member 3's sum is 80, not 40, and printing their two rows shows the duplicate immediately. The shrink-and-print step found in seconds what staring at the aggregate could not.

## 3.3 Staying calm under pushback

The interviewer will sometimes disagree, say "are you sure?", or change a requirement. Sometimes they are right. Sometimes they are testing whether you cave. Sometimes they are just curious. Your job is the same in all three cases: separate the claim from your feelings, then check.

A four-step response: **acknowledge, restate, check, decide.**

- Acknowledge: "Good point, let me check that."
- Restate: "You are saying that PL should appear with zero, not disappear."
- Check: run something. Evidence ends arguments faster than confidence.
- Decide: "I was right, here is the evidence" or "I was wrong, here is the fix." Both are good outcomes. Only avoiding the check is a bad outcome.

A dialogue where the interviewer is right:

> Interviewer: "I do not see Poland in your output."
> You: "Good catch. Let me check which join I used. [prints] I used an inner join, so a country with no tickets disappears. You asked earlier that all countries appear, so I will start from `members` with a left join and fill zero. [fixes, reruns] Poland now appears with 0."

A dialogue where you are right but the interviewer pushes:

> Interviewer: "I think PT should be 18.4."
> You: "That would be the case if the two t4 rows were two purchases. Their ticket id, member, amount and currency are all identical, so I treated them as one repeated record. I can show you the rows. If you know they are separate purchases, I will change the dedupe rule. Which is it?"

You neither cave nor argue. You offer the evidence and the rule that would change your answer. Show it:

```python
dupe_rows = tickets[tickets["ticket_id"].eq("t4")]
print(dupe_rows)
print("identical rows:", int(dupe_rows.duplicated(keep=False).sum()))

with_dupes = (tickets["amount"] * tickets["currency"].map(fx_to_eur))[tickets["member_id"].eq(3)].sum()
without = (
    tickets.drop_duplicates("ticket_id")
    .query("member_id == 3")
    .eval("amount * 0.23")
    .sum()
)
print("PT with duplicates:", round(with_dupes, 2), "without:", round(without, 2))
```

<!-- output -->
```text
  ticket_id  member_id  amount currency
3        t4          3    40.0      PLN
4        t4          3    40.0      PLN
identical rows: 2
PT with duplicates: 18.4 without: 9.2
```

Both numbers are on screen, and the rule that would justify either is stated. The interviewer can now steer from facts. In real life you would also ask who owns the data, because a duplicate and a repeat purchase look the same in the file.

## 3.4 "I do not know, here is how I would find out"

A good "I do not know" has four parts: the honest statement, what you do know that is adjacent, your guess labelled as a guess, and a concrete way to settle it.

Frame: "I have not worked with X. What I do know is Y, which is related. My guess is Z, but I would not rely on it. To find out I would run A on a small example or read B."

Examples:

- "I do not remember whether `COUNT(DISTINCT)` is allowed over a window in this dialect. I know it is restricted in several engines. I would avoid depending on it and use the calendar-join form, and test the syntax on a sample before trusting it."
- "I have not used that library. From the name it should do X. I would read the signature and try it on three rows."
- "I do not know our fraud base rate, and my answer depends on it. If it is around half a percent, I would do this. If it is five percent, I would revisit the metric."

What you should avoid: inventing a fact with confidence, apologizing at length, or going silent. The interviewer is judging whether they could trust you when you say "this is solid". A candidate who labels guesses is more believable when stating facts.

## 3.5 Stakeholder-communication frames, applied live

Several questions in the loop quietly ask: can you explain this to a Product Owner or a business head? The skill is to summarize in the language of the person asking. Three frames.

**Frame A: result, confidence, decision.** "The model catches 7 of every 10 frauds. We are fairly confident in that, because it held on a month we did not train on. The decision for you is whether to accept the review workload that comes with it."

**Frame B: metric translated into cost or customers.** Replace technical measures with counts, hours or customers. Compute the translation instead of waving at it.

```python
alerts_per_day = 1000
precision = 0.40
review_minutes = 3

false_alerts = alerts_per_day * (1 - precision)
wasted_hours = false_alerts * review_minutes / 60
print("false alerts per day:", false_alerts)
print("reviewer hours wasted per day:", wasted_hours)

for p in [0.40, 0.60]:
    fa = alerts_per_day * (1 - p)
    print(f"precision {p}: {fa:.0f} false alerts, {fa * review_minutes / 60:.0f} reviewer hours per day")
```

<!-- output -->
```text
false alerts per day: 600.0
reviewer hours wasted per day: 30.0
precision 0.4: 600 false alerts, 30 reviewer hours per day
precision 0.6: 400 false alerts, 20 reviewer hours per day
```

"At the current setting, 600 of 1000 daily alerts are false, which is about 30 hours of reviewer time a day. Raising precision from 40% to 60% would save about 10 of those hours, at the cost of missing some fraud. Do you want to spend reviewer time or accept missed fraud?"

**Frame C: limit and what to do about it.** "The assistant is reliable on questions covered by our help articles. It is weaker on new products, because it has not seen their articles. So we should let it answer the covered topics and hand the rest to people, until the articles exist."

Before and after rewrites for live use:

| Technical, said by a nervous candidate | Said to a Product Owner |
| --- | --- |
| "The AUC is 0.93." | "If we pick one fraud and one normal payment at random, the model ranks the fraud higher about 93 times in 100. That does not tell you how many alerts your team gets; that depends on where we set the cut." |
| "Recall is low for the rare intents." | "For uncommon requests like chargebacks, the assistant misses more of them, so those customers reach an agent later." |
| "The p-value is 0.02." | "If the change did nothing, we would see a gap this big about 2 times in 100 by chance. That is fairly strong evidence it helped, but we should look at the size of the gain, not only whether it is real." |
| "We have training-serving skew." | "The live data looks different from the data we trained on, so the model behaves worse than in tests. We need to fix how the live inputs are prepared." |

Rule of thumb: one number, one unit people recognize (customers, hours, euros), one decision. If the asker interrupts with "so what should we do?", they are asking for the third item; give it.

Further reading on the numbers behind these frames: [rare-event metrics](../day04/lesson_ml_fundamentals.md) and [the project story](../day08/lesson_project_story.md) (both optional).

## 3.6 The end-of-session summary

Reserve the last four minutes. Say three things, in this order:

1. **What works**, and how you know. "The function returns one row per country, and I hand-checked Portugal and Spain."
2. **What is untested or assumed.** "I assumed null-currency tickets are excluded, not converted. I did not test an empty `tickets` table, and I did not handle currencies missing from the rate table beyond counting them."
3. **Next step.** "Next I would add a test for the empty case, ask the owner for the null-currency policy, and move the rates into a dated table so the conversion is point-in-time correct."

This turns an unfinished hour into a credible one. Interviewers remember a candidate who named her own gaps, and they remember the one who claimed completeness and was wrong. Keep it under a minute, and offer the numbers from your audit.

```python
summary = {
    "works": ["one row per country", "hand-checked ES and PT", "audit counters reported"],
    "untested": ["empty tickets table", "currencies missing from the rate table (counted only)"],
    "next": ["add empty-input test", "confirm null-currency policy", "dated FX table"],
}
for k, v in summary.items():
    print(k.upper(), "-", "; ".join(v))
```

<!-- output -->
```text
WORKS - one row per country; hand-checked ES and PT; audit counters reported
UNTESTED - empty tickets table; currencies missing from the rate table (counted only)
NEXT - add empty-input test; confirm null-currency policy; dated FX table
```

## 3.7 Warnings

### Warning 4: "it works" claimed from the happy path

Wrong: say "done" after one run on friendly data.

```python
# raises
def top_country(df):
    return df.sort_values("spend_eur").iloc[-1]["country"]

print(top_country(result))
print(top_country(result.iloc[0:0]))
```

<!-- output -->
```text
ES
IndexError: single positional indexer is out-of-bounds
```

The first call returns a country and the second, on an empty frame, raises an `IndexError`. The function was never run on empty input, so "it works" was a statement about one case. Why it matters: in production the empty case happens on the first quiet day. Fix: either handle it (return `None` or raise a clear error) or say it in the summary as untested. Both are acceptable. Pretending is not.

### Warning 5: defending a number instead of checking it

Wrong: when asked "are you sure about ES?", reply "yes" without looking. The number may well be right, but the interviewer has just handed you a free chance to show verification.

```python
es_members = members.loc[members["country"].eq("ES"), "member_id"]
es_rows = tickets.drop_duplicates("ticket_id").query("member_id in @es_members and currency == 'EUR'")
print(es_rows[["ticket_id", "member_id", "amount"]])
print("ES by hand:", es_rows["amount"].sum(), "code:", result.loc[result["country"].eq("ES"), "spend_eur"].iloc[0])
```

<!-- output -->
```text
  ticket_id  member_id  amount
0        t1          1    10.0
1        t2          1    12.0
2        t3          2     8.0
ES by hand: 30.0 code: 30.0
```

The three rows sum to 30, and the code agrees. The answer is the same either way; what changes is that "I checked, here are the three rows" is a very different message from "yes". Fix: always reply to "are you sure?" with a check you can show.

### Warning 6: confident guessing at an API you do not know

Wrong: type a method name that sounds right.

```python
# raises
tickets.group_by("member_id")["amount"].sum()
```

<!-- output -->
```text
AttributeError: 'DataFrame' object has no attribute 'group_by'
```

The error is an `AttributeError`: a pandas DataFrame has `groupby`, not `group_by` (the underscore spelling belongs to other libraries). The cost is small here, but guessing becomes expensive when the wrong name happens to exist and does something else. Fix: when you are not sure, say so, look at `dir` or the signature, and try it on a small example, as in 2.5.

### Warning 7: filling a silence with speculation

Conceptual warning (no code). When you are asked something you do not know, filling the silence with plausible-sounding detail is worse than a short "I do not know, here is how I would find out". It tempts you to state a fact that the next question will test. The fix is the four-part frame in 3.4. Reproduce it in practice: record yourself answering a question you do not know, and count how many sentences were facts you were sure about.

## Level 3 self-check

- Can you recite the minute marks of the 45-minute plan, and which block you will not cut?
- Can you describe the six-rung ladder for being stuck, starting with "say it plainly"?
- Can you respond to "are you sure?" with acknowledge, restate, check, decide?
- Can you say "I do not know" with an adjacent fact, a labelled guess and a way to find out?
- Can you translate one technical metric into customers or hours, and finish with a decision for the listener?

---

# The checklist template (fill in your own)

This is a template. The blanks are for you. Fill it in on paper or in your own notes file, in your own words. Nothing here is a finished answer.

```text
BEFORE I TOUCH THE KEYBOARD
  Task in my words:            ______________________________
  Grain of each input:         ______________________________
  Grain of the output:         ______________________________
  Question 1 (units/currency): ______________________________
  Question 2 (nulls/dupes):    ______________________________
  Question 3 (rows that must appear): __________________________
  My plan in 3 steps:          1. ______  2. ______  3. ______

WHILE CODING
  Function name and signature: ______________________________
  Inputs not modified?         [ ]
  I ran it on the tiny table by minute: ______
  My own phrase when stuck:    ______________________________

VERIFY (every time)
  Rows in: ____   rows out: ____   reason for the difference: ________
  Nulls found in: ______________________
  Duplicate keys found in: ______________
  Hand-checked row (which one and why I chose it): ______________

WITH A GENAI ASSISTANT
  Goal in my words:                  ______________________________
  What I must tell it (grain, rules): ______________________________
  What I will reject or look up:     ______________________________
  Row I will hand-check:             ______________________________

IF I GET PUSHBACK
  My four words: acknowledge / restate / check / decide
  The check I can run in under 30 seconds: ______________

CLOSING (last 4 minutes)
  What works and how I know:   ______________________________
  What is untested / assumed:  ______________________________
  Next step:                   ______________________________
  Say it in the asker's words: ______________________________

OTHER SESSIONS
  Online test: platform time ____ minutes; my budget per SQL ____ per stats ____
  SQL dialect I will state: ______
  Three p-value and CI traps I will watch for: ______________________________
```

---

# Say it out loud (60-90 seconds)

"At the start of a task I restate it, name the grain of each table and of the output, ask three questions that would change the code, and state a short plan. I write a function with a clear signature that returns its result and does not modify its inputs, and I run it on a tiny table early. Before I show a number I check row counts, nulls, duplicate keys, and one hand-computed row, and I report what I dropped. If I use an assistant, I state the goal first, prompt with the grain and the rules, reject anything I cannot explain, and hand-check one row. If I get stuck, I say it plainly, shrink to one example, and print the data. If I am challenged, I acknowledge, restate, check, and decide. If I do not know something, I say what I do know, label my guess, and say how I would find out. In the last four minutes I say what works, what is untested, and the next step, in the words of the person asking."

---

# Practice ladder

## Easy 1: spot the problems in a table in 60 seconds

Write a small checker and use it on this `parcels` table. Report the row count, the nulls, and the duplicate key.

<details><summary>Solution</summary>

```python
import pandas as pd

parcels = pd.DataFrame(
    {
        "parcel_id": ["p1", "p2", "p2", "p3", "p4"],
        "weight_kg": [1.2, 0.8, 0.8, None, 2.5],
        "city": ["Lyon", "Nice", "Nice", "Lyon", None],
    }
)

n_rows = len(parcels)
null_counts = parcels.isna().sum().to_dict()
dup_key_rows = int(parcels.duplicated(subset=["parcel_id"], keep=False).sum())
print(n_rows, null_counts, dup_key_rows)

assert n_rows == 5
assert null_counts == {"parcel_id": 0, "weight_kg": 1, "city": 1}
assert dup_key_rows == 2
print("checks ok")
```

<!-- output -->
```text
5 {'parcel_id': 0, 'weight_kg': 1, 'city': 1} 2
checks ok
```

</details>

## Easy 2: write your first-minute script

Task: "give me the average basket per store from `baskets` and `stores`". Write the restatement, the grains, three questions and the plan as data, and prove one grain claim with code.

<details><summary>Solution</summary>

```python
import pandas as pd

stores = pd.DataFrame({"store_id": [1, 2, 3], "city": ["Oslo", "Oslo", "Bergen"]})
baskets = pd.DataFrame(
    {
        "basket_id": ["b1", "b2", "b3", "b4"],
        "store_id": [1, 1, 2, 3],
        "total": [20.0, 30.0, 10.0, 40.0],
    }
)

script = {
    "restate": "Average basket value per store.",
    "grains": {"baskets": "one row per basket", "stores": "one row per store", "output": "one row per store"},
    "questions": [
        "Is 'average basket' the mean of basket totals, or total spend divided by number of customers?",
        "Should stores with no baskets appear, and with what value?",
        "Are totals all in one currency and are refunds included?",
    ],
    "plan": ["check basket_id is unique", "group baskets by store_id", "left join from stores"],
}
assert len(script["questions"]) == 3

# prove the grain claim
assert baskets["basket_id"].is_unique and stores["store_id"].is_unique

avg = baskets.groupby("store_id")["total"].mean()
out = stores.merge(avg.rename("avg_basket"), on="store_id", how="left")
print(out)

# hand-check store 1: (20 + 30) / 2 = 25
assert out.loc[out["store_id"].eq(1), "avg_basket"].iloc[0] == 25.0
```

<!-- output -->
```text
   store_id    city  avg_basket
0         1    Oslo        25.0
1         2    Oslo        10.0
2         3  Bergen        40.0
```

</details>

## Medium 1: rolling 7-day active users, verified two ways

Given the `visit_log` table below, compute distinct users active in the 7-day window ending each day, in SQL, and verify against a plain Python computation.

<details><summary>Solution</summary>

```python
import sqlite3
from datetime import date, timedelta

rows = [
    (1, "2026-05-01"), (2, "2026-05-01"), (1, "2026-05-03"), (3, "2026-05-05"),
    (2, "2026-05-09"), (4, "2026-05-09"), (1, "2026-05-09"), (3, "2026-05-12"),
]
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE visit_log (user_id INTEGER, day TEXT)")
con.executemany("INSERT INTO visit_log VALUES (?, ?)", rows)

sql = """
WITH RECURSIVE cal(d) AS (
  SELECT '2026-05-01'
  UNION ALL
  SELECT date(d, '+1 day') FROM cal WHERE d < '2026-05-12'
)
SELECT cal.d, COUNT(DISTINCT v.user_id)
FROM cal LEFT JOIN visit_log v ON v.day BETWEEN date(cal.d, '-6 day') AND cal.d
GROUP BY cal.d ORDER BY cal.d
"""
from_sql = dict(con.execute(sql).fetchall())

# independent check in plain Python
from_py = {}
d = date(2026, 5, 1)
while d <= date(2026, 5, 12):
    lo = d - timedelta(days=6)
    users = {u for u, day in rows if lo <= date.fromisoformat(day) <= d}
    from_py[d.isoformat()] = len(users)
    d += timedelta(days=1)

assert from_sql == from_py
print(from_sql)
```

<!-- output -->
```text
{'2026-05-01': 2, '2026-05-02': 2, '2026-05-03': 2, '2026-05-04': 2, '2026-05-05': 3, '2026-05-06': 3, '2026-05-07': 3, '2026-05-08': 2, '2026-05-09': 4, '2026-05-10': 4, '2026-05-11': 4, '2026-05-12': 4}
```

</details>

## Medium 2: eliminate wrong statistics options with numbers

Control: 90 of 1500 users convert; treatment: 120 of 1500. Compute the absolute lift in percentage points, the relative lift and the two-sided p-value of a pooled z-test. Decide which statements hold: (A) significant at 5%, (B) the lift is 2 percent, (C) the p-value is the probability that treatment does nothing.

<details><summary>Solution</summary>

```python
import math

xc, nc, xt, nt = 90, 1500, 120, 1500
pc, pt = xc / nc, xt / nt
pp = (xc + xt) / (nc + nt)
se = math.sqrt(pp * (1 - pp) * (1 / nc + 1 / nt))
z = (pt - pc) / se
pval = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))

lift_pp = (pt - pc) * 100
rel = pt / pc - 1
print(round(lift_pp, 2), round(rel, 3), round(z, 3), round(pval, 4))

assert abs(lift_pp - 2.0) < 1e-9          # 8.0% vs 6.0%
assert abs(rel - 1 / 3) < 1e-9            # a one-third relative lift
assert 0.01 < pval < 0.05                  # significant at 5%, not at 1%

verdict = {
    "A": pval < 0.05,                       # true
    "B": "ambiguous: 2 percentage points, 33 percent relative",
    "C": False,                             # p-value is not P(null is true)
}
print(verdict)
```

<!-- output -->
```text
2.0 0.333 2.147 0.0318
{'A': True, 'B': 'ambiguous: 2 percentage points, 33 percent relative', 'C': False}
```

</details>

## Senior 1: a merge checker that reports fan-out and orphans

Write `check_merge(left, right, key)` that returns the expected row count for a left join, the number of left orphans, and whether the right side has duplicate keys. Test it on the `drivers` and `trips` tables below, then verify against the real merge.

<details><summary>Solution</summary>

```python
import pandas as pd

drivers = pd.DataFrame({"driver_id": [1, 2, 3], "name": ["Ana", "Ben", "Cy"]})
trips = pd.DataFrame({"trip_id": ["a", "b", "c", "d"], "driver_id": [1, 1, 2, 7], "km": [3, 5, 2, 9]})

def check_merge(left, right, key):
    right_counts = right[key].value_counts()
    right_dups = bool((right_counts > 1).any())
    expected_left_join_rows = int(left[key].map(right_counts).fillna(1).sum())
    orphans_in_right = int((~right[key].isin(left[key])).sum())
    return {
        "right_has_duplicate_keys": right_dups,
        "expected_left_join_rows": expected_left_join_rows,
        "right_rows_without_left": orphans_in_right,
    }

report = check_merge(drivers, trips, "driver_id")
print(report)

actual = drivers.merge(trips, on="driver_id", how="left")
assert len(actual) == report["expected_left_join_rows"]   # Ana x2, Ben x1, Cy x1 = 4
assert report["right_has_duplicate_keys"] is True
assert report["right_rows_without_left"] == 1             # trip d, driver 7
assert "name" in actual.columns
print("ok")
```

<!-- output -->
```text
{'right_has_duplicate_keys': True, 'expected_left_join_rows': 4, 'right_rows_without_left': 1}
ok
```

</details>

## Senior 2: answer "your total looks too high" with a reconciliation

A manager expects 100 EUR of settled payments and your raw sum shows 142. Reconcile the 42 difference exactly into named causes using the `payments` table, and print the waterfall.

<details><summary>Solution</summary>

```python
import pandas as pd

payments = pd.DataFrame(
    {
        "pay_id": ["a", "b", "b", "c", "d", "e"],
        "amount": [30.0, 20.0, 20.0, 10.0, 12.0, 50.0],
        "status": ["settled", "settled", "settled", "settled", "refunded", "settled"],
        "test_account": [False, False, False, True, False, False],
    }
)

raw = payments["amount"].sum()
step1 = payments.drop_duplicates("pay_id")
dup_effect = raw - step1["amount"].sum()
step2 = step1[step1["status"].eq("settled")]
refund_effect = step1["amount"].sum() - step2["amount"].sum()
step3 = step2[~step2["test_account"]]
test_effect = step2["amount"].sum() - step3["amount"].sum()
final = step3["amount"].sum()

waterfall = pd.Series(
    {"raw": raw, "duplicates": -dup_effect, "refunded": -refund_effect, "test accounts": -test_effect, "final": final}
)
print(waterfall)

assert raw == 142.0 and final == 100.0
assert abs(raw - dup_effect - refund_effect - test_effect - final) < 1e-9
print("reconciles exactly")
```

<!-- output -->
```text
raw              142.0
duplicates       -20.0
refunded         -12.0
test accounts    -10.0
final            100.0
dtype: float64
reconciles exactly
```

The steps remove 20 (the repeated row), 12 (the refund) and 10 (the test account) from 142 and land exactly on 100. If the final figure had still differed from the manager's number, you would say so: the remaining gap would be a question about their definition, not an arithmetic error.

</details>

## Explain it to an interviewer

You have 30 seconds left in a coding session and the code has a known untested edge case. Say aloud what you would tell the interviewer, in the words of a Product Owner, in three sentences.

<details><summary>Solution</summary>

```python
answer = [
    "The report gives one total per country and I checked two of them by hand against the raw rows.",
    "One case is untested: if there are no tickets at all, I have not tried it, so it might fail rather than show zeros.",
    "Next I would add a test for that, ask you how null-currency tickets should be treated, and then it is safe to schedule.",
]
for s in answer:
    print(s)
assert len(answer) == 3
```

<!-- output -->
```text
The report gives one total per country and I checked two of them by hand against the raw rows.
One case is untested: if there are no tickets at all, I have not tried it, so it might fail rather than show zeros.
Next I would add a test for that, ask you how null-currency tickets should be treated, and then it is safe to schedule.
```

The shape is what works, what is untested in plain language, and the next step, with a decision for the listener. No jargon like "grain" or "fan-out" is needed.

</details>

---

# Cheat sheet

**First minute:** restate; name grains; 3 clarifying questions (units, nulls/dupes, rows that must appear); state plan; ask "does that match?".

**Function boundary:** signature plus docstring first; inputs in, new frame out; no printing inside; no mutation; return an audit dict.

**Verify (every time):** rows in vs out; nulls; duplicate keys; one odd hand-checked row; `np.isclose` for floats.

**Rapid fire frames:**
- Rolling 7-day active users: grain (day), calendar table, join range `d-6..d`, `COUNT(DISTINCT)`, first-6-days edge, state the dialect.
- Rare fraud: base rate, accuracy fails, precision and recall, PR-AUC, threshold from cost and review capacity, time-based holdout.
- Bot: offline recall@k and groundedness; online resolution without re-contact and escalation; they can disagree; abstain when retrieval is weak or the answer is unsupported.
- Project (3 min, about 400-480 words): problem, constraint, decision and rejected option, one number, production lesson, redo.

**GenAI:** goal -> prompt (grain, rules, shape) -> reject unknowns -> hand-check a row. Narrate it.

**Online test:** read the rules first (time, back navigation, penalties); budget with a reserve; flag and move on at 1.5x budget; state dialect; eliminate options with named reasons; watch p-value, CI, "not significant means no effect", percentage points vs percent.

**No assistant:** name the operation in words, use `dir`, `help`, `inspect.signature`, try on three rows; fall back to the standard library.

**Stuck ladder:** say it -> shrink to one example -> print data and dtypes -> simplify -> offer two options -> ask a specific nudge.

**Pushback:** acknowledge, restate, check, decide.

**Do not know:** statement + adjacent fact + labelled guess + how to find out.

**Stakeholder frames:** result-confidence-decision; metric as customers/hours/euros; limit and what to do.

**Last 4 minutes:** what works (and how I know), what is untested or assumed, next step.

**Warnings:** coding before clarifying; mutating inputs; silent assumptions; "it works" from one run; defending instead of checking; guessing an API; filling silence with speculation.
