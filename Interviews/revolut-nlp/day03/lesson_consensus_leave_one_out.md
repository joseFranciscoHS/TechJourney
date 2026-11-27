# Lesson: votes, consensus and leave-one-out agreement in pandas

This lesson is self-contained. Every table is defined here, and every output shown was produced by running the code with pandas 3.0 and NumPy.

**Who it is for:** you, preparing for a Problem Solving Interview in CoderPad where the data is "assessors labelled jobs" and the tasks are incremental: count votes, find a consensus, score each assessor against that consensus, then handle the ugly cases.

**Example world:** a quality-review team. Each **job** (a piece of work to check) is looked at by several **assessors** (reviewers). Each assessor gives a **label** (`pass` or `fail`). The table has one row per vote.

## Why this gets asked

It looks like a toy problem, but it contains the three things the interviewer is actually grading:

1. **Grain.** One row is one vote. A job has many rows, an assessor has many rows. If you do not say this first, every count after it is a guess.
2. **Bias awareness.** If you compare an assessor to the consensus of all votes on a job, the assessor's own vote is inside that consensus. That inflates agreement, most of all when a job has few votes. A fair score removes the assessor's own vote first (leave-one-out).
3. **Edge cases.** Jobs with one vote, ties, missing labels, assessors who labelled one job. A score computed from one job is not a score.

A strong opening sounds like: "One row is one vote from one assessor on one job. Before I code I want to know: can a vote label be missing, can the same assessor vote twice on a job, and how many labels exist. I will compute consensus per vote from the other voters only, return undefined when there are no other voters or the others are tied, and report how many jobs each assessor score is based on."

## Glossary (read once, refer back)

- **Vote:** one assessor's label on one job. The row grain of the table.
- **Consensus:** the label most voters chose. Also called the majority label.
- **Tie:** two or more labels with the same top count. No unique majority.
- **Leave-one-out (LOO) consensus:** for one vote, the majority label computed from the **other** votes on the same job, excluding that vote.
- **Self-influence / bias:** the effect of a vote being counted in the consensus it is then compared to. With 2 votes on a job, the "consensus" including self agrees with you at least half the time by construction.
- **Agreement rate:** the share of an assessor's votes that match the (LOO) consensus.
- **Support (sample size):** how many votes an agreement rate is based on. 1 of 1 is 100% but means almost nothing.
- **Minimum support:** the rule "only report a rate when the support is at least N".
- **Undefined consensus:** no other voters, or a tie among the others. Such votes are excluded from scoring and counted separately.
- **Shrinkage:** pulling a noisy small-sample rate toward the overall rate (Level 3).

---

# Level 1: Foundations

Goal: build the data, state the grain, clean it, and count.

## 1.1 The data

Six jobs, four assessors (A, B, C, D), 16 rows. Small enough to check by hand. Each job is built to show one case:

- `J1`: three votes, a split (2 pass, 1 fail).
- `J2`: two votes, they agree.
- `J3`: one vote only.
- `J4`: four votes, 2 vs 2 (tie).
- `J5`: has a missing label (assessor D).
- `J6`: three votes, unanimous.

```python
import numpy as np
import pandas as pd

votes = pd.DataFrame({
    "job_id":      ["J1","J1","J1","J2","J2","J3","J4","J4","J4","J4","J5","J5","J5","J6","J6","J6"],
    "assessor_id": ["A","B","C","A","B","A","A","B","C","D","B","C","D","C","D","A"],
    "label":       ["pass","pass","fail","fail","fail","pass","pass","fail","pass","fail","pass","pass",None,"fail","fail","fail"],
})
print(votes)
```

<!-- output -->
```text
   job_id assessor_id label
0      J1           A  pass
1      J1           B  pass
2      J1           C  fail
3      J2           A  fail
4      J2           B  fail
5      J3           A  pass
6      J4           A  pass
7      J4           B  fail
8      J4           C  pass
9      J4           D  fail
10     J5           B  pass
11     J5           C  pass
12     J5           D   NaN
13     J6           C  fail
14     J6           D  fail
15     J6           A  fail
```

Say the grain: one row = one vote. The natural key is `(job_id, assessor_id)`.

## 1.2 Clean first, and say what you did

A missing label is not a vote. Drop it, but count it. Then assert that the key is unique.

```python
def clean_votes(v: pd.DataFrame) -> pd.DataFrame:
    """Drop votes without a label and check one vote per (job, assessor)."""
    out = v.dropna(subset=["label"]).copy()
    assert not out.duplicated(["job_id", "assessor_id"]).any(), "assessor voted twice on a job"
    return out.reset_index(drop=True)

v = clean_votes(votes)
print("rows in:", len(votes), "rows kept:", len(v), "dropped:", len(votes) - len(v))
```

<!-- output -->
```text
rows in: 16 rows kept: 15 dropped: 1
```

If the interviewer says duplicates can occur, you must choose a rule (keep the latest, keep the first, or drop both) and say it aloud. Do not guess silently.

## 1.3 Task 1: votes per job and jobs per assessor

```python
n_votes_per_job = v.groupby("job_id").size().rename("n_votes")
n_jobs_per_assessor = v.groupby("assessor_id")["job_id"].nunique().rename("n_jobs")
print(n_votes_per_job)
print(n_jobs_per_assessor)
```

<!-- output -->
```text
job_id
J1    3
J2    2
J3    1
J4    4
J5    2
J6    3
Name: n_votes, dtype: int64
assessor_id
A    5
B    4
C    4
D    2
Name: n_jobs, dtype: int64
```

Hand check: A voted on J1, J2, J3, J4, J6 = 5. D voted on J4 and J6 only (J5 was NaN and dropped) = 2. `J3` has one vote, so no consensus can come from other voters.

`size` counts rows. `count` skips nulls. `nunique` counts distinct values. When the key is unique they agree, so using `nunique` on `job_id` also acts as a safety check.

## 1.4 Task 2: the majority label per job

Build a job x label table of counts with `crosstab`. Then the majority is the label with the maximum count, unless two labels share it.

```python
def majority_per_job(v: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(v["job_id"], v["label"])        # rows: jobs, columns: labels
    top = counts.max(axis=1)
    n_top = counts.eq(top, axis=0).sum(axis=1)           # how many labels share the top count
    majority = counts.idxmax(axis=1).where(n_top == 1)   # NaN when tied
    return pd.DataFrame({"n_votes": counts.sum(axis=1), "majority": majority})

print(majority_per_job(v))
```

<!-- output -->
```text
        n_votes majority
job_id                  
J1            3     pass
J2            2     fail
J3            1     pass
J4            4      NaN
J5            2     pass
J6            3     fail
```

Warning: `idxmax` returns the first label on a tie. Without the `n_top == 1` check, `J4` would silently become `fail` (or `pass`, depending on column order). That is a deterministic-looking wrong answer, the most dangerous kind.

## Level 1 self-check

- Can you say what one row is, and the natural key?
- Can you explain `size` vs `count` vs `nunique`?
- Can you say why `idxmax` alone is wrong on a tie?

---

# Level 2: Working practitioner

Goal: score assessors fairly, and handle the edge cases without a rewrite.

## 2.1 The naive score and why it is biased

Naive version: compare each vote to the job majority that includes it.

```python
maj = majority_per_job(v)["majority"]
naive = v.assign(consensus=v["job_id"].map(maj))
naive = naive[naive["consensus"].notna()].copy()
naive["agree"] = naive["label"] == naive["consensus"]
print(naive.groupby("assessor_id")["agree"].agg(n="size", agreement="mean"))
```

<!-- output -->
```text
               n  agreement
assessor_id                
A              4        1.0
B              3        1.0
C              3  0.666667
D              1        1.0
```

A, B and D look perfect. Look at why. On `J2` (two votes) the "consensus" is just the two voters, so each is compared with a result they helped create. On a job with one vote the vote is 100% of its own consensus. The more a job has few votes, the more the score is inflated. This is the bias the email warns about.

## 2.2 Task 3: leave-one-out consensus per vote

Idea: for each vote, take the label counts of its job and subtract that vote's own label. What remains is the other voters. Then take the majority of the remainder.

```python
def loo_consensus(v: pd.DataFrame) -> pd.DataFrame:
    """Add n_others and loo_consensus (label of the other voters, NaN if undefined)."""
    counts = pd.crosstab(v["job_id"], v["label"])
    labels = counts.columns.to_numpy()
    job_counts = counts.reindex(v["job_id"]).to_numpy()                   # one row per vote
    own = (v["label"].to_numpy()[:, None] == labels[None, :]).astype(int)  # one-hot of own label
    others = job_counts - own                                              # counts without me
    n_others = others.sum(axis=1)
    top = others.max(axis=1)
    n_top = (others == top[:, None]).sum(axis=1)
    defined = (n_others > 0) & (n_top == 1)                                # someone else voted, no tie
    out = v.copy()
    out["n_others"] = n_others
    out["loo_consensus"] = np.where(defined, labels[others.argmax(axis=1)], None)
    return out

print(loo_consensus(v))
```

<!-- output -->
```text
   job_id assessor_id label  n_others loo_consensus
0      J1           A  pass         2           NaN
1      J1           B  pass         2           NaN
2      J1           C  fail         2          pass
3      J2           A  fail         1          fail
4      J2           B  fail         1          fail
5      J3           A  pass         0           NaN
6      J4           A  pass         3          fail
7      J4           B  fail         3          pass
8      J4           C  pass         3          fail
9      J4           D  fail         3          pass
10     J5           B  pass         1          pass
11     J5           C  pass         1          pass
12     J6           C  fail         2          fail
13     J6           D  fail         2          fail
14     J6           A  fail         2          fail
```

Hand check three rows, because the interviewer will:

- Row 2 (`J1`, C, fail): others are A pass and B pass, so the consensus is `pass`. C disagrees.
- Row 0 (`J1`, A, pass): others are B pass and C fail, a 1 vs 1 tie. Undefined. Without leave-one-out this job looked like a clear `pass`.
- Row 5 (`J3`, A): `n_others = 0`. Undefined.

Row 6 (`J4`, A, pass): the job was a 2 vs 2 tie overall, but removing A leaves 1 pass (C) vs 2 fail (B, D), so `fail`. Leave-one-out can define a consensus that the full-job majority could not. That is correct: for each assessor the question is "what did the others say".

## 2.3 Task 3 (continued): agreement per assessor

Score only the votes where the LOO consensus is defined. Report how many votes the rate is based on.

```python
def assessor_agreement(v: pd.DataFrame, min_scored: int = 2) -> pd.DataFrame:
    s = loo_consensus(v)
    scored = s[s["loo_consensus"].notna()].copy()
    scored["agree"] = scored["label"] == scored["loo_consensus"]
    out = scored.groupby("assessor_id").agg(n_scored=("agree", "size"), agreement=("agree", "mean"))
    out["reliable"] = out["n_scored"] >= min_scored
    return out

print(assessor_agreement(v, min_scored=3))
```

<!-- output -->
```text
             n_scored  agreement  reliable
assessor_id                                
A                   3   0.666667      True
B                   3   0.666667      True
C                   4   0.500000      True
D                   2   0.500000     False
```

Compare with the naive table: A went from 1.00 to 0.67, B from 1.00 to 0.67, D from 1.00 to 0.50. The numbers are lower and honest. Also notice an assessor with no scoreable votes would be absent from the groupby result. If every assessor must appear, reindex on all assessor ids and report `n_scored = 0` and `agreement = NaN`.

## 2.4 Task 4: minimum support and what to show

Rate with a flag is better than hiding or showing blindly:

- Keep the column `agreement` and the column `n_scored` together. Never show one without the other.
- Mark `reliable = n_scored >= min_scored`.
- Make `min_scored` a parameter and say why you chose the default. For a toy dataset 2 or 3. In practice something like 20 to 30 votes, or use shrinkage (Level 3).
- Say the cost of each choice: a high threshold hides new assessors, a low one lets noise through.

## 2.5 The pure Python version

Raw Python is allowed in the interview. It is a good check on the pandas answer, and it shows complexity clearly.

```python
from collections import Counter, defaultdict

def loo_python(rows):
    """rows: list of (job_id, assessor_id, label). Returns (job, assessor, label, loo_consensus)."""
    by_job = defaultdict(Counter)
    for job, _, label in rows:
        by_job[job][label] += 1                  # one pass: count labels per job
    result = []
    for job, assessor, label in rows:
        others = by_job[job].copy()
        others[label] -= 1                       # remove my own vote
        others = +others                         # unary plus drops zero counts
        top = others.most_common(2)
        if not top or (len(top) > 1 and top[0][1] == top[1][1]):
            result.append((job, assessor, label, None))
        else:
            result.append((job, assessor, label, top[0][0]))
    return result

rows = list(v.itertuples(index=False, name=None))
py = loo_python(rows)
assert [r[3] for r in py] == [None if pd.isna(x) else x for x in loo_consensus(v)["loo_consensus"]]
print("python and pandas agree")
```

<!-- output -->
```text
python and pandas agree
```

Complexity: counting is O(n) for n votes. The second pass is O(n * L) where L is the number of labels (each `Counter` copy is O(L)). With 2 labels that is O(n). The naive way, filtering the whole table for each vote, is O(n^2). Space is O(jobs * L).

The `+others` trick matters: after `others[label] -= 1` the key stays with count 0, and `most_common` would list it as a label. Unary plus keeps only positive counts.

## 2.6 Warnings

- **Majority including self** is the bias this problem is about. Say it before the interviewer does.
- **`idxmax` on ties** picks the first column silently.
- **Missing labels** left in the table are counted by `size` and not by `crosstab`. Your vote counts then disagree. Clean first.
- **Assessors dropped by `groupby`** after filtering. Reindex if the output must list everyone.
- **Chained comparison on NaN:** `label == loo_consensus` is `False` when the consensus is NaN, which would count as disagreement. Filter undefined consensus out first, as the code above does.
- **Labels as dtype `str`** in pandas 3. Use `.to_numpy()` for vectorised comparison, as above, to avoid dtype surprises with `None`.

## Level 2 self-check

- Can you explain on `J2` why the naive score is inflated?
- Can you compute LOO for one row by hand?
- Can you say why a tie among the others is excluded and not counted as a disagreement?

---

# Level 3: Senior / Lead

Goal: defend the design, handle small samples with statistics, and be fast under time pressure.

## 3.1 The timed hour, minute by minute

| Minutes | What you do |
| --- | --- |
| 0 to 5 | Restate the task. Ask: missing labels? duplicate votes? how many labels? What should happen on ties and one-vote jobs? State the grain. Open the drawing tool and sketch the job x assessor grid. |
| 5 to 15 | Task 1 and 2 with a simple version. Check counts on one job by hand. |
| 15 to 35 | Task 3: say the bias out loud, then implement leave-one-out. Check three rows by hand. |
| 35 to 50 | Task 4: edge cases and minimum support. Add small tests. |
| 50 to 60 | Summarise: what works, limits, what you would do next. |

Pass bar from the email: 2 tasks done well beats 4 tasks done badly.

## 3.2 What to draw

In the drawing tool, draw a grid: jobs as rows, assessors as columns, labels in cells, blanks where an assessor did not vote. Then circle the cell you are scoring and cross it out: "for this vote I ignore my own cell and take the majority of the others in my row". It shows the idea in ten seconds.

```python
grid = v.pivot(index="job_id", columns="assessor_id", values="label")
print(grid)
```

<!-- output -->
```text
assessor_id     A     B     C     D
job_id                            
J1           pass  pass  fail   NaN
J2           fail  fail   NaN   NaN
J3           pass   NaN   NaN   NaN
J4           pass  fail  pass  fail
J5            NaN  pass  pass   NaN
J6           fail   NaN  fail  fail
```

`pivot` raises if `(job_id, assessor_id)` is duplicated, so it doubles as an uniqueness check.

## 3.3 Small samples: shrinkage

One of one is 100%. A simple fix: shrink each rate toward the overall rate with pseudo-counts.

\[ \hat r_a = \frac{\text{agree}_a + k\,\bar r}{n_a + k} \]

where \(\bar r\) is the overall agreement rate and \(k\) is the pseudo-count (how many votes of the overall rate you pretend you saw). A large \(n_a\) keeps the raw rate. A small \(n_a\) moves toward \(\bar r\).

```python
r = assessor_agreement(v, min_scored=1)
agree = r["agreement"] * r["n_scored"]
prior = agree.sum() / r["n_scored"].sum()
k = 2
r["shrunk"] = (agree + k * prior) / (r["n_scored"] + k)
print(round(prior, 3))
print(r[["n_scored", "agreement", "shrunk"]])
```

<!-- output -->
```text
0.583
             n_scored  agreement   shrunk
assessor_id                              
A                   3   0.666667  0.633333
B                   3   0.666667  0.633333
C                   4   0.500000  0.527778
D                   2   0.500000  0.541667
```

This is a design choice, not a law. Say that \(k\) is a tuning parameter, and that an honest alternative is a confidence interval (Wilson) next to the raw rate.

## 3.4 More than two labels

The code in 2.2 works for any number of labels, because it uses the label columns of the crosstab. Example with three labels:

```python
m = pd.DataFrame({
    "job_id": ["K1"] * 4 + ["K2"] * 3,
    "assessor_id": list("ABCD") + list("ABC"),
    "label": ["spam", "spam", "ok", "unsure", "ok", "ok", "ok"],
})
print(loo_consensus(m))
```

<!-- output -->
```text
  job_id assessor_id   label  n_others loo_consensus
0     K1           A    spam         3           NaN
1     K1           B    spam         3           NaN
2     K1           C      ok         3          spam
3     K1           D  unsure         3          spam
4     K2           A      ok         2            ok
5     K2           B      ok         2            ok
6     K2           C      ok         2            ok
```

Row 0: others are spam, ok, unsure, a three-way tie, so undefined. Row 2: others are spam, spam, unsure, so `spam`.

## 3.5 Other design choices to be ready for

- **Tie handling.** Options: exclude (what we did), count as half agreement, or break by a pre-agreed rule such as the label of the most reliable assessor. State the one you choose and why.
- **Weighted votes.** Experienced assessors could count more. Beware the circularity: the weights come from agreement, which comes from the consensus. Say so.
- **Pairwise agreement.** A different view: for each pair of assessors, agreement on the jobs both labelled. Show the shared count next to it.
- **Chance correction.** If one label is 90% of votes, agreement is high by chance. Cohen's kappa (two raters) or Fleiss' kappa (many) corrects for it. Mention it, do not implement unless asked.
- **A ground truth, if one exists.** Compare each assessor to the truth instead of the consensus, and compare the consensus to the truth too.
- **Scale.** The vectorised version is O(n * L) in time and memory with one dense matrix of votes by labels. With many labels, use a sparse structure or the dictionary version.

## 3.6 Test with tiny cases

```python
def test_loo():
    t = pd.DataFrame({"job_id": ["X", "X", "Y"], "assessor_id": ["a", "b", "a"], "label": ["p", "p", "f"]})
    res = loo_consensus(t)
    assert res["loo_consensus"].tolist()[:2] == ["p", "p"]   # each one's only other voter said "p"
    assert pd.isna(res["loo_consensus"].iloc[2])             # job Y has one vote: undefined

test_loo()
print("ok")
```

<!-- output -->
```text
ok
```

Each edge case becomes a three-row test: a one-vote job, a tie, a unanimous job. They take seconds to write and show the interviewer that your function is trusted by you.

## 3.7 Explaining AI-generated code

If you paste an answer from an assistant, be ready to say: what the grain is, why the own vote is removed, what happens on ties and one-vote jobs, and the complexity. A common wrong answer is `df.groupby("job_id")["label"].transform(lambda s: s.mode()[0])`. It is slow (a Python call per group), includes the own vote, and `mode()[0]` picks a tie winner silently.

## 3.8 How to explain it to a Product Owner

"We score each reviewer against what the other reviewers said about the same job, never including their own vote. Reviewers with too few comparable jobs are marked as low-confidence instead of getting a score that looks precise. Jobs where the others are split have no reference answer, so they are not counted."

## Level 3 self-check

- Can you justify minimum support and shrinkage and name the trade-off?
- Can you list three tie policies and pick one?
- Can you say why weighting by agreement is circular?

---

# Say it out loud (60 to 90 seconds)

"One row is one vote, and a job can have many votes. I clean first: drop missing labels and assert one vote per assessor and job. For consensus I count labels per job; a tie is undefined, not the first label. To score an assessor I must not compare them to a consensus that includes their own vote, because that inflates agreement, especially on jobs with few votes. So I subtract their own label from the job counts and take the majority of the others. If nobody else voted, or the others are tied, the vote is not scored. Then I aggregate per assessor and always show how many votes the rate rests on, with a minimum support flag. In pure Python this is one pass of counters, O(n) with two labels."

---

# Practice ladder

Use the `votes` table and functions above. Try each before reading the solution.

## Easy 1: jobs with one vote

List the jobs that have exactly one vote after cleaning, and the share of jobs that is.

<details><summary>Solution</summary>

```python
n = v.groupby("job_id").size()
single = n[n == 1].index.tolist()
print(single, round(len(single) / len(n), 3))
```

<!-- output -->
```text
['J3'] 0.167
```

</details>

## Easy 2: assessors with one job

Which assessors labelled only one job?

<details><summary>Solution</summary>

```python
jobs = v.groupby("assessor_id")["job_id"].nunique()
print(jobs[jobs == 1].index.tolist())
```

<!-- output -->
```text
[]
```

None in this data (D has two jobs). The exercise is the pattern: in the real data this list is non-empty, and you must decide what to report for them.

</details>

## Medium 1: the number of undefined votes

How many cleaned votes have an undefined LOO consensus, and why (no others vs tie)?

<details><summary>Solution</summary>

```python
s = loo_consensus(v)
und = s[s["loo_consensus"].isna()]
print(len(und), "undefined of", len(s))
print("no others:", int((und["n_others"] == 0).sum()), " tie among others:", int((und["n_others"] > 0).sum()))
```

<!-- output -->
```text
3 undefined of 15
no others: 1  tie among others: 2
```

The undefined rows are J1 A and J1 B (1 vs 1 among the others) and J3 A (no other voters).

</details>

## Medium 2: three labels

Use the `m` table from 3.4. What fraction of its votes has a defined LOO consensus?

<details><summary>Solution</summary>

```python
res = loo_consensus(m)
print(round(res["loo_consensus"].notna().mean(), 3))
```

<!-- output -->
```text
0.714
```

5 of 7 votes are defined.

</details>

## Senior 1: pairwise agreement

For each pair of assessors compute the number of shared jobs and their agreement on those jobs.

<details><summary>Solution</summary>

```python
rows = []
ids = list(grid.columns)
for i, a in enumerate(ids):
    for b in ids[i + 1:]:
        both = grid[[a, b]].dropna()
        rows.append((a, b, len(both), (both[a] == both[b]).mean() if len(both) else np.nan))
print(pd.DataFrame(rows, columns=["a", "b", "n_shared", "agreement"]))
```

<!-- output -->
```text
   a  b  n_shared  agreement
0  A  B         3   0.666667
1  A  C         3   0.666667
2  A  D         2   0.500000
3  B  C         3   0.333333
4  B  D         1   1.000000
5  C  D         2   0.500000
```

The pair B and D agree 100% on one shared job. Show `n_shared` beside it, always.

</details>

## Senior 2: write the one-line risk

In one sentence, what is the risk of reporting the table from 2.3 to a manager as it is?

<details><summary>Solution</summary>

"Rates of 0.67 on 3 comparable jobs are very noisy, and jobs with a tied or single vote are excluded, so the ranking of assessors can change with a couple of extra votes. I would show the support next to each rate and mark low-support assessors."

</details>

---

# Cheat sheet

```python
v = votes.dropna(subset=["label"])                    # missing label is not a vote
assert not v.duplicated(["job_id", "assessor_id"]).any()

counts = pd.crosstab(v["job_id"], v["label"])         # jobs x labels
others = counts.reindex(v["job_id"]).to_numpy() - one_hot_of_own_label
# defined if others.sum(1) > 0 and the top count is unique
# agree = label == loo_consensus  (only where defined)
# per assessor: n_scored, agreement, reliable = n_scored >= min_scored
```

- Grain first: one row = one vote.
- Never score a vote against a consensus that contains it.
- Ties and one-vote jobs: undefined, counted, not guessed.
- Rate and support always travel together.
- Pure Python: `defaultdict(Counter)`, one pass, O(n) for two labels.
