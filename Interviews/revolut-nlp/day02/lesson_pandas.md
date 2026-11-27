# Lesson: wide vs long tables, reshaping, dates and time series in pandas

This lesson is self-contained. You do not need any other file to follow it. Every table is defined inside the lesson, and every output shown was produced by running the code with pandas 3.0.

**Who it is for:** you, preparing for a data-science live-coding interview where the data arrives in the wrong shape. It starts from "what does wide mean" and ends with how a senior person reshapes data, protects it with tests and explains the decisions.

**Example world:** a fitness app. Every user wears a tracker that reports, per day, `steps`, `kcal_burned` (calories) and `active_minutes`. The app stores this as a **wide** table (one column per metric). It also keeps a sparse **long** event log (one row per measurement that was received).

## Why this gets asked

Real data is almost never in the shape the question needs. An interviewer will hand you a table and ask "average steps per user per week" or "which users had no data on Tuesday". They are not testing whether you remember the signature of `melt`. They listen for these habits:

1. You say what one row means (the **grain**) before and after you reshape.
2. You know why a reshape fails (duplicates, missing keys) and decide what the business rule is, instead of silently picking one.
3. You never turn "no data" into "zero" without saying so.
4. You treat dates as dates (parsed, with a known time zone), not as strings.
5. You prove the reshape is lossless with a round-trip test.

A strong answer sounds like: "The grain is one row per user per day per metric. Pivot would raise on duplicates, so I will first ask: if a tracker sent steps twice for the same day, do we keep the latest, sum them or drop exact copies? I will assume the latest because steps are a running counter. Then I check that melting and pivoting back gives the original table."

## Glossary (read once, refer back)

- **Wide table:** one row per entity (user-day), one column per measured thing (`steps`, `kcal_burned`). Easy to read, easy to compute across columns on the same row.
- **Long (tidy) table:** one row per measurement: columns like `user_id`, `day`, `metric`, `value`. Easy to filter, group and store when metrics are added later.
- **Grain:** what one row represents. Wide grain: "one user on one day". Long grain: "one metric of one user on one day".
- **melt:** wide to long.
- **pivot:** long to wide. Requires that each (index, column) pair appears once.
- **pivot_table:** like pivot, but aggregates duplicates with a function (`aggfunc`). Defaults to the mean.
- **Index / MultiIndex:** the row labels. A MultiIndex has several levels, for example (user_id, day).
- **stack / unstack:** move a column level into the row index (`stack`) or a row level into the columns (`unstack`).
- **dtype:** the type of a column. `int64`, `float64`, `str`, `datetime64`, `Int64` (capital I, nullable integer).
- **NaN / NA / NaT:** missing value. `NaN` in float columns, `<NA>` in nullable columns, `NaT` for missing timestamps.
- **Naive vs aware timestamp:** a naive timestamp has no time zone (just "2025-03-01 23:30"). An aware one knows its zone, so it names one exact moment in time.
- **Resample:** group a time series into regular time buckets (days, weeks) and aggregate.
- **Round trip:** transform data and transform it back, then check you got the original.

## The data used in this lesson

Different parts of the lesson use different tables, defined next to where they are used. They share the same story: a few users, a few March 2025 days, a few planted problems.

---

# Level 1: Foundations

Goal: tell wide from long, convert in both directions on tiny tables you can check by hand, and know the size identity.

## 1.1 Wide versus long

Here is a wide table. The grain is **one row per user per day**.

```python
import pandas as pd
import numpy as np

wide = pd.DataFrame(
    {
        "user_id": [1, 1, 2],
        "day": ["2025-03-01", "2025-03-02", "2025-03-01"],
        "steps": [8000, 12000, 5000],
        "kcal_burned": [320, 480, 200],
        "active_minutes": [45, 70, 25],
    }
)
print(wide)
print(wide.shape)
```

<!-- output -->
```text
   user_id         day  steps  kcal_burned  active_minutes
0        1  2025-03-01   8000          320              45
1        1  2025-03-02  12000          480              70
2        2  2025-03-01   5000          200              25
(3, 5)
```

Three rows and five columns: two id columns (`user_id`, `day`) and three value columns.

Which question does each shape answer easily?

- Wide answers "compare two metrics on the same row": `wide["kcal_burned"] / wide["steps"]` is one line.
- Long answers "treat all metrics uniformly": a bar chart with one bar series per metric, a filter `metric == "steps"`, or adding a fourth metric without changing the table schema.

Plotting libraries, `groupby("metric")` and databases that store events usually want long. Humans reading a report and models that need one feature per column usually want wide.

## 1.2 `melt`: wide to long

`melt` takes the value columns and stacks them into two columns: one that holds the old column name, one that holds the value.

```python
long = wide.melt(
    id_vars=["user_id", "day"],
    value_vars=["steps", "kcal_burned", "active_minutes"],
    var_name="metric",
    value_name="value",
)
print(long)
print(long.shape)
```

<!-- output -->
```text
   user_id         day          metric  value
0        1  2025-03-01           steps   8000
1        1  2025-03-02           steps  12000
2        2  2025-03-01           steps   5000
3        1  2025-03-01     kcal_burned    320
4        1  2025-03-02     kcal_burned    480
5        2  2025-03-01     kcal_burned    200
6        1  2025-03-01  active_minutes     45
7        1  2025-03-02  active_minutes     70
8        2  2025-03-01  active_minutes     25
(9, 4)
```

Read the output: every wide row now appears three times, once per metric. The id columns repeat. The new grain is one row per user per day per metric.

## 1.3 The size identity

Each wide row becomes one long row per value column, so:

`n_long = n_wide x n_value_columns`

Check it in code. This is the first test to run after any `melt`.

```python
n_wide = len(wide)
n_value_cols = 3
print(n_wide, n_value_cols, n_wide * n_value_cols, len(long))
assert len(long) == n_wide * n_value_cols
```

<!-- output -->
```text
3 3 9 9
```

If this assertion fails, you forgot a column, you left a value column in `id_vars`, or you dropped rows.

## 1.4 `pivot`: long back to wide

`pivot` reverses `melt`: `index` says which columns identify a row, `columns` says which column's values become new column names, `values` says what fills the cells.

```python
back = long.pivot(index=["user_id", "day"], columns="metric", values="value")
print(back)
```

<!-- output -->
```text
metric              active_minutes  kcal_burned  steps
user_id day                                           
1       2025-03-01              45          320   8000
        2025-03-02              70          480  12000
2       2025-03-01              25          200   5000
```

Two things to see. The ids are now the row index, not columns. And the metric columns are in alphabetical order (`active_minutes`, `kcal_burned`, `steps`), not the original order. We fix both in Level 2 and Level 3.

For now, a quick tidy-up so the result looks like the original:

```python
back = back.reset_index().rename_axis(columns=None)[["user_id", "day", "steps", "kcal_burned", "active_minutes"]]
print(back)
print(back.equals(wide))
```

<!-- output -->
```text
   user_id         day  steps  kcal_burned  active_minutes
0        1  2025-03-01   8000          320              45
1        1  2025-03-02  12000          480              70
2        2  2025-03-01   5000          200              25
True
```

`equals` is `True`: nothing was lost. That is the habit: change shape, change it back, compare.

## 1.5 Hand-check on one cell

User 2, day `2025-03-01` had 5000 steps. In the long table that is the row with `user_id == 2`, `metric == "steps"`.

```python
print(long[(long.user_id == 2) & (long.metric == "steps")])
```

<!-- output -->
```text
   user_id         day metric  value
2        2  2025-03-01  steps   5000
```

One row, value 5000. Always pick one cell and follow it through the reshape.

## Level 1 self-check

- Can you say, for any table, what one row means?
- Given 4 rows and 5 value columns, can you say how many rows `melt` gives (20)?
- Can you say which of `melt` and `pivot` goes wide to long?
- Do you know why you check `len(long) == len(wide) * k`?

---

# Level 2: Working practitioner

Goal: handle the messy parts: duplicates, missing values, string dates, integer columns that turn into floats, and the aggregate defaults that quietly lie.

## 2.1 The four arguments of `melt`

- `id_vars`: columns kept as identifiers (repeated on every output row).
- `value_vars`: columns to unpivot. If you leave it out, every column not in `id_vars` is unpivoted. Better to be explicit, so a new column added later does not sneak in.
- `var_name`: name of the new column holding the old column names. The default is the unhelpful `variable`.
- `value_name`: name of the new column holding the values. The default is `value`.

Subsetting columns while melting:

```python
only_two = wide.melt(
    id_vars=["user_id", "day"],
    value_vars=["steps", "active_minutes"],
    var_name="metric",
    value_name="amount",
)
print(only_two)
```

<!-- output -->
```text
   user_id         day          metric  amount
0        1  2025-03-01           steps    8000
1        1  2025-03-02           steps   12000
2        2  2025-03-01           steps    5000
3        1  2025-03-01  active_minutes      45
4        1  2025-03-02  active_minutes      70
5        2  2025-03-01  active_minutes      25
```

Six rows: 3 wide rows x 2 chosen value columns. `kcal_burned` is dropped because we did not list it in `value_vars`.

## 2.2 The event log, and why pivot raises on duplicates

Now the sparse long log: each row is one measurement that the app received. Real logs have retries and re-syncs, so the same (user, day, metric) can show up more than once.

```python
events = pd.DataFrame(
    {
        "user_id": [1, 1, 1, 2, 2, 2, 2],
        "day": ["2025-03-01", "2025-03-01", "2025-03-01", "2025-03-01", "2025-03-01", "2025-03-02", "2025-03-02"],
        "metric": ["steps", "steps", "kcal_burned", "steps", "kcal_burned", "steps", "steps"],
        "value": [3000.0, 8000.0, 300.0, 5000.0, np.nan, 6000.0, 6000.0],
        "received_at": [
            "2025-03-01 12:00", "2025-03-01 22:00", "2025-03-01 22:00",
            "2025-03-01 21:00", "2025-03-01 21:00",
            "2025-03-02 20:00", "2025-03-02 20:00",
        ],
    }
)
print(events)
```

<!-- output -->
```text
   user_id         day       metric   value       received_at
0        1  2025-03-01        steps  3000.0  2025-03-01 12:00
1        1  2025-03-01        steps  8000.0  2025-03-01 22:00
2        1  2025-03-01  kcal_burned   300.0  2025-03-01 22:00
3        2  2025-03-01        steps  5000.0  2025-03-01 21:00
4        2  2025-03-01  kcal_burned     NaN  2025-03-01 21:00
5        2  2025-03-02        steps  6000.0  2025-03-02 20:00
6        2  2025-03-02        steps  6000.0  2025-03-02 20:00
```

What is planted here:

- User 1 sent `steps` twice on 03-01: 3000 at noon and 8000 at 22:00.
- User 2 has a `kcal_burned` row with a missing value on 03-01.
- User 2 sent the identical `steps` row twice on 03-02 (same value, same timestamp).

Now try the naive pivot:

```python
# raises
events.pivot(index=["user_id", "day"], columns="metric", values="value")
```

<!-- output -->
```text
ValueError: Index contains duplicate entries, cannot reshape
```

`pivot` raises because a pair (index, column) appears more than once and pandas will not guess which value to keep. This is a feature. The error is asking you a business question.

## 2.3 Three business rules for duplicates

Which rule is right depends on what the numbers mean, so ask:

1. **Keep latest:** the metric is a running counter or a final reading, so a later report supersedes the earlier one. Steps for a day are usually a running total that the phone re-sends.
2. **Sum:** each row is an independent increment. Two separate workouts in the same day each report `active_minutes` and the day total is the sum.
3. **Drop exact duplicates:** the same message was delivered twice (a retry). The second copy carries no new information.

Rule 3 comes first in practice, because exact duplicates should be removed before any other rule gets applied. Then rule 1 or rule 2.

```python
dedup = events.drop_duplicates()
print(len(events), "->", len(dedup))

latest = (
    dedup.sort_values("received_at")
    .drop_duplicates(["user_id", "day", "metric"], keep="last")
)
print(latest)
```

<!-- output -->
```text
7 -> 6
   user_id         day       metric   value       received_at
3        2  2025-03-01        steps  5000.0  2025-03-01 21:00
4        2  2025-03-01  kcal_burned     NaN  2025-03-01 21:00
1        1  2025-03-01        steps  8000.0  2025-03-01 22:00
2        1  2025-03-01  kcal_burned   300.0  2025-03-01 22:00
5        2  2025-03-02        steps  6000.0  2025-03-02 20:00
```

The exact copy for user 2 on 03-02 is gone (7 rows to 6), and then user 1's steps keep only the 22:00 value, 8000. Now the pivot works:

```python
wide_latest = latest.pivot(index=["user_id", "day"], columns="metric", values="value")
print(wide_latest)
```

<!-- output -->
```text
metric              kcal_burned   steps
user_id day                            
1       2025-03-01        300.0  8000.0
2       2025-03-01          NaN  5000.0
        2025-03-02          NaN  6000.0
```

Notice `NaN` for user 2 `kcal_burned` on 03-01: the row existed but the value was missing. And user 2 has no `kcal_burned` at all on 03-02: the row did not exist, so pivot also puts `NaN` there. Pivot cannot tell "reported as missing" from "never reported". Remember that, it matters in Level 3.

`pivot_table` is the one-call alternative; you say how to combine duplicates:

```python
summed = dedup.pivot_table(
    index=["user_id", "day"], columns="metric", values="value", aggfunc="sum"
)
print(summed)
```

<!-- output -->
```text
metric              kcal_burned    steps
user_id day                             
1       2025-03-01        300.0  11000.0
2       2025-03-01          0.0   5000.0
        2025-03-02          NaN   6000.0
```

Two things to read here. First, we dropped exact copies and then summed, so user 1's steps are 3000 + 8000 = 11000. Second, look at user 2's `kcal_burned` on 03-01: the input value was missing, and `aggfunc="sum"` turned it into `0.0`, while the cell that had no row at all stayed `NaN`. The sum of nothing is zero. That is the same trap as in the next section, and it means `pivot_table(aggfunc="sum")` can invent zeros.

User 1's steps are 11000 here. That is wrong for a running counter (rule 1 says 8000) and right for independent increments. The code is simple; the decision is the point.

## 2.4 `sum(min_count=1)`: no data is not zero

By default, the sum of an all-missing group is `0`. For "total steps in a week" that says "the user walked zero steps", when the truth is "the tracker sent nothing".

```python
steps_week = pd.DataFrame(
    {
        "user_id": [1, 1, 2, 2, 3, 3],
        "steps": [4000.0, np.nan, np.nan, np.nan, 0.0, 100.0],
    }
)
print(steps_week.groupby("user_id")["steps"].sum())
print(steps_week.groupby("user_id")["steps"].sum(min_count=1))
```

<!-- output -->
```text
user_id
1    4000.0
2       0.0
3     100.0
Name: steps, dtype: float64
user_id
1    4000.0
2       NaN
3     100.0
Name: steps, dtype: float64
```

User 2 had no data at all. The default sum prints `0.0`, which looks like a real, very lazy week. With `min_count=1` the answer is `NaN`, which says "unknown". User 1 got 4000 in both cases because a partial week still has one real value. User 3 really walked 100 steps and has one explicit zero: zero is data.

`min_count=1` means "need at least one non-missing value, otherwise return NaN".

## 2.5 Parsing dates

Dates arrive as strings. Strings sort alphabetically, not chronologically, and you cannot do date arithmetic on them. Parse them with `to_datetime`.

```python
raw_days = pd.Series(["2025-03-09", "2025-03-10", "not a date", "2025-13-01", None])
parsed = pd.to_datetime(raw_days, format="%Y-%m-%d", errors="coerce")
print(parsed)
print("bad or missing:", parsed.isna().sum())
```

<!-- output -->
```text
0   2025-03-09
1   2025-03-10
2          NaT
3          NaT
4          NaT
dtype: datetime64[us]
bad or missing: 3
```

`format=` tells pandas exactly how the text is laid out. That is faster, and, more important, it removes guessing. `errors="coerce"` turns anything unparseable into `NaT` (missing timestamp) instead of raising. Coerce is useful only if you then count and look at the failures: here 3 values failed (the text, month 13, and the missing one). Silent coercion hides bad data.

Ambiguous formats are the real danger: `03/04/2025` is 3 April in Madrid and 4 March in New York. Always pass `format=`.

```python
ambiguous = pd.Series(["03/04/2025"])
print(pd.to_datetime(ambiguous, format="%d/%m/%Y")[0])
print(pd.to_datetime(ambiguous, format="%m/%d/%Y")[0])
```

<!-- output -->
```text
2025-04-03 00:00:00
2025-03-04 00:00:00
```

## 2.6 Why integer columns become float, and `Int64`

A NumPy integer column cannot hold a missing value. The moment one `NaN` appears, pandas converts the whole column to float.

```python
steps_int = pd.Series([8000, 12000, 5000])
print(steps_int.dtype)

steps_with_gap = steps_int.reindex([0, 1, 2, 3])
print(steps_with_gap)
print(steps_with_gap.dtype)
```

<!-- output -->
```text
int64
0     8000.0
1    12000.0
2     5000.0
3        NaN
dtype: float64
float64
```

Row 3 did not exist, so reindex invented a `NaN`, and `int64` became `float64`. The numbers still look fine, but 8000 is now `8000.0`, and an id column that turns into `float64` prints as `1234.0`, fails to match integer keys in a later join on some code paths, and silently loses exactness above 2**53 (about 9 quadrillion).

pandas has **nullable integers**, written `Int64` with a capital I. They hold integers and a proper missing value `<NA>`.

```python
nullable = steps_int.astype("Int64").reindex([0, 1, 2, 3])
print(nullable)
print(nullable.dtype)
print(nullable.sum(), nullable.sum(min_count=5))
```

<!-- output -->
```text
0     8000
1    12000
2     5000
3     <NA>
dtype: Int64
Int64
25000 <NA>
```

The column stays integer and the missing cell prints as `<NA>`. Use `Int64` for counts and ids that can be missing.

## 2.7 The leftover `columns.name` after a pivot

After a pivot the columns carry a name (`metric`), which is a label for the column axis. It prints above the column headings. It is harmless until you `reset_index`, `to_csv` or `merge`, when it can surprise you.

```python
print(wide_latest.columns.name)
tidy = wide_latest.reset_index()
print(tidy.columns.name)
print(tidy.columns.tolist())
tidy = tidy.rename_axis(columns=None)
print(tidy.columns.name)
print(tidy)
```

<!-- output -->
```text
metric
metric
['user_id', 'day', 'kcal_burned', 'steps']
None
   user_id         day  kcal_burned   steps
0        1  2025-03-01        300.0  8000.0
1        2  2025-03-01          NaN  5000.0
2        2  2025-03-02          NaN  6000.0
```

`rename_axis(columns=None)` removes the leftover name. It matters when you compare against an expected table: the `name` attribute is part of the index and some comparisons check it.

## 2.8 Warnings

### Warning 1: summing a melted `value` column across unlike metrics

After `melt`, one column holds steps, calories and minutes together. Summing it is easy and meaningless.

```python
print(long["value"].sum())
```

<!-- output -->
```text
26140
```

That number mixes steps, kilocalories and minutes. It is dimensionally nonsense. The code did not complain, because every value is a number. Fix: group by `metric` first.

```python
print(long.groupby("metric")["value"].sum())
```

<!-- output -->
```text
metric
active_minutes      140
kcal_burned        1000
steps             25000
Name: value, dtype: int64
```

Long format needs an explicit `metric` key in every aggregation. If you ever see a long-table sum without `metric` in the group, stop.

### Warning 2: `pivot_table` silently averages by default

`pivot_table` has `aggfunc="mean"`. If you forget to pass `aggfunc`, duplicates are averaged and you get plausible numbers.

```python
wrong = dedup.pivot_table(index=["user_id", "day"], columns="metric", values="value")
print(wrong)
```

<!-- output -->
```text
metric              kcal_burned   steps
user_id day                            
1       2025-03-01        300.0  5500.0
2       2025-03-01          NaN  5000.0
        2025-03-02          NaN  6000.0
```

User 1's steps on 03-01 show `5500.0`, the mean of 3000 and 8000. It is neither the latest value (8000) nor the sum (11000). Nothing warned you. Note also that the average ignores missing values, so a half-missing cell shows the other half. Fix: always pass `aggfunc` explicitly, and check the number of duplicates first:

```python
dupes = dedup.duplicated(["user_id", "day", "metric"], keep=False).sum()
print("rows sharing a key:", dupes)
```

<!-- output -->
```text
rows sharing a key: 2
```

### Warning 3: dates as strings sort wrongly

```python
log = pd.DataFrame(
    {
        "day": ["10/03/2025", "09/04/2025", "02/03/2025"],
        "steps": [100, 200, 300],
    }
)
print(log.sort_values("day"))
```

<!-- output -->
```text
          day  steps
2  02/03/2025    300
1  09/04/2025    200
0  10/03/2025    100
```

String order puts `02/03/2025` first, then `09/04/2025`, then `10/03/2025`. In calendar order (day/month/year) it should be 2 March, 10 March, 9 April. The middle row is wrong. Fix: parse, then sort.

```python
log["day"] = pd.to_datetime(log["day"], format="%d/%m/%Y")
print(log.sort_values("day"))
```

<!-- output -->
```text
         day  steps
2 2025-03-02    300
0 2025-03-10    100
1 2025-04-09    200
```

ISO strings (`2025-03-09`) happen to sort correctly as text, which hides the habit until a different format arrives. Parse anyway.

### Warning 4: filling missing cells with zero blindly

```python
filled = wide_latest.fillna(0)
print(filled)
```

<!-- output -->
```text
metric              kcal_burned   steps
user_id day                            
1       2025-03-01        300.0  8000.0
2       2025-03-01          0.0  5000.0
        2025-03-02          0.0  6000.0
```

User 2 now "burned 0 kcal" on both days. On 03-01 the tracker reported a missing value, and on 03-02 there was no row at all; after `fillna(0)` the two cases look identical. Filling with zero makes absent data look like a real zero and pulls averages down. Fill only after you decided the missing means zero, and never in a shared helper.

## Level 2 self-check

- Can you say why `pivot` raises, and list the three rules for resolving duplicates?
- Can you explain why `pivot_table` without `aggfunc` is dangerous?
- Can you tell when `sum()` should be `sum(min_count=1)`?
- Do you know what `errors="coerce"` does and why you should count what it coerced?
- Can you say why `int64` turned into `float64` and how `Int64` avoids it?

---

# Level 3: Senior / Lead

Goal: work with MultiIndex data, reshape column names that carry information, make time gaps visible, deal with time zones, test the reshape, and talk about trade-offs.

## 3.1 A messy table to work with

```python
rng = np.random.default_rng(0)
days = pd.date_range("2025-03-01", periods=10, freq="D")
rows = []
for uid in [1, 2, 3]:
    for d in days:
        rows.append({"user_id": uid, "day": d, "steps": int(rng.integers(2000, 14000)), "active_minutes": int(rng.integers(5, 90))})
activity = pd.DataFrame(rows)
# plant gaps: user 2 has no data on 03-04 and 03-05 (tracker off), user 3 on 03-10
activity = activity[~((activity.user_id == 2) & activity.day.isin(pd.to_datetime(["2025-03-04", "2025-03-05"])))]
activity = activity[~((activity.user_id == 3) & (activity.day == "2025-03-10"))]
activity = activity.reset_index(drop=True)
print(activity.head(6))
print(len(activity), "rows; expected 30 if complete")
```

<!-- output -->
```text
   user_id        day  steps  active_minutes
0        1 2025-03-01  12207              59
1        1 2025-03-02   8133              27
2        1 2025-03-03   5693               8
3        1 2025-03-04   2902               6
4        1 2025-03-05   4103              74
5        1 2025-03-06   9792              82
27 rows; expected 30 if complete
```

Thirty user-days would be complete; we have three fewer. Those missing rows are the main subject of this level.

## 3.2 MultiIndex, `stack` and `unstack`

`set_index` moves columns into the row index. With two key columns you get a MultiIndex.

```python
indexed = activity.set_index(["user_id", "day"])
print(indexed.head(4))
print(indexed.index.names)
```

<!-- output -->
```text
                    steps  active_minutes
user_id day                              
1       2025-03-01  12207              59
        2025-03-02   8133              27
        2025-03-03   5693               8
        2025-03-04   2902               6
['user_id', 'day']
```

`unstack` moves an index level into the columns. Here it creates one column per day, per metric: a wide table of users by day.

```python
steps_by_day = indexed["steps"].unstack("day")
print(steps_by_day.iloc[:, :5])
print(steps_by_day.shape)
```

<!-- output -->
```text
day      2025-03-01  2025-03-02  2025-03-03  2025-03-04  2025-03-05
user_id                                                            
1           12207.0      8133.0      5693.0      2902.0      4103.0
2            5328.0     10050.0      6729.0         NaN         NaN
3            6838.0      2064.0      2099.0      8307.0      5087.0
(3, 10)
```

The shape is 3 users by 10 days. The cells for the planted gaps are `NaN`. Two points: `unstack` on a Series gives one level of columns; on a DataFrame it gives a column MultiIndex (metric, day).

`stack` is the inverse: it pushes columns into the index.

```python
back_to_long = steps_by_day.stack()
print(back_to_long.head(5))
print(len(back_to_long))
```

<!-- output -->
```text
user_id  day       
1        2025-03-01    12207.0
         2025-03-02     8133.0
         2025-03-03     5693.0
         2025-03-04     2902.0
         2025-03-05     4103.0
dtype: float64
30
```

In pandas 3 `stack` keeps missing cells (the new `future_stack` behaviour is the default), so the result has 3 x 10 = 30 entries, including the 3 `NaN` cells that were not in the original data. Older pandas versions dropped them by default. This is a classic round-trip surprise: after `unstack().stack()` the data has more rows than before. If you want the original shape, call `.dropna()`.

```python
print(len(back_to_long.dropna()))
```

<!-- output -->
```text
27
```

27 again, matching the source.

## 3.3 `wide_to_long` for stubbed column names

Sometimes the column names carry data: `steps_w1`, `steps_w2`, `kcal_w1`, `kcal_w2` mean "steps in week 1", and so on. Here the id is a user and the week is *inside* the column name. `melt` would give names like `steps_w1` that you would have to split. `wide_to_long` does it in one call.

```python
weekly_wide = pd.DataFrame(
    {
        "user_id": [1, 2],
        "steps_w1": [50000, 42000],
        "steps_w2": [61000, 39000],
        "kcal_w1": [2100, 1800],
        "kcal_w2": [2500, 1700],
    }
)
weekly_long = pd.wide_to_long(
    weekly_wide,
    stubnames=["steps", "kcal"],
    i="user_id",
    j="week",
    sep="_",
    suffix=r"w\d+",
)
print(weekly_long)
print(weekly_long.shape)
```

<!-- output -->
```text
              steps  kcal
user_id week             
1       w1    50000  2100
2       w1    42000  1800
1       w2    61000  2500
2       w2    39000  1700
(4, 2)
```

`stubnames` are the prefixes. `i` identifies the row. `j` names the new column that holds the suffix (`w1`, `w2`). `sep` is the separator between the stub and the suffix. `suffix` is a regular expression for what the suffix looks like; the default is only digits, so for `w1` we must pass `r"w\d+"`. Here the output has one row per (user, week) with two value columns. Contrast with `melt`: `wide_to_long` keeps `steps` and `kcal` as separate columns because they are different stubs, whereas `melt` would stack them into one `value` column.

If your suffix regex does not match, the result silently has fewer rows or empty frames. Check the shape: 2 users x 2 weeks = 4.

## 3.4 Filling missing days: `reindex` and `asfreq`

The table has missing days. Whether to fill them is a **product decision**, not a technical one:

- If the metric is "average steps on days the tracker was on", leave the gaps: filling zeros would drag the average down.
- If the metric is "how many days in the week did the user reach 8,000 steps", a missing day is a day without reaching it: count it as not reached, so fill.
- If the question is "which users went silent", the gap itself is the signal and you want it visible.

Say this aloud in the interview. For one user, `asfreq("D")` builds a complete daily index:

```python
u2 = activity[activity.user_id == 2].set_index("day")["steps"]
print(len(u2))
u2_full = u2.asfreq("D")
print(len(u2_full))
print(u2_full[u2_full.isna()])
```

<!-- output -->
```text
8
10
day
2025-03-04   NaN
2025-03-05   NaN
Freq: D, Name: steps, dtype: float64
```

Eight rows became ten, and the two new rows (03-04 and 03-05) are `NaN`. `asfreq` requires a unique, sorted `DatetimeIndex`.

For many users at once, `reindex` against the full product of users and days:

```python
full_index = pd.MultiIndex.from_product([[1, 2, 3], days], names=["user_id", "day"])
complete = activity.set_index(["user_id", "day"]).reindex(full_index)
print(complete.shape)
print(complete["steps"].isna().sum(), "missing user-days")
print(complete[complete["steps"].isna()])
```

<!-- output -->
```text
(30, 2)
3 missing user-days
                    steps  active_minutes
user_id day                              
2       2025-03-04    NaN             NaN
        2025-03-05    NaN             NaN
3       2025-03-10    NaN             NaN
```

This is the table you want when you must know who is *absent*. Note that `active_minutes` became float (missing values appeared), while `steps` did too. Convert with `astype("Int64")` if you want integers back.

```python
complete = complete.astype("Int64")
print(complete.dtypes)
```

<!-- output -->
```text
steps             Int64
active_minutes    Int64
dtype: object
```

Filling with a value is explicit:

```python
as_zero = complete["steps"].fillna(0)
print(as_zero.sum(), complete["steps"].sum())
```

<!-- output -->
```text
194471 194471
```

The totals are equal, since adding zeros changes no sum. But the mean changes:

```python
print(round(complete["steps"].mean(), 1), round(as_zero.mean(), 1))
```

<!-- output -->
```text
7202.6 6482.4
```

Same data, a different story. Ask the product owner which one they mean.

## 3.5 `resample` for weekly rollups

`resample` groups a time-indexed table into regular buckets. For `"W"` the default week ends on Sunday, and the bucket is labelled by that Sunday.

```python
u1 = activity[activity.user_id == 1].set_index("day")
weekly = u1["steps"].resample("W").sum()
print(weekly)
```

<!-- output -->
```text
day
2025-03-02    20340
2025-03-09    53768
2025-03-16     8719
Freq: W-SUN, Name: steps, dtype: int64
```

1 March 2025 is a Saturday, so the first bucket (week ending Sunday 2 March) has only two days (1 and 2 March). The data stops on 10 March, so the last bucket (week ending 16 March) has one day. Partial weeks are normal at the edges and must be flagged, or you compare a 2-day week with a 7-day week.

Count days in each bucket next to the sum:

```python
weekly_info = u1["steps"].resample("W").agg(["sum", "count"])
print(weekly_info)
```

<!-- output -->
```text
              sum  count
day                     
2025-03-02  20340      2
2025-03-09  53768      7
2025-03-16   8719      1
```

For user 2, who has two missing days, the middle week has `count` 5, not 7, so the weekly sum is not comparable with user 1's:

```python
u2_daily = activity[activity.user_id == 2].set_index("day")["steps"]
print(u2_daily.resample("W").agg(["sum", "count"]))
```

<!-- output -->
```text
              sum  count
day                     
2025-03-02  15378      2
2025-03-09  27187      5
2025-03-16   7772      1
```

`resample().sum()` also has the same default as `groupby().sum()`: a bucket with no data at all gives 0, which may be false. Here is a tracker that was off for two whole weeks:

```python
off = pd.Series([100, 200], index=pd.to_datetime(["2025-03-01", "2025-03-17"]))
print(off.resample("W").sum())
print(off.resample("W").sum(min_count=1))
```

<!-- output -->
```text
2025-03-02    100
2025-03-09      0
2025-03-16      0
2025-03-23    200
Freq: W-SUN, dtype: int64
2025-03-02    100.0
2025-03-09      NaN
2025-03-16      NaN
2025-03-23    200.0
Freq: W-SUN, dtype: float64
```

The default shows weeks of exactly 0 steps in the middle. With `min_count=1` those weeks are `NaN`: unknown.

## 3.6 Time zones: naive versus aware

Timestamps from the server are in UTC. A user in Madrid has a different midnight. If you cut days in UTC you assign evening walks to the wrong date.

```python
ev = pd.DataFrame(
    {
        "user_id": [1, 1, 1],
        "ts_utc": pd.to_datetime(["2025-03-01 22:30", "2025-03-01 23:30", "2025-03-02 08:00"]),
        "steps": [1000, 2000, 500],
    }
)
print(ev["ts_utc"].dt.tz)
```

<!-- output -->
```text
None
```

`None` means naive: pandas has no idea of the zone. Tell it the truth with `tz_localize` (attach a zone to naive stamps), then convert with `tz_convert` (re-express the same moment in another zone):

```python
ev["ts_utc"] = ev["ts_utc"].dt.tz_localize("UTC")
ev["ts_madrid"] = ev["ts_utc"].dt.tz_convert("Europe/Madrid")
ev["day_utc"] = ev["ts_utc"].dt.normalize().dt.tz_localize(None)
ev["day_madrid"] = ev["ts_madrid"].dt.normalize().dt.tz_localize(None)
print(ev[["ts_utc", "ts_madrid", "day_utc", "day_madrid"]])
```

<!-- output -->
```text
                     ts_utc                 ts_madrid    day_utc day_madrid
0 2025-03-01 22:30:00+00:00 2025-03-01 23:30:00+01:00 2025-03-01 2025-03-01
1 2025-03-01 23:30:00+00:00 2025-03-02 00:30:00+01:00 2025-03-01 2025-03-02
2 2025-03-02 08:00:00+00:00 2025-03-02 09:00:00+01:00 2025-03-02 2025-03-02
```

In March (before daylight saving begins on 30 March) Madrid is UTC+1. The 23:30 UTC event happens at 00:30 on 2 March in Madrid. Cut by UTC day, it belongs to 1 March; cut by local day, to 2 March.

```python
print(ev.groupby("day_utc")["steps"].sum())
print(ev.groupby("day_madrid")["steps"].sum())
```

<!-- output -->
```text
day_utc
2025-03-01    3000
2025-03-02     500
Name: steps, dtype: int64
day_madrid
2025-03-01    1000
2025-03-02    2500
Name: steps, dtype: int64
```

Same events, different daily totals (3000 and 500 in UTC, 1000 and 2500 in Madrid). Mixing naive and aware stamps is an error:

```python
# raises
ev["ts_utc"] - pd.Timestamp("2025-03-01 22:00")
```

<!-- output -->
```text
TypeError: Cannot subtract tz-naive and tz-aware datetime-like objects
```

That error is helpful. The fix is to make both sides aware. A day is not always 24 hours either. On 30 March 2025 clocks in Madrid jump forward, so the local day has 23 hours:

```python
dst_day = pd.date_range("2025-03-30", "2025-03-31", freq="h", tz="Europe/Madrid", inclusive="left")
print(len(dst_day))
```

<!-- output -->
```text
23
```

Daily `resample` on an aware index respects this; a hand-written "24 hours after" would not:

```python
hourly = pd.Series(1, index=pd.date_range("2025-03-29", "2025-03-31", freq="h", tz="Europe/Madrid", inclusive="left"))
print(hourly.resample("D").sum())
```

<!-- output -->
```text
2025-03-29 00:00:00+01:00    24
2025-03-30 00:00:00+01:00    23
Freq: D, dtype: int64
```

## 3.7 Round-trip tests with `assert_frame_equal`

Reshaping is where data goes missing quietly. The strongest test is a round trip: wide to long to wide, then compare with the original.

```python
from pandas.testing import assert_frame_equal

orig = wide.copy()
rt = (
    orig.melt(id_vars=["user_id", "day"], var_name="metric", value_name="value")
    .pivot(index=["user_id", "day"], columns="metric", values="value")
    .reset_index()
    .rename_axis(columns=None)
)
print(rt.columns.tolist())
```

<!-- output -->
```text
['user_id', 'day', 'active_minutes', 'kcal_burned', 'steps']
```

The columns came back in alphabetical order. A naive comparison fails, and the message tells you what the failure means:

```python
# raises
assert_frame_equal(rt, orig)
```

<!-- output -->
```text
AssertionError: DataFrame.columns are different

DataFrame.columns values are different (40.0 %)
[left]:  Index(['user_id', 'day', 'active_minutes', 'kcal_burned', 'steps'], dtype='str')
[right]: Index(['user_id', 'day', 'steps', 'kcal_burned', 'active_minutes'], dtype='str')
At positional index 2, first diff: active_minutes != steps
```

"columns are different" means: same data, different layout. Reorder the columns, then compare again:

```python
rt = rt[orig.columns]
assert_frame_equal(rt, orig)
print("round trip ok")
```

<!-- output -->
```text
round trip ok
```

Other failure kinds have different meanings:

- **"Attribute dtype are different"**: values equal but types differ (int vs float). Often fine after a missing value was introduced; use `check_dtype=False` consciously.
- **"values are different"**: data really changed. Look at the percent and the first differing positions in the message.
- **"index are different"**: rows are in a different order or the index was lost. `reset_index(drop=True)` or `sort_values` first.

A mini example of the dtype case:

```python
# raises
as_float = orig.astype({"steps": "float64"})
assert_frame_equal(as_float, orig)
```

<!-- output -->
```text
AssertionError: Attributes of DataFrame.iloc[:, 2] (column name="steps") are different

Attribute "dtype" are different
[left]:  float64
[right]: int64
```

```python
assert_frame_equal(as_float, orig, check_dtype=False)
print("equal once dtype is ignored")
```

<!-- output -->
```text
equal once dtype is ignored
```

Use `check_dtype=False` when you understand why dtypes differ, never as a blanket way to make a red test green. Also useful: `check_like=True` ignores row and column order.

For the lossy direction (`unstack` then `stack`) the right test is "same non-missing entries": compare `.dropna()` versions.

## 3.8 When long is the right storage format

- New metrics appear often (add a heart-rate metric tomorrow): long needs no schema change; wide needs a new column and a backfill.
- Metrics are sparse (most users do not have a heart-rate monitor): wide fills the table with `NaN`, long stores only what exists.
- Each measurement has its own timestamp and source: that is natural in long.

Wide is right when you serve a model or a report, where every user-day needs the same columns. A common design: store long (append-only, flexible), derive wide (a view or a feature table) for use.

Long costs more bytes per fact because the ids repeat. Using the `category` dtype for repeated strings such as `metric` shrinks it a lot.

## 3.9 Performance: pivoting a big table

```python
n = 600_000
big = pd.DataFrame(
    {
        "user_id": np.repeat(np.arange(200_000), 3),
        "metric": np.tile(["steps", "kcal_burned", "active_minutes"], 200_000),
        "value": rng.random(n),
    }
)
big_wide = big.pivot(index="user_id", columns="metric", values="value")
print(big_wide.shape)
print(len(big) == big_wide.size)
```

<!-- output -->
```text
(200000, 3)
True
```

`pivot` is fast because it only rearranges. `pivot_table` has to group and aggregate, so it is slower; use `pivot` when you know keys are unique (and let it fail loudly if not). Memory is the other cost: converting a repeated string column to `category` stores small integer codes.

```python
as_str = big["metric"].memory_usage(deep=True)
as_cat = big["metric"].astype("category").memory_usage(deep=True)
print(as_str > 3 * as_cat)
```

<!-- output -->
```text
True
```

Two habits: pivot only the columns you need (select before reshaping), and prefer built-in vectorised reshapes over loops that build rows one at a time.

## 3.10 Warnings

### Warning 1: `unstack().stack()` does not give you the original rows back

```python
sparse = pd.Series(
    [1.0, 2.0, 3.0],
    index=pd.MultiIndex.from_tuples([(1, "a"), (1, "b"), (2, "a")], names=["user", "metric"]),
)
round_trip = sparse.unstack().stack()
print(len(sparse), len(round_trip))
print(round_trip)
```

<!-- output -->
```text
3 4
user  metric
1     a         1.0
      b         2.0
2     a         3.0
      b         NaN
dtype: float64
```

The input had 3 rows; the output has 4, including `(2, "b")` with `NaN`. A row count check would pass or fail depending on pandas version, which is exactly why you test with `.dropna()` on purpose:

```python
print(len(round_trip.dropna()) == len(sparse))
```

<!-- output -->
```text
True
```

### Warning 2: reindexing against an index with duplicates

```python
# raises
dup = pd.Series([1, 2, 3], index=pd.to_datetime(["2025-03-01", "2025-03-01", "2025-03-02"]))
dup.asfreq("D")
```

<!-- output -->
```text
ValueError: cannot reindex on an axis with duplicate labels
```

`asfreq` and `reindex` need a unique index; duplicate days must be resolved first with one of the Level 2 rules. Do not silence this with `.drop_duplicates()` on values; resolve by key.

### Warning 3: a weekly resample hides partial weeks

```python
partial = u1["steps"].resample("W").sum()
print(partial.iloc[-1], partial.iloc[0])
```

<!-- output -->
```text
8719 20340
```

The last bucket is 1 day of data and the first is 2. A chart of weekly steps would show a cliff that is a calendar artefact. Show `count` next to every resampled sum, and drop or flag buckets with fewer than 7 days.

### Warning 4: grouping by a day cut in the wrong zone

Shown in 3.6: totals of 3000/500 vs 1000/2500 on the same events. State the zone in the first minute of any day-level question.

## Level 3 self-check

- Can you explain what `unstack` does and why `stack` after it can add rows?
- Can you read `steps_w1` style names and use `wide_to_long` with the right `suffix`?
- Can you say, for one metric, whether a missing day should be filled, left or flagged, and why it is a product decision?
- Can you explain why a UTC day differs from a Madrid day, and which `tz_` method does what?
- Can you read an `assert_frame_equal` error and say what failed?

---

# Say it out loud (60-90 seconds)

"First I want to know the grain: is one row a user on a day, or a single measurement? If it is a log, I expect duplicates, so before I pivot I want to know the rule: keep the latest for running counters like steps, sum for independent increments, drop exact copies from retries. I will not use pivot_table with its default mean. I parse the dates with an explicit format and tell you how many failed, and I confirm the time zone, because a day in UTC is not a day in Madrid. For weekly totals I use sum with min_count=1 so a week with no data is missing, not zero, and I show the count of days beside every weekly number so partial weeks are visible. After reshaping I run a round-trip check: melt and pivot back and compare, and check the row identity n_long equals n_wide times the number of value columns."

---

# Practice ladder

Each exercise defines its own data, so any solution can be run alone.

## Easy 1: melt and check the size identity

Melt `ex1` into columns `user_id`, `metric`, `value`, and assert the row count.

<details>
<summary>Solution</summary>

```python
ex1 = pd.DataFrame({"user_id": [1, 2], "steps": [100, 200], "kcal": [10, 20], "mins": [5, 6]})
ex1_long = ex1.melt(id_vars="user_id", var_name="metric", value_name="value")
print(ex1_long)
assert len(ex1_long) == len(ex1) * 3
```

<!-- output -->
```text
   user_id metric  value
0        1  steps    100
1        2  steps    200
2        1   kcal     10
3        2   kcal     20
4        1   mins      5
5        2   mins      6
```

Two rows and three value columns give six rows.

</details>

## Easy 2: pivot back and compare

Pivot `ex1_long` back to the wide shape and prove it equals `ex1`.

<details>
<summary>Solution</summary>

```python
ex2_back = (
    ex1_long.pivot(index="user_id", columns="metric", values="value")
    .reset_index()
    .rename_axis(columns=None)
)
ex2_back = ex2_back[ex1.columns]
assert_frame_equal(ex2_back, ex1)
print("equal")
```

<!-- output -->
```text
equal
```

Columns came back alphabetical, so we reorder before the comparison.

</details>

## Medium 1: resolve duplicates three ways

For the log `ex3`, produce a wide table with the latest value, then with the sum, and compare user 1.

<details>
<summary>Solution</summary>

```python
ex3 = pd.DataFrame(
    {
        "user_id": [1, 1, 2],
        "metric": ["steps", "steps", "steps"],
        "value": [100.0, 250.0, 70.0],
        "received_at": ["09:00", "18:00", "10:00"],
    }
)
latest3 = (
    ex3.sort_values("received_at")
    .drop_duplicates(["user_id", "metric"], keep="last")
    .pivot(index="user_id", columns="metric", values="value")
)
sum3 = ex3.pivot_table(index="user_id", columns="metric", values="value", aggfunc="sum")
print(latest3)
print(sum3)
assert latest3.loc[1, "steps"] == 250.0
assert sum3.loc[1, "steps"] == 350.0
```

<!-- output -->
```text
metric   steps
user_id       
1        250.0
2         70.0
metric   steps
user_id       
1        350.0
2         70.0
```

Same input, different business meaning: 250 (latest) versus 350 (sum).

</details>

## Medium 2: weekly total that keeps "no data" missing

Compute the weekly total per user for `ex4`. User 2 has no data and must show `NaN`, not 0.

<details>
<summary>Solution</summary>

```python
ex4 = pd.DataFrame(
    {
        "user_id": [1, 1, 2, 2],
        "week": ["w1", "w1", "w1", "w1"],
        "steps": [1000.0, 2000.0, np.nan, np.nan],
    }
)
ex4_total = ex4.groupby(["user_id", "week"])["steps"].sum(min_count=1)
print(ex4_total)
assert ex4_total.loc[(1, "w1")] == 3000
assert np.isnan(ex4_total.loc[(2, "w1")])
```

<!-- output -->
```text
user_id  week
1        w1      3000.0
2        w1         NaN
Name: steps, dtype: float64
```

</details>

## Senior 1: find who is absent

From `ex5`, list the (user, day) pairs with no row between 1 and 4 March for users 1 and 2.

<details>
<summary>Solution</summary>

```python
ex5 = pd.DataFrame(
    {
        "user_id": [1, 1, 1, 2, 2],
        "day": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-04", "2025-03-01", "2025-03-03"]),
        "steps": [1, 2, 4, 5, 7],
    }
)
full5 = pd.MultiIndex.from_product(
    [[1, 2], pd.date_range("2025-03-01", "2025-03-04")], names=["user_id", "day"]
)
present = ex5.set_index(["user_id", "day"])
missing5 = full5.difference(present.index)
print(list(missing5))
assert len(missing5) == 8 - len(ex5)
```

<!-- output -->
```text
[(1, Timestamp('2025-03-03 00:00:00')), (2, Timestamp('2025-03-02 00:00:00')), (2, Timestamp('2025-03-04 00:00:00'))]
```

Eight possible user-days, five present, so three are absent: user 1 on 03-03, user 2 on 03-02 and 03-04.

</details>

## Senior 2: day totals in the user's time zone

Assign each event to a Madrid calendar day and total the steps. Assert the total is unchanged.

<details>
<summary>Solution</summary>

```python
ex6 = pd.DataFrame(
    {
        "ts": pd.to_datetime(["2025-03-01 23:10", "2025-03-02 00:20", "2025-03-02 12:00"]),
        "steps": [10, 20, 30],
    }
)
ex6["local_day"] = ex6["ts"].dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.normalize().dt.tz_localize(None)
by_day6 = ex6.groupby("local_day")["steps"].sum()
print(by_day6)
assert by_day6.sum() == ex6["steps"].sum()
```

<!-- output -->
```text
local_day
2025-03-02    60
Name: steps, dtype: int64
```

All three events fall on 2 March in Madrid (UTC+1 in early March). In UTC the first would have been on 1 March, so a UTC cut would give 10 steps on 1 March and 50 on 2 March.

</details>

## Explain it to an interviewer

"Why does `pivot` raise on duplicates, and how do you decide what to do about them?" A good answer names the key, says pandas will not guess, then gives the three rules and the question that picks one (is the value a running counter, an increment or a retry copy?). It ends with how you check it: count duplicates, apply the rule, run the round trip.

---

# Cheat sheet

- Wide: one row per entity, a column per metric. Long: one row per measurement.
- `melt(id_vars, value_vars, var_name, value_name)`: wide to long. `n_long = n_wide x k`.
- `pivot(index, columns, values)`: long to wide; raises on duplicate keys.
- `pivot_table(..., aggfunc=...)`: always pass `aggfunc`; the default is the mean.
- Duplicates: drop exact copies, then keep latest or sum, by meaning.
- `sum(min_count=1)`: all-missing groups stay `NaN`.
- `pd.to_datetime(s, format=..., errors="coerce")`, then count the `NaT`.
- `int64` + `NaN` becomes `float64`; use `Int64` for nullable integers.
- `rename_axis(columns=None)` removes the pivot's leftover columns name.
- `set_index`, `unstack`, `stack`: MultiIndex reshapes; `stack` can bring back missing cells.
- `wide_to_long(df, stubnames, i, j, sep, suffix)` for names like `steps_w1`.
- `asfreq("D")` or `reindex(product)` to see missing days; filling is a product decision.
- `resample("W").agg(["sum", "count"])`: always see the count.
- `tz_localize` attaches a zone, `tz_convert` changes it; state the zone for day cuts.
- Test: `assert_frame_equal(a, b)`; `check_dtype=False` only when you know why.
