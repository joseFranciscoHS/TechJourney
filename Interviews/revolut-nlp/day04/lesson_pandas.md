# Lesson: per-listener feature tables, point-in-time correctness and rule-based labeling

This lesson is self-contained. You do not need any other file to follow it. Every table is defined in the lesson itself, and every output shown was produced by running the code with pandas 3.0 and numpy 2.

**Who it is for:** you, preparing for a data-science live-coding interview where the task is "turn these raw event tables into one row per entity that a model (or a rule) can use". It starts from "what is a feature table" and ends with how a senior person keeps such a table correct in time, testable, and documented.

**Example world:** a music-streaming service. A `listener` is a person with an account. A `play` is one time that person listened to a track. We want one row per listener with numbers such as "how many plays in the last window" and "what share of plays are in their favourite genre", and then a rule-based label such as "heavy", "casual" or "dormant".

## Why this gets asked

Feature engineering from event logs is the most common "real" pandas task for a data scientist. The interviewer hands you an events table and a users table and says "build features for a churn model" or "label each user". They are watching for:

1. You say the **grain** of the output first (one row per listener), and you make sure listeners with no plays still appear.
2. You know what a missing value **means** (no plays at all is a count of 0, but an average over nothing is unknown, not 0).
3. You respect **time**: a feature must only use information available at the moment you would have used it (`as_of`).
4. You add requirements (dedupe, unit fix, a new feature) one small function at a time, instead of rewriting a 40-line chain.
5. You check your work on a tiny frame you can verify by hand.

A strong answer sounds like: "Output is one row per listener, so I start from `listeners` and left join the aggregated plays. Counts become 0 for listeners with no plays, but means stay NaN because there is nothing to average. I only count plays up to `as_of`, otherwise the feature leaks the future. Let me build it as small functions and test each on three rows."

## Glossary (read once, refer back)

- **Feature:** a number (or category) computed per entity that a model or rule uses as input, for example `n_plays`.
- **Entity / grain:** the thing one row describes. Here: one row per `listener_id`.
- **Feature table:** a table with one row per entity and one column per feature.
- **as_of:** the "now" for the feature computation. Only events at or before `as_of` may be used. Fixed in this lesson at `2025-06-30` so the outputs never change.
- **Point-in-time correctness:** the feature value you compute for a past moment equals what you would have known at that moment. Computing it with later data is **leakage**.
- **Label:** the thing we want to predict or assign (a segment name, or "churned next month").
- **Leakage:** using information in a feature or label that would not exist at prediction time.
- **Train/serve skew:** the feature is computed one way in training (a notebook over history) and another way in production (a service). The model sees different numbers than it was trained on.
- **Named aggregation:** `agg(new_name=("column", "function"))`. Gives readable output column names.
- **Zero-fill:** replacing missing values with 0 after a join. Right for counts and sums, wrong for means and ratios.
- **Tie:** two groups with the same top value (two genres with 3 plays each). "Top" is then ambiguous until you define a tie-break.
- **`pipe`:** a DataFrame method: `df.pipe(f, x=1)` is the same as `f(df, x=1)`, but lets you chain functions.
- **Feature contract:** a short written definition of each feature: name, meaning, window, what null means, type.
- **Bucketing / binning:** turning a number into ordered groups ("0-5 min", "5-30 min").
- **Rule-based labeling:** assigning a label with explicit if/else rules rather than a trained model.

---

# Level 1: Foundations

Goal: understand what a feature table is, build one with `groupby`, and compute a time-based feature from a fixed `as_of`.

## 1.1 Two small tables

```python
import numpy as np
import pandas as pd

as_of = pd.Timestamp("2025-06-30")

listeners = pd.DataFrame(
    {
        "listener_id": [1, 2, 3, 4, 5],
        "country": ["ES", "ES", "PT", "PT", "PL"],
        "signed_up_at": pd.to_datetime(
            ["2025-01-10", "2025-03-05", "2025-05-20", "2025-06-01", "2025-06-25"]
        ),
    }
)

plays = pd.DataFrame(
    {
        "play_id": ["a1", "a2", "a3", "a4", "a5", "a6", "a7"],
        "listener_id": [1, 1, 1, 2, 2, 3, 3],
        "genre": ["rock", "rock", "jazz", "pop", "pop", "jazz", "rock"],
        "seconds_played": [200, 180, 240, 100, 120, 300, 60],
        "played_at": pd.to_datetime(
            ["2025-06-01", "2025-06-03", "2025-06-10", "2025-06-02", "2025-06-05", "2025-06-22", "2025-06-25"]
        ),
    }
)

print(listeners)
print(plays)
print(listeners.shape, plays.shape)
print(plays.dtypes)
```

<!-- output -->
```text
   listener_id country signed_up_at
0            1      ES   2025-01-10
1            2      ES   2025-03-05
2            3      PT   2025-05-20
3            4      PT   2025-06-01
4            5      PL   2025-06-25
  play_id  listener_id genre  seconds_played  played_at
0      a1            1  rock             200 2025-06-01
1      a2            1  rock             180 2025-06-03
2      a3            1  jazz             240 2025-06-10
3      a4            2   pop             100 2025-06-02
4      a5            2   pop             120 2025-06-05
5      a6            3  jazz             300 2025-06-22
6      a7            3  rock              60 2025-06-25
(5, 3) (7, 5)
play_id                      str
listener_id                int64
genre                        str
seconds_played             int64
played_at         datetime64[us]
dtype: object
```

**Grain, said out loud:**

- `listeners`: one row is one listener. Key: `listener_id`.
- `plays`: one row is one play. Key: `play_id`. `listener_id` is a foreign key to `listeners`.
- The feature table we want: one row per **listener**.

Notice that listeners 4 and 5 have no plays yet. They must still be in the output, because the question is "a feature row for every listener".

## 1.2 Per-listener count, sum and mean

`groupby("listener_id")` splits `plays` into one bundle per listener. Then we summarise each bundle.

```python
by_listener = plays.groupby("listener_id")
print(by_listener.size())
print(by_listener["seconds_played"].sum())
print(by_listener["seconds_played"].mean())
```

<!-- output -->
```text
listener_id
1    3
2    2
3    2
dtype: int64
listener_id
1    620
2    220
3    360
Name: seconds_played, dtype: int64
listener_id
1    206.666667
2    110.000000
3    180.000000
Name: seconds_played, dtype: float64
```

Each result has one row per listener **that appears in plays**: 1, 2 and 3. Listeners 4 and 5 are missing. That is exactly the "inner join" style problem from any group-by: groups only exist if at least one row exists.

Put the three numbers in one table with named aggregation:

```python
play_feats = plays.groupby("listener_id").agg(
    n_plays=("play_id", "count"),
    total_seconds=("seconds_played", "sum"),
    mean_seconds=("seconds_played", "mean"),
)
print(play_feats)
```

<!-- output -->
```text
             n_plays  total_seconds  mean_seconds
listener_id                                      
1                  3            620    206.666667
2                  2            220    110.000000
3                  2            360    180.000000
```

Hand check for listener 1: plays of 200, 180 and 240 seconds. Count 3, sum 620, mean 620 / 3 = 206.67. The output should agree. If you cannot verify one row by hand, you do not yet know your table is right.

## 1.3 Join back so every listener is present

The left table decides which rows survive. Start from `listeners`:

```python
features = listeners.merge(play_feats, on="listener_id", how="left")
print(features)
print(len(listeners), len(features))
```

<!-- output -->
```text
   listener_id country signed_up_at  n_plays  total_seconds  mean_seconds
0            1      ES   2025-01-10      3.0          620.0    206.666667
1            2      ES   2025-03-05      2.0          220.0    110.000000
2            3      PT   2025-05-20      2.0          360.0    180.000000
3            4      PT   2025-06-01      NaN            NaN           NaN
4            5      PL   2025-06-25      NaN            NaN           NaN
5 5
```

The row count equals `len(listeners)`: a left join from a table that is unique on the key, to an aggregated table that is also unique on the key, cannot change the number of rows. Always check this one number after a join.

Listeners 4 and 5 now show `NaN` in all three feature columns. Is that what we want? It depends on the column, and Level 2 returns to this. For now just notice that `NaN` here means "no plays", which is information.

## 1.4 `days_since_signup` from a fixed `as_of`

Subtracting two timestamps gives a `Timedelta`. The `.dt.days` accessor turns a column of timedeltas into whole days.

```python
features["days_since_signup"] = (as_of - features["signed_up_at"]).dt.days
print(features[["listener_id", "signed_up_at", "days_since_signup"]])
```

<!-- output -->
```text
   listener_id signed_up_at  days_since_signup
0            1   2025-01-10                171
1            2   2025-03-05                117
2            3   2025-05-20                 41
3            4   2025-06-01                 29
4            5   2025-06-25                  5
```

Check one by hand: 2025-06-01 to 2025-06-30 is 29 days (June has 30 days, so the 1st to the 30th is 29 days later). Listener 4 should show 29.

**Never use `now()` or `today()` inside a feature function.** You cannot reproduce the output tomorrow and you cannot use it for training on a past date. Always pass `as_of` in.

## Level 1 self-check

- Can you say, without looking, what one row means in `plays` and in the feature table?
- Can you explain why listeners 4 and 5 vanish from `groupby` but come back after the left join?
- Can you hand-verify count, sum and mean for one listener?
- Can you explain why `as_of` is a parameter and not `pd.Timestamp.now()`?

---

# Level 2: Working practitioner

Goal: handle messy event data, build richer features (distinct counts, top-genre share), fill missing values correctly, respect `as_of`, add requirements one at a time, and assign rule-based labels.

## 2.1 A messier world

Real logs have problems. This version of the tables has: a duplicated row, a null genre, a null duration, a play for a listener who does not exist, plays after `as_of`, a listener who signs up after `as_of`, and a second source (`web`) that reports durations in **milliseconds** instead of seconds.

```python
listeners2 = pd.DataFrame(
    {
        "listener_id": [1, 2, 3, 4, 5, 6],
        "country": ["ES", "ES", "PT", "PT", "PL", "DE"],
        "signed_up_at": pd.to_datetime(
            ["2025-01-10", "2025-03-05", "2025-05-20", "2025-06-01", "2025-06-25", "2025-07-02"]
        ),
    }
)

plays2 = pd.DataFrame(
    {
        "play_id": ["b01", "b02", "b03", "b03", "b04", "b05", "b06", "b07", "b08", "b09", "b10", "b11", "b12", "b13", "b14", "b15"],
        "listener_id": [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 5, 5, 5, 6, 99],
        "genre": ["rock", "rock", "jazz", "jazz", "pop", "pop", "jazz", "jazz", "rock", None, "jazz", "rock", "pop", "pop", "rock", "rock"],
        "seconds_played": [200, 180, 240, 240, 100, 120, 150000, 300, 60, 90, np.nan, 80, 70, 100, 90, 50],
        "source": ["app", "app", "app", "app", "app", "app", "web", "app", "app", "app", "app", "app", "app", "app", "app", "app"],
        "played_at": pd.to_datetime(
            [
                "2025-06-01", "2025-06-03", "2025-06-10", "2025-06-10", "2025-06-02", "2025-06-05", "2025-06-20",
                "2025-06-22", "2025-06-25", "2025-06-26", "2025-06-27", "2025-06-28", "2025-06-29", "2025-07-03",
                "2025-07-05", "2025-06-10",
            ]
        ),
    }
)
print(plays2.shape)
print(plays2.isna().sum())
print(plays2.duplicated().sum(), plays2["play_id"].duplicated().sum())
print(plays2["listener_id"].isin(listeners2["listener_id"]).value_counts())
```

<!-- output -->
```text
(16, 6)
play_id           0
listener_id       0
genre             1
seconds_played    1
source            0
played_at         0
dtype: int64
1 1
listener_id
True     15
False     1
Name: count, dtype: int64
```

Read the profile before you touch anything. 16 rows. One null genre, one null `seconds_played`. `b03` appears twice (an exact duplicate row). One play belongs to listener 99, who is not in `listeners2`. We will decide a policy for each.

## 2.2 Named aggregation and `nunique`

`count` counts non-null values of a column, `size` counts rows, and `nunique` counts distinct non-null values. Use them on purpose:

```python
demo = plays2.drop_duplicates("play_id")
agg_demo = demo.groupby("listener_id").agg(
    rows=("play_id", "size"),
    seconds_non_null=("seconds_played", "count"),
    distinct_genres=("genre", "nunique"),
    total_seconds=("seconds_played", "sum"),
)
print(agg_demo)
```

<!-- output -->
```text
             rows  seconds_non_null  distinct_genres  total_seconds
listener_id                                                        
1               3                 3                2          620.0
2               3                 3                2       150220.0
3               4                 3                2          450.0
5               3                 3                2          250.0
6               1                 1                1           90.0
99              1                 1                1           50.0
```

Listener 3 has 4 rows but only 3 non-null durations, and 2 distinct genres even though one row has a null genre (`nunique` skips nulls). That is usually what you want, but say it out loud: "null genre is not counted as a genre."

Also look at `total_seconds` for listener 2: 150000 + 100 + 120. That 150000 is a `web` play in milliseconds, so the total is wrong by a factor of 1000 for that row. We will fix units in 2.6.

## 2.3 Top-genre share, with a tie policy

"Share of plays in the top genre" is a classic feature: it says how focused a listener is. You need two groupbys: first count per (listener, genre), then pick the best genre per listener.

Decisions to state up front:

- Plays with a null genre are excluded from this feature (both from the numerator and the denominator). Their count is reported separately.
- If two genres tie for first place, the tie-break is alphabetical genre name, and we also record how many genres were tied so a reader can see the ambiguity.

```python
def top_genre_features(plays_df: pd.DataFrame) -> pd.DataFrame:
    known = plays_df.dropna(subset=["genre"])
    counts = known.groupby(["listener_id", "genre"]).size().rename("n").reset_index()
    totals = counts.groupby("listener_id")["n"].transform("sum")
    max_n = counts.groupby("listener_id")["n"].transform("max")
    counts = counts.assign(total=totals, is_top=counts["n"] == max_n)
    n_tied = counts.groupby("listener_id")["is_top"].sum().rename("n_top_genres_tied")
    best = (
        counts.sort_values(["listener_id", "n", "genre"], ascending=[True, False, True])
        .drop_duplicates("listener_id")
        .set_index("listener_id")
    )
    out = pd.DataFrame(
        {
            "top_genre": best["genre"],
            "top_genre_share": best["n"] / best["total"],
        }
    ).join(n_tied)
    return out

tg = top_genre_features(plays2.drop_duplicates("play_id").loc[lambda d: d["played_at"] <= as_of])
print(tg)
```

<!-- output -->
```text
            top_genre  top_genre_share  n_top_genres_tied
listener_id                                              
1                rock         0.666667                  1
2                 pop         0.666667                  1
3                jazz         0.666667                  1
5                 pop         0.500000                  2
99               rock         1.000000                  1
```

Read it. We cut the plays at `as_of` inline here (2.5 explains why), but orphan listener 99 is still present, which is why it shows up. Listener 1 has rock twice and jazz once, so top genre rock, share 2/3 = 0.667, no tie. Listener 5 has one rock play and one pop play, so both genres are tied at 1: the reported top genre is `pop` only because it comes before `rock` alphabetically, the share is 0.5, and `n_top_genres_tied` is 2 so a reader can see the ambiguity. Listener 6 is gone because their only play is after `as_of`.

### Warning 1: `idxmax` silently picks one genre when there is a tie

```python
tie_demo = pd.DataFrame(
    {
        "listener_id": [7, 7, 7, 7],
        "genre": ["rock", "rock", "pop", "pop"],
    }
)
c = tie_demo.groupby(["listener_id", "genre"]).size().unstack(fill_value=0)
print(c)
print(c.idxmax(axis=1))
```

<!-- output -->
```text
genre        pop  rock
listener_id           
7              2     2
listener_id
7    pop
dtype: str
```

The listener played rock twice and pop twice, but `idxmax` returns `pop` with no hint that `rock` was just as good. Which one it returns depends on column order, which depends on the data. If a model trains on this feature, the value is arbitrary in tie cases. Fix: define the tie-break explicitly (as in `top_genre_features`), and keep a `n_top_genres_tied` column so you can measure how common ties are. If ties are 30 percent of the rows, "top genre" is not a good feature.

## 2.4 Left join, then zero-fill the right way

After a left join, listeners with no plays have NaN everywhere. Whether to replace NaN depends on what the column **means**:

- A **count** of plays with no plays is 0. Safe to fill.
- A **sum** of seconds with no plays is 0. Safe to fill.
- A **mean** of seconds with no plays is undefined: there are zero plays to average. Filling 0 says "this listener plays tracks for 0 seconds on average", which is false and will confuse any model or threshold rule.
- A **share** of a top genre with no plays is also undefined.

So fill by column, not on the whole frame.

```python
clean = (
    plays2.drop_duplicates("play_id")
    .loc[lambda d: d["listener_id"].isin(listeners2["listener_id"])]
)
agg = clean.groupby("listener_id").agg(
    n_plays=("play_id", "count"),
    total_seconds=("seconds_played", "sum"),
    mean_seconds=("seconds_played", "mean"),
)
feat = listeners2.merge(agg, on="listener_id", how="left")
feat = feat.fillna({"n_plays": 0, "total_seconds": 0})
feat["n_plays"] = feat["n_plays"].astype("int64")
print(feat)
```

<!-- output -->
```text
   listener_id country signed_up_at  n_plays  total_seconds  mean_seconds
0            1      ES   2025-01-10        3          620.0    206.666667
1            2      ES   2025-03-05        3       150220.0  50073.333333
2            3      PT   2025-05-20        4          450.0    150.000000
3            4      PT   2025-06-01        0            0.0           NaN
4            5      PL   2025-06-25        3          250.0     83.333333
5            6      DE   2025-07-02        1           90.0     90.000000
```

Listener 4 (no plays) has `n_plays` 0, `total_seconds` 0.0 and `mean_seconds` NaN. That NaN is deliberate. Most tree libraries accept NaN; for models that do not, add a flag column such as `has_plays` and fill the mean with a documented value (for example the global mean) **computed on training data only**.

### Warning 2: `fillna(0)` on the whole frame makes a mean lie

```python
bad = listeners2.merge(agg, on="listener_id", how="left").fillna(0)
print(bad[["listener_id", "n_plays", "mean_seconds"]])
print("average of mean_seconds, wrong:", round(bad["mean_seconds"].mean(), 1))
print("average of mean_seconds, honest:", round(feat["mean_seconds"].mean(), 1))
```

<!-- output -->
```text
   listener_id  n_plays  mean_seconds
0            1      3.0    206.666667
1            2      3.0  50073.333333
2            3      4.0    150.000000
3            4      0.0      0.000000
4            5      3.0     83.333333
5            6      1.0     90.000000
average of mean_seconds, wrong: 8433.9
average of mean_seconds, honest: 10120.7
```

Listener 4 now says "mean play of 0 seconds", which was never observed. The average over that column is pulled down by an invented zero (and the 150000 ms play from the unit problem inflates both numbers; we fix that in 2.6). Fix: fill counts and sums with 0, leave means as NaN, and let `.mean()` skip them (it skips NaN by default).

## 2.5 Filtering to `played_at <= as_of` (and listeners too)

If you compute features "as of 2025-06-30", every table must be cut at that date. That includes events (plays after the date are the future) and the entity table (a listener who signs up after the date did not exist yet).

```python
def as_of_plays(plays_df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    return plays_df.loc[plays_df["played_at"] <= as_of]

def as_of_listeners(listeners_df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    return listeners_df.loc[listeners_df["signed_up_at"] <= as_of]

print(len(plays2), len(as_of_plays(plays2, as_of)))
print(len(listeners2), len(as_of_listeners(listeners2, as_of)))
```

<!-- output -->
```text
16 14
6 5
```

Boundary: a play at exactly midnight of `as_of` is included by `<=`. Choose `<` or `<=` on purpose and write it in the contract. Be careful with `Timestamp("2025-06-30")`, which is 00:00. A play at 2025-06-30 15:00 is after it and would be excluded. If you mean "through the end of June 30", use `< as_of + 1 day`.

### Warning 3: computing features on data after `as_of`

```python
future = plays2.drop_duplicates("play_id").groupby("listener_id").size().rename("n_all")
past = as_of_plays(plays2.drop_duplicates("play_id"), as_of).groupby("listener_id").size().rename("n_asof")
print(pd.concat([future, past], axis=1))
```

<!-- output -->
```text
             n_all  n_asof
listener_id               
1                3     3.0
2                3     3.0
3                4     4.0
5                3     2.0
6                1     NaN
99               1     1.0
```

Listener 5 has 3 plays in the full log but only 2 up to `as_of`, and listener 6 has 1 play in the log but no row at all as of June 30 (NaN after the concat: they had not even signed up, and their play is in July). A model trained on the "all" column would learn from plays that happen after the moment of prediction. Offline accuracy looks great; in production the feature is smaller and the model degrades. Fix: cut by `as_of` at the start of the pipeline, in one place, with a test.

## 2.6 Adding constraints one at a time

Interviewers often start simple and then add: "also, dedupe plays", "web durations are in milliseconds", "add a new feature". The pattern: keep each requirement as its own small function that takes a DataFrame and returns a DataFrame, and add one step at a time. You never rewrite the chain.

Step A: dedupe by `play_id`.

```python
def dedupe_plays(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates("play_id", keep="first")

step_a = dedupe_plays(plays2)
print(len(plays2), len(step_a))
```

<!-- output -->
```text
16 15
```

Step B: unit conversion. Web durations are in milliseconds; convert them to seconds, as a vectorised `where`, not a loop.

```python
def normalise_seconds(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["seconds_played"] = out["seconds_played"].where(out["source"] != "web", out["seconds_played"] / 1000)
    return out

step_b = normalise_seconds(step_a)
print(step_b.loc[step_b["source"] == "web", ["play_id", "seconds_played"]])
```

<!-- output -->
```text
  play_id  seconds_played
6     b06           150.0
```

150000 ms becomes 150.0 seconds. Without this step the feature would have been off by 1000x for web users.

Step C: a new feature, "distinct genres" and "plays in the last 7 days", added without touching A or B.

```python
def add_recent_plays(df: pd.DataFrame, as_of: pd.Timestamp, days: int = 7) -> pd.DataFrame:
    start = as_of - pd.Timedelta(days=days)
    recent = df.loc[(df["played_at"] > start) & (df["played_at"] <= as_of)]
    counts = recent.groupby("listener_id").size().rename(f"plays_last_{days}d")
    return counts.to_frame()

step_c = add_recent_plays(step_b, as_of)
print(step_c)
```

<!-- output -->
```text
             plays_last_7d
listener_id               
3                        3
5                        2
```

The window is `(as_of - 7 days, as_of]`: exclusive at the start, inclusive at the end, so exactly seven calendar days. State the window convention; the interviewer will probably ask.

## 2.7 Rule-based data labeling

Sometimes the "label" is not learned; it is defined by business rules: "label each listener as new, heavy, casual or dormant". You should know four tools, and know which to reach for.

First, a feature table to label (built from the pieces above):

```python
def build_features(plays_df, listeners_df, as_of):
    p = as_of_plays(dedupe_plays(normalise_seconds(plays_df)), as_of)
    p = p.loc[p["listener_id"].isin(listeners_df["listener_id"])]
    ls = as_of_listeners(listeners_df, as_of)
    agg = p.groupby("listener_id").agg(
        n_plays=("play_id", "count"),
        total_seconds=("seconds_played", "sum"),
        mean_seconds=("seconds_played", "mean"),
    )
    out = ls.merge(agg, on="listener_id", how="left")
    out = out.fillna({"n_plays": 0, "total_seconds": 0})
    out["n_plays"] = out["n_plays"].astype("int64")
    out["days_since_signup"] = (as_of - out["signed_up_at"]).dt.days
    return out

f = build_features(plays2, listeners2, as_of)
print(f)
```

<!-- output -->
```text
   listener_id country signed_up_at  n_plays  total_seconds  mean_seconds  days_since_signup
0            1      ES   2025-01-10        3          620.0    206.666667                171
1            2      ES   2025-03-05        3          370.0    123.333333                117
2            3      PT   2025-05-20        4          450.0    150.000000                 41
3            4      PT   2025-06-01        0            0.0           NaN                 29
4            5      PL   2025-06-25        2          150.0     75.000000                  5
```

**Tool 1: `np.select(conditions, choices, default)` for ordered rules.** It evaluates the conditions in order, and the **first one that is true wins**. This is the vectorised if/elif/else.

```python
conditions = [
    f["days_since_signup"] < 14,
    f["n_plays"] == 0,
    f["n_plays"] >= 3,
]
choices = ["new", "dormant", "heavy"]
f["segment"] = np.select(conditions, choices, default="casual")
print(f[["listener_id", "days_since_signup", "n_plays", "segment"]])
```

<!-- output -->
```text
   listener_id  days_since_signup  n_plays  segment
0            1                171        3    heavy
1            2                117        3    heavy
2            3                 41        4    heavy
3            4                 29        0  dormant
4            5                  5        2      new
```

Listener 4 (signed up 29 days ago, no plays) is `dormant`; listener 5 (signed up 5 days ago) is `new`. Because `new` is listed first, a brand-new account with no plays would also be `new`, not `dormant`. The order of the rules decides which label an overlapping row receives. See Warning 4 in Level 3.

**Tool 2: `pd.cut` and `pd.qcut` for buckets.** `cut` uses bin edges you choose; `qcut` uses quantiles so groups have roughly equal size.

```python
f["minutes"] = f["total_seconds"] / 60
f["minutes_bucket"] = pd.cut(
    f["minutes"], bins=[-0.001, 0, 5, 15, np.inf], labels=["none", "short", "medium", "long"]
)
print(f[["listener_id", "minutes", "minutes_bucket"]])

scores = pd.Series([1, 2, 3, 4, 5, 6, 7, 8])
print(pd.qcut(scores, q=4, labels=["q1", "q2", "q3", "q4"]).value_counts().sort_index())
```

<!-- output -->
```text
   listener_id    minutes minutes_bucket
0            1  10.333333         medium
1            2   6.166667         medium
2            3   7.500000         medium
3            4   0.000000           none
4            5   2.500000          short
q1    2
q2    2
q3    2
q4    2
Name: count, dtype: int64
```

`cut` intervals are right-closed by default (`(0, 5]`), so a value of exactly 5 minutes falls in "short", not "medium". That is the usual off-by-one trap; the `-0.001` lower edge is there so that 0 minutes lands in a bucket (otherwise the left-open first interval would make 0 into NaN). `qcut` on 8 distinct values into 4 groups gives 2 per group; with many repeated values `qcut` can fail because edges collide, and you then pass `duplicates="drop"`.

**Tool 3: `map` for lookups.** A dictionary (or Series) maps one value to another. Unmapped values become NaN, which is a useful loud failure.

```python
region = {"ES": "Iberia", "PT": "Iberia", "PL": "Central", "DE": "Central"}
f["region"] = f["country"].map(region)
print(f[["listener_id", "country", "region"]])
print(pd.Series(["ES", "FR"]).map(region).tolist())
```

<!-- output -->
```text
   listener_id country   region
0            1      ES   Iberia
1            2      ES   Iberia
2            3      PT   Iberia
3            4      PT   Iberia
4            5      PL  Central
['Iberia', nan]
```

`FR` is not in the dictionary, so it maps to NaN. Check `f["region"].isna().sum() == 0` as a guard.

**Tool 4: `apply(axis=1)`, the slow last resort.** It calls a Python function once per row. It is flexible and readable but typically far slower than vectorised code on large tables (often tens of times). Use it only when the logic cannot be expressed with `np.select`, `map`, `cut` or boolean masks (for instance, parsing a free-text field with branching).

```python
import time

def label_row(row):
    if row["days_since_signup"] < 14:
        return "new"
    if row["n_plays"] == 0:
        return "dormant"
    if row["n_plays"] >= 3:
        return "heavy"
    return "casual"

rng = np.random.default_rng(0)
big = pd.DataFrame(
    {
        "days_since_signup": rng.integers(0, 400, 50_000),
        "n_plays": rng.integers(0, 10, 50_000),
    }
)

t0 = time.perf_counter()
slow = big.apply(label_row, axis=1)
t_apply = time.perf_counter() - t0

t0 = time.perf_counter()
fast = pd.Series(
    np.select(
        [big["days_since_signup"] < 14, big["n_plays"] == 0, big["n_plays"] >= 3],
        ["new", "dormant", "heavy"],
        default="casual",
    ),
    index=big.index,
)
t_vec = time.perf_counter() - t0

print("same answer:", bool((slow == fast).all()))
print("apply slower than np.select:", t_apply > t_vec)
```

<!-- output -->
```text
same answer: True
apply slower than np.select: True
```

Both give the same labels; the row-wise version is slower. The exact times differ per machine, so they are not printed; the lesson is: write it vectorised, and use `apply(axis=1)` only if you must.

## Level 2 self-check

- Can you explain which of count, sum, mean and share should be zero-filled after a left join, and why?
- Can you write a top-genre feature with a stated tie policy?
- Can you say what `nunique` ignores, and what `count` vs `size` differ in?
- Can you state the boundary convention of your `as_of` window and your `pd.cut` edges?
- Can you add "dedupe" and "unit conversion" to an existing pipeline without rewriting it?
- Do you know which of `np.select`, `cut`, `map` and `apply(axis=1)` to reach for first?

---

# Level 3: Senior / Lead

Goal: make the feature code a pipeline of small, testable, point-in-time-correct functions, with a written contract, and be ready for requirement changes mid-interview.

## 3.1 A pipeline of small functions with `.pipe`

A pipeline in a defensible order:

1. **Cut by `as_of`** first (both tables). Nothing downstream may see the future.
2. **Validate keys** (drop or quarantine orphans, report counts).
3. **Dedupe** (before any aggregation, or counts double).
4. **Normalise units** (before sums or means).
5. **Aggregate** to the entity grain.
6. **Join** to the entity table (left), **zero-fill** by column.
7. **Derive** features that depend on the join (days since signup, flags).

Each function takes and returns a DataFrame, takes `as_of` explicitly when it needs time, and has no side effects.

```python
def cut_plays_as_of(df, as_of):
    return df.loc[df["played_at"] <= as_of]

def drop_orphans(df, valid_ids):
    return df.loc[df["listener_id"].isin(valid_ids)]

def aggregate_plays(df):
    return df.groupby("listener_id").agg(
        n_plays=("play_id", "count"),
        total_seconds=("seconds_played", "sum"),
        mean_seconds=("seconds_played", "mean"),
        n_genres=("genre", "nunique"),
    )

def attach_to_listeners(agg, listeners_df, as_of):
    ls = listeners_df.loc[listeners_df["signed_up_at"] <= as_of]
    out = ls.merge(agg, on="listener_id", how="left")
    out = out.fillna({"n_plays": 0, "total_seconds": 0, "n_genres": 0})
    out[["n_plays", "n_genres"]] = out[["n_plays", "n_genres"]].astype("int64")
    out["days_since_signup"] = (as_of - out["signed_up_at"]).dt.days
    return out

def make_features(plays_df, listeners_df, as_of):
    agg = (
        plays_df
        .pipe(cut_plays_as_of, as_of)
        .pipe(drop_orphans, listeners_df["listener_id"])
        .pipe(dedupe_plays)
        .pipe(normalise_seconds)
        .pipe(aggregate_plays)
    )
    return attach_to_listeners(agg, listeners_df, as_of)

final = make_features(plays2, listeners2, as_of)
print(final)
```

<!-- output -->
```text
   listener_id country signed_up_at  n_plays  total_seconds  mean_seconds  n_genres  days_since_signup
0            1      ES   2025-01-10        3          620.0    206.666667         2                171
1            2      ES   2025-03-05        3          370.0    123.333333         2                117
2            3      PT   2025-05-20        4          450.0    150.000000         2                 41
3            4      PT   2025-06-01        0            0.0           NaN         0                 29
4            5      PL   2025-06-25        2          150.0     75.000000         2                  5
```

The chain reads like a recipe, and each name tells a reviewer what the step does. When the interviewer adds a requirement ("also exclude plays shorter than 5 seconds"), you add one function and one `.pipe` line.

## 3.2 Unit-testing each step on a 3-row frame

Every function should be tested on a frame small enough to verify by eye. Make the 3 rows cover the cases: a normal row, a duplicate or boundary row, and an edge row.

```python
def test_dedupe_plays():
    df = pd.DataFrame({"play_id": ["x", "x", "y"], "listener_id": [1, 1, 2]})
    out = dedupe_plays(df)
    assert list(out["play_id"]) == ["x", "y"]

def test_normalise_seconds():
    df = pd.DataFrame({"seconds_played": [2000.0, 30.0, np.nan], "source": ["web", "app", "web"]})
    out = normalise_seconds(df)
    assert out["seconds_played"].iloc[0] == 2.0
    assert out["seconds_played"].iloc[1] == 30.0
    assert np.isnan(out["seconds_played"].iloc[2])

def test_cut_plays_as_of_boundary():
    df = pd.DataFrame({"played_at": pd.to_datetime(["2025-06-29", "2025-06-30", "2025-07-01"])})
    out = cut_plays_as_of(df, pd.Timestamp("2025-06-30"))
    assert len(out) == 2  # the 30th at 00:00 is included, the 1st is not

def test_zero_fill_counts_not_means():
    ls = pd.DataFrame({"listener_id": [1, 2], "signed_up_at": pd.to_datetime(["2025-01-01", "2025-01-02"])})
    agg = pd.DataFrame(
        {"n_plays": [3], "total_seconds": [300.0], "mean_seconds": [100.0], "n_genres": [2]},
        index=pd.Index([1], name="listener_id"),
    )
    out = attach_to_listeners(agg, ls, pd.Timestamp("2025-06-30"))
    row2 = out.loc[out["listener_id"] == 2].iloc[0]
    assert row2["n_plays"] == 0 and row2["total_seconds"] == 0
    assert np.isnan(row2["mean_seconds"])

for t in (test_dedupe_plays, test_normalise_seconds, test_cut_plays_as_of_boundary, test_zero_fill_counts_not_means):
    t()
    print("passed:", t.__name__)
```

<!-- output -->
```text
passed: test_dedupe_plays
passed: test_normalise_seconds
passed: test_cut_plays_as_of_boundary
passed: test_zero_fill_counts_not_means
```

Plain `assert` functions are enough in an interview; in a real repository you would put them in `pytest` files. The last test encodes the whole "counts 0, means NaN" rule, so nobody can break it silently later.

A pipeline-level invariant also helps: the output must have exactly one row per eligible listener, and unique keys.

```python
eligible = listeners2.loc[listeners2["signed_up_at"] <= as_of, "listener_id"]
assert final["listener_id"].is_unique
assert set(final["listener_id"]) == set(eligible)
assert (final["n_plays"] >= 0).all()
print("invariants hold:", len(final), "rows for", len(eligible), "eligible listeners")
```

<!-- output -->
```text
invariants hold: 5 rows for 5 eligible listeners
```

## 3.3 Point-in-time correctness and train/serve skew

Imagine a churn model: for each listener we want to predict "will they play at least once in July?" The label uses July plays. The features must use only data up to 30 June. If a feature accidentally includes July plays, the model learns from the answer.

Build a **training set** at `as_of = 2025-06-30` with a label from the following 31 days:

```python
def make_label(plays_df, listeners_df, as_of, horizon_days=31):
    end = as_of + pd.Timedelta(days=horizon_days)
    future = plays_df.loc[(plays_df["played_at"] > as_of) & (plays_df["played_at"] <= end)]
    active = set(dedupe_plays(future)["listener_id"])
    ls = listeners_df.loc[listeners_df["signed_up_at"] <= as_of, ["listener_id"]]
    return ls.assign(played_next_31d=ls["listener_id"].isin(active).astype("int64"))

labels = make_label(plays2, listeners2, as_of)
train = make_features(plays2, listeners2, as_of).merge(labels, on="listener_id")
print(train[["listener_id", "n_plays", "played_next_31d"]])
```

<!-- output -->
```text
   listener_id  n_plays  played_next_31d
0            1        3                0
1            2        3                0
2            3        4                0
3            4        0                0
4            5        2                1
```

Features come from `<= as_of`, the label from `(as_of, as_of + 31d]`. These windows do not overlap. That is point-in-time correctness.

**Train/serve skew** appears when training and serving compute the "same" feature differently. Here is a typical way it happens: the notebook computes features with a `make_features` over the full log (so "n_plays" includes plays after the date), while the production service computes at request time with only the plays that exist so far.

```python
leaky = (
    plays2.pipe(dedupe_plays).pipe(normalise_seconds)
    .groupby("listener_id").size().rename("n_plays_leaky")
)
cmp = train[["listener_id", "n_plays"]].merge(leaky, on="listener_id", how="left").fillna({"n_plays_leaky": 0})
print(cmp)
print("rows where training and serving would disagree:", int((cmp["n_plays"] != cmp["n_plays_leaky"]).sum()))
```

<!-- output -->
```text
   listener_id  n_plays  n_plays_leaky
0            1        3            3.0
1            2        3            3.0
2            3        4            4.0
3            4        0            0.0
4            5        2            3.0
rows where training and serving would disagree: 1
```

Listener 5 is the disagreement: the notebook-style column counts 3 because it sees the play on 2025-07-03, while the as-of value is 2. The cure is **one function** used both offline and online, parameterised by `as_of`; and a test that runs it with `as_of` in the past and checks that adding future rows does not change the output.

```python
def test_no_future_information():
    base = make_features(plays2, listeners2, as_of)
    extra = plays2.copy()
    new_row = {
        "play_id": "zz1", "listener_id": 1, "genre": "rock", "seconds_played": 100.0,
        "source": "app", "played_at": pd.Timestamp("2025-08-01"),
    }
    extra = pd.concat([extra, pd.DataFrame([new_row])], ignore_index=True)
    again = make_features(extra, listeners2, as_of)
    pd.testing.assert_frame_equal(base, again)

test_no_future_information()
print("future rows do not change the features")
```

<!-- output -->
```text
future rows do not change the features
```

That single test is the strongest defence against leakage: if it passes, nothing after `as_of` can influence the table.

## 3.4 Feature naming and a written feature contract

Name features so the definition is visible: `<thing>_<aggregation>_<window>`, for example `plays_count_asof` or `plays_last_7d`. A contract is a small table (or dict) describing each feature. It doubles as an automated check.

```python
contract = {
    "n_plays": {"dtype": "int64", "nullable": False, "meaning": "valid plays up to as_of, deduped by play_id", "null_means": "n/a"},
    "total_seconds": {"dtype": "float64", "nullable": False, "meaning": "sum of seconds played, web converted from ms", "null_means": "n/a"},
    "mean_seconds": {"dtype": "float64", "nullable": True, "meaning": "mean seconds per play", "null_means": "no plays"},
    "n_genres": {"dtype": "int64", "nullable": False, "meaning": "distinct non-null genres", "null_means": "n/a"},
    "days_since_signup": {"dtype": "int64", "nullable": False, "meaning": "whole days from signup to as_of", "null_means": "n/a"},
}

def check_contract(df, contract):
    problems = []
    for col, spec in contract.items():
        if col not in df.columns:
            problems.append(f"{col}: missing")
            continue
        if str(df[col].dtype) != spec["dtype"]:
            problems.append(f"{col}: dtype {df[col].dtype} != {spec['dtype']}")
        if not spec["nullable"] and df[col].isna().any():
            problems.append(f"{col}: unexpected nulls")
    return problems

print(check_contract(final, contract))
print(check_contract(final.drop(columns=["n_genres"]).assign(n_plays=final["n_plays"].astype("float64")), contract))
```

<!-- output -->
```text
[]
['n_plays: dtype float64 != int64', 'n_genres: missing']
```

The first call returns an empty list: the table honours the contract. The second call, with a missing column and a changed dtype, returns the list of problems. Run the check in the pipeline's last step and in the serving code.

## 3.5 Performance and memory of wide feature tables

Feature tables get wide (hundreds of columns) and long (millions of listeners). Cheap wins:

- Use `category` for low-cardinality strings (country, genre) and the smallest safe numeric types (`int32`, `float32`).
- Compute many aggregates in **one** `groupby().agg(...)` call, not one groupby per feature.
- Do not call `apply(axis=1)` over millions of rows; use vectorised operations.

```python
n = 200_000
rng = np.random.default_rng(1)
wide = pd.DataFrame(
    {
        "listener_id": np.arange(n),
        "country": rng.choice(["ES", "PT", "PL", "DE", "FR"], n),
        "n_plays": rng.integers(0, 500, n),
        "mean_seconds": rng.normal(180, 40, n),
    }
)
before = wide.memory_usage(deep=True).sum()
slim = wide.assign(
    country=wide["country"].astype("category"),
    n_plays=wide["n_plays"].astype("int16"),
    mean_seconds=wide["mean_seconds"].astype("float32"),
    listener_id=wide["listener_id"].astype("int32"),
)
after = slim.memory_usage(deep=True).sum()
print("memory reduced:", after < before, "ratio below 0.5:", after / before < 0.5)
```

<!-- output -->
```text
memory reduced: True ratio below 0.5: True
```

Be careful with `float32`: it has only about 7 significant digits. For money or large sums keep `float64` (or integers of minor units).

## 3.6 Unknown categories

At serving time you will see a category you never saw in training (a new country `NL`, a new genre). Decide a policy and test it:

```python
train_countries = ["ES", "PT", "PL", "DE"]

def encode_country(s: pd.Series, known: list[str]) -> pd.DataFrame:
    s2 = s.where(s.isin(known), "OTHER")
    cats = pd.Categorical(s2, categories=known + ["OTHER"])
    return pd.get_dummies(cats).astype("int64")

print(encode_country(pd.Series(["ES", "NL", "DE"]), train_countries))
```

<!-- output -->
```text
   ES  PT  PL  DE  OTHER
0   1   0   0   0      0
1   0   0   0   0      1
2   0   0   0   1      0
```

The encoding has a fixed column set (the training categories plus `OTHER`), so a new value `NL` maps to `OTHER` instead of crashing or silently creating a new column that the model has never seen. If you used `pd.get_dummies` directly on serving data, the columns would depend on which values happened to appear in that batch: a classic train/serve skew.

## 3.7 When the interviewer changes a requirement midway

Typical changes: "make the window 14 days", "also include a second event table", "do it per country, not per listener", "now exclude plays shorter than 30 seconds". A pipeline of small functions handles these:

- **Parameter changes** (window length): the function already takes it as an argument.
- **New filter**: add one function and one `.pipe` line, then rerun the tests.
- **New grain** (per country): ask "is the output still one row per entity, and is that entity now country?" Only the aggregate function and the key change.
- **Second table**: aggregate it to the entity grain **first**, then merge, never join two event tables directly (fan-out).

```python
def drop_short_plays(df, min_seconds):
    return df.loc[~(df["seconds_played"] < min_seconds)]

def make_features_v2(plays_df, listeners_df, as_of, min_seconds=0):
    agg = (
        plays_df
        .pipe(cut_plays_as_of, as_of)
        .pipe(drop_orphans, listeners_df["listener_id"])
        .pipe(dedupe_plays)
        .pipe(normalise_seconds)
        .pipe(drop_short_plays, min_seconds)
        .pipe(aggregate_plays)
    )
    return attach_to_listeners(agg, listeners_df, as_of)

v2 = make_features_v2(plays2, listeners2, as_of, min_seconds=100)
print(v2[["listener_id", "n_plays", "total_seconds"]])
```

<!-- output -->
```text
   listener_id  n_plays  total_seconds
0            1        3          620.0
1            2        3          370.0
2            3        2          300.0
3            4        0            0.0
4            5        0            0.0
```

Listener 5 drops to 0 plays because all their plays are shorter than 100 seconds, and listener 3 keeps 2 plays (300 s, and one whose duration is null). Note `~(x < min)` keeps rows with a null duration (a null comparison is False). That is a decision: do we keep plays whose duration is unknown? Say it out loud, or ask.

## 3.8 Labeling pitfalls

Rule-based labels are code too, and they fail in specific ways.

### Warning 4: rule order and overlapping rules

```python
cases = pd.DataFrame(
    {
        "n_plays": [0, 5, 5],
        "days_since_signup": [100, 5, 100],
    }
)
a = np.select([cases["n_plays"] >= 3, cases["days_since_signup"] < 14], ["heavy", "new"], default="casual")
b = np.select([cases["days_since_signup"] < 14, cases["n_plays"] >= 3], ["new", "heavy"], default="casual")
print(pd.DataFrame({"n_plays": cases["n_plays"], "days": cases["days_since_signup"], "order_A": a, "order_B": b}))
```

<!-- output -->
```text
   n_plays  days order_A order_B
0        0   100  casual  casual
1        5     5   heavy     new
2        5   100   heavy   heavy
```

The second row (a 5-day-old account with 5 plays) is `heavy` under order A and `new` under order B. Both rules are true; `np.select` takes the first one it meets. Neither answer is wrong in itself, but the labeling is only defined once you write down which rule has priority. Fix: make rules mutually exclusive when you can, otherwise record the priority explicitly and test overlap counts:

```python
cond_new = cases["days_since_signup"] < 14
cond_heavy = cases["n_plays"] >= 3
overlap = (cond_new & cond_heavy).sum()
uncovered = (~(cond_new | cond_heavy)).sum()
print("rows matching both rules:", int(overlap), "| rows matching neither (hit the default):", int(uncovered))
```

<!-- output -->
```text
rows matching both rules: 1 | rows matching neither (hit the default): 1
```

### Warning 5: label leakage from information after the event

```python
hist = pd.DataFrame(
    {
        "listener_id": [1, 2, 3],
        "plays_before": [4, 1, 0],
        "plays_after": [5, 0, 2],
    }
)
hist["label_ok"] = np.where(hist["plays_after"] > 0, "retained", "churned")
hist["feat_leaky"] = hist["plays_before"] + hist["plays_after"]
print(hist)
print(np.corrcoef(hist["feat_leaky"], (hist["label_ok"] == "retained").astype(int))[0, 1].round(2))
print(np.corrcoef(hist["plays_before"], (hist["label_ok"] == "retained").astype(int))[0, 1].round(2))
```

<!-- output -->
```text
   listener_id  plays_before  plays_after  label_ok  feat_leaky
0            1             4            5  retained           9
1            2             1            0   churned           1
2            3             0            2  retained           2
0.6
0.28
```

The label is "retained" when there are plays after the date. A feature that includes `plays_after` (here `feat_leaky = plays_before + plays_after`) trivially predicts the label, and its correlation with it is higher than the honest feature's. The test of whether a label or feature is legitimate: "could I compute this at the moment of prediction?" If the answer is no, it is leakage. Fix: the label may use the future; features may not. Keep them in different windows (see 3.3).

### Warning 6: undocumented rules cannot be audited

Rules living inside a function body are invisible. Put the rules in a small table with a priority, a label and a plain-words description, keep the conditions next to it in one function, and generate the labels from it. Then a reviewer can read the table, and a test can count how many rows hit each rule.

```python
rules = pd.DataFrame(
    {
        "priority": [1, 2, 3],
        "label": ["new", "dormant", "heavy"],
        "description": ["signed up in the last 13 days", "no plays up to as_of", "3 or more plays up to as_of"],
    }
)
print(rules)

def label_with_rules(df):
    conds = [
        df["days_since_signup"] < 14,
        df["n_plays"] == 0,
        df["n_plays"] >= 3,
    ]
    out = np.select(conds, rules["label"].tolist(), default="casual")
    hits = pd.Series({lab: int(c.sum()) for lab, c in zip(rules["label"], conds)})
    return pd.Series(out, index=df.index, name="segment"), hits

seg, hits = label_with_rules(final)
print(seg.value_counts().to_dict())
print(hits.to_dict())
assert len(seg) == len(final) and seg.notna().all()
```

<!-- output -->
```text
   priority    label                    description
0         1      new  signed up in the last 13 days
1         2  dormant           no plays up to as_of
2         3    heavy    3 or more plays up to as_of
{'heavy': 3, 'dormant': 1, 'new': 1}
{'new': 1, 'dormant': 1, 'heavy': 3}
```

The hit counts count rows each rule matches before priority is applied. If they sum to more than the number of rows, rules overlap, which is what the priority column resolves. A reviewer can see all this without reading code.

## 3.9 How to explain it to a non-technical stakeholder

"Each listener gets one row of numbers describing their listening up to a cut-off date, such as the number of plays and the share in their favourite genre. We only use things that had already happened by that date, so the numbers mean the same in training and in production. Listeners with no plays show zero plays and a blank average, because an average of nothing is not zero. If two genres tie, we pick alphabetically and flag it."

## 3.10 Questions to ask before you code

- What is the entity (listener, account, device) and should it include people who signed up after the cut-off?
- What is the cut-off date, and is it inclusive?
- What is a "play" (a minimum duration? skips? repeats of the same track)?
- Are there several sources with different units or time zones?
- Is this for a one-off analysis or for a model that will serve online (then skew matters)?
- What does a missing value mean for each feature?

## Level 3 self-check

- Can you list the order of pipeline steps and justify why the `as_of` cut is first?
- Can you write a 3-row unit test for a dedupe step and a zero-fill step?
- Can you show a test that proves future rows do not change the features?
- Can you describe train/serve skew with a concrete example and its cure?
- Can you explain why overlapping rules need a priority and how to detect overlap?
- Can you say how a label can leak, and how to prevent it?

---

# Say it out loud (60-90 seconds)

"I would first fix the grain: one row per listener, so I start from the listeners table and left join the aggregated plays. I pass an `as_of` date into everything, cut both tables at it, and write a test showing that adding later plays does not change the result, so the features are point-in-time correct and training matches serving. Then the cleaning: dedupe by play id, convert web durations from milliseconds, and drop plays for unknown listeners while reporting how many. Aggregation is a single named `agg` for count, sum, mean and `nunique`. After the join I zero-fill counts and sums but leave means and shares as NaN, because an average over no plays is unknown. For the top-genre share I define a tie-break and keep a tie count. Each step is a small function chained with `pipe` and tested on a three-row frame. For labels I use `np.select` with an explicit priority, check how many rows hit each rule, and document the rules in a table. I avoid `apply(axis=1)` unless I have no vectorised option."

---

# Practice ladder

## Easy 1: plays and minutes per listener, all listeners present

Build a feature table with `n_plays` and `total_minutes` per listener (including listeners with no plays).

<details>
<summary>Solution</summary>

```python
ex1_listeners = pd.DataFrame({"listener_id": [1, 2, 3]})
ex1_plays = pd.DataFrame(
    {
        "play_id": ["p1", "p2", "p3"],
        "listener_id": [1, 1, 2],
        "seconds_played": [60, 120, 90],
    }
)
ex1_agg = ex1_plays.groupby("listener_id").agg(
    n_plays=("play_id", "count"), total_seconds=("seconds_played", "sum")
)
ex1 = ex1_listeners.merge(ex1_agg, on="listener_id", how="left").fillna({"n_plays": 0, "total_seconds": 0})
ex1["n_plays"] = ex1["n_plays"].astype("int64")
ex1["total_minutes"] = ex1["total_seconds"] / 60
print(ex1)
assert len(ex1) == len(ex1_listeners)
assert ex1.loc[ex1["listener_id"] == 1, "total_minutes"].iloc[0] == 3.0
assert ex1.loc[ex1["listener_id"] == 3, "n_plays"].iloc[0] == 0
```

<!-- output -->
```text
   listener_id  n_plays  total_seconds  total_minutes
0            1        2          180.0            3.0
1            2        1           90.0            1.5
2            3        0            0.0            0.0
```

</details>

## Easy 2: days since signup

Compute `days_since_signup` for three listeners at a fixed `as_of` of 2025-03-31 and check one by hand.

<details>
<summary>Solution</summary>

```python
ex2_asof = pd.Timestamp("2025-03-31")
ex2 = pd.DataFrame(
    {
        "listener_id": [1, 2, 3],
        "signed_up_at": pd.to_datetime(["2025-03-01", "2025-03-31", "2025-01-01"]),
    }
)
ex2["days_since_signup"] = (ex2_asof - ex2["signed_up_at"]).dt.days
print(ex2)
assert list(ex2["days_since_signup"]) == [30, 0, 89]  # Jan has 31, Feb 28, then 30 into March
```

<!-- output -->
```text
   listener_id signed_up_at  days_since_signup
0            1   2025-03-01                 30
1            2   2025-03-31                  0
2            3   2025-01-01                 89
```

</details>

## Medium 1: top genre with tie handling

For the plays below, produce `top_genre`, `top_share` and `n_tied` per listener. The tie-break is alphabetical.

<details>
<summary>Solution</summary>

```python
ex3_plays = pd.DataFrame(
    {
        "listener_id": [1, 1, 1, 2, 2, 2, 2, 3],
        "genre": ["rock", "rock", "jazz", "pop", "pop", "jazz", "jazz", "folk"],
    }
)
ex3_counts = ex3_plays.groupby(["listener_id", "genre"]).size().rename("n").reset_index()
ex3_counts["total"] = ex3_counts.groupby("listener_id")["n"].transform("sum")
ex3_counts["is_top"] = ex3_counts["n"] == ex3_counts.groupby("listener_id")["n"].transform("max")
ex3_tied = ex3_counts.groupby("listener_id")["is_top"].sum().rename("n_tied")
ex3_best = (
    ex3_counts.sort_values(["listener_id", "n", "genre"], ascending=[True, False, True])
    .drop_duplicates("listener_id")
    .set_index("listener_id")
)
ex3 = pd.DataFrame({"top_genre": ex3_best["genre"], "top_share": ex3_best["n"] / ex3_best["total"]}).join(ex3_tied)
print(ex3)
assert ex3.loc[1, "top_genre"] == "rock" and abs(ex3.loc[1, "top_share"] - 2 / 3) < 1e-9
assert ex3.loc[2, "top_genre"] == "jazz" and ex3.loc[2, "n_tied"] == 2  # jazz and pop tie at 2
assert ex3.loc[3, "top_share"] == 1.0
```

<!-- output -->
```text
            top_genre  top_share  n_tied
listener_id                             
1                rock   0.666667       1
2                jazz   0.500000       2
3                folk   1.000000       1
```

</details>

## Medium 2: as_of boundary and a rule-based label

Given plays and an `as_of` of 2025-05-31, count plays up to and including the date per listener and label them `heavy` (3 or more), `light` (1 or 2), `none` (0) with `np.select`. Test the boundary row.

<details>
<summary>Solution</summary>

```python
ex4_asof = pd.Timestamp("2025-05-31")
ex4_listeners = pd.DataFrame({"listener_id": [1, 2, 3]})
ex4_plays = pd.DataFrame(
    {
        "play_id": ["a", "b", "c", "d", "e", "f"],
        "listener_id": [1, 1, 1, 2, 2, 2],
        "played_at": pd.to_datetime(
            ["2025-05-29", "2025-05-30", "2025-05-31", "2025-05-31", "2025-06-01", "2025-06-02"]
        ),
    }
)
ex4_cut = ex4_plays.loc[ex4_plays["played_at"] <= ex4_asof]
ex4_counts = ex4_cut.groupby("listener_id").size().rename("n_plays")
ex4 = ex4_listeners.merge(ex4_counts, on="listener_id", how="left").fillna({"n_plays": 0})
ex4["n_plays"] = ex4["n_plays"].astype("int64")
ex4["label"] = np.select([ex4["n_plays"] >= 3, ex4["n_plays"] >= 1], ["heavy", "light"], default="none")
print(ex4)
assert list(ex4["n_plays"]) == [3, 1, 0]  # the plays on 05-31 are included, June ones are not
assert list(ex4["label"]) == ["heavy", "light", "none"]
```

<!-- output -->
```text
   listener_id  n_plays  label
0            1        3  heavy
1            2        1  light
2            3        0   none
```

</details>

## Senior 1: prove the pipeline has no future leakage

Write a function `features(plays, as_of)` that returns plays per listener up to `as_of`. Write a test that adds a future play and shows the output does not change, and a second test that shows a "leaky" version does change.

<details>
<summary>Solution</summary>

```python
def ex5_features(plays_df, as_of):
    cut = plays_df.loc[plays_df["played_at"] <= as_of]
    return cut.groupby("listener_id").size().rename("n_plays").to_frame()

def ex5_leaky(plays_df, as_of):
    return plays_df.groupby("listener_id").size().rename("n_plays").to_frame()

ex5_asof = pd.Timestamp("2025-04-30")
ex5_plays = pd.DataFrame(
    {
        "listener_id": [1, 1, 2],
        "played_at": pd.to_datetime(["2025-04-01", "2025-04-20", "2025-04-25"]),
    }
)
ex5_future = pd.concat(
    [ex5_plays, pd.DataFrame({"listener_id": [1], "played_at": pd.to_datetime(["2025-05-10"])})],
    ignore_index=True,
)
pd.testing.assert_frame_equal(ex5_features(ex5_plays, ex5_asof), ex5_features(ex5_future, ex5_asof))
changed = not ex5_leaky(ex5_plays, ex5_asof).equals(ex5_leaky(ex5_future, ex5_asof))
assert changed
print("clean version stable; leaky version changed:", changed)
```

<!-- output -->
```text
clean version stable; leaky version changed: True
```

</details>

## Senior 2: change of requirement - second table and a contract

The interviewer adds a `skips` table (one row per skip event). Add `n_skips` per listener and a `skip_rate = n_skips / n_plays` (NaN when there are no plays), without fan-out. Add a contract check that `n_skips` is a non-null integer.

<details>
<summary>Solution</summary>

```python
ex6_listeners = pd.DataFrame({"listener_id": [1, 2, 3]})
ex6_plays = pd.DataFrame({"play_id": ["p1", "p2", "p3", "p4"], "listener_id": [1, 1, 1, 2]})
ex6_skips = pd.DataFrame({"skip_id": ["s1", "s2"], "listener_id": [1, 1]})

ex6_pa = ex6_plays.groupby("listener_id").agg(n_plays=("play_id", "count"))
ex6_sa = ex6_skips.groupby("listener_id").agg(n_skips=("skip_id", "count"))

ex6 = (
    ex6_listeners.merge(ex6_pa, on="listener_id", how="left", validate="one_to_one")
    .merge(ex6_sa, on="listener_id", how="left", validate="one_to_one")
    .fillna({"n_plays": 0, "n_skips": 0})
)
ex6[["n_plays", "n_skips"]] = ex6[["n_plays", "n_skips"]].astype("int64")
ex6["skip_rate"] = (ex6["n_skips"] / ex6["n_plays"]).where(ex6["n_plays"] > 0)
print(ex6)

assert len(ex6) == len(ex6_listeners)
assert ex6["n_skips"].dtype == "int64" and not ex6["n_skips"].isna().any()
assert ex6.loc[ex6["listener_id"] == 1, "skip_rate"].iloc[0] == 2 / 3
assert ex6["skip_rate"].isna().sum() == 1  # listener 3 has no plays
```

<!-- output -->
```text
   listener_id  n_plays  n_skips  skip_rate
0            1        3        2   0.666667
1            2        1        0   0.000000
2            3        0        0        NaN
```

</details>

## Explain it to an interviewer

Prompt: "You built a feature table for a churn model and the offline AUC is 0.98. The production AUC is 0.70. What do you check first, and how do you explain it?" A good answer names point-in-time leakage and train/serve skew first (features computed with data after `as_of`, a different code path, a label-adjacent feature), shows the "adding future rows must not change the output" test, and mentions timing and the unit/dedupe differences between the notebook and the service.

---

# Cheat sheet

- Grain first: one row per listener. Start from the entity table, `how="left"`, check `len(out) == len(entities)`.
- `groupby(...).agg(name=("col", "func"))`; `count` ignores nulls, `size` counts rows, `nunique` ignores nulls.
- After a left join: counts and sums `fillna(0)`, means and shares stay NaN. Fill by column, never the whole frame.
- Top-genre share: count by (entity, genre), sort by entity, count desc, genre asc, `drop_duplicates`. Report a tie count.
- `as_of` is a parameter. Cut events (`<=`) and entities first. Test: adding future rows changes nothing.
- Pipeline order: cut by `as_of`, drop orphans, dedupe, normalise units, aggregate, join, zero-fill, derive.
- `.pipe(f, arg)` = `f(df, arg)`. One function per requirement; test each on 3 rows.
- Train/serve skew: one feature function for both; fixed category sets with `OTHER`.
- Labels: `np.select` (first true wins; set priority), `pd.cut` (right-closed bins), `qcut` (quantiles), `map` (NaN if unmapped), `apply(axis=1)` last resort.
- Labels may use the future; features may not.
- Document rules in a table; count the rows hitting each rule; check overlap and uncovered rows.
- Memory: `category`, `int16`/`int32`, `float32` (not for money), one `agg` call.
