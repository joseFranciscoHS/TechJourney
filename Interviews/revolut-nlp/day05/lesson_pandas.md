# Lesson: business rules in pandas - duplicates, currency conversion and time zones

This lesson is self-contained. You do not need any other file to follow it. Every table is defined here and every printed output was produced by running the code with pandas 3.0 (Python standard library `zoneinfo` for time zones).

**Who it is for:** you, preparing for a data-science live-coding round where the interviewer says "remove duplicate payments, convert everything to EUR, and tell me how many rows you changed". It starts from "what is a duplicate?" and ends with how a senior person writes the rule down, tests it, measures how sensitive it is, and explains it to a product owner.

**Example world:** an event-ticketing website. People (`buyer_id`) pay for tickets. Each payment row has an amount in some currency and a timestamp. A second table, `fx_rates`, says how many euros one unit of a foreign currency is worth.

## Why this gets asked

Real payment data is messy: a user double-taps "Pay", a mobile app retries after a timeout, a currency has no exchange rate that day, and timestamps arrive in different time zones. The interviewer is not testing whether you know `drop_duplicates`. They are testing whether you:

1. Define the business rule **before** you code (which columns identify "the same payment", how close in time, which row survives).
2. Make every dropped row **countable** and **explainable** (audit counters).
3. Handle the tie, the chain, the missing rate, the null, and the time zone as explicit decisions.
4. Can say the impact in one sentence to a non-technical person: "this rule removes 1.8% of rows and 2.1% of revenue; with a 10-minute window it would be 2.6%".

A strong answer sounds like: "Before I code: one row is one payment attempt. I treat two rows as the same payment when buyer, amount and currency match and they are within 5 minutes. I keep the earliest. If two rows have the same timestamp I keep the smaller payment id so the result is repeatable. I will report how many rows each step removed."

## Glossary (read once, refer back)

- **Business rule:** a sentence a non-programmer can read that decides what happens to a row. "Same buyer, same amount, same currency, within 5 minutes: keep the first."
- **Exact duplicate:** two rows equal in all the columns you compare (the ones in `subset`).
- **Near-duplicate:** two rows that are almost certainly one real event but differ slightly, usually in timestamp (a retry two seconds later).
- **Key columns:** the columns that must be equal for two rows to be candidates for being the same event.
- **Window:** the maximum time gap for two candidates to count as the same event.
- **Sliding rule:** a row is a duplicate if it is within the window of the **previous row in the group** (kept or not).
- **Anchored rule** (also called "gap from the kept original"): a row is a duplicate if it is within the window of the **last kept row**. After a row is kept it becomes the new anchor.
- **Tumbling rule:** time is cut into fixed buckets (for example 5-minute clock buckets) and one row is kept per bucket. Easy to code, but two rows 1 second apart can land in different buckets.
- **Chain duplicates:** A, B, C each a few minutes after the previous one. Rules differ on whether C is a duplicate of A.
- **Tie:** two rows that sort identically (same key and same timestamp). Without an extra sort column, which one wins can depend on input order.
- **Deterministic:** same input gives the same output every run, in any row order.
- **Idempotent:** applying a step twice gives the same result as applying it once.
- **Quarantine:** rows set aside, with a reason, instead of being deleted. They can be reviewed or fixed later.
- **Audit counters:** a small dictionary of counts (`input_rows`, `dropped_duplicates`, `quarantined_no_fx`, ...) that reconcile: input = output + everything removed.
- **FX rate:** exchange rate. Here `eur_per_unit` means "1 unit of this currency = this many EUR".
- **Naive timestamp:** a time without a time zone attached ("2026-03-01 10:00"). Ambiguous.
- **Aware timestamp:** a time that carries a time zone ("2026-03-01 10:00 UTC").
- **UTC:** the reference time zone with no daylight saving changes.
- **`tz_localize`:** attach a time zone to a naive timestamp ("this clock reading was in Madrid"). It does not change the clock reading.
- **`tz_convert`:** show the same instant in another zone. The instant does not change, the clock reading does.
- **DST (daylight saving time):** clocks jump forward one hour in spring (a 23-hour day) and back in autumn (a 25-hour day) in many zones.
- **`merge_asof`:** a join that matches each left row to the nearest earlier (or later) right row by a sorted key such as time. "Latest rate at or before the payment."
- **Sensitivity analysis:** re-running a rule with different parameters (window 3, 5, 10 minutes) to see how much the answer moves.

## Data used

Level 1 uses a hand-checkable table. Levels 2 and 3 use messier tables that are created where first needed.

```python
import pandas as pd
import numpy as np
from zoneinfo import ZoneInfo

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)

pay1 = pd.DataFrame(
    {
        "payment_id": ["p1", "p2", "p3", "p4", "p5", "p6", "p7"],
        "buyer_id": ["b1", "b1", "b2", "b2", "b2", "b3", "b3"],
        "amount": [50.0, 50.0, 30.0, 30.0, 30.0, 80.0, 80.0],
        "currency": ["EUR", "EUR", "EUR", "EUR", "EUR", "GBP", "GBP"],
        "paid_at": pd.to_datetime(
            [
                "2026-03-01 10:00:00",
                "2026-03-01 10:00:00",
                "2026-03-01 11:00:00",
                "2026-03-01 11:00:00",
                "2026-03-01 11:30:00",
                "2026-03-01 12:00:00",
                "2026-03-02 12:00:00",
            ]
        ),
    }
)
print(pay1)
print(pay1.dtypes)
```

<!-- output -->
```text
  payment_id buyer_id  amount currency             paid_at
0         p1       b1    50.0      EUR 2026-03-01 10:00:00
1         p2       b1    50.0      EUR 2026-03-01 10:00:00
2         p3       b2    30.0      EUR 2026-03-01 11:00:00
3         p4       b2    30.0      EUR 2026-03-01 11:00:00
4         p5       b2    30.0      EUR 2026-03-01 11:30:00
5         p6       b3    80.0      GBP 2026-03-01 12:00:00
6         p7       b3    80.0      GBP 2026-03-02 12:00:00
payment_id               str
buyer_id                 str
amount               float64
currency                 str
paid_at       datetime64[us]
dtype: object
```

---

# Level 1: Foundations

Goal: write the rule in words, then apply it to exact duplicates and count what you removed.

## 1.1 Write the rule before the code

Before touching pandas, answer five questions. Interviewers listen for them.

1. **Grain:** what is one row? Here: one payment attempt, identified by `payment_id`.
2. **Keys:** which columns identify "the same payment"? Not `payment_id` (every retry gets a new id). Say `buyer_id`, `amount`, `currency`.
3. **Time window:** how close in time? Exact same timestamp (Level 1), then "within N minutes" (Level 2).
4. **Which row survives:** earliest, latest, or the one with more information?
5. **What do you report:** how many rows were dropped, and why.

Writing it as a small dictionary forces you to be explicit, and you can print it into your notes.

```python
RULE_V1 = {
    "grain": "one row = one payment attempt",
    "keys": ["buyer_id", "amount", "currency", "paid_at"],
    "keep": "first",
    "report": "rows_in, rows_out, rows_dropped",
}
for k, v in RULE_V1.items():
    print(f"{k:7s}: {v}")
```

<!-- output -->
```text
grain  : one row = one payment attempt
keys   : ['buyer_id', 'amount', 'currency', 'paid_at']
keep   : first
report : rows_in, rows_out, rows_dropped
```

## 1.2 `drop_duplicates(subset=..., keep=...)`

`drop_duplicates` removes rows that are equal in the `subset` columns.

- `subset`: the columns to compare. If you leave it out, **all** columns are compared, and since `payment_id` is unique nothing would ever be a duplicate.
- `keep="first"` (default): keep the first occurrence in the current row order. `"last"` keeps the last. `False` drops **every** member of a duplicated group, including the original.

```python
subset = ["buyer_id", "amount", "currency", "paid_at"]

print("no subset:", len(pay1.drop_duplicates()))
first = pay1.drop_duplicates(subset=subset, keep="first")
last = pay1.drop_duplicates(subset=subset, keep="last")
none_kept = pay1.drop_duplicates(subset=subset, keep=False)

print("keep first ->", first["payment_id"].tolist())
print("keep last  ->", last["payment_id"].tolist())
print("keep False ->", none_kept["payment_id"].tolist())
```

<!-- output -->
```text
no subset: 7
keep first -> ['p1', 'p3', 'p5', 'p6', 'p7']
keep last  -> ['p2', 'p4', 'p5', 'p6', 'p7']
keep False -> ['p5', 'p6', 'p7']
```

Hand check: `p1` and `p2` are identical in the subset (same buyer, amount, currency, second). So are `p3` and `p4`. `p5` differs in time (11:30), and `p6` / `p7` differ in date. So 7 rows, 2 duplicated pairs: `keep="first"` leaves 5 rows, `keep=False` leaves 3 (only the rows that were never duplicated).

Notice what "first" means: first **in the current row order**, not first in time. Here the table happens to be in time order. In Level 2 you will see this is a trap.

## 1.3 Report how many rows you dropped

Always return the dropped rows or at least a count. A tiny helper makes it a habit.

```python
def dedupe_exact(df, subset, keep="first"):
    kept = df.drop_duplicates(subset=subset, keep=keep)
    report = {"rows_in": len(df), "rows_out": len(kept), "rows_dropped": len(df) - len(kept)}
    return kept, report

kept1, report1 = dedupe_exact(pay1, subset)
print(report1)
assert report1["rows_in"] == report1["rows_out"] + report1["rows_dropped"]
print(kept1[["payment_id", "buyer_id", "amount", "paid_at"]])
```

<!-- output -->
```text
{'rows_in': 7, 'rows_out': 5, 'rows_dropped': 2}
  payment_id buyer_id  amount             paid_at
0         p1       b1    50.0 2026-03-01 10:00:00
2         p3       b2    30.0 2026-03-01 11:00:00
4         p5       b2    30.0 2026-03-01 11:30:00
5         p6       b3    80.0 2026-03-01 12:00:00
6         p7       b3    80.0 2026-03-02 12:00:00
```

> Note: `rows_in == rows_out + rows_dropped` is the cheapest reconciliation you can write. Put it in every step.

## 1.4 Which rows were dropped? `duplicated`

`drop_duplicates` hides the removed rows. `duplicated(subset, keep)` returns a True/False mask, so you can look at them or save them for audit.

```python
mask = pay1.duplicated(subset=subset, keep="first")
print(mask.tolist())
print(pay1[mask][["payment_id", "buyer_id", "paid_at"]])
```

<!-- output -->
```text
[False, True, False, True, False, False, False]
  payment_id buyer_id             paid_at
1         p2       b1 2026-03-01 10:00:00
3         p4       b2 2026-03-01 11:00:00
```

`duplicated(keep="first")` marks the **later** copies as True. To see the whole duplicated group, including the original, use `keep=False`.

```python
groups = pay1[pay1.duplicated(subset=subset, keep=False)]
print(groups[["payment_id", "buyer_id", "paid_at"]])
```

<!-- output -->
```text
  payment_id buyer_id             paid_at
0         p1       b1 2026-03-01 10:00:00
1         p2       b1 2026-03-01 10:00:00
2         p3       b2 2026-03-01 11:00:00
3         p4       b2 2026-03-01 11:00:00
```

## 1.5 Warning: forgetting `subset`

```python
wrong = pay1.drop_duplicates()
print(len(pay1), len(wrong))
```

<!-- output -->
```text
7 7
```

Nothing was removed. Every row has a different `payment_id`, so no two rows are fully equal. The code ran without error and silently did nothing. **Fix:** always pass `subset` and say which columns define sameness.

## Level 1 self-check

- Can you say, before coding, what columns define "the same payment" and why `payment_id` is not one?
- Do you know the difference between `keep="first"`, `"last"` and `False`?
- Can you produce both the cleaned table and the list of dropped rows?
- Do you check `rows_in == rows_out + rows_dropped`?

---

# Level 2: Working practitioner

Goal: handle near-duplicates, chains, ties, currencies, and the traps that produce a plausible but wrong answer.

## 2.1 Near-duplicates: a window instead of equality

Real retries are not identical: the second attempt is a few seconds or minutes later. The rule now says: **same buyer, amount and currency, within W minutes, keep the earliest.**

The recipe:

1. Sort by the keys, then by time, then by a tie-break column (`payment_id`).
2. Within each key group, compute the gap to the previous row (`groupby(...).diff()`).
3. Mark rows whose gap is within the window as duplicates.

Here is a messy table. Read it first and say which rows you think are duplicates.

```python
pay2 = pd.DataFrame(
    {
        "payment_id": ["p101", "p102", "p103", "p111", "p110", "p120", "p121", "p130", "p131", "p132", "p140", "p150", "p160", "p161"],
        "buyer_id":   ["b1",   "b1",   "b1",   "b2",   "b2",   "b3",   "b3",   "b4",   "b4",   "b4",   "b5",   "b6",   "b7",   "b7"],
        "amount":     [50.0,   50.0,   50.0,   30.0,   30.0,   20.0,   20.0,   20.0,   20.0,   20.0,   40.0,   15.0,   60.0,   60.0],
        "currency":   ["EUR",  "EUR",  "EUR",  "EUR",  "EUR",  "EUR",  "EUR",  "USD",  "USD",  "GBP",  "EUR",  "CHF",  "GBP",  "GBP"],
        "paid_at": pd.to_datetime(
            [
                "2026-03-01 10:00:00", "2026-03-01 10:04:00", "2026-03-01 10:08:00",
                "2026-03-01 11:00:00", "2026-03-01 11:00:00",
                "2026-03-01 12:00:00", "2026-03-01 12:05:00",
                "2026-03-01 09:00:00", "2026-03-01 09:01:00", "2026-03-01 09:01:00",
                "2026-03-01 13:00:00",
                "2026-03-01 14:00:00",
                "2026-03-02 15:00:00", "2026-03-02 15:02:00",
            ]
        ),
    }
)
pay2.loc[pay2["payment_id"] == "p140", "amount"] = np.nan
print(pay2.sort_values(["buyer_id", "paid_at", "payment_id"]).to_string(index=False))
```

<!-- output -->
```text
payment_id buyer_id  amount currency             paid_at
      p101       b1    50.0      EUR 2026-03-01 10:00:00
      p102       b1    50.0      EUR 2026-03-01 10:04:00
      p103       b1    50.0      EUR 2026-03-01 10:08:00
      p110       b2    30.0      EUR 2026-03-01 11:00:00
      p111       b2    30.0      EUR 2026-03-01 11:00:00
      p120       b3    20.0      EUR 2026-03-01 12:00:00
      p121       b3    20.0      EUR 2026-03-01 12:05:00
      p130       b4    20.0      USD 2026-03-01 09:00:00
      p131       b4    20.0      USD 2026-03-01 09:01:00
      p132       b4    20.0      GBP 2026-03-01 09:01:00
      p140       b5     NaN      EUR 2026-03-01 13:00:00
      p150       b6    15.0      CHF 2026-03-01 14:00:00
      p160       b7    60.0      GBP 2026-03-02 15:00:00
      p161       b7    60.0      GBP 2026-03-02 15:02:00
```

What the story is:

- `b1`: three payments of 50 EUR at 10:00, 10:04, 10:08. A **chain**.
- `b2`: two payments at exactly 11:00:00. A **tie**; note the ids are in the "wrong" order in the table (`p111` before `p110`).
- `b3`: 20 EUR at 12:00 and 12:05, exactly **5 minutes** apart. A boundary case: is 5 minutes "within 5 minutes"?
- `b4`: USD twice a minute apart, plus a GBP row. Different currency means a different payment.
- `b5`: amount is null.
- `b6`: CHF, a currency we will not have a rate for.
- `b7`: GBP twice, two minutes apart, on 2 March.

## 2.2 Sliding rule, vectorised

```python
WINDOW = pd.Timedelta(minutes=5)
KEYS = ["buyer_id", "amount", "currency"]

def sort_for_dedupe(df, keys=KEYS):
    # keys, then time, then payment_id as the deterministic tie-break
    return df.sort_values(keys + ["paid_at", "payment_id"], kind="stable").reset_index(drop=True)

def flag_sliding(df, window, keys=KEYS):
    d = sort_for_dedupe(df, keys)
    gap = d.groupby(keys, dropna=False)["paid_at"].diff()
    d["gap"] = gap
    d["is_dup"] = gap.notna() & (gap <= window)
    return d

s = flag_sliding(pay2, WINDOW)
print(s[["payment_id", "buyer_id", "currency", "paid_at", "gap", "is_dup"]].to_string(index=False))
```

<!-- output -->
```text
payment_id buyer_id currency             paid_at             gap  is_dup
      p101       b1      EUR 2026-03-01 10:00:00             NaT   False
      p102       b1      EUR 2026-03-01 10:04:00 0 days 00:04:00    True
      p103       b1      EUR 2026-03-01 10:08:00 0 days 00:04:00    True
      p110       b2      EUR 2026-03-01 11:00:00             NaT   False
      p111       b2      EUR 2026-03-01 11:00:00 0 days 00:00:00    True
      p120       b3      EUR 2026-03-01 12:00:00             NaT   False
      p121       b3      EUR 2026-03-01 12:05:00 0 days 00:05:00    True
      p132       b4      GBP 2026-03-01 09:01:00             NaT   False
      p130       b4      USD 2026-03-01 09:00:00             NaT   False
      p131       b4      USD 2026-03-01 09:01:00 0 days 00:01:00    True
      p140       b5      EUR 2026-03-01 13:00:00             NaT   False
      p150       b6      CHF 2026-03-01 14:00:00             NaT   False
      p160       b7      GBP 2026-03-02 15:00:00             NaT   False
      p161       b7      GBP 2026-03-02 15:02:00 0 days 00:02:00    True
```

Read the `gap` column. `NaT` means "first row of its group, nothing before it". The `p102` row has gap 4 min, so it is a duplicate. `p103` has gap 4 min **to p102**, which is also within 5, so the sliding rule drops it too. The `b3` pair has gap exactly 5 minutes and `<=` marks it as a duplicate. Whether you want `<` or `<=` is a business decision. State it.

Note `dropna=False` in `groupby`. By default pandas silently discards rows whose key is null from `groupby`. `p140` has a null amount; with the default it would leave the diff as missing and the row would be treated as "not a duplicate" for the wrong reason. Section 2.8 shows the trap.

## 2.3 Chains: sliding vs anchored vs tumbling

For `b1`: A = 10:00, B = 10:04, C = 10:08. Each is 4 minutes after the previous one, but C is 8 minutes after A.

- **Sliding** (gap to previous row): B is a dup of A. C is a dup of B. Result: keep only A.
- **Anchored** (gap to last kept row): B is within 5 minutes of A, dropped. C is 8 minutes from A (the anchor), so C is a **new** payment and is kept. Result: keep A and C.
- **Tumbling** (5-minute clock buckets): A is in 10:00-10:05, B in 10:00-10:05, C in 10:05-10:10. Keep A and C here, but with other times the result depends on where the bucket edge falls.

Anchored needs memory of the last kept row, so it is a loop per group. For a small number of rows per group that is fine.

```python
def flag_anchored(df, window, keys=KEYS):
    d = sort_for_dedupe(df, keys)
    is_dup = np.zeros(len(d), dtype=bool)
    times = d["paid_at"].to_numpy()
    for _, positions in d.groupby(keys, dropna=False).indices.items():
        anchor = None
        for pos in positions:  # positions are already in sorted order
            t = times[pos]
            if anchor is not None and (t - anchor) <= window.to_timedelta64():
                is_dup[pos] = True
            else:
                anchor = t
    d["is_dup"] = is_dup
    return d

def flag_tumbling(df, window, keys=KEYS):
    d = sort_for_dedupe(df, keys)
    d["bucket"] = d["paid_at"].dt.floor(window)
    d["is_dup"] = d.duplicated(subset=keys + ["bucket"], keep="first")
    return d

for name, fn in [("sliding", flag_sliding), ("anchored", flag_anchored), ("tumbling", flag_tumbling)]:
    out = fn(pay2, WINDOW)
    b1 = out[out["buyer_id"] == "b1"]
    print(name, "b1 dropped:", b1.loc[b1["is_dup"], "payment_id"].tolist(), "| total dropped:", int(out["is_dup"].sum()))
```

<!-- output -->
```text
sliding b1 dropped: ['p102', 'p103'] | total dropped: 6
anchored b1 dropped: ['p102'] | total dropped: 5
tumbling b1 dropped: ['p102'] | total dropped: 4
```

On the chain, sliding drops B and C, while anchored and tumbling drop only B. The totals differ too: sliding 6, anchored 5, tumbling 4. Tumbling also misses the `b3` pair (12:00 and 12:05 are exactly 5 minutes apart but fall in different clock buckets). So the rule changes the headline number. This is why the rule must be written down and agreed.

To see the tumbling weakness, take two payments 3 minutes apart that straddle a bucket edge.

```python
edge = pd.DataFrame(
    {
        "payment_id": ["e1", "e2"],
        "buyer_id": ["bx", "bx"],
        "amount": [10.0, 10.0],
        "currency": ["EUR", "EUR"],
        "paid_at": pd.to_datetime(["2026-03-01 10:04:00", "2026-03-01 10:07:00"]),
    }
)
print("sliding dups :", int(flag_sliding(edge, WINDOW)["is_dup"].sum()))
print("anchored dups:", int(flag_anchored(edge, WINDOW)["is_dup"].sum()))
print("tumbling dups:", int(flag_tumbling(edge, WINDOW)["is_dup"].sum()))
```

<!-- output -->
```text
sliding dups : 1
anchored dups: 1
tumbling dups: 0
```

Three minutes apart is clearly a retry, yet tumbling does not see it because 10:04 and 10:07 fall in different clock buckets. Prefer sliding or anchored for "within N minutes".

Which of sliding or anchored should you choose?

- **Sliding** merges long chains: a user who legitimately pays every 4 minutes for a long time gets collapsed into one row. Danger: over-deduplication.
- **Anchored** has a hard limit: nothing is dropped more than W after a kept row. Usually safer for payments. Cost: a loop.

State the choice and show the number it changes.

## 2.4 Ties: identical timestamps and a deterministic tie-break

`b2` has two rows at 11:00:00 with ids `p110` and `p111`. They are the same payment for any window, so one is dropped. **Which?** If you sort only by time, rows with equal times keep their input order (with a stable sort), so the winner depends on how the file was loaded. Run the same data in two row orders:

```python
b2 = pay2[pay2["buyer_id"] == "b2"].copy()

def keep_first_by_time_only(df):
    d = df.sort_values("paid_at", kind="stable")
    return d.drop_duplicates(subset=["buyer_id", "amount", "currency"], keep="first")["payment_id"].tolist()

def keep_first_with_tiebreak(df):
    d = df.sort_values(["paid_at", "payment_id"], kind="stable")
    return d.drop_duplicates(subset=["buyer_id", "amount", "currency"], keep="first")["payment_id"].tolist()

print("time only, order A   :", keep_first_by_time_only(b2))
print("time only, order B   :", keep_first_by_time_only(b2.iloc[::-1]))
print("with tie-break, A    :", keep_first_with_tiebreak(b2))
print("with tie-break, B    :", keep_first_with_tiebreak(b2.iloc[::-1]))
```

<!-- output -->
```text
time only, order A   : ['p111']
time only, order B   : ['p110']
with tie-break, A    : ['p110']
with tie-break, B    : ['p110']
```

Without a tie-break the survivor flips with input order (rerunning the nightly job on a differently ordered extract changes which `payment_id` is in the table, and downstream joins on `payment_id` break). With `payment_id` as the last sort column the answer is the same in either order.

> Note: a good tie-break is a stable, meaningful column: smallest `payment_id`, or a database insertion sequence number. Never rely on row position.

## 2.5 Currency conversion with a missing-rate policy

`fx_rates` has one row per currency per day. EUR needs no rate. We have rates for USD on 1 and 2 March but for GBP only on 1 March.

```python
fx_rates = pd.DataFrame(
    {
        "currency": ["USD", "USD", "GBP"],
        "rate_date": pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-01"]),
        "eur_per_unit": [0.92, 0.93, 1.17],
    }
)
print(fx_rates)
```

<!-- output -->
```text
  currency  rate_date  eur_per_unit
0      USD 2026-03-01          0.92
1      USD 2026-03-02          0.93
2      GBP 2026-03-01          1.17
```

What can go wrong when you join payments to rates?

1. **Unknown currency** (`CHF` has no rate at all).
2. **Known currency, no rate on that day** (GBP on 2 March).
3. **Null amount.**

Policies for a row you cannot convert:

- **Drop:** simple, but your totals silently shrink and nobody knows why.
- **Quarantine:** put the row in a separate table with a reason, count it, keep it out of the main totals. Someone can fix the rate and re-run.

Senior answer: quarantine, with a counter per reason, and an agreed rule such as "if more than 1% of rows are quarantined the job fails loudly".

```python
def convert_to_eur(df, fx):
    d = df.copy()
    d["rate_date"] = d["paid_at"].dt.normalize()
    d = d.merge(fx, on=["currency", "rate_date"], how="left", validate="many_to_one")
    d.loc[d["currency"] == "EUR", "eur_per_unit"] = 1.0
    d["amount_eur"] = d["amount"] * d["eur_per_unit"]
    return d

converted = convert_to_eur(pay2, fx_rates)
print(converted[["payment_id", "currency", "amount", "eur_per_unit", "amount_eur"]].to_string(index=False))
```

<!-- output -->
```text
payment_id currency  amount  eur_per_unit  amount_eur
      p101      EUR    50.0          1.00        50.0
      p102      EUR    50.0          1.00        50.0
      p103      EUR    50.0          1.00        50.0
      p111      EUR    30.0          1.00        30.0
      p110      EUR    30.0          1.00        30.0
      p120      EUR    20.0          1.00        20.0
      p121      EUR    20.0          1.00        20.0
      p130      USD    20.0          0.92        18.4
      p131      USD    20.0          0.92        18.4
      p132      GBP    20.0          1.17        23.4
      p140      EUR     NaN          1.00         NaN
      p150      CHF    15.0           NaN         NaN
      p160      GBP    60.0           NaN         NaN
      p161      GBP    60.0           NaN         NaN
```

`validate="many_to_one"` makes pandas raise if `fx_rates` contains two rows for the same currency and day (which would duplicate payments). A day-level rate table with a duplicate key is a classic fan-out.

## 2.6 The pipeline with audit counters

Order of operations (a decision to state aloud): (1) quarantine rows that are not valid payments (null amount), (2) near-duplicate removal, (3) currency conversion, quarantine rows without a rate. Each step records what it removed. Section 2.8 shows why the order matters.

```python
def run_rule(payments, fx, window, rule="anchored", keys=KEYS):
    audit = {"input_rows": len(payments)}
    quarantine = []

    # step 1: null amounts are not usable payments
    bad = payments["amount"].isna()
    q1 = payments[bad].assign(reason="null_amount")
    quarantine.append(q1)
    audit["quarantined_null_amount"] = len(q1)
    step = payments[~bad]

    # step 2: near duplicates
    flagger = flag_anchored if rule == "anchored" else flag_sliding
    flagged = flagger(step, window, keys)
    dropped = flagged[flagged["is_dup"]]
    audit["dropped_duplicates"] = len(dropped)
    step = flagged[~flagged["is_dup"]].drop(columns=[c for c in ["gap", "is_dup"] if c in flagged.columns])

    # step 3: conversion
    conv = convert_to_eur(step, fx)
    no_rate = conv["eur_per_unit"].isna()
    q3 = conv[no_rate].assign(reason="no_fx_rate")
    quarantine.append(q3[payments.columns.tolist() + ["reason"]])
    audit["quarantined_no_fx"] = len(q3)
    clean = conv[~no_rate].drop(columns=["rate_date"]).reset_index(drop=True)

    audit["output_rows"] = len(clean)
    q_all = pd.concat(quarantine, ignore_index=True)
    assert audit["input_rows"] == (
        audit["output_rows"] + audit["dropped_duplicates"]
        + audit["quarantined_null_amount"] + audit["quarantined_no_fx"]
    ), "row counts do not reconcile"
    return clean, q_all, dropped, audit

clean, quarantine, dropped, audit = run_rule(pay2, fx_rates, WINDOW)
print(audit)
print(clean[["payment_id", "buyer_id", "currency", "amount", "amount_eur"]].to_string(index=False))
print(quarantine[["payment_id", "currency", "reason"]].to_string(index=False))
```

<!-- output -->
```text
{'input_rows': 14, 'quarantined_null_amount': 1, 'dropped_duplicates': 5, 'quarantined_no_fx': 2, 'output_rows': 6}
payment_id buyer_id currency  amount  amount_eur
      p101       b1      EUR    50.0        50.0
      p103       b1      EUR    50.0        50.0
      p110       b2      EUR    30.0        30.0
      p120       b3      EUR    20.0        20.0
      p132       b4      GBP    20.0        23.4
      p130       b4      USD    20.0        18.4
payment_id currency      reason
      p140      EUR null_amount
      p150      CHF  no_fx_rate
      p160      GBP  no_fx_rate
```

Check by hand. Input 14 rows. Null amount: `p140` (1). Dedupe with anchored 5-minute rule: `p102` (b1, 4 min after p101), `p111` (b2, tie; `p110` has the smaller id and survives), `p121` (b3, exactly 5 minutes, `<=`), `p131` (b4 USD, 1 min), `p161` (b7 GBP, 2 min). That is 5 dropped. `p103` survives because it is 8 minutes after the anchor `p101`. Of the remaining 8 rows, `p150` (CHF, unknown) and `p160` (GBP on 2 March, no rate that day) have no rate: 2 quarantined. Output rows = 14 - 1 - 5 - 2 = 6.

## 2.7 Per-user EUR spend after the rules

```python
spend = (
    clean.groupby("buyer_id", as_index=False)
    .agg(payments=("payment_id", "count"), spend_eur=("amount_eur", "sum"))
)
print(spend)
print("total EUR:", round(spend["spend_eur"].sum(), 2))
```

<!-- output -->
```text
  buyer_id  payments  spend_eur
0       b1         2      100.0
1       b2         1       30.0
2       b3         1       20.0
3       b4         2       41.8
total EUR: 191.8
```

Hand check `b4`: the surviving rows are one USD 20 at 0.92 = 18.40 and one GBP 20 at 1.17 = 23.40, total 41.80.

## 2.8 Warnings

### Warning 1: timestamps with no time zone

Two systems write payments. The app writes UTC. A legacy system writes Madrid local clock time (in March that is UTC+1). Concatenated, the columns are just "datetime without zone".

```python
app = pd.DataFrame({"payment_id": ["a1"], "buyer_id": ["b9"], "amount": [25.0], "currency": ["EUR"],
                    "paid_at": pd.to_datetime(["2026-03-01 10:00:00"])})
legacy = pd.DataFrame({"payment_id": ["l1"], "buyer_id": ["b9"], "amount": [25.0], "currency": ["EUR"],
                       "paid_at": pd.to_datetime(["2026-03-01 11:00:01"])})  # 10:00:01 UTC, written in Madrid time
naive_all = pd.concat([app, legacy], ignore_index=True)
print(naive_all["paid_at"].dtype)
print("naive dups dropped:", int(flag_sliding(naive_all, pd.Timedelta(minutes=5))["is_dup"].sum()))
```

<!-- output -->
```text
datetime64[us]
naive dups dropped: 0
```

These are the same payment one second apart, but the legacy clock reading is an hour ahead, so the rule sees a 1 hour gap and keeps both. **Fix:** attach the correct zone to each source first, convert to UTC, then concatenate.

```python
app_utc = app.assign(paid_at=app["paid_at"].dt.tz_localize("UTC"))
legacy_utc = legacy.assign(paid_at=legacy["paid_at"].dt.tz_localize("Europe/Madrid").dt.tz_convert("UTC"))
aware_all = pd.concat([app_utc, legacy_utc], ignore_index=True)
print(aware_all["paid_at"].dtype)
print(aware_all[["payment_id", "paid_at"]])
print("aware dups dropped:", int(flag_sliding(aware_all, pd.Timedelta(minutes=5))["is_dup"].sum()))
```

<!-- output -->
```text
datetime64[us, UTC]
  payment_id                   paid_at
0         a1 2026-03-01 10:00:00+00:00
1         l1 2026-03-01 10:00:01+00:00
aware dups dropped: 1
```

### Warning 2: comparing naive and aware datetimes

```python
# raises
naive_ts = pd.Timestamp("2026-03-01 10:00:00")
aware_ts = pd.Timestamp("2026-03-01 10:00:00", tz="UTC")
print(naive_ts < aware_ts)
```

<!-- output -->
```text
TypeError: Cannot compare tz-naive and tz-aware timestamps
```

pandas refuses, which is a good thing: the silent alternative would pick a zone for you. If you see this error, do not "fix" it by stripping the zone with `tz_localize(None)` unless you have decided the zone first. **Fix:** make both sides aware in the same zone.

### Warning 3: dropping nulls before the dedupe changes the result

A payment provider sometimes writes a first row with a null amount (authorisation started), then a second row for the same purchase with the real amount, a minute later. The rule here keys on `buyer_id` and `currency` only, because the amount is the thing that is missing on one side.

```python
retry = pd.DataFrame(
    {
        "payment_id": ["r1", "r2"],
        "buyer_id": ["b8", "b8"],
        "amount": [np.nan, 45.0],
        "currency": ["EUR", "EUR"],
        "paid_at": pd.to_datetime(["2026-03-01 18:00:00", "2026-03-01 18:01:00"]),
    }
)
keys2 = ["buyer_id", "currency"]

# order A: dedupe first, then drop nulls
a = sort_for_dedupe(retry, keys2)
a = a[~a.duplicated(subset=keys2, keep="first")]
a = a.dropna(subset=["amount"])
print("dedupe then drop nulls ->", a["payment_id"].tolist(), "revenue", a["amount"].sum())

# order B: drop nulls, then dedupe
b = retry.dropna(subset=["amount"])
b = sort_for_dedupe(b, keys2)
b = b[~b.duplicated(subset=keys2, keep="first")]
print("drop nulls then dedupe ->", b["payment_id"].tolist(), "revenue", b["amount"].sum())
```

<!-- output -->
```text
dedupe then drop nulls -> [] revenue 0.0
drop nulls then dedupe -> ['r2'] revenue 45.0
```

Order A keeps the empty row `r1` as the "original", drops the real one as the duplicate, and then drops `r1` because of its null: revenue 0. Order B keeps `r2`: revenue 45. Same code pieces, opposite answers. Also notice how the audit counters would differ (one `dropped_duplicates` vs one `null_amount`). **Fix:** decide the order in the rule, test it with exactly this case, and write the order down.

A related trap: `groupby` silently discards null keys.

```python
nulls = pd.DataFrame({"buyer_id": ["b5", "b5"], "amount": [np.nan, np.nan], "paid_at": pd.to_datetime(["2026-03-01 13:00", "2026-03-01 13:01"])})
print(nulls.groupby(["buyer_id", "amount"])["paid_at"].diff().tolist())
print(nulls.groupby(["buyer_id", "amount"], dropna=False)["paid_at"].diff().tolist())
```

<!-- output -->
```text
[NaT, NaT]
[NaT, Timedelta('0 days 00:01:00')]
```

Without `dropna=False` both rows get a missing gap and pass as "not duplicates" for the wrong reason. With it, the second row has a 1 minute gap.

## Level 2 self-check

- Can you explain the difference between sliding and anchored on a 3-row chain, with numbers?
- Do you always add a final sort column so ties are deterministic?
- Can you say whether your window is `<` or `<=` and why?
- Does your pipeline reconcile (input = output + each removed reason)?
- Do you know why a missing FX rate should be quarantined with a reason rather than silently dropped?

---

# Level 3: Senior / Lead

Goal: time zones and DST, "latest rate before payment", sensitivity analysis, repeatable and auditable steps, performance, and explaining the result.

## 3.1 `tz_localize` vs `tz_convert`

Two different verbs that people mix up.

- `tz_localize(zone)`: the timestamp is **naive**. You are telling pandas which zone the clock reading was in. The clock reading stays, the instant is now defined.
- `tz_convert(zone)`: the timestamp is already **aware**. Same instant, different clock reading.

```python
naive = pd.Series(pd.to_datetime(["2026-03-01 10:00:00"]))
as_madrid = naive.dt.tz_localize("Europe/Madrid")
as_utc = as_madrid.dt.tz_convert("UTC")
as_ny = as_madrid.dt.tz_convert("America/New_York")
print(as_madrid[0], "| localized as Madrid")
print(as_utc[0], "| same instant in UTC")
print(as_ny[0], "| same instant in New York")
print(as_madrid[0] == as_utc[0] == as_ny[0])
```

<!-- output -->
```text
2026-03-01 10:00:00+01:00 | localized as Madrid
2026-03-01 09:00:00+00:00 | same instant in UTC
2026-03-01 04:00:00-05:00 | same instant in New York
True
```

Madrid is UTC+1 in March before DST, so 10:00 Madrid is 09:00 UTC and 04:00 New York. All three print different clock times but compare equal because they are one instant. Calling `tz_localize` on an already-aware series raises an error; calling `tz_convert` on a naive one raises too.

```python
# raises
naive.dt.tz_convert("UTC")
```

<!-- output -->
```text
TypeError: Cannot convert tz-naive timestamps, use tz_localize to localize
```

## 3.2 DST: 23-hour and 25-hour days

In 2026 Europe moves its clocks on 29 March (forward at 01:00 UTC, so local 02:00 becomes 03:00) and on 25 October (back). The local day then has 23 or 25 hours. In New York the changes are 8 March and 1 November. Computing a local day's length from midnight to next midnight shows it:

```python
def day_hours(date, tz):
    start = pd.Timestamp(date).tz_localize(tz)
    end = (pd.Timestamp(date) + pd.Timedelta(days=1)).tz_localize(tz)
    return (end.tz_convert("UTC") - start.tz_convert("UTC")) / pd.Timedelta(hours=1)

for d in ["2026-03-28", "2026-03-29", "2026-03-30", "2026-10-24", "2026-10-25", "2026-10-26"]:
    print(d, "Europe/Madrid", day_hours(d, "Europe/Madrid"), "| America/New_York", day_hours(d, "America/New_York"))
print("2026-03-08 New York:", day_hours("2026-03-08", "America/New_York"))
print("2026-11-01 New York:", day_hours("2026-11-01", "America/New_York"))
print("Tokyo any day:", day_hours("2026-03-29", "Asia/Tokyo"))
```

<!-- output -->
```text
2026-03-28 Europe/Madrid 24.0 | America/New_York 24.0
2026-03-29 Europe/Madrid 23.0 | America/New_York 24.0
2026-03-30 Europe/Madrid 24.0 | America/New_York 24.0
2026-10-24 Europe/Madrid 24.0 | America/New_York 24.0
2026-10-25 Europe/Madrid 25.0 | America/New_York 24.0
2026-10-26 Europe/Madrid 24.0 | America/New_York 24.0
2026-03-08 New York: 23.0
2026-11-01 New York: 25.0
Tokyo any day: 24.0
```

Consequences: "payments per day" is not comparable across a 23-hour and a 25-hour day, "within 24 hours" is not the same as "the same local day", and adding `Timedelta(days=1)` to an aware timestamp is exact hours, while adding a calendar day is not. (Note: in some zones DST changes at midnight, so even local midnight can be missing. The helper above would raise there; Madrid and New York do not do that.)

Local times that do not exist or exist twice cannot be localized silently.

```python
# raises
pd.Series(pd.to_datetime(["2026-03-29 02:30:00"])).dt.tz_localize("Europe/Madrid")
```

<!-- output -->
```text
ValueError: 2026-03-29 02:30:00 is a nonexistent time due to daylight savings time. Try using the 'nonexistent' argument.
```

```python
# raises
pd.Series(pd.to_datetime(["2026-10-25 02:30:00"])).dt.tz_localize("Europe/Madrid")
```

<!-- output -->
```text
ValueError: Cannot infer dst time from 2026-10-25 02:30:00, try using the 'ambiguous' argument
```

The first is a nonexistent time (the clock jumps from 02:00 to 03:00). The second is ambiguous (02:30 happens twice). You choose explicitly:

```python
gaps = pd.Series(pd.to_datetime(["2026-03-29 02:30:00", "2026-10-25 02:30:00"]))
print(gaps.dt.tz_localize("Europe/Madrid", nonexistent="shift_forward", ambiguous="NaT").tolist())
print(pd.Series(pd.to_datetime(["2026-10-25 02:30:00"])).dt.tz_localize("Europe/Madrid", ambiguous=np.array([True])).tolist())
print(pd.Series(pd.to_datetime(["2026-10-25 02:30:00"])).dt.tz_localize("Europe/Madrid", ambiguous=np.array([False])).tolist())
```

<!-- output -->
```text
[Timestamp('2026-03-29 03:00:00+0200', tz='Europe/Madrid'), NaT]
[Timestamp('2026-10-25 02:30:00+0200', tz='Europe/Madrid')]
[Timestamp('2026-10-25 02:30:00+0100', tz='Europe/Madrid')]
```

`ambiguous=True` means "the first (summer time) occurrence", `False` the second (winter time). Setting ambiguous rows to `NaT` makes them countable (an audit counter!) rather than silently guessed. Best of all: store UTC at the source so you never face this.

The standard library gives the same facts, which is a good independent check:

```python
from datetime import datetime, timedelta, timezone
z = ZoneInfo("Europe/Madrid")
before = datetime(2026, 10, 25, 0, 30, tzinfo=z)
print(before.utcoffset(), (before + timedelta(hours=3)).utcoffset())
print((before.astimezone(timezone.utc) + timedelta(hours=3)).astimezone(z))
```

<!-- output -->
```text
2:00:00 1:00:00
2026-10-25 02:30:00+01:00
```

## 3.3 Per-user local-day boundaries

Question from a product owner: "a buyer may make at most 2 purchases per local day". The day boundary depends on the buyer's zone. One pandas column holds one zone, so we convert zone by zone.

```python
buyers = pd.DataFrame({"buyer_id": ["u1", "u2", "u3"], "tz": ["Europe/Madrid", "America/New_York", "Asia/Tokyo"]})
events = pd.DataFrame(
    {
        "payment_id": [f"q{i}" for i in range(1, 9)],
        "buyer_id": ["u1", "u1", "u1", "u2", "u2", "u2", "u3", "u3"],
        "paid_at": pd.to_datetime(
            [
                "2026-10-24 21:30", "2026-10-24 22:30", "2026-10-24 23:30",
                "2026-10-25 03:30", "2026-10-25 04:30", "2026-10-26 04:30",
                "2026-10-24 14:59", "2026-10-24 15:01",
            ]
        ).tz_localize("UTC"),
    }
)

def add_local_date(ev, users):
    ev = ev.merge(users, on="buyer_id", how="left", validate="many_to_one")
    assert ev["tz"].notna().all(), "buyer without a time zone"
    local_date = pd.Series(pd.NaT, index=ev.index, dtype="datetime64[us]")
    for tz, idx in ev.groupby("tz").groups.items():
        local_date.loc[idx] = ev.loc[idx, "paid_at"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    ev["local_date"] = local_date.dt.date
    return ev

local = add_local_date(events, buyers)
print(local[["payment_id", "buyer_id", "paid_at", "local_date"]].to_string(index=False))
per_day = local.groupby(["buyer_id", "local_date"]).size().rename("purchases").reset_index()
print(per_day)
```

<!-- output -->
```text
payment_id buyer_id                   paid_at local_date
        q1       u1 2026-10-24 21:30:00+00:00 2026-10-24
        q2       u1 2026-10-24 22:30:00+00:00 2026-10-25
        q3       u1 2026-10-24 23:30:00+00:00 2026-10-25
        q4       u2 2026-10-25 03:30:00+00:00 2026-10-24
        q5       u2 2026-10-25 04:30:00+00:00 2026-10-25
        q6       u2 2026-10-26 04:30:00+00:00 2026-10-26
        q7       u3 2026-10-24 14:59:00+00:00 2026-10-24
        q8       u3 2026-10-24 15:01:00+00:00 2026-10-25
  buyer_id  local_date  purchases
0       u1  2026-10-24          1
1       u1  2026-10-25          2
2       u2  2026-10-24          1
3       u2  2026-10-25          1
4       u2  2026-10-26          1
5       u3  2026-10-24          1
6       u3  2026-10-25          1
```

Hand check `u1` (Madrid, still on summer time UTC+2 until 03:00 local on the 25th): 21:30 UTC is 23:30 local on the 24th, 22:30 UTC is 00:30 on the 25th. So the three payments split 1 on the 24th and 2 on the 25th. A UTC-day count would say all three happened on the 24th and flag the buyer as over the limit of 2. `u3` (Tokyo, UTC+9): 14:59 UTC is 23:59 on the 24th and 15:01 UTC is 00:01 on the 25th, two payments two minutes apart on different local days. `u2` (New York): UTC-4 until 1 November, so 03:30 UTC on the 25th is 23:30 on the 24th local.

Note the warning inside `add_local_date`: a buyer with no zone should fail loudly or fall back to a documented default zone, not quietly use UTC.

## 3.4 `merge_asof`: the latest rate at or before the payment

Daily rates were a simplification. Real FX feeds publish rates throughout the day, and the correct rate for a payment is the **latest one at or before** the payment time. A normal merge needs exact equality, so it cannot do that. `merge_asof` can:

- both tables must be sorted by the time key;
- `direction="backward"` (default) picks the nearest earlier row;
- `by="currency"` does it separately per currency;
- `tolerance` rejects a match that is too old.

```python
ticks = pd.DataFrame(
    {
        "currency": ["USD", "USD", "USD", "GBP"],
        "ts": pd.to_datetime(
            ["2026-03-01 08:00", "2026-03-01 12:00", "2026-03-01 18:00", "2026-03-01 08:00"]
        ).tz_localize("UTC"),
        "eur_per_unit": [0.91, 0.92, 0.93, 1.17],
    }
).sort_values("ts")

pay_asof = pd.DataFrame(
    {
        "payment_id": ["m1", "m2", "m3", "m4", "m5", "m6"],
        "currency": ["USD", "USD", "USD", "GBP", "GBP", "USD"],
        "amount": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        "paid_at": pd.to_datetime(
            ["2026-03-01 07:00", "2026-03-01 12:00", "2026-03-01 17:59", "2026-03-01 09:00", "2026-03-02 09:00", "2026-03-01 18:00"]
        ).tz_localize("UTC"),
    }
).sort_values("paid_at")

asof = pd.merge_asof(
    pay_asof, ticks, left_on="paid_at", right_on="ts", by="currency",
    direction="backward", tolerance=pd.Timedelta(hours=12),
)
asof["amount_eur"] = asof["amount"] * asof["eur_per_unit"]
print(asof[["payment_id", "currency", "paid_at", "ts", "eur_per_unit", "amount_eur"]].to_string(index=False))
```

<!-- output -->
```text
payment_id currency                   paid_at                        ts  eur_per_unit  amount_eur
        m1      USD 2026-03-01 07:00:00+00:00                       NaT           NaN         NaN
        m4      GBP 2026-03-01 09:00:00+00:00 2026-03-01 08:00:00+00:00          1.17       117.0
        m2      USD 2026-03-01 12:00:00+00:00 2026-03-01 12:00:00+00:00          0.92        92.0
        m3      USD 2026-03-01 17:59:00+00:00 2026-03-01 12:00:00+00:00          0.92        92.0
        m6      USD 2026-03-01 18:00:00+00:00 2026-03-01 18:00:00+00:00          0.93        93.0
        m5      GBP 2026-03-02 09:00:00+00:00                       NaT           NaN         NaN
```

Read it row by row. `m1` is at 07:00, before the first USD rate (08:00): no earlier rate, so `NaN`. `m2` is exactly at 12:00, and `allow_exact_matches=True` (the default) uses the 12:00 rate. `m3` at 17:59 still gets the 12:00 rate. `m6` at 18:00 gets the 18:00 rate. `m4` gets the GBP 08:00 rate. `m5` is a day later: the only GBP rate is 25 hours old, outside the 12-hour tolerance, so it is `NaN`. Those `NaN` rows go to the quarantine with reason `no_fx_rate_within_tolerance`; the audit counter counts them separately from "unknown currency".

Using `direction="nearest"` would peek at future rates: a payment cannot be priced with a rate that did not exist yet. That is **look-ahead**, the same kind of leak as in machine learning.

```python
# raises
pd.merge_asof(pay_asof.sort_values("payment_id", ascending=False), ticks, left_on="paid_at", right_on="ts", by="currency")
```

<!-- output -->
```text
ValueError: left keys must be sorted
```

If either side is not sorted by its time key, pandas raises. Sort both sides first.

## 3.5 Sensitivity analysis: window 3, 5, 10 minutes

A window is a parameter somebody picked. Before you defend it, measure how much the result moves. Build a reproducible synthetic day with 2,000 purchases and some retries:

```python
rng = np.random.default_rng(0)
n = 2000
base = pd.DataFrame(
    {
        "payment_id": [f"s{i:05d}" for i in range(n)],
        "buyer_id": rng.integers(0, 400, n).astype(str),
        "amount": rng.choice([10.0, 25.0, 50.0, 80.0], n),
        "currency": "EUR",
        "paid_at": pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 24 * 3600, n), unit="s"),
    }
)
# 8% of purchases are retried once; the retry arrives after a random delay of 5 s to 12 min
retried = base.sample(frac=0.08, random_state=1).copy()
retried["payment_id"] = "r" + retried["payment_id"].str[1:]
retried["paid_at"] = retried["paid_at"] + pd.to_timedelta(rng.integers(5, 12 * 60, len(retried)), unit="s")
synthetic = pd.concat([base, retried], ignore_index=True)
print(len(base), len(retried), len(synthetic))
```

<!-- output -->
```text
2000 160 2160
```

Now run both rules for 3, 5 and 10 minutes and report rows and revenue.

```python
rows = []
total_rev = synthetic["amount"].sum()
for minutes in [3, 5, 10]:
    w = pd.Timedelta(minutes=minutes)
    for name, fn in [("sliding", flag_sliding), ("anchored", flag_anchored)]:
        f = fn(synthetic, w)
        rows.append(
            {
                "window_min": minutes,
                "rule": name,
                "rows_dropped": int(f["is_dup"].sum()),
                "pct_rows": round(100 * f["is_dup"].mean(), 2),
                "pct_revenue": round(100 * f.loc[f["is_dup"], "amount"].sum() / total_rev, 2),
            }
        )
sens = pd.DataFrame(rows)
print(sens.to_string(index=False))
```

<!-- output -->
```text
 window_min     rule  rows_dropped  pct_rows  pct_revenue
          3  sliding            50      2.31         2.54
          3 anchored            50      2.31         2.54
          5  sliding            77      3.56         4.11
          5 anchored            77      3.56         4.11
         10  sliding           163      7.55         8.17
         10 anchored           162      7.50         8.14
```

Read the table the way you would read it to a stakeholder: a 3 minute window removes 50 rows (2.31% of rows, 2.54% of revenue), 5 minutes removes 77, and 10 minutes removes 163 with the sliding rule (162 with anchored). Going from 5 to 10 minutes more than doubles the count, so the answer is very sensitive to the window. The count grows because longer windows catch slower retries and also genuine repeat purchases that happen to share buyer, amount and currency. Sliding and anchored are almost identical here because chains are rare in this data (they differ by one row at 10 minutes). Real data with rapid repeat purchases separates them more. The question to bring back to the product owner: "what is the longest delay in a genuine retry?" If the retry logs say "p99 is 2 minutes", a 10-minute window is mostly removing real purchases.

Also compare which rows move between windows, not only how many:

```python
d5 = set(flag_anchored(synthetic, pd.Timedelta(minutes=5)).query("is_dup")["payment_id"])
d10 = set(flag_anchored(synthetic, pd.Timedelta(minutes=10)).query("is_dup")["payment_id"])
d3 = set(flag_anchored(synthetic, pd.Timedelta(minutes=3)).query("is_dup")["payment_id"])
print("3 min subset of 5 min:", d3 <= d5, "| 5 min subset of 10 min:", d5 <= d10)
print("rows that move between 5 and 10 min:", len(d10 - d5))
```

<!-- output -->
```text
3 min subset of 5 min: True | 5 min subset of 10 min: True
rows that move between 5 and 10 min: 85
```

For the anchored rule a larger window can occasionally keep a row that a smaller window dropped (the anchors shift), so "subset" is not guaranteed in general, which is why you check rather than assume. Read the printed booleans for this data.

## 3.6 Idempotent, auditable steps

A step is idempotent if running it twice changes nothing the second time. This matters because jobs get retried. Test it:

```python
once, _, _, a1 = run_rule(synthetic[["payment_id", "buyer_id", "amount", "currency", "paid_at"]], fx_rates, WINDOW)
print(a1)
```

<!-- output -->
```text
{'input_rows': 2160, 'quarantined_null_amount': 0, 'dropped_duplicates': 77, 'quarantined_no_fx': 0, 'output_rows': 2083}
```

`fx_rates` only covers March 1 and 2 for a few currencies, but our synthetic data is all EUR, so conversion needs no rate. Now check idempotence and order-independence:

```python
cols = ["payment_id", "buyer_id", "amount", "currency", "paid_at"]
twice, _, _, a2 = run_rule(once[cols], fx_rates, WINDOW)
print("second pass dropped:", a2["dropped_duplicates"])
assert a2["dropped_duplicates"] == 0

shuffled = synthetic[cols].sample(frac=1.0, random_state=42)
again, _, _, a3 = run_rule(shuffled, fx_rates, WINDOW)
assert again["payment_id"].tolist() == once["payment_id"].tolist()
print("same result from shuffled input:", a3 == a1)
```

<!-- output -->
```text
second pass dropped: 0
same result from shuffled input: True
```

Checklist for a step that you can defend:

1. **Pure:** takes DataFrames in, returns DataFrames and a counter dict out, does not modify its inputs.
2. **Reconciles:** input = output + sum of removed.
3. **Deterministic:** sort with a full tie-break; no dependence on input order.
4. **Idempotent:** a second pass removes nothing.
5. **Parameters visible:** the window and keys are arguments, printed in the report.
6. **Keeps the evidence:** dropped and quarantined rows are returned with a reason, not thrown away.

## 3.7 Vectorised vs row loops

A loop over rows with `iterrows` or a Python loop works for 14 rows but is slow for millions. The sliding rule vectorises completely (sort, `groupby.diff`, compare). Compare on 200,000 rows:

```python
import time

big_n = 200_000
rng2 = np.random.default_rng(1)
big = pd.DataFrame(
    {
        "payment_id": np.arange(big_n),
        "buyer_id": rng2.integers(0, 20_000, big_n),
        "amount": rng2.choice([10.0, 25.0, 50.0], big_n),
        "currency": "EUR",
        "paid_at": pd.Timestamp("2026-03-01") + pd.to_timedelta(rng2.integers(0, 7 * 86400, big_n), unit="s"),
    }
)

t0 = time.perf_counter()
vec = flag_sliding(big, WINDOW)
t_vec = time.perf_counter() - t0

def sliding_loop(df, window, keys=KEYS):
    d = sort_for_dedupe(df, keys)
    last_seen = {}
    flags = []
    for row in d.itertuples(index=False):
        k = (row.buyer_id, row.amount, row.currency)
        prev = last_seen.get(k)
        flags.append(prev is not None and (row.paid_at - prev) <= window)
        last_seen[k] = row.paid_at
    d["is_dup"] = flags
    return d

t0 = time.perf_counter()
loop = sliding_loop(big, WINDOW)
t_loop = time.perf_counter() - t0

assert (vec["is_dup"].to_numpy() == loop["is_dup"].to_numpy()).all()
print("same answer:", True, "| duplicates:", int(vec["is_dup"].sum()))
print(f"vectorised {t_vec:.2f}s, loop {t_loop:.2f}s, ratio about {t_loop / t_vec:.1f}x (timings vary per machine)")
```

<!-- output -->
```text
same answer: True | duplicates: 314
vectorised 0.08s, loop 0.41s, ratio about 4.9x (timings vary per machine)
```

Both give the identical answer (the assert proves it), so the vectorised version is a performance choice, not a different rule. The anchored rule is inherently sequential within a group, so a loop over groups is acceptable; keep the inner work small (NumPy arrays, not DataFrame row access). If it is too slow, options include compiling the loop (Numba) or computing it in the database. Do not optimise before you have a correct, tested version and a number that says it is slow.

> Note: `iterrows` builds a Series per row and is slower than `itertuples`; both are slower than vectorised column operations.

## 3.8 Presenting the rule and its impact to a product owner

Do not show code. Show a rule card, a table of impact and the open decisions. You can generate them from the audit so they cannot disagree with the data.

```python
clean_s, quarantine_s, dropped_s, audit_s = run_rule(synthetic[cols], fx_rates, WINDOW)
rev_in = synthetic["amount"].sum()
rev_out = clean_s["amount_eur"].sum()
card = (
    f"Rule: same buyer, amount and currency within 5 minutes of the first payment counts as one payment (earliest kept).\n"
    f"Rows in: {audit_s['input_rows']}, duplicates removed: {audit_s['dropped_duplicates']} "
    f"({100 * audit_s['dropped_duplicates'] / audit_s['input_rows']:.1f}% of rows), quarantined: {audit_s['quarantined_null_amount'] + audit_s['quarantined_no_fx']}.\n"
    f"Revenue: {rev_in:,.0f} EUR before, {rev_out:,.0f} EUR after ({100 * (rev_in - rev_out) / rev_in:.1f}% removed).\n"
    f"Sensitivity: a 3 minute window removes {len(d3)} rows, 10 minutes removes {len(d10)}.\n"
    f"Open question: are there genuine repeat purchases inside 5 minutes (for example a group buying tickets one by one)?"
)
print(card)
```

<!-- output -->
```text
Rule: same buyer, amount and currency within 5 minutes of the first payment counts as one payment (earliest kept).
Rows in: 2160, duplicates removed: 77 (3.6% of rows), quarantined: 0.
Revenue: 89,690 EUR before, 86,000 EUR after (4.1% removed).
Sensitivity: a 3 minute window removes 50 rows, 10 minutes removes 162.
Open question: are there genuine repeat purchases inside 5 minutes (for example a group buying tickets one by one)?
```

What the product owner needs to hear, in order: the rule in one sentence, the impact in rows **and** money, what changes if the parameter changes, what you are unsure about, and what you need from them (the real retry delay, whether group purchases exist). Offer to run a labelled sample: take 50 flagged pairs and ask support whether each was a real duplicate. That gives a precision number for the rule.

## 3.9 Warnings

### Warning 1: stripping the zone and re-labelling it (UTC clock readings treated as local)

The events table stores UTC. Someone drops the zone "to make it simple" and then localizes the clock readings as Madrid time, which silently shifts every instant by one or two hours.

```python
wrong = events.copy()
wrong["paid_at"] = wrong["paid_at"].dt.tz_localize(None).dt.tz_localize("Europe/Madrid")
wrong["local_date"] = wrong["paid_at"].dt.date
right = events.assign(local_date=events["paid_at"].dt.tz_convert("Europe/Madrid").dt.date)
cmp_ = right[right["buyer_id"] == "u1"][["payment_id", "paid_at", "local_date"]].merge(
    wrong[wrong["buyer_id"] == "u1"][["payment_id", "local_date"]], on="payment_id", suffixes=("_right", "_wrong"))
print(cmp_.to_string(index=False))
```

<!-- output -->
```text
payment_id                   paid_at local_date_right local_date_wrong
        q1 2026-10-24 21:30:00+00:00       2026-10-24       2026-10-24
        q2 2026-10-24 22:30:00+00:00       2026-10-25       2026-10-24
        q3 2026-10-24 23:30:00+00:00       2026-10-25       2026-10-24
```

The wrong version reads the clock times `21:30`, `22:30`, `23:30` as Madrid wall time, so all three land on 24 October, while the right conversion puts the last two on the 25th. **Why it is wrong:** `tz_localize` declares what zone a clock reading was *in*; the readings were UTC, so the declaration must be `"UTC"`. **Fix:** `tz_localize("UTC")` once at ingestion, then `tz_convert(local_zone)` for display and day boundaries.

### Warning 2: `merge_asof` with `direction="nearest"` prices payments with future rates

```python
nearest = pd.merge_asof(
    pay_asof.sort_values("paid_at"), ticks, left_on="paid_at", right_on="ts", by="currency", direction="nearest",
)
row = nearest[nearest["payment_id"] == "m1"][["payment_id", "paid_at", "ts", "eur_per_unit"]]
print(row.to_string(index=False))
print("rate timestamp is after the payment:", bool((row["ts"] > row["paid_at"]).iloc[0]))
```

<!-- output -->
```text
payment_id                   paid_at                        ts  eur_per_unit
        m1 2026-03-01 07:00:00+00:00 2026-03-01 08:00:00+00:00          0.91
rate timestamp is after the payment: True
```

Payment `m1` happened at 07:00 and was priced with the 08:00 rate, which did not exist yet. In a back-test this "looks" more accurate than the real process could have been. **Fix:** `direction="backward"` (the default) plus a `tolerance`, and assert `ts <= paid_at` in a test.

### Warning 3: counting "per day" in UTC when the rule is about the user's local day

```python
utc_counts = events.assign(utc_date=events["paid_at"].dt.date).groupby(["buyer_id", "utc_date"]).size()
print(utc_counts.loc[["u1", "u3"]])
print("u1 over a limit of 2 per day (UTC view):", bool((utc_counts.loc["u1"] > 2).any()))
print("u1 over a limit of 2 per day (local view):", bool((per_day[per_day["buyer_id"] == "u1"]["purchases"] > 2).any()))
```

<!-- output -->
```text
buyer_id  utc_date  
u1        2026-10-24    3
u3        2026-10-24    2
dtype: int64
u1 over a limit of 2 per day (UTC view): True
u1 over a limit of 2 per day (local view): False
```

In the UTC view `u1` made 3 purchases on 24 October and is blocked; in Madrid local time the same payments are 1 and 2, within the limit. `u3` in Tokyo shows 2 payments on one UTC day, but they are on two different local days (23:59 and 00:01 in Tokyo). The day *boundary* is what differs per user. **Fix:** define the day in the user's zone (3.3), and write the zone choice in the rule.

## Level 3 self-check

- Can you explain `tz_localize` vs `tz_convert` with an example, and what happens on a 23-hour day?
- Can you compute a buyer's local day boundary when buyers are in different zones?
- Do you know what `merge_asof` needs (sorted keys, direction, `by`, tolerance) and why `nearest` leaks the future?
- Can you show how the number of dropped rows changes with the window, and say which assumption drives it?
- Can you prove a step is idempotent and order-independent?
- Can you explain the impact in rows and money in two sentences?

---

# Say it out loud (60-90 seconds)

"Before I code I want to fix the rule. One row is one payment attempt. I will treat two rows as the same payment if buyer, amount and currency match and they are within five minutes, measured from the last row I kept, and I keep the earliest one. If two rows have the same timestamp I break the tie by payment id so the result does not depend on row order. I will first set aside rows with a null amount, then dedupe, then convert to EUR with the rate for that day. If a currency has no rate I quarantine the row with a reason instead of dropping it, and I count each reason. At the end input rows equal output plus every removed category, I assert that. Timestamps: I assume UTC, and if a source is in local time I localize it first and convert to UTC, because naive times make duplicates look an hour apart. For daily limits I convert to the user's local zone, remembering that a day can have 23 or 25 hours. I will also run the window at three, five and ten minutes and report how many rows move, because the window is a judgement call and the product owner should know how sensitive the answer is. Finally I check one buyer by hand."

---

# Practice ladder

Every exercise defines its own data. Try it first, then open the solution.

## Easy 1: drop exact duplicates and count them

A table has repeated rows from a double submit. Keep the last submission per (`buyer_id`, `amount`, `paid_at`) and report how many rows were removed.

<details><summary>Solution</summary>

```python
ex1 = pd.DataFrame(
    {
        "payment_id": ["a1", "a2", "a3", "a4"],
        "buyer_id": ["x", "x", "y", "y"],
        "amount": [10.0, 10.0, 5.0, 6.0],
        "paid_at": pd.to_datetime(["2026-03-01 09:00"] * 2 + ["2026-03-01 10:00"] * 2),
    }
)
ex1_kept = ex1.drop_duplicates(subset=["buyer_id", "amount", "paid_at"], keep="last")
print(ex1_kept["payment_id"].tolist(), "dropped:", len(ex1) - len(ex1_kept))
assert ex1_kept["payment_id"].tolist() == ["a2", "a3", "a4"]
assert len(ex1) == len(ex1_kept) + 1
```

<!-- output -->
```text
['a2', 'a3', 'a4'] dropped: 1
```

</details>

## Easy 2: which rows does `keep=False` remove?

For the table below, predict how many rows `drop_duplicates(subset=["k"], keep=False)` leaves, then verify.

<details><summary>Solution</summary>

```python
ex2 = pd.DataFrame({"k": ["a", "a", "b", "c", "c", "c"], "v": [1, 2, 3, 4, 5, 6]})
left = ex2.drop_duplicates(subset=["k"], keep=False)
print(left)
assert left["k"].tolist() == ["b"]  # only the group that was never duplicated survives
```

<!-- output -->
```text
   k  v
2  b  3
```

Prediction: `a` appears twice and `c` three times, both groups are entirely removed, only `b` stays: 1 row.

</details>

## Medium 1: sliding vs anchored on a chain

Five payments of the same buyer, amount and currency, 4 minutes apart (10:00, 10:04, 10:08, 10:12, 10:16). With a 5-minute window, predict how many rows each rule keeps, then verify with the functions from the lesson.

<details><summary>Solution</summary>

```python
ex3 = pd.DataFrame(
    {
        "payment_id": [f"c{i}" for i in range(5)],
        "buyer_id": "z",
        "amount": 20.0,
        "currency": "EUR",
        "paid_at": pd.Timestamp("2026-03-01 10:00") + pd.to_timedelta([0, 4, 8, 12, 16], unit="min"),
    }
)
sl = flag_sliding(ex3, pd.Timedelta(minutes=5))
an = flag_anchored(ex3, pd.Timedelta(minutes=5))
print("sliding keeps :", sl.loc[~sl["is_dup"], "payment_id"].tolist())
print("anchored keeps:", an.loc[~an["is_dup"], "payment_id"].tolist())
# sliding: every gap is 4 min, so only c0 survives. anchored: c0 (anchor), c1 dup (4), c2 kept (8 from c0), c3 dup (4 from c2), c4 kept (8 from c2)
assert sl.loc[~sl["is_dup"], "payment_id"].tolist() == ["c0"]
assert an.loc[~an["is_dup"], "payment_id"].tolist() == ["c0", "c2", "c4"]
```

<!-- output -->
```text
sliding keeps : ['c0']
anchored keeps: ['c0', 'c2', 'c4']
```

</details>

## Medium 2: quarantine with reasons

Convert the payments below to EUR. Currencies: EUR (no rate needed), USD (rate 0.9), and `JPY` (no rate). Produce a clean table, a quarantine table with a reason, and an audit dictionary that reconciles.

<details><summary>Solution</summary>

```python
ex4 = pd.DataFrame(
    {
        "payment_id": ["f1", "f2", "f3", "f4", "f5"],
        "amount": [10.0, 20.0, 1000.0, np.nan, 5.0],
        "currency": ["EUR", "USD", "JPY", "USD", "EUR"],
    }
)
ex4_fx = {"USD": 0.9, "EUR": 1.0}
ex4["rate"] = ex4["currency"].map(ex4_fx)
reason = np.select(
    [ex4["amount"].isna(), ex4["rate"].isna()],
    ["null_amount", "no_fx_rate"],
    default="ok",
)
ex4["reason"] = reason
ex4_clean = ex4[ex4["reason"] == "ok"].assign(amount_eur=lambda d: d["amount"] * d["rate"])
ex4_quar = ex4[ex4["reason"] != "ok"]
ex4_audit = {"input": len(ex4), "output": len(ex4_clean), **ex4_quar["reason"].value_counts().to_dict()}
print(ex4_audit)
print(ex4_clean[["payment_id", "amount_eur"]])
assert ex4_audit["input"] == ex4_audit["output"] + ex4_audit["null_amount"] + ex4_audit["no_fx_rate"]
assert abs(ex4_clean["amount_eur"].sum() - (10 + 18 + 5)) < 1e-9
```

<!-- output -->
```text
{'input': 5, 'output': 3, 'no_fx_rate': 1, 'null_amount': 1}
  payment_id  amount_eur
0         f1        10.0
1         f2        18.0
4         f5         5.0
```

Note that the null-amount check comes first in `np.select`, so a row that has both problems is counted once, under the first reason. Order of reasons is part of the rule.

</details>

## Senior 1: local days across the autumn DST change

Three Madrid buyers' payments are stored in UTC. Count payments per Madrid local date, show that the UTC date gives a different answer, and compute the length in hours of 25 October 2026 in Madrid.

<details><summary>Solution</summary>

```python
ex5 = pd.DataFrame(
    {
        "payment_id": ["d1", "d2", "d3", "d4", "d5"],
        "paid_at": pd.to_datetime(
            ["2026-10-24 21:59", "2026-10-24 22:00", "2026-10-25 22:59", "2026-10-25 23:00", "2026-10-25 23:30"]
        ).tz_localize("UTC"),
    }
)
ex5["madrid_date"] = ex5["paid_at"].dt.tz_convert("Europe/Madrid").dt.date
ex5["utc_date"] = ex5["paid_at"].dt.date
print(ex5)
print(ex5.groupby("madrid_date").size().to_dict())
print(ex5.groupby("utc_date").size().to_dict())
hours = (pd.Timestamp("2026-10-26").tz_localize("Europe/Madrid") - pd.Timestamp("2026-10-25").tz_localize("Europe/Madrid")) / pd.Timedelta(hours=1)
print(hours)
assert hours == 25.0
# 22:00 UTC on 24 Oct is 00:00 on the 25th in Madrid (UTC+2); from 25 Oct the offset is UTC+1,
# so the Madrid day 25 Oct runs 22:00 UTC (24th) to 23:00 UTC (25th)
assert ex5.groupby("madrid_date").size().to_dict() == {pd.Timestamp("2026-10-24").date(): 1, pd.Timestamp("2026-10-25").date(): 2, pd.Timestamp("2026-10-26").date(): 2}
```

<!-- output -->
```text
  payment_id                   paid_at madrid_date    utc_date
0         d1 2026-10-24 21:59:00+00:00  2026-10-24  2026-10-24
1         d2 2026-10-24 22:00:00+00:00  2026-10-25  2026-10-24
2         d3 2026-10-25 22:59:00+00:00  2026-10-25  2026-10-25
3         d4 2026-10-25 23:00:00+00:00  2026-10-26  2026-10-25
4         d5 2026-10-25 23:30:00+00:00  2026-10-26  2026-10-25
{datetime.date(2026, 10, 24): 1, datetime.date(2026, 10, 25): 2, datetime.date(2026, 10, 26): 2}
{datetime.date(2026, 10, 24): 2, datetime.date(2026, 10, 25): 3}
25.0
```

Note the subtraction of two aware Timestamps is exact elapsed time, so it gives 25 hours. Madrid's 25 October runs from 22:00 UTC on the 24th (UTC+2 until 03:00 local) to 23:00 UTC on the 25th. So `d2` (22:00 UTC, local 00:00) and `d3` (22:59 UTC, local 23:59) are on the 25th, `d1` is still on the 24th, and `d4`, `d5` are on the 26th. The UTC dates split the same five rows differently (the 24th gets 2 and the 25th gets 3).

</details>

## Senior 2: price with `merge_asof` and measure the staleness

Use the rate ticks and payments below. Price each payment with the latest earlier rate per currency, report the age of the rate in minutes, and quarantine payments whose rate is older than 90 minutes or missing. Assert no payment used a future rate.

<details><summary>Solution</summary>

```python
ex6_rates = pd.DataFrame(
    {
        "currency": ["USD", "USD", "GBP"],
        "ts": pd.to_datetime(["2026-05-01 09:00", "2026-05-01 10:00", "2026-05-01 09:00"]).tz_localize("UTC"),
        "eur_per_unit": [0.90, 0.91, 1.15],
    }
).sort_values("ts")
ex6_pay = pd.DataFrame(
    {
        "payment_id": ["g1", "g2", "g3", "g4"],
        "currency": ["USD", "USD", "GBP", "USD"],
        "amount": [10.0, 10.0, 10.0, 10.0],
        "paid_at": pd.to_datetime(["2026-05-01 08:59", "2026-05-01 10:30", "2026-05-01 11:00", "2026-05-01 10:00"]).tz_localize("UTC"),
    }
).sort_values("paid_at")
m = pd.merge_asof(ex6_pay, ex6_rates, left_on="paid_at", right_on="ts", by="currency", direction="backward")
m["rate_age_min"] = (m["paid_at"] - m["ts"]) / pd.Timedelta(minutes=1)
m["status"] = np.where(m["ts"].isna(), "no_rate", np.where(m["rate_age_min"] > 90, "stale", "ok"))
print(m[["payment_id", "currency", "paid_at", "ts", "rate_age_min", "status"]].to_string(index=False))
ok = m[m["status"] == "ok"]
assert (ok["ts"] <= ok["paid_at"]).all()
assert m.set_index("payment_id")["status"].to_dict() == {"g1": "no_rate", "g4": "ok", "g2": "ok", "g3": "stale"}
```

<!-- output -->
```text
payment_id currency                   paid_at                        ts  rate_age_min  status
        g1      USD 2026-05-01 08:59:00+00:00                       NaT           NaN no_rate
        g4      USD 2026-05-01 10:00:00+00:00 2026-05-01 10:00:00+00:00           0.0      ok
        g2      USD 2026-05-01 10:30:00+00:00 2026-05-01 10:00:00+00:00          30.0      ok
        g3      GBP 2026-05-01 11:00:00+00:00 2026-05-01 09:00:00+00:00         120.0   stale
```

`g1` is before any USD rate, `g4` at exactly 10:00 uses the 10:00 rate (age 0), `g2` uses the 10:00 rate (age 30), and `g3` uses the GBP 09:00 rate which is 120 minutes old and so is stale.

</details>

## Explain it to an interviewer

"You removed 2% of payments as duplicates. The head of payments says it should be 1%. How do you respond?" Write 6-8 sentences using the sensitivity table, the sliding/anchored difference, and a labelled sample.

<details><summary>Solution</summary>

Model answer: "I would first agree on the definition, because the number depends on it, not on the code. I wrote the rule as same buyer, amount, currency, within five minutes of the last kept row, earliest wins, and I can show the 3, 5 and 10 minute counts so we see how sensitive it is. The usual reasons for a 2x gap are a longer window than their logs support, a sliding rule that merges chains of genuine repeat purchases, and a key that is too loose (for example ignoring currency). I would pull 50 flagged pairs at random and have support label them as real duplicates or genuine repeats; that gives a precision for the rule, and it tells us which parameter to change. I would also show the rows moved between windows rather than only totals. If the labelled sample says 90% are real duplicates, 2% is right and I explain why. If it says half are genuine repeats, I tighten the window or add a key, rerun, and publish the audit counters again. Either way the rule and the counters go in the report so the number is reproducible."

</details>

---

# Cheat sheet

**Write the rule first:** grain, keys, window (`<` or `<=`), which row survives, tie-break, null policy, time zone, order of steps, what you report.

**Exact duplicates:** `df.drop_duplicates(subset=[...], keep="first"|"last"|False)`; `df.duplicated(subset, keep)` to see the rows.

**Near duplicates:**

1. `sort_values(keys + [time, tie_break], kind="stable")`.
2. `groupby(keys, dropna=False)[time].diff()`.
3. Sliding: `gap <= window`. Anchored: loop per group, compare to the last kept row. Tumbling: `dt.floor(window)` then `duplicated` (edge problem).

**Audit:** `input = output + dropped + quarantined (by reason)`; assert it; return dropped and quarantined rows.

**FX:** `merge(..., how="left", validate="many_to_one")`; EUR needs no rate; missing rate goes to quarantine with a reason; day-level rate by `dt.normalize()`.

**Time zones:** `tz_localize` = attach a zone to naive; `tz_convert` = same instant, other zone; store UTC; naive vs aware comparison raises; DST days have 23 or 25 hours; `nonexistent=` and `ambiguous=` choose how to resolve gaps; local day by converting per user zone.

**merge_asof:** both sorted by the key, `by=`, `direction="backward"`, `tolerance=`; never `nearest` for pricing (look-ahead).

**Sensitivity:** run window 3/5/10 for both rules; report rows and revenue; ask for the real retry delay; check a labelled sample.

**Quality bar:** deterministic, idempotent, reconciled, parameters visible, evidence kept.

**Pandas 3 reminders:** text columns are `str`; copy-on-write means assigning into a slice does not change the original, use `.loc[mask, col] = value` on the frame you own or `assign`.
