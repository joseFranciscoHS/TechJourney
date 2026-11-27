# Lesson: product sense and business cases - metrics, funnels, diagnosing a drop, and recommending

This lesson is self-contained. Every table is generated inside the lesson with fixed seeds, and every number shown was produced by running the code with pandas 3.0 and numpy 2.5. All data is **synthetic** (invented for teaching); no number describes a real company.

**Who it is for:** a candidate who gets a vague business question in an interview ("completed transfers dropped 8% last week, what do you do?", "how would you tell if Google Maps got better?", "applicants are declining, why?") and must produce a structured, quantitative answer in 20-30 minutes. It starts from "what is a metric" and ends with prioritization, assumptions for vague take-homes, the limits of observational analysis, and two fully worked cases.

**Example world:** a payments app. People open accounts, verify their identity, and send money to each other. The team owns an *account-opening funnel* (start sign-up, upload ID, get verified, open the account) and a *transfers* product.

## Why this gets asked

The product-sense round is usually the least prepared round. The interviewer is not looking for a single correct answer. They are looking for a repeatable method:

1. You **clarify** the question and define the metric exactly (numerator, denominator, time window).
2. You **check the data first** (is the drop real, or a logging bug or a pipeline delay?).
3. You **split** the metric until the drop localizes (time, platform, country, cohort, funnel step).
4. You **form hypotheses**, rank them by impact and likelihood, and say how you would test each.
5. You **recommend** an action with trade-offs, assumptions and a way to check you were right.

A strong answer sounds like: "Before I explain anything, let me check the number is real: does the ledger agree with the event stream, and is the last day complete? Then I will split by platform and country and by funnel step, and I will separate how much of the change comes from the mix of users and how much from the rate within each group."

## Glossary (read once, refer back)

- **Metric:** a number computed from data that tracks something you care about. Always define numerator, denominator and window.
- **North-star metric:** the single metric that best captures the value delivered to users and the business, and that the team tries to grow over the long term.
- **Input metric (driver):** a metric that moves the north star and that a team can influence directly (sign-up conversion, verification pass rate).
- **Guardrail metric:** a metric you must not make worse while improving another (fraud rate, complaint rate, latency).
- **Funnel:** an ordered list of steps users pass through. Each step has fewer users than the one before.
- **Step conversion:** users at step k+1 divided by users at step k. **Cumulative conversion:** users at step k divided by users at step 1.
- **Cohort:** a group of users sharing a start condition (they signed up in the same week).
- **Segment:** a slice of the data defined by an attribute (platform, country).
- **Mix shift:** the share of traffic changes between segments with different rates, so the overall rate changes even if no segment's own rate changed.
- **Rate change:** the rate inside a segment changed.
- **Simpson's paradox:** a trend that appears in the totals reverses or disappears in the segments (or the other way around), because of mix.
- **Logging bug:** an event is recorded wrongly or not at all, so the metric changes without the real behaviour changing.
- **Pipeline delay:** data arrives late, so the latest days look lower than they will end up.
- **Seasonality:** regular patterns (weekday, month-end, holidays).
- **Hypothesis:** a specific, testable explanation ("Android users in Poland fail at the ID-upload step after release 5.2").
- **Experiment (A/B test):** randomly assign users to treatment or control, compare outcomes. Randomization removes confounding.
- **Observational analysis:** comparing groups you did not randomize. Prone to selection bias.
- **Selection bias:** the groups differ before the treatment (users who choose a feature are more engaged anyway).
- **Counterfactual:** what would have happened without the change. You never observe it; you estimate it.
- **Assumption:** something you take as true without proof. Say it aloud, and say how you would check it.

---

# Level 1: Foundations

Goal: know what a metric is, tell north-star, input and guardrail metrics apart, and read a funnel without mixing up step and cumulative conversion.

## 1.1 What is a metric, exactly?

"Conversion went down" is not a statement until you say conversion of what, divided by what, over what window. Write metrics as a small sentence:

> **Account-opening conversion** = number of users who opened an account within 7 days of starting sign-up / number of users who started sign-up that day.

Three questions always apply: what is the **unit** (users, events, accounts), what is the **denominator** (who could have done it), and what is the **time window** (same day, within 7 days). Most "mysterious" drops are caused by a change in one of the three.

## 1.2 North-star, input and guardrail metrics for a payments app

Think of a tree. At the top is one number that says "are we delivering value?". Below are the numbers that feed it. Beside it are numbers that must not get worse.

| Kind | Example for a payments app | Why |
|---|---|---|
| North-star | Weekly users who complete at least one transfer | Captures real use, not just installs |
| Input | Sign-up to account-opened conversion | More new accounts feed the north star |
| Input | Verification pass rate | Each failed verification is a lost user |
| Input | Transfer success rate (initiated to completed) | Failed transfers frustrate users |
| Input | Time to first transfer | Early use predicts retention |
| Guardrail | Fraud losses per 1,000 transfers | Do not buy growth with fraud |
| Guardrail | Complaints or support contacts per 1,000 transfers | Do not hide failures |
| Guardrail | p95 transfer latency | Speed is part of the product |

A good habit in the interview: name the metric tree in one breath before you dive in. "Our north star is weekly users who send money. The funnel that feeds it is sign-up to account to first transfer. For guardrails I would watch fraud and complaints."

## 1.3 A funnel with five steps, by hand

A funnel lists steps in order. Here is a tiny one with round numbers so you can check the arithmetic in your head.

```python
import numpy as np
import pandas as pd

funnel = pd.DataFrame(
    {
        "step": ["visited_app", "started_signup", "uploaded_id", "verified", "account_opened"],
        "users": [10000, 4000, 3000, 2400, 2160],
    }
)
funnel["step_conversion"] = funnel["users"] / funnel["users"].shift(1)
funnel["cumulative_conversion"] = funnel["users"] / funnel["users"].iloc[0]
funnel["lost_here"] = funnel["users"].shift(1) - funnel["users"]
print(funnel)
```

<!-- output -->
```text
             step  users  step_conversion  cumulative_conversion  lost_here
0     visited_app  10000              NaN                  1.000        NaN
1  started_signup   4000             0.40                  0.400     6000.0
2     uploaded_id   3000             0.75                  0.300     1000.0
3        verified   2400             0.80                  0.240      600.0
4  account_opened   2160             0.90                  0.216      240.0
```

Read it: 4,000 of 10,000 visitors start sign-up (40% step conversion). Of the 4,000, 3,000 upload an ID (75%). Cumulative conversion at the end is 2,160 / 10,000 = 21.6%, which equals 0.40 x 0.75 x 0.80 x 0.90. The biggest absolute loss is between visit and start (6,000 users), but the *weakest step conversion after sign-up starts* is "uploaded to verified" at 80%. Which step you work on depends on what you can change: you cannot fix a visitor's intent, but you can fix a broken ID camera.

## 1.4 Check: the product of step conversions is the cumulative conversion

```python
product = funnel["step_conversion"].iloc[1:].prod()
print(product, funnel["cumulative_conversion"].iloc[-1])
assert abs(product - funnel["cumulative_conversion"].iloc[-1]) < 1e-12
```

<!-- output -->
```text
0.21600000000000005 0.216
```

If you ever see a step with more users than the previous step, something is wrong: an event is logged twice, steps are not ordered, or users enter in the middle. That is also a data check (see Level 2).

## 1.5 Warning: users versus events

A funnel should count *distinct users* (or sessions) at each step. If a user retries the upload three times and you count events, step 3 can look as large as step 2.

```python
events = pd.DataFrame(
    {
        "user": ["a", "a", "a", "b", "c", "c"],
        "step": ["started", "uploaded", "uploaded", "started", "started", "uploaded"],
    }
)
print(events.groupby("step").size())
print(events.groupby("step")["user"].nunique())
```

<!-- output -->
```text
step
started     3
uploaded    3
dtype: int64
step
started     3
uploaded    2
Name: user, dtype: int64
```

Why: `size()` counts rows (events), so "uploaded" shows 3 although only 2 users uploaded. Fix: count `nunique()` of users. State the unit out loud.

## Notes

- Define every metric as numerator / denominator / window.
- Name the tree: one north star, a few inputs, a few guardrails.
- Step conversion and cumulative conversion answer different questions.

## Level 1 self-check

- Can you define a conversion metric with numerator, denominator and window?
- Can you give a north-star, two inputs and two guardrails for a payments app?
- Can you compute step and cumulative conversion for a funnel by hand?
- Can you say why a funnel counts users and not events?

---

# Level 2: Working practitioner

Goal: diagnose a metric drop in the right order, with runnable code on a synthetic funnel; define success metrics for a new feature; measure "improvement" for an existing product.

## 2.1 The order of a diagnosis

When a metric moves, do these in order. The order matters because each step is cheaper than the next and can make the next unnecessary.

1. **Clarify and define.** Which metric, which direction, how big, since when, compared to what? Is it the number the executives see (dashboard) or a raw table?
2. **Confirm the data first.** Is the drop real? Logging bug (an event stopped firing or fires twice)? Pipeline delay (the latest day is incomplete)? A definition change? Does an independent source (the ledger, the database of record) agree?
3. **Split.** By time (is it a step or a trend?), by platform (iOS, Android, web), by country, by cohort (new versus old users, acquisition channel), by funnel step.
4. **Separate mix from rate.** How much of the change is "different users" versus "the same kinds of users behaving differently"?
5. **Check causes.** Releases and config changes (feature flags), marketing campaigns, seasonality and holidays, outages, external events (competitor, regulation, press).
6. **Hypothesize, rank, test, recommend.**

## 2.2 The synthetic funnel dataset

We generate daily counts for 9 segments (3 platforms x 3 countries) over 21 days starting 2026-03-01. A release ships on day 11 (2026-03-11). A marketing campaign at the same time adds web traffic in two countries, and web users convert less. In addition, **one segment has a real problem**. We do not say which one yet. The last day (2026-03-21) is loaded only for the first 9 hours (a pipeline delay).

```python
rng = np.random.default_rng(0)

platforms = ["ios", "android", "web"]
countries = ["ES", "PL", "DE"]
daily_traffic = {  # users starting sign-up per day, before the release
    ("ios", "ES"): 300, ("android", "ES"): 250, ("web", "ES"): 150,
    ("ios", "PL"): 120, ("android", "PL"): 200, ("web", "PL"): 80,
    ("ios", "DE"): 200, ("android", "DE"): 120, ("web", "DE"): 160,
}
step_probs = {  # P(upload | start), P(verified | upload), P(open | verified)
    "ios": (0.80, 0.85, 0.92),
    "android": (0.78, 0.85, 0.90),
    "web": (0.65, 0.80, 0.88),
}
country_upload_adj = {"ES": 0.00, "PL": -0.02, "DE": 0.02}

dates = pd.date_range("2026-03-01", periods=21, freq="D")
release_day = pd.Timestamp("2026-03-11")
rows = []
for d in dates:
    for (plat, ctry), base in daily_traffic.items():
        lam = base
        if d >= release_day and plat == "web" and ctry in ("ES", "DE"):
            lam = base * 1.8  # campaign adds low-converting web traffic
        started = rng.poisson(lam)
        p_up, p_ver, p_open = step_probs[plat]
        p_up = p_up + country_upload_adj[ctry]
        if d >= release_day and plat == "android" and ctry == "PL":
            p_up = 0.45  # the real problem: ID upload fails after the release
        up = rng.binomial(started, p_up)
        ver = rng.binomial(up, p_ver)
        opened = rng.binomial(ver, p_open)
        rows.append([d, plat, ctry, started, up, ver, opened, 24])

funnel_daily = pd.DataFrame(
    rows, columns=["date", "platform", "country", "started", "uploaded", "verified", "opened", "loaded_hours"]
)

# pipeline delay on the last day: only 9 hours loaded, and later steps lag even more
last = funnel_daily["date"] == dates[-1]
funnel_daily.loc[last, "loaded_hours"] = 9
for col in ["started", "uploaded", "verified"]:
    funnel_daily.loc[last, col] = rng.binomial(funnel_daily.loc[last, col].to_numpy(), 9 / 24)
funnel_daily.loc[last, "opened"] = rng.binomial(funnel_daily.loc[last, "opened"].to_numpy(), 0.2)
# keep the funnel ordered (a later step never exceeds an earlier one) after the thinning
funnel_daily.loc[last, "uploaded"] = np.minimum(funnel_daily.loc[last, "uploaded"], funnel_daily.loc[last, "started"])
funnel_daily.loc[last, "verified"] = np.minimum(funnel_daily.loc[last, "verified"], funnel_daily.loc[last, "uploaded"])
funnel_daily.loc[last, "opened"] = np.minimum(funnel_daily.loc[last, "opened"], funnel_daily.loc[last, "verified"])

print(funnel_daily.shape)
print(funnel_daily.head(4))
print(funnel_daily.tail(3))
```

<!-- output -->
```text
(189, 8)
        date platform country  started  uploaded  verified  opened  loaded_hours
0 2026-03-01      ios      ES      307       245       204     183            24
1 2026-03-01  android      ES      252       188       165     147            24
2 2026-03-01      web      ES      155       103        74      64            24
3 2026-03-01      ios      PL      125        99        88      80            24
          date platform country  started  uploaded  verified  opened  loaded_hours
186 2026-03-21      ios      DE       84        64        54      17             9
187 2026-03-21  android      DE       43        32        27      13             9
188 2026-03-21      web      DE       95        67        45      29             9
```

Grain: one row per (date, platform, country). Every metric below is a ratio of sums over these rows - never an average of the daily row-level rates (average of averages gives wrong answers when segments have different sizes).

## 2.3 Step 1 of the diagnosis: confirm the data

Three cheap checks: completeness of the latest day, funnel monotonicity (a later step can never exceed an earlier step), and duplicates.

```python
checks = {}
checks["duplicate_keys"] = int(funnel_daily.duplicated(["date", "platform", "country"]).sum())
checks["negative_or_null"] = int((funnel_daily[["started", "uploaded", "verified", "opened"]].isna() | (funnel_daily[["started", "uploaded", "verified", "opened"]] < 0)).sum().sum())
mono_bad = ~((funnel_daily["started"] >= funnel_daily["uploaded"]) & (funnel_daily["uploaded"] >= funnel_daily["verified"]) & (funnel_daily["verified"] >= funnel_daily["opened"]))
checks["funnel_order_violations"] = int(mono_bad.sum())
print(checks)

by_day = funnel_daily.groupby("date").agg(started=("started", "sum"), opened=("opened", "sum"), hours=("loaded_hours", "min"))
by_day["open_rate"] = by_day["opened"] / by_day["started"]
print(by_day.tail(4))
print("median started on complete days:", by_day.loc[by_day["hours"] == 24, "started"].median())
```

<!-- output -->
```text
{'duplicate_keys': 0, 'negative_or_null': 0, 'funnel_order_violations': 0}
            started  opened  hours  open_rate
date                                         
2026-03-18     1788     950     24   0.531320
2026-03-19     1804     983     24   0.544900
2026-03-20     1819     960     24   0.527763
2026-03-21      621     170      9   0.273752
median started on complete days: 1715.0
```

The first print shows zero duplicates, zero null or negative values and zero funnel-order violations, so the table is structurally sound. The last day has `hours = 9`: only part of the day is loaded, and the conversion is low because users who started cannot have finished yet. Judging by that day would be a classic error. Decision: **exclude incomplete days** and say so.

```python
complete = funnel_daily[funnel_daily["loaded_hours"] == 24].copy()
complete["period"] = np.where(complete["date"] < release_day, "before", "after")
print(complete.groupby("period")["date"].agg(["min", "max", "nunique"]))
```

<!-- output -->
```text
              min        max  nunique
period                               
after  2026-03-11 2026-03-20       10
before 2026-03-01 2026-03-10       10
```

Now each period is 10 complete days. (If you only have one period, compare the same weekdays: here both periods have 10 days; in general compare the same number of each weekday to avoid seasonality.)

## 2.4 Step 2: the overall change, then splits

```python
def rate(df, num="opened", den="started"):
    return df[num].sum() / df[den].sum()

overall = complete.groupby("period").apply(lambda g: pd.Series({"started": g["started"].sum(), "opened": g["opened"].sum(), "open_rate": rate(g)}), include_groups=False)
print(overall)
R0 = overall.loc["before", "open_rate"]
R1 = overall.loc["after", "open_rate"]
print("change in points:", round((R1 - R0) * 100, 2))
```

<!-- output -->
```text
        started  opened  open_rate
period                            
after   18302.0  9879.0   0.539777
before  15978.0  9121.0   0.570847
change in points: -3.11
```

Now split by platform and by country. A good split table shows, per group, the volume share and the rate in both periods:

```python
def split_table(df, col):
    g = df.groupby([col, "period"]).agg(started=("started", "sum"), opened=("opened", "sum")).reset_index()
    g["rate"] = g["opened"] / g["started"]
    wide = g.pivot(index=col, columns="period", values=["started", "rate"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide["share_before"] = wide["started_before"] / wide["started_before"].sum()
    wide["share_after"] = wide["started_after"] / wide["started_after"].sum()
    wide["rate_change_pts"] = (wide["rate_after"] - wide["rate_before"]) * 100
    return wide[["share_before", "share_after", "rate_before", "rate_after", "rate_change_pts"]].round(3)

print(split_table(complete, "platform"))
print(split_table(complete, "country"))
```

<!-- output -->
```text
          share_before  share_after  rate_before  rate_after  rate_change_pts
platform                                                                     
android          0.353        0.311        0.597       0.511           -8.614
ios              0.399        0.340        0.621       0.640            1.917
web              0.248        0.349        0.453       0.468            1.472
         share_before  share_after  rate_before  rate_after  rate_change_pts
country                                                                     
DE              0.299        0.334        0.579       0.563           -1.673
ES              0.449        0.446        0.573       0.570           -0.317
PL              0.253        0.220        0.557       0.444          -11.274
```

Read both tables. In the platform table, the web share goes up (the campaign), and web converts less, so part of the overall decline is just mix. Android's own rate also falls. In the country table, Poland's rate falls by 11 points while the other countries move by less than 2. The campaign shows up in the platform table (web share rises from 24.8% to 34.9%), not in the country shares. A single split cannot tell which story is the real one. We need the two-way view.

## 2.5 Step 3: the two-way split and the funnel step

```python
seg = complete.groupby(["platform", "country", "period"]).agg(started=("started", "sum"), uploaded=("uploaded", "sum"), verified=("verified", "sum"), opened=("opened", "sum")).reset_index()
seg["upload_rate"] = seg["uploaded"] / seg["started"]
seg["verify_rate"] = seg["verified"] / seg["uploaded"]
seg["open_rate"] = seg["opened"] / seg["verified"]
seg["end_to_end"] = seg["opened"] / seg["started"]
wide = seg.pivot(index=["platform", "country"], columns="period", values=["upload_rate", "verify_rate", "open_rate", "end_to_end"])
change = (wide.xs("after", axis=1, level=1) - wide.xs("before", axis=1, level=1)) * 100
print(change.round(1).sort_values("end_to_end"))
```

<!-- output -->
```text
                  upload_rate  verify_rate  open_rate  end_to_end
platform country                                                 
android  PL             -32.2         -0.2        0.7       -24.9
         DE               1.0         -1.4       -1.5        -1.3
web      DE              -0.3          2.8       -0.7         1.0
ios      DE               0.1          2.2       -0.9         1.1
android  ES              -0.2          0.1        2.2         1.3
web      ES              -0.0          1.1        1.6         1.4
ios      ES               1.1          1.8       -0.1         2.1
web      PL               4.2         -0.2       -1.0         2.3
ios      PL               0.9          2.3        0.7         2.8
```

Which segment and which step stand out? Sort by the end-to-end change: one row has a large negative change, and the column that carries it is `upload_rate`: that is the funnel step where the loss happens. The other segments move by small amounts that look like noise. This is "localizing" a drop: one platform, one country, one step.

How do we know the small changes are noise? A segment's rate on a few thousand users has sampling noise. An approximate standard error for a proportion is sqrt(p(1-p)/n). Check the size for a typical segment and compare with the large change:

```python
def se_points(p, n):
    return 100 * (p * (1 - p) / n) ** 0.5

tmp = seg.pivot(index=["platform", "country"], columns="period", values=["end_to_end", "started"])
tmp["se_before_pts"] = [se_points(p, n) for p, n in zip(tmp[("end_to_end", "before")], tmp[("started", "before")])]
tmp["se_after_pts"] = [se_points(p, n) for p, n in zip(tmp[("end_to_end", "after")], tmp[("started", "after")])]
tmp["z_of_change"] = (tmp[("end_to_end", "after")] - tmp[("end_to_end", "before")]) * 100 / (tmp["se_before_pts"] ** 2 + tmp["se_after_pts"] ** 2) ** 0.5
print(tmp["z_of_change"].round(1).sort_values())
```

<!-- output -->
```text
platform  country
android   PL        -16.4
          DE         -0.7
ios       DE          0.7
web       DE          0.7
          ES          0.9
          PL          0.9
android   ES          1.0
ios       PL          1.4
          ES          1.7
Name: z_of_change, dtype: float64
```

A z-score around 2 or less in magnitude is within normal noise for a single comparison; one segment stands far outside. Remember that with 9 segments you expect one or two to land near |z| = 2 by chance - another reason to look at the funnel step as well.

## 2.6 Step 4: mix shift versus rate change (the decomposition)

The overall rate is a weighted average of segment rates: R = sum over segments of (weight w_s) x (rate r_s), where w_s is the segment's share of starters. Between two periods:

Delta R = sum (w1 - w0) x (r0 - R0) [mix effect] + sum w0 x (r1 - r0) [rate effect] + sum (w1 - w0) x (r1 - r0) [interaction]

- The mix effect asks: did traffic move toward segments with lower or higher baseline rates? (Subtracting R0 centers it, which is valid because the weights each sum to 1; it does not change the total and makes each segment's term interpretable: moving traffic into a below-average segment is negative.)
- The rate effect asks: holding the old mix, how much did each segment's own rate change?
- The interaction is the small remainder (both change together).

The three pieces add exactly to the total change, which is the invariant we assert.

```python
def decompose(df, seg_cols, num="opened", den="started"):
    g = df.groupby(seg_cols + ["period"]).agg(n=(den, "sum"), k=(num, "sum")).reset_index()
    a = g[g["period"] == "before"].set_index(seg_cols)
    b = g[g["period"] == "after"].set_index(seg_cols)
    out = pd.DataFrame({"n0": a["n"], "n1": b["n"], "k0": a["k"], "k1": b["k"]}).fillna(0)
    out["w0"] = out["n0"] / out["n0"].sum()
    out["w1"] = out["n1"] / out["n1"].sum()
    out["r0"] = out["k0"] / out["n0"]
    out["r1"] = out["k1"] / out["n1"]
    R0_ = out["k0"].sum() / out["n0"].sum()
    R1_ = out["k1"].sum() / out["n1"].sum()
    out["mix"] = (out["w1"] - out["w0"]) * (out["r0"] - R0_)
    out["rate"] = out["w0"] * (out["r1"] - out["r0"])
    out["interaction"] = (out["w1"] - out["w0"]) * (out["r1"] - out["r0"])
    total = R1_ - R0_
    assert abs(out[["mix", "rate", "interaction"]].sum().sum() - total) < 1e-12, "decomposition does not add up"
    return out, total

dec, total_change = decompose(complete, ["platform", "country"])
summary_dec = dec[["mix", "rate", "interaction"]].sum()
print("total change (points):", round(total_change * 100, 2))
print((summary_dec * 100).round(2))
print((dec[["w0", "w1", "r0", "r1", "mix", "rate", "interaction"]] * 100).round(2).sort_values("rate"))
```

<!-- output -->
```text
total change (points): -3.11
mix           -1.55
rate          -1.90
interaction    0.34
dtype: float64
                     w0     w1     r0     r1   mix  rate  interaction
platform country                                                     
android  PL       12.59  11.16  58.40  33.53 -0.02 -3.13         0.36
         DE        7.25   6.51  62.64  61.33 -0.04 -0.10         0.01
web      DE        9.91  15.64  46.94  47.97 -0.58  0.10         0.06
         PL        5.08   4.32  44.46  46.78  0.10  0.12        -0.02
ios      DE       12.72  11.22  63.80  64.85 -0.10  0.13        -0.02
web      ES        9.84  14.96  44.12  45.54 -0.66  0.14         0.07
android  ES       15.44  13.44  59.46  60.80 -0.05  0.21        -0.03
ios      PL        7.59   6.52  58.83  61.61 -0.02  0.21        -0.03
         ES       19.57  16.23  62.20  64.34 -0.17  0.42        -0.07
```

How to read it: the first line is the total change in percentage points. The `mix` row says how much of it is explained by the campaign shifting traffic to lower-converting web segments. The `rate` row says how much comes from real within-segment changes. In the table, the segment with the most negative `rate` value is where the real problem is; the segments with negative `mix` are the web segments that received the extra traffic (their own rates did not change, so their `rate` terms are close to zero).

Localizing, quantified: what would the overall rate have been if the problem segment had kept its old rate?

```python
worst = dec["rate"].idxmin()
share_of_total_change = (dec.loc[worst, "rate"] + dec.loc[worst, "interaction"]) / total_change
counterfactual = dec.copy()
counterfactual.loc[worst, "r1"] = counterfactual.loc[worst, "r0"]
R1_cf = (counterfactual["w1"] * counterfactual["r1"]).sum()
print("segment:", worst)
print("rate + interaction of that segment, as a share of the total change:", round(share_of_total_change, 3))
print("sum of rate effects of all the other segments (points):", round(float((dec["rate"].sum() - dec.loc[worst, "rate"]) * 100), 2))
print("overall after (actual):", round(R1, 4), " (if that segment had not changed):", round(R1_cf, 4), " before:", round(R0, 4))
```

<!-- output -->
```text
segment: ('android', 'PL')
rate + interaction of that segment, as a share of the total change: 0.894
sum of rate effects of all the other segments (points): 1.24
overall after (actual): 0.5398  (if that segment had not changed): 0.5675  before: 0.5708
```

Two conclusions follow. First, the problem is localized to one platform and country at one funnel step: that segment's rate and interaction terms account for about 89% of the total change, and without it the overall rate would be almost unchanged (56.8% against 57.1%). Second, there are two opposing smaller forces: the campaign's mix effect (-1.55 points; more users, but lower-converting ones) and small positive rate changes elsewhere (+1.2 points in total, each within normal noise, so do not celebrate them). Presenting everything as one number would mislead the team into reverting a successful campaign, or into ignoring a real bug.

## 2.7 Step 5: causes and the timeline

Once you have the segment, check what happened to it: the release notes (which build is on Android, which countries), feature flags, an ID-verification vendor change, an outage, a holiday. A useful picture is the daily rate for the segment against the rest:

```python
daily_seg = complete.assign(is_problem=(complete["platform"] == worst[0]) & (complete["country"] == worst[1]))
tl = daily_seg.groupby(["date", "is_problem"]).apply(lambda g: g["uploaded"].sum() / g["started"].sum(), include_groups=False).unstack()
tl.columns = ["rest_upload_rate", "problem_upload_rate"]
print(tl.round(3).iloc[[0, 4, 8, 9, 10, 11, 14, 19]])
```

<!-- output -->
```text
            rest_upload_rate  problem_upload_rate
date                                             
2026-03-01             0.739                0.692
2026-03-05             0.752                0.735
2026-03-09             0.750                0.749
2026-03-10             0.751                0.772
2026-03-11             0.758                0.495
2026-03-12             0.735                0.409
2026-03-15             0.738                0.380
2026-03-20             0.721                0.414
```

The problem segment's upload rate steps down on the release date (the 11th), while the rest of the funnel does not. A sudden step on a known date points at a release or config change; a gradual slope points at a trend (competition, seasonality, product-market change); a weekly sawtooth points at weekday seasonality.

## 2.8 Success metrics for a new feature

Question: "We launch a split-the-bill feature. How do you know it worked?" Build the answer in layers:

1. **Goal of the feature:** what user problem and what business outcome (more transfers between friends, retention).
2. **Adoption:** share of eligible users who try it within 7 days.
3. **Engagement and repeat use:** share who use it again; uses per active user.
4. **Outcome:** incremental transfers per user versus a control (the main number), and retention at 30 days.
5. **Guardrails:** failed transfers, support contacts, fraud or disputes per 1,000 transfers, latency.
6. **Counterfactual:** a holdout group or staged rollout, not "before versus after".
7. **Decision rule written in advance:** "ship to everyone if incremental transfers per user are at least +X% and no guardrail worsens by more than Y".

Do not use adoption alone as success: a feature can be used a lot and add nothing (it just moves transfers that would have happened anyway). That is the difference between *usage* and *incremental value*.

## 2.9 Measuring "improvement" for an existing product (the Google-Maps-style question)

"How would you measure whether Google Maps has improved?" The trap is jumping to engagement. Instead, start from the user's job: get to a place reliably and quickly.

- **Task success:** trip completed without re-routing or abandoning; arrival at the intended place.
- **Accuracy:** ETA error (predicted versus actual time), wrong-turn or reroute rate, place data correctness (is the shop open when the map says so?).
- **Efficiency:** time to find the destination, taps per search.
- **Satisfaction:** explicit ratings, but biased toward extremes; use a sample, not only volunteers.
- **Guardrails:** crashes, battery use, latency, safety incidents.
- **Segments:** driving versus walking versus transit, new versus experienced users, regions with good versus poor map coverage.

Engagement (time in app) is a poor metric for a navigation tool: a better app can reduce time spent. Computing an accuracy metric looks like this on a synthetic example of ETA errors:

```python
rng2 = np.random.default_rng(1)
n_trips = 2000
actual = rng2.gamma(shape=6, scale=5, size=n_trips) + 5  # minutes
old_eta = actual * rng2.normal(1.00, 0.20, size=n_trips)
new_eta = actual * rng2.normal(1.00, 0.14, size=n_trips)
def mape(pred, true):
    return float(np.mean(np.abs(pred - true) / true))
def p90_abs_err(pred, true):
    return float(np.percentile(np.abs(pred - true), 90))
print({"old MAPE": round(mape(old_eta, actual), 3), "new MAPE": round(mape(new_eta, actual), 3)})
print({"old p90 abs error (min)": round(p90_abs_err(old_eta, actual), 1), "new p90 abs error (min)": round(p90_abs_err(new_eta, actual), 1)})
```

<!-- output -->
```text
{'old MAPE': 0.16, 'new MAPE': 0.112}
{'old p90 abs error (min)': 11.9, 'new p90 abs error (min)': 8.3}
```

Report a typical error (MAPE) and a tail error (p90): users remember the bad ETA, not the average one. Then say how you would check it was not a mix effect: compare within the same trip lengths and regions.

## Warnings at this level

**Warning 1: reading only the aggregate.** The overall rate fell, but the reason is partly mix. A tiny example where *no segment gets worse* and the total still falls:

```python
simpson = pd.DataFrame(
    {
        "segment": ["mobile", "web", "mobile", "web"],
        "period": ["before", "before", "after", "after"],
        "started": [900, 100, 300, 700],
        "opened": [540, 30, 180, 224],
    }
)
simpson["rate"] = simpson["opened"] / simpson["started"]
print(simpson)
print(simpson.groupby("period")[["opened", "started"]].sum().assign(rate=lambda d: d["opened"] / d["started"]))
```

<!-- output -->
```text
  segment  period  started  opened  rate
0  mobile  before      900     540  0.60
1     web  before      100      30  0.30
2  mobile   after      300     180  0.60
3     web   after      700     224  0.32
        opened  started   rate
period                        
after      404     1000  0.404
before     570     1000  0.570
```

Mobile stays at 60% and web goes from 30% to 32%, yet the total falls from 57% to 40.4% because web traffic went from 10% to 70% of the volume. Fix: always show the volume shares next to the rates, and decompose into mix and rate (2.6).

**Warning 2: judging an incomplete day.** The last day in our data is 9 hours loaded.

```python
partial = funnel_daily[funnel_daily["date"] == dates[-1]]
print("started:", int(partial["started"].sum()), "opened:", int(partial["opened"].sum()), "rate:", round(partial["opened"].sum() / partial["started"].sum(), 3))
```

<!-- output -->
```text
started: 621 opened: 170 rate: 0.274
```

The rate printed (about 27%) is far below the normal range of 53-57%, but nothing is wrong with the product: the later steps lag. Fix: filter on completeness (`loaded_hours`), or compare only cohorts old enough to have finished the funnel (a "7-day conversion" needs 7 days).

**Warning 3: an average of daily rates.** Averaging row-level rates weights a 80-user segment the same as a 300-user one.

```python
by_seg_period = complete[complete["period"] == "after"].copy()
by_seg_period["row_rate"] = by_seg_period["opened"] / by_seg_period["started"]
print("mean of row rates:", round(by_seg_period["row_rate"].mean(), 4), " ratio of sums:", round(by_seg_period["opened"].sum() / by_seg_period["started"].sum(), 4))
```

<!-- output -->
```text
mean of row rates: 0.5412  ratio of sums: 0.5398
```

The two numbers differ (slightly here, more when segment sizes are more uneven). The right number is the ratio of sums, because it is what "share of starters who opened" means. Fix: sum the numerator and the denominator, then divide.

**Warning 4: confusing the timeline with the cause.** A drop on the same day as a release is a clue, not a proof: the campaign started the same day. The segment analysis separates them: the web segments did not change their rate, but the Android Poland segment did. Fix: use the timeline to *generate* hypotheses and the segmentation (or an experiment) to *test* them.

## Notes

- Check the data before explaining the movement.
- Always show shares next to rates.
- Compare complete periods, with the same weekdays.
- Sums over sums, never means of rates.

## Level 2 self-check

- Can you list the six steps of a diagnosis in order?
- Can you name two data problems that look like a real drop?
- Can you explain mix shift versus rate change with the formula?
- Can you say why adoption alone is not a success metric for a feature?
- Can you propose three metrics for "Maps got better" that are not time spent in the app?

---

# Level 3: Senior / Lead

Goal: prioritize hypotheses, write explicit assumptions, know what an experiment can prove that an observational analysis cannot, present a recommendation with trade-offs, and work two complete cases.

## 3.1 Prioritizing hypotheses: impact times likelihood

After the diagnosis you usually have more candidate explanations than time. Score each on three things: **impact** (if true, how much of the problem it explains), **likelihood** (how probable it is, given the evidence so far), and **effort/cost to test**. Rank by impact x likelihood, break ties with cost.

```python
hyp = pd.DataFrame(
    {
        "hypothesis": [
            "Android camera/ID upload broke in release 5.2 (PL only)",
            "ID vendor outage in Poland",
            "Marketing campaign brings lower-intent web users",
            "Seasonality (spring holidays)",
            "Competitor promotion in Poland",
            "Logging change double-counts starts",
        ],
        "impact_share": [0.60, 0.50, 0.25, 0.10, 0.20, 0.30],  # fraction of the drop it would explain if true
        "likelihood": [0.60, 0.15, 0.90, 0.20, 0.10, 0.05],   # evidence so far
        "test_cost_hours": [2, 4, 1, 3, 8, 1],
    }
)
hyp["score"] = hyp["impact_share"] * hyp["likelihood"]
hyp["score_per_hour"] = hyp["score"] / hyp["test_cost_hours"]
print(hyp.sort_values("score", ascending=False).round(3).to_string(index=False))
```

<!-- output -->
```text
                                             hypothesis  impact_share  likelihood  test_cost_hours  score  score_per_hour
Android camera/ID upload broke in release 5.2 (PL only)          0.60        0.60                2  0.360           0.180
       Marketing campaign brings lower-intent web users          0.25        0.90                1  0.225           0.225
                             ID vendor outage in Poland          0.50        0.15                4  0.075           0.019
                          Seasonality (spring holidays)          0.10        0.20                3  0.020           0.007
                         Competitor promotion in Poland          0.20        0.10                8  0.020           0.003
                    Logging change double-counts starts          0.30        0.05                1  0.015           0.015
```

These scores are judgments, not measurements; say so. The point is the ordering and the argument: the Android upload hypothesis and the campaign top the list, the vendor outage can be ruled out with the vendor's status page and our own error logs, and a logging double-count is unlikely given the funnel monotonicity check passed. Sorting by `score_per_hour` puts the one-hour campaign check first; decide whether you want the biggest explanation first or the cheapest elimination first and say which.

## 3.2 Explicit assumptions for a vague take-home or case

A prompt like "Use this dataset to tell us how to grow the product" is deliberately vague. Do not start coding. Write a short assumptions block and send it (or read it aloud) before you begin. Template:

1. **Objective:** the one metric I am trying to move, and the time horizon.
2. **Definitions:** what counts as an "active user", a "conversion", a "week".
3. **Data assumptions:** what each table means (grain), what is missing, which timestamps are in UTC.
4. **Scope:** what I will not do (no causal claims; no modelling of seasonality beyond weekday).
5. **Method:** the 2-3 analyses I will run, in order.
6. **Checks:** how I will validate (row counts, invariants, independent source).
7. **Decision framing:** what decision this analysis is meant to support and what would change my recommendation.

Example for a take-home on "new users are not becoming active": *Objective: raise the share of new users who complete a transfer within 14 days. Definitions: "new user" = account opened in the period; "active" = at least one completed transfer. Assumptions: timestamps are UTC; the transfers table includes failed transfers flagged by status; users in the dataset are a complete cohort, not a sample. Scope: descriptive and diagnostic only; no causal claim without an experiment. Method: funnel by cohort, split by channel and country, then the mix and rate decomposition. Checks: reconcile completed transfers against the ledger.* Writing this is itself a scored behavior: interviewers see that you will not silently answer a different question.

## 3.3 Experiment versus observational analysis: why the difference matters

"Users who used the new split-the-bill feature sent 40% more money than those who did not." Can we say the feature caused it? Not from this comparison, because people who choose the feature are different people. We can show this with a simulation where we **know** the true effect.

```python
rng3 = np.random.default_rng(42)
n_users = 20000
engagement = rng3.normal(0, 1, n_users)                   # latent trait: how engaged the user already is
baseline_transfers = np.exp(0.9 + 0.5 * engagement)       # expected monthly transfers without the feature
true_effect = 0.5                                         # the feature truly adds 0.5 transfers per month
p_adopt = 1 / (1 + np.exp(-(engagement * 1.5 - 0.5)))      # engaged users adopt more often

# observational world: people choose
adopt_obs = rng3.random(n_users) < p_adopt
y_obs = rng3.poisson(baseline_transfers + true_effect * adopt_obs)
naive = y_obs[adopt_obs].mean() - y_obs[~adopt_obs].mean()

# experiment world: coin flip decides who gets the feature
adopt_rct = rng3.random(n_users) < 0.5
y_rct = rng3.poisson(baseline_transfers + true_effect * adopt_rct)
rct = y_rct[adopt_rct].mean() - y_rct[~adopt_rct].mean()

print({"true_effect": true_effect, "naive_observational": round(float(naive), 2), "randomized": round(float(rct), 2)})
```

<!-- output -->
```text
{'true_effect': 0.5, 'naive_observational': 2.02, 'randomized': 0.43}
```

The observational comparison overstates the effect by a large factor, because adopters were already high-engagement users (selection bias). The randomized comparison lands close to the true value (0.43 against 0.5; the gap is sampling noise). Interview rules:

- **If you can randomize, do** (or stage the rollout with a holdout). The estimate is causal and the noise is quantifiable.
- **If you cannot,** compare like with like: match or stratify on pre-period behaviour, use difference-in-differences (change over time versus a comparable group), or an instrument; and say plainly that the estimate may still be biased by anything you cannot observe.
- **Always state the limit:** "this shows association; a holdout would show causation".
- **Experiment limits too:** novelty effects, interference between users (friends affect each other), too short to see retention, and sample size needed for small effects.

## 3.4 Presenting a recommendation with trade-offs

Structure: **answer first**, then evidence, then options, then risks, then next step.

1. **Headline (one sentence):** "The 3-point drop is mostly one bug on Android in Poland; fix it, and keep the web campaign."
2. **Evidence (three numbers):** share of the drop localized, the funnel step, the counterfactual.
3. **Options with trade-offs:** (A) hotfix now: fast, small risk; (B) roll back the release: safe, loses other features; (C) wait for the next release: cheap, keeps the loss for weeks. Give the cost of each in the metric ("each day of delay is about N lost accounts").
4. **Recommendation + why.**
5. **What I'm unsure about** and what would change my mind.
6. **How we will know it worked:** the metric, the expected recovery, the date to check.

Computing the cost of delay turns the options into a decision. Using the segment from section 2.5:

```python
seg_after = seg[(seg["period"] == "after") & (seg["platform"] == worst[0]) & (seg["country"] == worst[1])].iloc[0]
seg_before = seg[(seg["period"] == "before") & (seg["platform"] == worst[0]) & (seg["country"] == worst[1])].iloc[0]
daily_starters_after = seg_after["started"] / 10
r_before, r_after = seg_before["end_to_end"], seg_after["end_to_end"]
lost_per_day = daily_starters_after * (r_before - r_after)
print({"daily_starters": round(float(daily_starters_after), 1), "rate_before": round(float(r_before), 3), "rate_after": round(float(r_after), 3), "accounts_lost_per_day": round(float(lost_per_day), 1)})
for days_delay in (2, 7, 21):
    print(f"{days_delay:>2} days of delay -> about {lost_per_day * days_delay:,.0f} accounts not opened")
```

<!-- output -->
```text
{'daily_starters': 204.3, 'rate_before': 0.584, 'rate_after': 0.335, 'accounts_lost_per_day': 50.8}
 2 days of delay -> about 102 accounts not opened
 7 days of delay -> about 356 accounts not opened
21 days of delay -> about 1,067 accounts not opened
```

"A hotfix this week saves about this many accounts compared to waiting for the next release" is a sentence the team can act on. Note the assumption inside: the traffic stays at the current level and that a fix returns the old rate.

## 3.5 Worked case A: "completed transfers fell about 10% in three days"

This is a dialogue-style walkthrough. All numbers come from the code in this section (synthetic data, fixed seed).

**Interviewer:** Completed transfers on our dashboard fell about 10% in the last three days. What do you do?

**You (clarify):** Which metric - the dashboard count of `transfer_completed` events, or the ledger? Compared to what - same weekdays last week? Everywhere or only some places? Let me first look at the data.

We build 28 days of daily completed transfers from two independent sources: the event stream (from the app) and the ledger (the database of record). The weekday pattern is strong (Fridays high, Sundays low). The event stream loses events on the last three days.

```python
rng4 = np.random.default_rng(7)
days = pd.date_range("2026-04-01", periods=28, freq="D")
weekday_factor = np.array([1.00, 1.00, 1.02, 1.05, 1.18, 0.90, 0.80])
true_counts = np.round(10000 * weekday_factor[days.dayofweek] * (1 + rng4.normal(0, 0.015, 28))).astype(int)
ledger = true_counts.copy()
events = true_counts.copy()
events[-3:] = np.round(events[-3:] * 0.88).astype(int)  # logging bug in the new app build
transfers = pd.DataFrame({"date": days, "weekday": days.day_name(), "events": events, "ledger": ledger})
transfers["events_vs_ledger"] = transfers["events"] / transfers["ledger"]
print(transfers.tail(6).to_string(index=False))
```

<!-- output -->
```text
      date  weekday  events  ledger  events_vs_ledger
2026-04-23 Thursday   10300   10300          1.000000
2026-04-24   Friday   11848   11848          1.000000
2026-04-25 Saturday    9021    9021          1.000000
2026-04-26   Sunday    7021    7978          0.880045
2026-04-27   Monday    8467    9622          0.879963
2026-04-28  Tuesday    8729    9919          0.880028
```

**You (confirm the data first):** the event stream and the ledger agree until three days ago; then events are about 12% below the ledger. If the real behaviour had dropped, the ledger would have dropped too.

```python
def pct_change_vs_last_week(series):
    return (series.iloc[-3:].to_numpy() / series.iloc[-10:-7].to_numpy() - 1) * 100

print("events vs same weekdays last week (%):", pct_change_vs_last_week(transfers["events"]).round(1))
print("ledger vs same weekdays last week (%):", pct_change_vs_last_week(transfers["ledger"]).round(1))
print("events/ledger ratio over the first 25 days (mean):", round((transfers["events"].iloc[:25] / transfers["ledger"].iloc[:25]).mean(), 4))
print("events/ledger ratio on the last 3 days:", (transfers["events_vs_ledger"].iloc[-3:]).round(3).to_numpy())
```

<!-- output -->
```text
events vs same weekdays last week (%): [ -9.7 -13.7 -10.2]
ledger vs same weekdays last week (%): [ 2.7 -1.9  2. ]
events/ledger ratio over the first 25 days (mean): 1.0
events/ledger ratio on the last 3 days: [0.88 0.88 0.88]
```

**Interviewer:** So there is no real drop?

**You:** The dashboard drop is mostly a logging problem: the ledger moved by about plus or minus a couple of percent against the same weekdays last week, which is normal noise on a strong weekday pattern, while the events fell by about 10% or more. I would not change the product; I would tell the data owners that `transfer_completed` is under-reported since the last app build, ask which build, and check whether the event schema changed. I would also say I cannot exclude a small real change; the ledger noise level is a couple of percent, so changes smaller than that would not be visible in three days. Next, I would check whether any downstream metric (conversion to first transfer, retention) used the broken event in the last three days and annotate those numbers.

What this case shows: (1) a clear definition, (2) a reconciliation with an independent source, (3) a comparison with the same weekdays, (4) a decision (do not "fix" the product), (5) a follow-up on dependent metrics.

## 3.6 Worked case B: "applications to open an account are declining"

**Interviewer:** New account applications have declined for a few weeks. Why, and what do you recommend?

This is a top-of-funnel *volume* problem, not a conversion problem; the decomposition is by acquisition channel. We use a synthetic weekly table.

```python
weeks = pd.date_range("2026-01-05", periods=8, freq="W-MON")
channels = ["paid_search", "social", "referral", "organic", "partners"]
base = {"paid_search": 4200, "social": 3000, "referral": 1800, "organic": 2600, "partners": 900}
rng5 = np.random.default_rng(11)
rows5 = []
for i, w in enumerate(weeks):
    for ch in channels:
        mult = 1.0
        if ch == "paid_search" and i >= 4:
            mult = 0.78            # budget cut + rising cost per click
        if ch == "referral" and i >= 5:
            mult = 0.90            # referral bonus reduced
        if ch == "organic":
            mult = 1.0 - 0.01 * i  # slow seasonal erosion
        rows5.append([w, ch, int(rng5.poisson(base[ch] * mult))])
apps = pd.DataFrame(rows5, columns=["week", "channel", "applications"])
wide5 = apps.pivot(index="week", columns="channel", values="applications")
wide5["total"] = wide5.sum(axis=1)
print(wide5)
```

<!-- output -->
```text
channel     organic  paid_search  partners  referral  social  total
week                                                               
2026-01-05     2713         4115       889      1721    3016  12454
2026-01-12     2626         4231       905      1821    2932  12515
2026-01-19     2543         4172       849      1854    2955  12373
2026-01-26     2374         4187       886      1865    3028  12340
2026-02-02     2389         3366       935      1795    2974  11459
2026-02-09     2506         3244       840      1616    2911  11117
2026-02-16     2414         3361       899      1556    3053  11283
2026-02-23     2455         3225       843      1613    3112  11248
```

**You (size the problem):** compare the last four weeks with the first four.

```python
first4 = apps[apps["week"] < weeks[4]].groupby("channel")["applications"].sum()
last4 = apps[apps["week"] >= weeks[4]].groupby("channel")["applications"].sum()
chg = pd.DataFrame({"first4": first4, "last4": last4})
chg["change"] = chg["last4"] - chg["first4"]
chg["pct"] = (chg["change"] / chg["first4"] * 100).round(1)
chg["share_of_total_drop_pct"] = (chg["change"] / chg["change"].sum() * 100).round(1)
print(chg.sort_values("change"))
print("total change:", int(chg["change"].sum()), "=", round(chg["change"].sum() / chg["first4"].sum() * 100, 1), "%")
```

<!-- output -->
```text
             first4  last4  change   pct  share_of_total_drop_pct
channel                                                          
paid_search   16705  13196   -3509 -21.0                     76.7
referral       7261   6580    -681  -9.4                     14.9
organic       10256   9764    -492  -4.8                     10.8
partners       3529   3517     -12  -0.3                      0.3
social        11931  12050     119   1.0                     -2.6
total change: -4575 = -9.2 %
```

**You (interpret):** paid search explains most of the decline, referral a part, and organic a small erosion. Since the conversion funnel is not mentioned, I would also check that it did not change (the Level 2 decomposition), to be sure this is volume and not conversion.

**You (hypotheses, ranked):** (1) paid search spend cut or cost-per-click increase, (2) referral incentive reduced, (3) seasonal decline in organic, (4) tracking change (attribution) moving applications from one channel to another - cheap to rule out by checking that the total is also down.

**You (what each costs and returns):** to choose a recommendation we need the value of an application. Compute cost per application per channel from assumed costs (assumption: stated, to be validated with finance).

```python
spend_per_week = {"paid_search": 21000, "social": 9000, "referral": 3500, "organic": 0, "partners": 1200}  # assumed
last4_weekly = last4 / 4
cpa = pd.Series({ch: (spend_per_week[ch] / last4_weekly[ch]) if last4_weekly[ch] else 0.0 for ch in channels})
opened_rate = pd.Series({"paid_search": 0.40, "social": 0.33, "referral": 0.55, "organic": 0.50, "partners": 0.45})  # assumed
cost_per_account = (cpa / opened_rate).replace(0, np.nan)
print(pd.DataFrame({"apps_per_week": last4_weekly.round(0), "cost_per_app": cpa.round(2), "assumed_open_rate": opened_rate, "cost_per_account": cost_per_account.round(2)}))
```

<!-- output -->
```text
             apps_per_week  cost_per_app  assumed_open_rate  cost_per_account
organic             2441.0          0.00               0.50               NaN
paid_search         3299.0          6.37               0.40             15.91
partners             879.0          1.36               0.45              3.03
referral            1645.0          2.13               0.55              3.87
social              3012.0          2.99               0.33              9.05
```

**You (recommendation with trade-offs):**

- *Headline:* the decline is mostly paid-search volume, so the first move is on paid search and referral, not on the product funnel.
- *Options:* (A) restore the paid-search budget: recovers volume, at a cost per account that the table shows; (B) shift money to referral, which is among the cheapest per account in this table (about 3.87, with partners at 3.03) but has limited capacity: it brings about 1,645 applications a week against 3,299 from paid search; (C) do nothing and accept lower growth.
- *Recommendation:* run (B) as an experiment on part of the budget and keep (A) at a level where cost per account stays below an agreed ceiling. Decide the ceiling with finance and product.
- *Assumptions I'm making aloud:* costs and open rates are assumed; I would replace them with the real numbers; I assume applications from different channels are comparable in quality (check the 90-day retention by channel before scaling).
- *How we know it worked:* weekly applications by channel back to the earlier level within a few weeks, and cost per account stable, with a guardrail on fraud rate by channel.

What this case shows: (1) a volume metric is decomposed by channel, not by funnel step, (2) a ranked list of hypotheses, (3) numbers to size each option, (4) the assumptions are named, (5) the recommendation compares alternatives and says how to verify.

## 3.7 Questions to ask in the interview

- Which metric, exactly, and over what window? Is it the dashboard or the table of record?
- When did it start, and is it a step or a slope?
- Has anything shipped or changed (release, campaign, pricing, vendor, policy)?
- Is it everywhere or concentrated?
- What decision will this analysis inform, and how fast must it be made?
- Can we randomize? If not, what is the best comparison group?

## Warnings at this level

**Warning 1: using a causal word for an observational result.** "The feature increased transfers by 40%" from the adopter comparison. Output shown in 3.3: the naive estimate is far above the true effect. Fix: say "associated with" and propose a holdout.

**Warning 2: a recommendation without cost of delay or alternatives.** "Fix the bug" is not a recommendation. Compare options by the metric (3.4). Fix: give at least two options, a cost for each, and your choice.

**Warning 3: unstated assumptions inside a number.** In case B the cost per account depends on assumed open rates.

```python
alt_open = opened_rate.copy()
alt_open["referral"] = 0.30
alt_cost = (cpa / alt_open).replace(0, np.nan)
print(pd.DataFrame({"base_assumption": cost_per_account.round(2), "if_referral_open_rate_is_0.30": alt_cost.round(2)}))
```

<!-- output -->
```text
             base_assumption  if_referral_open_rate_is_0.30
paid_search            15.91                          15.91
social                  9.05                           9.05
referral                3.87                           7.09
organic                  NaN                            NaN
partners                3.03                           3.03
```

Halving the assumed referral open rate roughly doubles its cost per account (3.87 to 7.09). Here the conclusion survives (referral is still far below paid search at 15.91 and below social at 9.05), and that is exactly what a sensitivity check is for: either you learn the conclusion is robust, or you learn which assumption to measure first. Fix: say the assumption, show sensitivity to it, and mark which numbers are measured and which are assumed.

**Warning 4: p-hacking the segments.** With 9 segments and a 5% threshold you expect a spurious "significant" segment about every other time. Fix: pre-state the splits you will run, use the funnel-step logic, and treat a single odd segment as a hypothesis until a second piece of evidence supports it.

## Level 3 self-check

- Can you rank three hypotheses by impact x likelihood and defend the ranking?
- Can you write a seven-point assumptions block for a vague prompt?
- Can you say, with an example, why an adopter-versus-non-adopter comparison is biased?
- Can you present a recommendation with options, cost of delay, and a check that it worked?
- Can you reconcile a metric with an independent source in two sentences?

---

# Say it out loud (60-90 seconds)

"First I define the metric: numerator, denominator and window, and what we compare against. Second, I check the data: is the latest day complete, do the event stream and the ledger agree, did a definition change? Third, I split the drop by time to see whether it is a step or a slope, then by platform, country, cohort and funnel step, until it localizes. Fourth, I separate mix from rate: how much is different users, how much is the same users behaving differently. Fifth, I list hypotheses - release, campaign, seasonality, vendor, external events - and rank them by impact times likelihood, checking the cheapest first. Last, I recommend with trade-offs: options, the cost of delay in the metric, my assumptions, and how we will know it worked. If we need causation I would propose a holdout, because an adopter comparison is biased."

---

# Practice ladder

Each exercise defines its own data, so every solution runs on its own.

## Easy 1: step and cumulative conversion

A funnel has 8,000 visitors, 2,400 starts, 1,800 uploads, 1,260 verified, 1,134 opened. Compute step and cumulative conversion and name the weakest step after "start".

<details>
<summary>Solution</summary>

```python
ex_f = pd.DataFrame({"step": ["visit", "start", "upload", "verified", "opened"], "users": [8000, 2400, 1800, 1260, 1134]})
ex_f["step_conv"] = ex_f["users"] / ex_f["users"].shift(1)
ex_f["cum_conv"] = ex_f["users"] / ex_f["users"].iloc[0]
print(ex_f)
weakest = ex_f.iloc[2:].sort_values("step_conv").iloc[0]["step"]
print("weakest step after start:", weakest)
assert weakest == "verified"
assert abs(ex_f["step_conv"].iloc[1:].prod() - ex_f["cum_conv"].iloc[-1]) < 1e-12
```

<!-- output -->
```text
       step  users  step_conv  cum_conv
0     visit   8000        NaN   1.00000
1     start   2400       0.30   0.30000
2    upload   1800       0.75   0.22500
3  verified   1260       0.70   0.15750
4    opened   1134       0.90   0.14175
weakest step after start: verified
```

Step conversions after start are 0.75, 0.70 and 0.90, so the verification step is the weakest.

</details>

## Easy 2: metric definition and a unit trap

Given the event log `ex_ev`, compute "users who opened an account" two ways (events vs distinct users) and show they differ.

<details>
<summary>Solution</summary>

```python
ex_ev = pd.DataFrame({"user": ["u1", "u1", "u2", "u3", "u3", "u3"], "event": ["opened"] * 6})
n_events = len(ex_ev)
n_users = ex_ev["user"].nunique()
print(n_events, n_users)
assert n_events == 6 and n_users == 3
```

<!-- output -->
```text
6 3
```

If an account-opened event is logged more than once per user (retries), counting events overstates users by a factor of two here. State the unit.

</details>

## Medium 1: detect an incomplete last day

Daily counts are in `ex_days`. Write a rule that flags days below 60% of the median of the previous seven days and apply it. Verify that only the last day is flagged.

<details>
<summary>Solution</summary>

```python
ex_days = pd.DataFrame(
    {"date": pd.date_range("2026-06-01", periods=12, freq="D"),
     "started": [100, 104, 98, 101, 99, 103, 102, 100, 97, 105, 99, 31]}
)
med7 = ex_days["started"].shift(1).rolling(7).median()
ex_days["flag"] = ex_days["started"] < 0.6 * med7
print(ex_days.tail(4))
assert ex_days["flag"].sum() == 1 and bool(ex_days["flag"].iloc[-1])
```

<!-- output -->
```text
         date  started   flag
8  2026-06-09       97  False
9  2026-06-10      105  False
10 2026-06-11       99  False
11 2026-06-12       31   True
```

A flagged day is excluded or marked partial, and you say so. Weekday seasonality would need a same-weekday median instead.

</details>

## Medium 2: mix versus rate on two segments

Segment A: 800 starts, 480 opened before; 400 starts, 260 opened after. Segment B: 200 starts, 60 opened before; 600 starts, 186 opened after. Compute the overall rates, and the mix and rate effects, with the decomposition identity checked.

<details>
<summary>Solution</summary>

```python
ex_seg = pd.DataFrame({"seg": ["A", "B"], "n0": [800, 200], "k0": [480, 60], "n1": [400, 600], "k1": [260, 186]}).set_index("seg")
ex_seg["w0"] = ex_seg["n0"] / ex_seg["n0"].sum()
ex_seg["w1"] = ex_seg["n1"] / ex_seg["n1"].sum()
ex_seg["r0"] = ex_seg["k0"] / ex_seg["n0"]
ex_seg["r1"] = ex_seg["k1"] / ex_seg["n1"]
R0x = ex_seg["k0"].sum() / ex_seg["n0"].sum()
R1x = ex_seg["k1"].sum() / ex_seg["n1"].sum()
mix = ((ex_seg["w1"] - ex_seg["w0"]) * (ex_seg["r0"] - R0x)).sum()
rate_eff = (ex_seg["w0"] * (ex_seg["r1"] - ex_seg["r0"])).sum()
inter = ((ex_seg["w1"] - ex_seg["w0"]) * (ex_seg["r1"] - ex_seg["r0"])).sum()
print(round(R0x, 4), round(R1x, 4), round(mix, 4), round(rate_eff, 4), round(inter, 4))
assert abs(mix + rate_eff + inter - (R1x - R0x)) < 1e-12
```

<!-- output -->
```text
0.54 0.446 -0.12 0.042 -0.016
```

Overall rate goes from 54.0% to 44.6% although A improves from 60% to 65% and B from 30% to 31%. The mix effect is -12.0 points (traffic moved to the lower-converting segment B), the rate effect is +4.2 and the interaction -1.6; they add to -9.4. This is Simpson's paradox again.

</details>

## Senior 1: prioritize and justify

Five hypotheses with impact share and likelihood are given in `ex_h`. Rank by impact x likelihood, then re-rank per hour of test cost. Explain in one line whether the top two orders agree.

<details>
<summary>Solution</summary>

```python
ex_h = pd.DataFrame(
    {"h": ["bug in release", "vendor outage", "campaign mix", "holiday", "logging change"],
     "impact": [0.6, 0.5, 0.3, 0.1, 0.3],
     "p": [0.5, 0.1, 0.8, 0.3, 0.1],
     "hours": [3, 1, 2, 4, 1]}
)
ex_h["score"] = ex_h["impact"] * ex_h["p"]
ex_h["per_hour"] = ex_h["score"] / ex_h["hours"]
by_score = ex_h.sort_values("score", ascending=False)["h"].tolist()
by_hour = ex_h.sort_values("per_hour", ascending=False)["h"].tolist()
print(by_score)
print(by_hour)
assert by_score[0] in ("bug in release", "campaign mix")
```

<!-- output -->
```text
['bug in release', 'campaign mix', 'vendor outage', 'holiday', 'logging change']
['campaign mix', 'bug in release', 'vendor outage', 'logging change', 'holiday']
```

By score the release bug (0.30) leads the campaign mix (0.24); per hour the campaign mix (0.12) leads the release bug (0.10), because it costs 2 hours to test against 3. The vendor outage is third in both. Say which ordering you use: biggest-first when you can run tests in parallel, cheapest-first when you can only run one.

</details>

## Senior 2: show selection bias with a simulation

Simulate 10,000 users where engagement raises both adoption of a feature and baseline spending, true effect +2.0, and compare the naive adopter difference with a randomized one (seed 5).

<details>
<summary>Solution</summary>

```python
g = np.random.default_rng(5)
m = 10000
eng = g.normal(0, 1, m)
base_spend = 20 + 6 * eng
true = 2.0
adopt = g.random(m) < 1 / (1 + np.exp(-2 * eng))
y_obs = base_spend + true * adopt + g.normal(0, 3, m)
naive_d = y_obs[adopt].mean() - y_obs[~adopt].mean()
rnd = g.random(m) < 0.5
y_rnd = base_spend + true * rnd + g.normal(0, 3, m)
rnd_d = y_rnd[rnd].mean() - y_rnd[~rnd].mean()
print(round(float(naive_d), 2), round(float(rnd_d), 2))
assert naive_d > 2 * true
assert abs(rnd_d - true) < 0.5
```

<!-- output -->
```text
9.38 2.01
```

The naive difference is several times the true effect, because adopters already spent more; the randomized estimate is close to 2.0.

</details>

## Explain it to an interviewer

Out loud, in under two minutes: "Completed transfers dropped 10%. Walk me through what you do first, and why you do not start with a hypothesis about the product." Use the words reconcile, ledger, same weekdays, split, mix versus rate.

---

# Cheat sheet

- Metric = numerator / denominator / window / unit. Name north star, inputs, guardrails.
- Funnel: count distinct users; step conversion and cumulative conversion; product of steps equals cumulative.
- Diagnosis order: clarify -> confirm data (logging, pipeline delay, independent source) -> split (time, platform, country, cohort, step) -> mix vs rate -> causes (release, campaign, seasonality, external) -> hypotheses ranked -> recommend.
- Ratio of sums, not mean of rates. Show shares next to rates. Exclude incomplete days. Compare the same weekdays.
- Decomposition: Delta R = sum (w1 - w0)(r0 - R0) + sum w0 (r1 - r0) + sum (w1 - w0)(r1 - r0); assert it adds up.
- New feature: adoption, repeat use, incremental outcome vs holdout, guardrails, decision rule written in advance.
- Improving a product: define the user's job; accuracy and success metrics, not time spent.
- Prioritize: impact x likelihood, then cost to test.
- Vague take-home: write objective, definitions, data assumptions, scope, method, checks, decision.
- Observational: association, selection bias; experiment: randomize; state limits either way.
- Recommend: headline, three numbers, options with cost of delay, choice, uncertainty, how we will know.
