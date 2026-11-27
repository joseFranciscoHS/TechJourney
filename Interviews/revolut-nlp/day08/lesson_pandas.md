# Lesson: pandas ledgers, net positions, as-of joins for FX, and daily flows

This lesson is self-contained. You do not need any other file. Every table is defined inside the lesson, and every output shown was produced by running the code with pandas 3.0 and numpy 2.5.

**Who it is for:** you, preparing for a data-science live-coding round where you must compute "who owes what" or "how much money moved per day" from a table of transfers, possibly in several currencies, possibly with no AI assistant allowed. It starts from "what is a ledger" and ends with invariants, time-zone traps, performance reasoning and how to work from the official documentation alone.

**Example world:** a shared-expense app. Friends belong to groups and settle up with each other: "Ana paid Ben 30 EUR". The tables are `members` (who exists), `settlements` (each row moves money from a payer to a payee) and `fx_quotes` (exchange-rate snapshots to convert foreign currencies to euros).

## Why this gets asked

Payment companies are built on ledgers. A typical question: "Given a table of transfers, compute each account's net position", then "now the transfers are in several currencies", then "show the daily net flow of one account". The interviewer is not testing whether you remember a function name. They are testing:

1. You treat each row as a **movement** with a direction, and you know what the output grain is (one row per account, or one row per account per day).
2. You do not lose accounts that only receive or only send, and you do not lose days with no activity.
3. You make explicit decisions on messy cases (self-transfers, missing exchange rates, stale rates) and state them out loud.
4. You prove your answer with invariants (the sum of all net positions is zero) instead of hoping.

A strong answer sounds like: "One row is one movement from payer to payee. Net position is inbound minus outbound per account. I will align the two sums on the union of ids so accounts that only send still show up. Self-transfers I will keep and show they net to zero. Before I add them up I convert to EUR with the latest quote at or before the settlement time, and I will flag settlements whose quote is older than three days. Then I will check that the nets sum to zero."

## Glossary (read once, refer back)

- **Ledger:** a table where each row records one movement of value between parties. Nothing is edited; corrections are new rows.
- **Payer / payee:** the party the money leaves / the party the money arrives at.
- **Inbound / outbound:** for one account, the total received (it is the payee) / the total sent (it is the payer).
- **Net position:** inbound minus outbound. Positive means the account is owed money overall, negative means it owes.
- **Gross volume:** the sum of all amounts moved, ignoring direction. Each movement is counted once.
- **Self-transfer:** a row where payer equals payee. Money goes from an account to itself.
- **Grain:** what one row of a table represents. "One row per settlement", "one row per account", "one row per account per day".
- **Union of ids:** every id that appears in either of two lists. Needed because someone may appear only as a payer, or only as a payee.
- **Reindex:** make a Series or DataFrame have exactly the index you give it, inserting missing labels as NaN (or a `fill_value`) and dropping others.
- **FX quote:** an exchange-rate snapshot: "at time T, 1 USD was worth 0.92 EUR". `to_eur` is the multiplier.
- **Stale quote:** a quote that is too old to trust for the transaction at hand. Your rule: "older than N days".
- **As-of join:** for each left row, find the single right row with the closest key that is not later than it (for the backward direction). Think "the latest known value at that time".
- **Look-ahead leak (future leak):** using information that was not available yet at the time of the event.
- **Tolerance:** the biggest allowed gap between the left key and the matched right key in an as-of join.
- **Resample:** group time-stamped rows into regular time buckets (days, weeks) and aggregate.
- **Cumulative sum (`cumsum`):** running total in order.
- **Invariant:** something that must always be true if the code is right ("nets sum to zero"). You assert it.
- **Cross join (cartesian product):** every left row paired with every right row. Size is left rows times right rows.
- **Idempotent:** running the same operation twice gives the same result as running it once.

---

# Level 1: Foundations

Goal: read a ledger, compute net position per account with two `groupby`s, and understand what the result's index means.

## 1.1 A tiny ledger

Everything here is in EUR, so currency does not matter yet.

```python
import numpy as np
import pandas as pd

members = pd.DataFrame({"member_id": ["ana", "ben", "caro", "dev", "eli"]})

ledger = pd.DataFrame(
    {
        "settlement_id": ["s1", "s2", "s3", "s4", "s5"],
        "payer": ["ana", "ben", "caro", "ana", "dev"],
        "payee": ["ben", "caro", "ana", "ben", "ana"],
        "amount": [30.0, 12.5, 8.0, 10.0, 20.0],
    }
)
print(ledger)
print(ledger.shape)
```

<!-- output -->
```text
  settlement_id payer payee  amount
0            s1   ana   ben    30.0
1            s2   ben  caro    12.5
2            s3  caro   ana     8.0
3            s4   ana   ben    10.0
4            s5   dev   ana    20.0
(5, 4)
```

Grain, said out loud: one row of `ledger` is one movement of money from `payer` to `payee`. One row of `members` is one person. The output we want ("net position") has one row **per account**.

Hand-check before any code: Ana sends 30 and 10 (outbound 40) and receives 8 and 20 (inbound 28). Her net is 28 - 40 = -12. Ben receives 30 and 10 (40) and sends 12.5, so his net is 27.5.

## 1.2 Two groupbys and a subtract

An account can appear as a payer, as a payee, or both. So we compute two separate totals and then combine them.

```python
inbound = ledger.groupby("payee")["amount"].sum()
outbound = ledger.groupby("payer")["amount"].sum()
print(inbound)
print(outbound)

net = inbound - outbound
print(net)
```

<!-- output -->
```text
payee
ana     28.0
ben     40.0
caro    12.5
Name: amount, dtype: float64
payer
ana     40.0
ben     12.5
caro     8.0
dev     20.0
Name: amount, dtype: float64
payee
ana    -12.0
ben     27.5
caro     4.5
dev      NaN
Name: amount, dtype: float64
```

Read the result carefully. `inbound` has an entry for ben, caro and ana (the people who were ever a payee). `outbound` has ana, ben, caro and dev. Subtraction in pandas **aligns on the index label**. A label that exists on only one side gives NaN, because "5 minus nothing" is "unknown" to pandas, not 5.

In the output above, `dev` (who only sends) is NaN. That is wrong for our purpose: dev's inbound is truly 0 and his net is -20. Fixing that is the whole point of Level 2. Also `eli`, who has no movements at all, is simply absent.

## 1.3 Fixing it the simple way: `Series.sub` with `fill_value`

```python
net_simple = inbound.sub(outbound, fill_value=0)
print(net_simple)
print(net_simple.sum())
```

<!-- output -->
```text
payee
ana    -12.0
ben     27.5
caro     4.5
dev    -20.0
Name: amount, dtype: float64
0.0
```

`Series.sub(other, fill_value=0)` treats a label missing on one side as 0, as long as it exists on the other. Now dev is -20. Eli is still absent, because he is on neither side. The sum of nets is 0, which is the first invariant (see Level 3): money only moves, it is not created.

## 1.4 Sign conventions and a sanity direction check

Say your sign convention out loud: "positive means this account is owed money". Then check one account against the story. Ben received 40 and sent 12.5, so a positive 27.5 matches "Ben is owed". If your sign is the other way around the numbers are right but the story is wrong, and you will confuse yourself later.

```python
print(net_simple.loc["ben"], net_simple.loc["dev"])
assert net_simple.loc["ben"] > 0 and net_simple.loc["dev"] < 0
```

<!-- output -->
```text
27.5 -20.0
```

## 1.5 Warning: subtracting without alignment awareness

```python
wrong = inbound - outbound
print(wrong)
print(wrong.sum())
```

<!-- output -->
```text
payee
ana    -12.0
ben     27.5
caro     4.5
dev      NaN
Name: amount, dtype: float64
20.0
```

Why it is wrong: `sum()` skips the NaN for `dev`, so the total is -12 + 27.5 + 4.5 = 20.0 instead of 0. The missing -20 is exactly the amount dev sent. The zero-sum invariant caught the bug: the printed total is 20.0, not 0. Fix: use `fill_value=0` or `reindex` first (next level).

## Notes

- A ledger row is a movement. Two `groupby`s answer "how much went in" and "how much went out".
- Pandas arithmetic aligns on labels, not on position.
- Always print `.sum()` of your nets. It should be 0.

## Level 1 self-check

- Can you say what one row of the ledger and one row of the output mean?
- Can you explain why `inbound - outbound` gives NaN for someone who only sends?
- Can you compute Ana's net by hand and match the code?
- Can you state your sign convention in one sentence?

---

# Level 2: Working practitioner

Goal: handle accounts missing from one side, self-transfers, several currencies, missing or stale exchange rates, and daily time series.

## 2.1 A messier ledger with timestamps and currencies

New data, with timestamps in UTC, three currencies plus one (PLN) that has no exchange-rate quote at all, and a self-transfer (`t4`).

```python
def utc(series):
    return pd.to_datetime(series, utc=True)

settlements = pd.DataFrame(
    {
        "settlement_id": ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t0"],
        "payer": ["ana", "ben", "caro", "ana", "dev", "ben", "ana", "caro", "ben", "dev", "caro"],
        "payee": ["ben", "caro", "ana", "ana", "ana", "dev", "caro", "ben", "ana", "ana", "dev"],
        "amount": [50.0, 20.0, 15.0, 10.0, 40.0, 30.0, 25.0, 100.0, 60.0, 5.0, 8.0],
        "currency": ["EUR", "USD", "GBP", "EUR", "EUR", "USD", "GBP", "PLN", "USD", "EUR", "GBP"],
        "settled_at": utc(
            [
                "2026-01-01 09:00",
                "2026-01-01 18:30",
                "2026-01-02 08:15",
                "2026-01-02 23:30",
                "2026-01-03 10:00",
                "2026-01-03 12:00",
                "2026-01-05 07:45",
                "2026-01-06 16:00",
                "2026-01-07 11:00",
                "2026-01-08 09:00",
                "2026-01-01 10:00",
            ]
        ),
    }
)

fx_quotes = pd.DataFrame(
    {
        "currency": ["USD", "USD", "GBP"],
        "to_eur": [0.92, 0.93, 1.17],
        "quoted_at": utc(["2026-01-01 08:00", "2026-01-04 08:00", "2026-01-02 06:00"]),
    }
)
print(settlements.sort_values("settled_at").reset_index(drop=True))
print(fx_quotes)
print(settlements.dtypes)
```

<!-- output -->
```text
   settlement_id payer payee  amount currency                settled_at
0             t1   ana   ben    50.0      EUR 2026-01-01 09:00:00+00:00
1             t0  caro   dev     8.0      GBP 2026-01-01 10:00:00+00:00
2             t2   ben  caro    20.0      USD 2026-01-01 18:30:00+00:00
3             t3  caro   ana    15.0      GBP 2026-01-02 08:15:00+00:00
4             t4   ana   ana    10.0      EUR 2026-01-02 23:30:00+00:00
5             t5   dev   ana    40.0      EUR 2026-01-03 10:00:00+00:00
6             t6   ben   dev    30.0      USD 2026-01-03 12:00:00+00:00
7             t7   ana  caro    25.0      GBP 2026-01-05 07:45:00+00:00
8             t8  caro   ben   100.0      PLN 2026-01-06 16:00:00+00:00
9             t9   ben   ana    60.0      USD 2026-01-07 11:00:00+00:00
10           t10   dev   ana     5.0      EUR 2026-01-08 09:00:00+00:00
  currency  to_eur                 quoted_at
0      USD    0.92 2026-01-01 08:00:00+00:00
1      USD    0.93 2026-01-04 08:00:00+00:00
2      GBP    1.17 2026-01-02 06:00:00+00:00
settlement_id                    str
payer                            str
payee                            str
amount                       float64
currency                         str
settled_at       datetime64[us, UTC]
dtype: object
```

Grain: one row per settlement; one row per quote. Note that the settlements are not in time order (t0 is last) - that matters for `merge_asof` later. Also there is no EUR quote on purpose: EUR to EUR is 1 by definition and does not need a table.

## 2.2 Align the two groupbys with `reindex` over the union of ids

`Series.sub(fill_value=0)` is quick. The explicit and more general version is to build the **universe of ids** first and reindex both totals onto it. That also lets you include accounts with no movements (Eli).

First, to keep this section on one concept, we use only the EUR rows.

```python
eur = settlements[settlements["currency"] == "EUR"]

inbound_e = eur.groupby("payee")["amount"].sum()
outbound_e = eur.groupby("payer")["amount"].sum()

all_ids = pd.Index(sorted(set(members["member_id"]) | set(eur["payer"]) | set(eur["payee"])), name="member_id")
print(all_ids.tolist())

positions = pd.DataFrame(
    {
        "inbound": inbound_e.reindex(all_ids, fill_value=0.0),
        "outbound": outbound_e.reindex(all_ids, fill_value=0.0),
    }
)
positions["net"] = positions["inbound"] - positions["outbound"]
print(positions)
print("sum of nets:", positions["net"].sum())
```

<!-- output -->
```text
['ana', 'ben', 'caro', 'dev', 'eli']
           inbound  outbound   net
member_id                         
ana           55.0      60.0  -5.0
ben           50.0       0.0  50.0
caro           0.0       0.0   0.0
dev            0.0      45.0 -45.0
eli            0.0       0.0   0.0
sum of nets: 0.0
```

Why a union of ids and not just `members`: a settlement could mention someone missing from `members` (an orphan id). If you reindex to `members` only, that person's money silently disappears and the nets no longer sum to zero. The union keeps everything; then you check for orphans separately:

```python
orphans = sorted(set(eur["payer"]) | set(eur["payee"]) - set(members["member_id"]))
print("orphans:", orphans)
```

<!-- output -->
```text
orphans: ['ana', 'dev']
```

The printed list is `['ana', 'dev']`, which is wrong: those two are members. The bug is operator precedence. In Python `-` binds tighter than `|`, so the expression computed `set(payee) - set(members)` first and then unioned that with all payers, so every payer survived. Correct it with parentheses:

```python
orphans = sorted((set(eur["payer"]) | set(eur["payee"])) - set(members["member_id"]))
print("orphans:", orphans)
```

<!-- output -->
```text
orphans: []
```

## 2.3 Self-transfers: exclude, or include and net to zero

A self-transfer has `payer == payee`. Money leaves the account and enters the same account. There are two defensible policies:

- **Include:** it appears in both inbound and outbound, so net is unchanged. Gross volume goes up by the amount.
- **Exclude:** drop it. Net is unchanged, and gross volume is "real" movement between different parties.

Neither changes net positions. They differ in **volume** and in **counts**. So the choice depends on the metric: for "net position" it does not matter; for "payments processed" you may want it in; for "money moved between people" you want it out. Choose, state, and check.

```python
self_mask = eur["payer"] == eur["payee"]
print("self-transfers:", int(self_mask.sum()), "amount:", eur.loc[self_mask, "amount"].sum())

def net_by_account(frame, ids):
    inb = frame.groupby("payee")["amount"].sum().reindex(ids, fill_value=0.0)
    out = frame.groupby("payer")["amount"].sum().reindex(ids, fill_value=0.0)
    return inb - out

net_incl = net_by_account(eur, all_ids)
net_excl = net_by_account(eur[~self_mask], all_ids)
print(pd.DataFrame({"include": net_incl, "exclude": net_excl}))
assert net_incl.equals(net_excl)
print("gross volume incl:", eur["amount"].sum(), " excl:", eur.loc[~self_mask, "amount"].sum())
```

<!-- output -->
```text
self-transfers: 1 amount: 10.0
           include  exclude
member_id                  
ana           -5.0     -5.0
ben           50.0     50.0
caro           0.0      0.0
dev          -45.0    -45.0
eli            0.0      0.0
gross volume incl: 105.0  excl: 95.0
```

The check `net_incl.equals(net_excl)` is a test of your stated policy: "nets do not depend on self-transfers". The volume line shows where they differ.

## 2.4 Mixed currencies: why you cannot just sum

Adding 20 USD to 50 EUR is meaningless. Convert every row to one currency (EUR) **before** aggregating. First, see the damage of not converting:

```python
bad_total = settlements.groupby("payee")["amount"].sum()
print(bad_total)
```

<!-- output -->
```text
payee
ana     130.0
ben     150.0
caro     45.0
dev      38.0
Name: amount, dtype: float64
```

Ana's total mixes EUR, GBP and USD amounts. The number looks plausible and is wrong. Convert first.

## 2.5 Attaching the right FX quote: `merge_asof`

For each settlement we want "the latest quote for that currency at or before the settlement time". That is exactly an as-of join with `direction="backward"` and `by="currency"`. Rules for `pandas.merge_asof`:

- Both frames must be sorted ascending by their key (`left_on`, `right_on`).
- `by` limits matching to rows with the same currency.
- `tolerance` is the largest allowed gap. If the nearest earlier quote is older than that, the result is NaN.

```python
TOLERANCE = pd.Timedelta(days=3)

foreign = settlements[settlements["currency"] != "EUR"].sort_values("settled_at")
quotes_sorted = fx_quotes.sort_values("quoted_at")

matched = pd.merge_asof(
    foreign,
    quotes_sorted,
    left_on="settled_at",
    right_on="quoted_at",
    by="currency",
    direction="backward",
    tolerance=TOLERANCE,
)
print(matched[["settlement_id", "currency", "amount", "settled_at", "quoted_at", "to_eur"]])
```

<!-- output -->
```text
  settlement_id currency  amount                settled_at                 quoted_at  to_eur
0            t0      GBP     8.0 2026-01-01 10:00:00+00:00                       NaT     NaN
1            t2      USD    20.0 2026-01-01 18:30:00+00:00 2026-01-01 08:00:00+00:00    0.92
2            t3      GBP    15.0 2026-01-02 08:15:00+00:00 2026-01-02 06:00:00+00:00    1.17
3            t6      USD    30.0 2026-01-03 12:00:00+00:00 2026-01-01 08:00:00+00:00    0.92
4            t7      GBP    25.0 2026-01-05 07:45:00+00:00                       NaT     NaN
5            t8      PLN   100.0 2026-01-06 16:00:00+00:00                       NaT     NaN
6            t9      USD    60.0 2026-01-07 11:00:00+00:00                       NaT     NaN
```

Read it row by row:

- `t0` (GBP, Jan 1 10:00): the only GBP quote is Jan 2, which is **after** it. Backward direction finds nothing, so NaN.
- `t8` (PLN): there is no PLN quote at all, so NaN.
- `t9` (USD, Jan 7 11:00): the nearest earlier USD quote is Jan 4 08:00, 3 days 3 hours old. That is more than the 3-day tolerance, so NaN.
- `t7` (GBP, Jan 5 07:45): the Jan 2 06:00 quote is 3 days 1 hour 45 minutes old, also over the limit, so NaN.
- `t2`, `t3` and `t6` find a quote that is within 3 days.

## 2.6 Telling "no quote" from "stale quote"

NaN hides *why*. For an audit you want different counters. Run the same join without tolerance and compute the age yourself:

```python
any_age = pd.merge_asof(
    foreign,
    quotes_sorted,
    left_on="settled_at",
    right_on="quoted_at",
    by="currency",
    direction="backward",
)
any_age["age"] = any_age["settled_at"] - any_age["quoted_at"]
any_age["fx_status"] = np.select(
    [any_age["quoted_at"].isna(), any_age["age"] > TOLERANCE],
    ["no_quote", "stale"],
    default="ok",
)
print(any_age[["settlement_id", "currency", "quoted_at", "age", "fx_status"]])
print(any_age["fx_status"].value_counts())
```

<!-- output -->
```text
  settlement_id currency                 quoted_at             age fx_status
0            t0      GBP                       NaT             NaT  no_quote
1            t2      USD 2026-01-01 08:00:00+00:00 0 days 10:30:00        ok
2            t3      GBP 2026-01-02 06:00:00+00:00 0 days 02:15:00        ok
3            t6      USD 2026-01-01 08:00:00+00:00 2 days 04:00:00        ok
4            t7      GBP 2026-01-02 06:00:00+00:00 3 days 01:45:00     stale
5            t8      PLN                       NaT             NaT  no_quote
6            t9      USD 2026-01-04 08:00:00+00:00 3 days 03:00:00     stale
fx_status
ok          3
no_quote    2
stale       2
Name: count, dtype: int64
```

Three statuses, three different actions: `no_quote` for a currency we never quoted (ask data owners) and for a settlement that happened before the first quote (a data-loading problem), `stale` (maybe use it with a warning, or reject), `ok`.

## 2.7 Convert and net, with the unconverted amounts quarantined

```python
def to_eur(frame, quotes, tolerance):
    """Return frame with eur_amount (NaN where no usable rate) and fx_status."""
    out = frame.copy()
    is_eur = out["currency"] == "EUR"
    other = out[~is_eur].sort_values("settled_at")
    joined = pd.merge_asof(
        other,
        quotes.sort_values("quoted_at"),
        left_on="settled_at",
        right_on="quoted_at",
        by="currency",
        direction="backward",
    )
    age = joined["settled_at"] - joined["quoted_at"]
    joined["fx_status"] = np.select(
        [joined["quoted_at"].isna(), age > tolerance], ["no_quote", "stale"], default="ok"
    )
    joined["rate"] = joined["to_eur"].where(joined["fx_status"] == "ok")
    joined = joined.drop(columns=["to_eur", "quoted_at"])
    base = out[is_eur].assign(rate=1.0, fx_status="eur")
    result = pd.concat([base, joined], ignore_index=True)
    result["eur_amount"] = result["amount"] * result["rate"]
    return result

converted = to_eur(settlements, fx_quotes, TOLERANCE).sort_values("settled_at")
print(converted[["settlement_id", "currency", "amount", "rate", "fx_status", "eur_amount"]])
print(converted["fx_status"].value_counts())
```

<!-- output -->
```text
   settlement_id currency  amount  rate fx_status  eur_amount
0             t1      EUR    50.0  1.00       eur       50.00
4             t0      GBP     8.0   NaN  no_quote         NaN
5             t2      USD    20.0  0.92        ok       18.40
6             t3      GBP    15.0  1.17        ok       17.55
1             t4      EUR    10.0  1.00       eur       10.00
2             t5      EUR    40.0  1.00       eur       40.00
7             t6      USD    30.0  0.92        ok       27.60
8             t7      GBP    25.0   NaN     stale         NaN
9             t8      PLN   100.0   NaN  no_quote         NaN
10            t9      USD    60.0   NaN     stale         NaN
3            t10      EUR     5.0  1.00       eur        5.00
fx_status
eur         4
ok          3
no_quote    2
stale       2
Name: count, dtype: int64
```

`rate` is NaN where status is not `ok` or `eur`, so `eur_amount` is NaN. A sum would skip those silently, which is why we keep a status column and report their count and original amount:

```python
usable = converted[converted["eur_amount"].notna()]
quarantine = converted[converted["eur_amount"].isna()]
print("usable rows:", len(usable), " quarantined:", len(quarantine))
print(quarantine[["settlement_id", "currency", "amount", "fx_status"]])

ids2 = pd.Index(sorted(set(settlements["payer"]) | set(settlements["payee"])), name="member_id")
inb = usable.groupby("payee")["eur_amount"].sum().reindex(ids2, fill_value=0.0)
outb = usable.groupby("payer")["eur_amount"].sum().reindex(ids2, fill_value=0.0)
net_eur = (inb - outb).round(2)
print(net_eur)
print("sum of nets:", round(net_eur.sum(), 10))
```

<!-- output -->
```text
usable rows: 7  quarantined: 4
   settlement_id currency  amount fx_status
4             t0      GBP     8.0  no_quote
8             t7      GBP    25.0     stale
9             t8      PLN   100.0  no_quote
10            t9      USD    60.0     stale
member_id
ana     12.55
ben      4.00
caro     0.85
dev    -17.40
Name: eur_amount, dtype: float64
sum of nets: 0.0
```

Because we dropped the same rows from both inbound and outbound (a row is either converted for both sides or for neither), the sum of nets is still 0. If you dropped inbound rows only, it would not be.

## 2.8 Daily net flow for one account

Question: "Ana's net flow per day, and her running balance". Net flow of day d = inbound on d minus outbound on d (EUR). Steps: build a signed amount for Ana (+ when she is payee, - when she is payer), resample by day, reindex to the full date range, cumulative sum.

A self-transfer by Ana would give two signed rows (+10 and -10) if you split by role. Keep the signing function correct for that case:

```python
def signed_flow(frame, account):
    """One signed row per movement: +eur when account is payee, -eur when payer (self-transfer gives both)."""
    inbound_part = frame[frame["payee"] == account].assign(signed=lambda d: d["eur_amount"])
    outbound_part = frame[frame["payer"] == account].assign(signed=lambda d: -d["eur_amount"])
    both = pd.concat([inbound_part, outbound_part])
    return both.set_index("settled_at").sort_index()["signed"]

ana_signed = signed_flow(usable, "ana")
print(ana_signed)

daily = ana_signed.resample("D").sum()
print(daily)
```

<!-- output -->
```text
settled_at
2026-01-01 09:00:00+00:00   -50.00
2026-01-02 08:15:00+00:00    17.55
2026-01-02 23:30:00+00:00    10.00
2026-01-02 23:30:00+00:00   -10.00
2026-01-03 10:00:00+00:00    40.00
2026-01-08 09:00:00+00:00     5.00
Name: signed, dtype: float64
settled_at
2026-01-01 00:00:00+00:00   -50.00
2026-01-02 00:00:00+00:00    17.55
2026-01-03 00:00:00+00:00    40.00
2026-01-04 00:00:00+00:00     0.00
2026-01-05 00:00:00+00:00     0.00
2026-01-06 00:00:00+00:00     0.00
2026-01-07 00:00:00+00:00     0.00
2026-01-08 00:00:00+00:00     5.00
Freq: D, Name: signed, dtype: float64
```

`resample("D")` buckets by calendar day (in the timestamp's own time zone, here UTC). Inside the data's own range, days with no activity (Jan 4) appear with 0. But `resample` only covers from the first to the last timestamp it sees. If you promised a report for Jan 1 to Jan 10, the edges are missing. Fix with `reindex` over an explicit range:

```python
full_days = pd.date_range("2026-01-01", "2026-01-10", freq="D", tz="UTC")
daily_full = daily.reindex(full_days, fill_value=0.0)
balance = daily_full.cumsum()
print(pd.DataFrame({"flow": daily_full, "balance": balance}))
print("total flow:", daily_full.sum(), " net_eur for ana:", net_eur["ana"])
assert abs(daily_full.sum() - net_eur["ana"]) < 1e-9
```

<!-- output -->
```text
                            flow  balance
2026-01-01 00:00:00+00:00 -50.00   -50.00
2026-01-02 00:00:00+00:00  17.55   -32.45
2026-01-03 00:00:00+00:00  40.00     7.55
2026-01-04 00:00:00+00:00   0.00     7.55
2026-01-05 00:00:00+00:00   0.00     7.55
2026-01-06 00:00:00+00:00   0.00     7.55
2026-01-07 00:00:00+00:00   0.00     7.55
2026-01-08 00:00:00+00:00   5.00    12.55
2026-01-09 00:00:00+00:00   0.00    12.55
2026-01-10 00:00:00+00:00   0.00    12.55
total flow: 12.549999999999997  net_eur for ana: 12.55
```

The final assert ties the daily series to the per-account net: the sum of the daily flows must equal the net position over the same rows.

## Warnings at this level

**Warning 1: `merge_asof` needs sorted keys.** Both sides must be sorted by the join key. If they are not, you get an error (good) or, in older habits, you may sort only one side.

```python
# raises
unsorted_left = settlements[settlements["currency"] != "EUR"]
pd.merge_asof(
    unsorted_left,
    quotes_sorted,
    left_on="settled_at",
    right_on="quoted_at",
    by="currency",
)
```

<!-- output -->
```text
ValueError: left keys must be sorted
```

Why: the algorithm walks both sorted lists once. It can only be correct when both are sorted. Fix: `sort_values` on **both** frames by the time key right before the call (we did so with `foreign` and `quotes_sorted`). Note that `by` columns do not need sorting, only the `on` key.

**Warning 2: a forward-looking quote leaks the future.** If you pick `direction="nearest"` or `"forward"`, a settlement can get a quote that was published after it happened.

```python
leaky = pd.merge_asof(
    foreign,
    quotes_sorted,
    left_on="settled_at",
    right_on="quoted_at",
    by="currency",
    direction="nearest",
)
leaky["quote_minus_settlement"] = leaky["quoted_at"] - leaky["settled_at"]
print(leaky.loc[leaky["quote_minus_settlement"] > pd.Timedelta(0), ["settlement_id", "currency", "settled_at", "quoted_at", "quote_minus_settlement"]])
```

<!-- output -->
```text
  settlement_id currency                settled_at                 quoted_at quote_minus_settlement
0            t0      GBP 2026-01-01 10:00:00+00:00 2026-01-02 06:00:00+00:00        0 days 20:00:00
3            t6      USD 2026-01-03 12:00:00+00:00 2026-01-04 08:00:00+00:00        0 days 20:00:00
```

Why it is wrong: the code runs and gives a number. But for the rows printed (`t0` and `t6`), the rate used was not known when the settlement happened. In a backtest or an audit this is look-ahead leakage; for a bank, it is also the wrong accounting rate. Fix: `direction="backward"`, and assert that `quoted_at <= settled_at` for every matched row (see Level 3).

**Warning 3: days vanish without a reindex.** Grouping by calendar date keeps only dates that exist in the data.

```python
by_date = ana_signed.groupby(ana_signed.index.date).sum()
print(by_date)
print(len(by_date), "days instead of 10")
```

<!-- output -->
```text
2026-01-01   -50.00
2026-01-02    17.55
2026-01-03    40.00
2026-01-08     5.00
Name: signed, dtype: float64
4 days instead of 10
```

Why: no row on a date means no group for that date. A running balance computed on this table skips the gap, and plotting draws a line across it. A `resample("D")` fills gaps inside the observed range but not at the edges. Fix: `reindex` to an explicit `date_range` with `fill_value=0`, as in 2.8.

**Warning 4: `eur_amount` NaN skipped silently.** `sum()` skips NaN by design. Always count and report the rows with NaN, otherwise a missing FX rate looks like "no activity".

## Notes

- Decide the self-transfer policy before coding and write it in a comment.
- Make the FX status explicit (`eur`, `ok`, `stale`, `no_quote`) rather than leaving only NaN.
- A row is either in both inbound and outbound or in neither: apply the usable filter once, before splitting by role.
- Convert first, aggregate second.

## Level 2 self-check

- Can you explain why `reindex(all_ids, fill_value=0)` is safer than `inbound - outbound`?
- Can you say what changes and what does not change if self-transfers are excluded?
- Can you describe `merge_asof(direction="backward", by=..., tolerance=...)` in two sentences and name its sorting requirement?
- Can you explain the difference between a missing quote and a stale quote, and why you want both counted?
- Can you produce a daily series that has a row for every day of the requested window?

---

# Level 3: Senior / Lead

Goal: invariants and tests, boundaries, time zones, performance, and working without an assistant.

## 3.1 A realistic messy ledger

Real exports have re-delivered rows (same `settlement_id` twice), missing amounts, ids with stray spaces and capital letters, and self-transfers. Here is one such table.

```python
raw = pd.DataFrame(
    {
        "settlement_id": ["a1", "a2", "a2", "a3", "a4", "a5", "a6", "a7", "a8"],
        "payer": ["ana", "Ben ", "Ben ", "caro", "dev", "ana", "ben", "caro", "dev"],
        "payee": ["ben", "caro", "caro", "caro", "ana", "ana", "dev", "ana", "eli"],
        "amount": [40.0, 15.0, 15.0, 7.0, np.nan, 12.0, 30.0, 18.0, 9.0],
        "currency": ["EUR", "EUR", "EUR", "EUR", "EUR", "EUR", "USD", "GBP", "EUR"],
        "settled_at": utc(
            [
                "2026-02-01 10:00",
                "2026-02-01 11:00",
                "2026-02-01 11:00",
                "2026-02-02 09:00",
                "2026-02-02 10:00",
                "2026-02-03 08:00",
                "2026-02-04 13:00",
                "2026-02-05 15:00",
                "2026-02-06 20:00",
            ]
        ),
    }
)
quotes3 = pd.DataFrame(
    {
        "currency": ["USD", "GBP"],
        "to_eur": [0.90, 1.20],
        "quoted_at": utc(["2026-02-02 08:00", "2026-02-01 08:00"]),
    }
)
print(raw)
```

<!-- output -->
```text
  settlement_id payer payee  amount currency                settled_at
0            a1   ana   ben    40.0      EUR 2026-02-01 10:00:00+00:00
1            a2  Ben   caro    15.0      EUR 2026-02-01 11:00:00+00:00
2            a2  Ben   caro    15.0      EUR 2026-02-01 11:00:00+00:00
3            a3  caro  caro     7.0      EUR 2026-02-02 09:00:00+00:00
4            a4   dev   ana     NaN      EUR 2026-02-02 10:00:00+00:00
5            a5   ana   ana    12.0      EUR 2026-02-03 08:00:00+00:00
6            a6   ben   dev    30.0      USD 2026-02-04 13:00:00+00:00
7            a7  caro   ana    18.0      GBP 2026-02-05 15:00:00+00:00
8            a8   dev   eli     9.0      EUR 2026-02-06 20:00:00+00:00
```

## 3.2 Small functions, each with one job, plus an audit ledger

Under time pressure, one 40-line function is hard to debug. Several 5-10 line functions let you print and test each step. Each returns a result; the audit counts what each step removed.

```python
def normalize_ids(df):
    out = df.copy()
    for col in ["payer", "payee"]:
        out[col] = out[col].str.strip().str.lower()
    return out

def drop_bad_rows(df):
    """Return (clean, audit). Drops duplicate settlement_id rows (first kept) and null amounts."""
    audit = {"input_rows": len(df)}
    dup = df.duplicated("settlement_id", keep="first")
    audit["duplicate_ids"] = int(dup.sum())
    df = df[~dup]
    null_amt = df["amount"].isna()
    audit["null_amount"] = int(null_amt.sum())
    df = df[~null_amt]
    audit["kept_rows"] = len(df)
    return df.copy(), audit

clean, audit = drop_bad_rows(normalize_ids(raw))
print(audit)
assert audit["input_rows"] == audit["kept_rows"] + audit["duplicate_ids"] + audit["null_amount"]
print(clean)
```

<!-- output -->
```text
{'input_rows': 9, 'duplicate_ids': 1, 'null_amount': 1, 'kept_rows': 7}
  settlement_id payer payee  amount currency                settled_at
0            a1   ana   ben    40.0      EUR 2026-02-01 10:00:00+00:00
1            a2   ben  caro    15.0      EUR 2026-02-01 11:00:00+00:00
3            a3  caro  caro     7.0      EUR 2026-02-02 09:00:00+00:00
5            a5   ana   ana    12.0      EUR 2026-02-03 08:00:00+00:00
6            a6   ben   dev    30.0      USD 2026-02-04 13:00:00+00:00
7            a7  caro   ana    18.0      GBP 2026-02-05 15:00:00+00:00
8            a8   dev   eli     9.0      EUR 2026-02-06 20:00:00+00:00
```

The assert is a row ledger: rows in equals rows kept plus rows dropped per reason. Note that `a3` (caro to caro) and `a5` (ana to ana) are self-transfers and survive on purpose.

Two decision notes. Deduplicating on `settlement_id` alone assumes ids are unique per event; if the same id could appear with different amounts you must not silently keep the first, so a stricter check is `df.duplicated(["settlement_id", "payer", "payee", "amount", "currency", "settled_at"])` first, then a separate alarm for conflicting duplicates. And `str.lower()` merges "Ben " and "ben": without it, "Ben " would become a different account and the zero-sum invariant would still hold - that is why invariants alone are not enough, and why you also compare the set of ids against `members`.

```python
conv = to_eur(clean, quotes3, pd.Timedelta(days=3))
print(conv[["settlement_id", "currency", "amount", "rate", "fx_status", "eur_amount"]].sort_values("settlement_id"))
```

<!-- output -->
```text
  settlement_id currency  amount  rate fx_status  eur_amount
0            a1      EUR    40.0   1.0       eur        40.0
1            a2      EUR    15.0   1.0       eur        15.0
2            a3      EUR     7.0   1.0       eur         7.0
3            a5      EUR    12.0   1.0       eur        12.0
5            a6      USD    30.0   0.9        ok        27.0
6            a7      GBP    18.0   NaN     stale         NaN
4            a8      EUR     9.0   1.0       eur         9.0
```

## 3.3 Invariants as code

Write the invariants down as a function, and call it at the end of every run. Under interview time pressure this single function catches most mistakes.

```python
def check_invariants(usable_rows, nets, daily_by_account=None, tol=1e-9):
    problems = []
    if abs(nets.sum()) > tol:
        problems.append(f"nets do not sum to zero: {nets.sum()}")
    if usable_rows["eur_amount"].isna().any():
        problems.append("NaN in usable rows")
    if (usable_rows["payer"].isna() | usable_rows["payee"].isna()).any():
        problems.append("missing party")
    if daily_by_account is not None:
        for acct, series in daily_by_account.items():
            if abs(series.sum() - nets[acct]) > tol:
                problems.append(f"daily flows of {acct} do not sum to their net")
    return problems

def account_nets(usable_rows, ids):
    inb = usable_rows.groupby("payee")["eur_amount"].sum().reindex(ids, fill_value=0.0)
    outb = usable_rows.groupby("payer")["eur_amount"].sum().reindex(ids, fill_value=0.0)
    return inb - outb

usable3 = conv[conv["eur_amount"].notna()]
ids3 = pd.Index(sorted(set(usable3["payer"]) | set(usable3["payee"]) | set(members["member_id"])), name="member_id")
nets3 = account_nets(usable3, ids3)
print(nets3.round(2))

daily3 = {
    acct: signed_flow(usable3, acct).resample("D").sum().reindex(
        pd.date_range("2026-02-01", "2026-02-07", freq="D", tz="UTC"), fill_value=0.0
    )
    for acct in ids3
}
print(check_invariants(usable3, nets3, daily3))
```

<!-- output -->
```text
member_id
ana    -40.0
ben     -2.0
caro    15.0
dev     18.0
eli      9.0
Name: eur_amount, dtype: float64
[]
```

An empty list means every invariant held. Now the important part: prove the checker can fail. A test that cannot fail is not a test.

```python
drop_one_side = usable3.copy()
drop_one_side.loc[drop_one_side["settlement_id"] == "a1", "payee"] = "ghost"
nets_bad = account_nets(drop_one_side, ids3)
print(nets_bad.sum())
```

<!-- output -->
```text
-40.0
```

Why this matters: we gave `a1` (ana pays ben 40) a payee called `ghost` that is not in the id list. `reindex` silently discarded the inbound side of that row, so Ben lost 40 of inbound and the nets now sum to -40 instead of 0. The checker would flag it: `check_invariants` would report "nets do not sum to zero". So the invariant can fail, which is what makes it a test. The cure is the union-of-ids rule: build `ids` from the data itself, then compare against `members`:

```python
ids_from_data = pd.Index(sorted(set(drop_one_side["payer"]) | set(drop_one_side["payee"])), name="member_id")
nets_ok = account_nets(drop_one_side, ids_from_data)
print(round(nets_ok.sum(), 10), "unknown ids:", sorted(set(ids_from_data) - set(members["member_id"])))
```

<!-- output -->
```text
0.0 unknown ids: ['ghost']
```

The sum is zero again and the orphan `ghost` is reported separately. The two checks (sum is zero, unknown ids reported) catch two different bugs.

## 3.4 The boundary test: exactly at the staleness limit

Your rule says "older than 3 days is stale". Is a quote exactly 3 days old stale? With `age > tolerance` it is fine. State it, and test it, with one quote exactly 3 days before the settlement and one a second more.

```python
boundary_quotes = pd.DataFrame({"currency": ["USD"], "to_eur": [0.5], "quoted_at": utc(["2026-03-01 12:00"])})
boundary_rows = pd.DataFrame(
    {
        "settlement_id": ["exact", "one_second_over", "one_second_under"],
        "payer": ["x", "x", "x"],
        "payee": ["y", "y", "y"],
        "amount": [10.0, 10.0, 10.0],
        "currency": ["USD", "USD", "USD"],
        "settled_at": utc(["2026-03-04 12:00:00", "2026-03-04 12:00:01", "2026-03-04 11:59:59"]),
    }
)
res = to_eur(boundary_rows, boundary_quotes, pd.Timedelta(days=3)).set_index("settlement_id")
print(res[["fx_status", "eur_amount"]])

# the pandas built-in tolerance, same three rows
asof_check = pd.merge_asof(
    boundary_rows.sort_values("settled_at"),
    boundary_quotes,
    left_on="settled_at",
    right_on="quoted_at",
    by="currency",
    tolerance=pd.Timedelta(days=3),
)
print(asof_check[["settlement_id", "to_eur"]])
assert res.loc["exact", "fx_status"] == "ok"
assert res.loc["one_second_over", "fx_status"] == "stale"
```

<!-- output -->
```text
                 fx_status  eur_amount
settlement_id                         
one_second_under        ok         5.0
exact                   ok         5.0
one_second_over      stale         NaN
      settlement_id  to_eur
0  one_second_under     0.5
1             exact     0.5
2   one_second_over     NaN
```

The two methods must agree: `merge_asof(tolerance=...)` accepts a gap equal to the tolerance (the exact row gets 0.5) and rejects the one second over. If a boundary must be exclusive in your business rule, you would write `age >= tolerance`, and the test would have to change. Write the test for whichever one you chose; that is the point.

A related option is `allow_exact_matches=False`: it excludes a quote with the *same* timestamp as the settlement (strictly earlier only). Useful when quotes are published at the moment of the event and may include its effect.

## 3.5 Time zones and day boundaries

"Daily flow" depends on **which midnight**. A settlement at 23:30 UTC on Jan 2 is already Jan 3 in Madrid (UTC+1 in winter). If the app reports per local day and you bucket in UTC, flows land on the wrong day.

```python
night = pd.DataFrame(
    {"settled_at": utc(["2026-01-02 22:30", "2026-01-02 23:30", "2026-01-03 00:30"]), "eur": [1.0, 10.0, 100.0]}
).set_index("settled_at")

by_utc = night["eur"].resample("D").sum()
by_madrid = night.tz_convert("Europe/Madrid")["eur"].resample("D").sum()
print(by_utc)
print(by_madrid)
```

<!-- output -->
```text
settled_at
2026-01-02 00:00:00+00:00     11.0
2026-01-03 00:00:00+00:00    100.0
Freq: D, Name: eur, dtype: float64
settled_at
2026-01-02 00:00:00+01:00      1.0
2026-01-03 00:00:00+01:00    110.0
Freq: D, Name: eur, dtype: float64
```

The same three rows give Jan 2: 11 and Jan 3: 100 in UTC, and Jan 2: 1 and Jan 3: 110 in Madrid. Neither is wrong, but they answer different questions. Rules: store timestamps in UTC; convert to the reporting time zone **before** resampling; say which zone you used in the column header; remember that days are 23 or 25 hours long around daylight-saving changes (do the conversion with `tz_convert`, never by adding a fixed offset).

Also mind the join: `merge_asof` compares instants, so time zones do not break it as long as both columns are tz-aware (or both naive). Mixing aware and naive raises an error.

## 3.6 Performance: `merge_asof` versus a cross join

Without an as-of join you might do: merge on currency (all pairs), keep pairs where `quoted_at <= settled_at`, then keep the latest per settlement. That works but creates (settlements per currency) times (quotes per currency) rows before filtering.

```python
rng = np.random.default_rng(0)
n_sett, n_quotes = 3000, 400
start = pd.Timestamp("2026-01-01", tz="UTC")
big_s = pd.DataFrame(
    {
        "settlement_id": np.arange(n_sett),
        "currency": rng.choice(["USD", "GBP"], size=n_sett),
        "settled_at": (start + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, size=n_sett), unit="min")).astype("datetime64[us, UTC]"),
    }
)
big_q = pd.DataFrame(
    {
        "currency": rng.choice(["USD", "GBP"], size=n_quotes),
        "quoted_at": (start + pd.to_timedelta(rng.integers(0, 60 * 24 * 60, size=n_quotes), unit="min")).astype("datetime64[us, UTC]"),
    }
)
big_q["to_eur"] = rng.uniform(0.8, 1.3, size=n_quotes).round(4)
big_q = big_q.drop_duplicates(["currency", "quoted_at"])

asof = pd.merge_asof(
    big_s.sort_values("settled_at"), big_q.sort_values("quoted_at"),
    left_on="settled_at", right_on="quoted_at", by="currency",
).set_index("settlement_id").sort_index()

pairs = big_s.merge(big_q, on="currency")
print("rows after currency-only join:", len(pairs), " vs settlements:", len(big_s))
pairs = pairs[pairs["quoted_at"] <= pairs["settled_at"]]
latest = pairs.sort_values("quoted_at").groupby("settlement_id").tail(1).set_index("settlement_id").sort_index()
same = np.allclose(latest["to_eur"].to_numpy(), asof["to_eur"].reindex(latest.index).to_numpy())
print("rows after time filter:", len(pairs))
print("same answer where a quote exists:", same, "| settlements with no quote at all:", int(asof["to_eur"].isna().sum()))
```

<!-- output -->
```text
rows after currency-only join: 596615  vs settlements: 3000
rows after time filter: 301414
same answer where a quote exists: True | settlements with no quote at all: 7
```

Reason about cost, not timing numbers (timings differ between machines). The cross join creates about n_settlements x n_quotes / (number of currencies) rows: 596,615 rows here from only 3,000 + 400 input rows (the printed number), and it grows with the **product**. For 10 million settlements and 100,000 quotes that product is impossible to hold in memory. `merge_asof` sorts both sides and walks them once: after sorting, work is proportional to the sum of the sizes, roughly O((n + m) log) for the sort and linear for the match. Say it as: "the join is monotone, so it needs one pass, not all pairs".

If you do not know `merge_asof`, an acceptable fallback in an interview is `numpy.searchsorted` on the sorted quote times per currency: also near-linear.

```python
usd_q = big_q[big_q["currency"] == "USD"].sort_values("quoted_at")
usd_s = big_s[big_s["currency"] == "USD"].sort_values("settled_at")
pos = np.searchsorted(usd_q["quoted_at"].to_numpy(), usd_s["settled_at"].to_numpy(), side="right") - 1
rate_search = np.where(pos >= 0, usd_q["to_eur"].to_numpy()[np.clip(pos, 0, None)], np.nan)
rate_asof = asof.loc[usd_s["settlement_id"], "to_eur"].to_numpy()
print("searchsorted matches merge_asof:", np.allclose(rate_search, rate_asof, equal_nan=True))
```

<!-- output -->
```text
searchsorted matches merge_asof: True
```

`side="right"` minus one finds the last quote with `quoted_at <= settled_at`, which is the backward, exact-matches-allowed rule.

## 3.7 Working from the documentation only, without a GenAI assistant

You can solve all of this with the official pandas documentation and a clean mind. Habits that make that possible:

- **Know where each function lives.** In the pandas docs, "API reference" groups pages by object. `pandas.merge_asof` is under *General functions* (as is `pandas.merge`, `pandas.concat`, `pandas.date_range`). `DataFrame.groupby` and `GroupBy.sum` are under *GroupBy*. `Series.reindex`, `Series.sub`, `Series.resample`, `Series.cumsum` are under *Series*. `DatetimeIndex.tz_convert` is under *Time series / date functionality* (index objects). The "User Guide" sections *Merge, join, concatenate and compare* and *Time series / date functionality* explain the same functions with examples.
- **Open the page, read three things:** the Parameters list (names, defaults), the Returns line, and the first Example. That takes a minute and answers 90% of questions like "is tolerance inclusive?".
- **Test unknown behavior on three rows** in a scratch cell (as we did in 3.4) instead of guessing.
- **Small functions.** Each function does one thing (`normalize_ids`, `drop_bad_rows`, `to_eur`, `account_nets`, `signed_flow`, `check_invariants`). When something is wrong you print the input and output of one function. Under pressure, a bug in a 5-line function takes a minute; in a 60-line block, ten.
- **Keep a "reference snippets" list in your head:** `df.groupby(k)[c].sum().reindex(ids, fill_value=0)`, `pd.merge_asof(L.sort_values(t), R.sort_values(t), on=t, by=k, direction="backward", tolerance=...)`, `s.resample("D").sum().reindex(full_range, fill_value=0).cumsum()`.
- Say aloud what you are checking: "the docs say both frames must be sorted, so I sort them right before the call."

## 3.8 Questions to ask before coding

- Is a self-transfer a real event or noise? Should it count in volume?
- Which currency do we report in, and which quote do we use: latest before the event, or end-of-day rate?
- How old can a quote be? What do we do when it is too old: use anyway with a flag, or exclude?
- Which time zone defines "a day"?
- Are ids clean (case, spaces)? Can a settlement be delivered twice? What is the key of uniqueness?
- Should accounts with no movements appear (with zero), and from which list do we take them?

## 3.9 How to explain it to a Product Owner

The conversation needs a number. Compute how much the decision matters, using the Level 2 data: what would Ana's net be if stale quotes were accepted instead of excluded?

```python
lenient = to_eur(settlements, fx_quotes, pd.Timedelta(days=365))
lenient_usable = lenient[lenient["eur_amount"].notna()]
inb_l = lenient_usable.groupby("payee")["eur_amount"].sum().reindex(ids2, fill_value=0.0)
out_l = lenient_usable.groupby("payer")["eur_amount"].sum().reindex(ids2, fill_value=0.0)
net_lenient = (inb_l - out_l).round(2)
print(pd.DataFrame({"strict_3d": net_eur, "accept_stale": net_lenient, "difference": (net_lenient - net_eur).round(2)}))
print("rows excluded under strict rule:", len(quarantine), "of", len(settlements))
```

<!-- output -->
```text
           strict_3d  accept_stale  difference
member_id                                     
ana            12.55          39.1       26.55
ben             4.00         -51.8      -55.80
caro            0.85          30.1       29.25
dev           -17.40         -17.4        0.00
rows excluded under strict rule: 4 of 11
```

Only `t7` and `t9` change between the two policies (the no-quote rows stay out in both), but Ben's balance moves a lot because `t9` is 60 USD. You can then say: "Everybody's balance is what they received minus what they sent, and all balances add up to zero - that is our built-in check. Four of the eleven transfers had no usable exchange rate under a three-day rule. I left them out of the totals and listed them instead of guessing. Accepting the old rates would move Ana's balance by the amount in the difference column; tell me which policy you prefer." Giving the size of the effect turns a technical choice into a decision.

## Warnings at this level

**Warning 1: reindexing to `members` only.** Orphan ids vanish and the nets do not sum to zero. Shown in 3.3 with `ghost`. Fix: build ids from the data, compare to members.

**Warning 2: using `merge_asof` without a `by` key.** Without `by="currency"`, a USD settlement can pick up a GBP quote that happens to be the closest in time.

```python
wrong_asof = pd.merge_asof(
    foreign.sort_values("settled_at"),
    quotes_sorted,
    left_on="settled_at",
    right_on="quoted_at",
    suffixes=("", "_q"),
    direction="backward",
)
print(wrong_asof[["settlement_id", "currency", "currency_q", "to_eur"]])
```

<!-- output -->
```text
  settlement_id currency currency_q  to_eur
0            t0      GBP        USD    0.92
1            t2      USD        USD    0.92
2            t3      GBP        GBP    1.17
3            t6      USD        GBP    1.17
4            t7      GBP        USD    0.93
5            t8      PLN        USD    0.93
6            t9      USD        USD    0.93
```

Why it is wrong: look at the rows where `currency` and `currency_q` differ: the rate is from the wrong currency. The code ran without an error. Fix: always pass `by="currency"` and assert `currency == currency_q` if you keep both columns.

**Warning 3: timestamps with different resolution or time zone.** Join keys must be the same dtype family: both tz-aware or both naive.

```python
# raises
naive_quotes = fx_quotes.assign(quoted_at=fx_quotes["quoted_at"].dt.tz_localize(None)).sort_values("quoted_at")
pd.merge_asof(foreign, naive_quotes, left_on="settled_at", right_on="quoted_at", by="currency")
```

<!-- output -->
```text
MergeError: incompatible merge keys [1] datetime64[us, UTC] and dtype('<M8[us]'), must be the same type
```

Why: you cannot compare an instant in UTC with a clock reading with no zone. Fix: `tz_localize("UTC")` the naive side if you know it is UTC, never drop the zone from the aware side.

**Warning 4: confusing gross volume with net.** "Total transfers" from the sum of all amounts is gross volume and counts a self-transfer; the sum of net positions is always 0. If a candidate reports "total net flow" as the sum of all nets, the answer 0 is correct and useless. Say which one you mean.

## Level 3 self-check

- Can you list three invariants and one input problem each would catch?
- Can you show that your boundary rule is inclusive or exclusive using a test with a row exactly at the limit?
- Can you explain why bucketing in UTC and in Madrid gives different daily flows?
- Can you explain, without timing numbers, why a cross join does not scale and `merge_asof` does?
- Can you name the docs page for each function you used?

---

# Say it out loud (60-90 seconds)

"One row of the ledger is one movement from payer to payee, and the output is one row per account. I compute inbound and outbound with two groupbys, align them on the union of all ids found in the data with `reindex` and `fill_value=0`, and take inbound minus outbound. Self-transfers I keep and show they net to zero; they only change gross volume. For other currencies I convert to EUR before summing, using a backward `merge_asof` by currency so each settlement gets the latest quote at or before it, never a future one, with a three-day tolerance; both sides sorted first. I report how many rows had no quote or a stale quote instead of silently dropping them. For daily flow I convert to the reporting time zone, resample by day, reindex to the full range with zeros, and take the cumulative sum. I finish by checking that the nets sum to zero and the daily flows sum to the net, and I test the boundary at exactly three days."

---

# Practice ladder

Each exercise defines its own data, so every solution runs on its own.

## Easy 1: net position with a sender-only account

Ledger: `p->q 10`, `q->r 4`, `s->p 3`. Compute the net for p, q, r, s. Verify the sum is 0.

<details>
<summary>Solution</summary>

```python
ex1 = pd.DataFrame({"payer": ["p", "q", "s"], "payee": ["q", "r", "p"], "amount": [10.0, 4.0, 3.0]})
ids_e1 = sorted(set(ex1["payer"]) | set(ex1["payee"]))
n1 = ex1.groupby("payee")["amount"].sum().reindex(ids_e1, fill_value=0.0) - ex1.groupby("payer")["amount"].sum().reindex(ids_e1, fill_value=0.0)
print(n1)
assert n1.sum() == 0
assert n1["p"] == -7.0 and n1["s"] == -3.0 and n1["r"] == 4.0
```

<!-- output -->
```text
payee
p   -7.0
q    6.0
r    4.0
s   -3.0
Name: amount, dtype: float64
```

Hand check: p receives 3 and sends 10 = -7; q receives 10 and sends 4 = 6; r receives 4; s sends 3.

</details>

## Easy 2: a self-transfer changes volume, not net

Using `ex2` below, compute net with and without the self-transfer and the gross volume with and without it.

<details>
<summary>Solution</summary>

```python
ex2 = pd.DataFrame({"payer": ["a", "b", "a"], "payee": ["b", "b", "c"], "amount": [5.0, 7.0, 2.0]})
def net_fn(d):
    ids = sorted(set(d["payer"]) | set(d["payee"]))
    return d.groupby("payee")["amount"].sum().reindex(ids, fill_value=0.0) - d.groupby("payer")["amount"].sum().reindex(ids, fill_value=0.0)
with_self = net_fn(ex2)
without_self = net_fn(ex2[ex2["payer"] != ex2["payee"]])
print(with_self.to_dict(), without_self.to_dict())
print(ex2["amount"].sum(), ex2.loc[ex2["payer"] != ex2["payee"], "amount"].sum())
assert with_self.equals(without_self)
```

<!-- output -->
```text
{'a': -7.0, 'b': 5.0, 'c': 2.0} {'a': -7.0, 'b': 5.0, 'c': 2.0}
14.0 7.0
```

Net is identical; gross volume is 14 with it and 7 without it.

</details>

## Medium 1: as-of FX with a tolerance and status

Convert the three rows in `ex3` using the latest EUR quote at or before each row, tolerance 2 days. Report each row's status and verify with a hand calculation.

<details>
<summary>Solution</summary>

```python
ex3 = pd.DataFrame(
    {"id": ["r1", "r2", "r3"], "currency": ["USD", "USD", "CHF"], "amount": [100.0, 100.0, 100.0],
     "t": pd.to_datetime(["2026-04-02 10:00", "2026-04-06 10:00", "2026-04-02 10:00"], utc=True)}
)
q3 = pd.DataFrame({"currency": ["USD"], "to_eur": [0.9], "q": pd.to_datetime(["2026-04-01 10:00"], utc=True)})
m3 = pd.merge_asof(ex3.sort_values("t"), q3.sort_values("q"), left_on="t", right_on="q", by="currency", tolerance=pd.Timedelta(days=2))
m3["eur"] = m3["amount"] * m3["to_eur"]
print(m3[["id", "currency", "to_eur", "eur"]].sort_values("id"))
res3 = m3.set_index("id")
assert abs(res3.loc["r1", "eur"] - 90.0) < 1e-9
assert pd.isna(res3.loc["r2", "eur"]) and pd.isna(res3.loc["r3", "eur"])
```

<!-- output -->
```text
   id currency  to_eur   eur
0  r1      USD     0.9  90.0
2  r2      USD     NaN   NaN
1  r3      CHF     NaN   NaN
```

r1 is 1 day after the quote: ok, 100 x 0.9 = 90. r2 is 5 days after: stale, NaN. r3 is CHF with no quote: NaN.

</details>

## Medium 2: daily flow with gaps and a running balance

One account `z` has +10 on Jan 1, nothing on Jan 2, -4 on Jan 3, with window Jan 1 to Jan 5. Produce flow and balance per day, including days 2, 4 and 5.

<details>
<summary>Solution</summary>

```python
ex4 = pd.Series([10.0, -4.0], index=pd.to_datetime(["2026-01-01 08:00", "2026-01-03 09:00"], utc=True))
days4 = pd.date_range("2026-01-01", "2026-01-05", freq="D", tz="UTC")
flow4 = ex4.resample("D").sum().reindex(days4, fill_value=0.0)
bal4 = flow4.cumsum()
print(pd.DataFrame({"flow": flow4, "balance": bal4}))
assert flow4.sum() == 6.0 and bal4.iloc[-1] == 6.0 and len(flow4) == 5
```

<!-- output -->
```text
                           flow  balance
2026-01-01 00:00:00+00:00  10.0     10.0
2026-01-02 00:00:00+00:00   0.0     10.0
2026-01-03 00:00:00+00:00  -4.0      6.0
2026-01-04 00:00:00+00:00   0.0      6.0
2026-01-05 00:00:00+00:00   0.0      6.0
```

</details>

## Senior 1: boundary test for a staleness rule

Write a function `fx_status(age, limit)` that returns `ok`/`stale` and two assertions proving that exactly at the limit is `ok` and one microsecond past is `stale`. Then show `merge_asof(tolerance=limit)` agrees on a pair of rows.

<details>
<summary>Solution</summary>

```python
def fx_status(age, limit):
    return "stale" if age > limit else "ok"

lim = pd.Timedelta(days=2)
assert fx_status(lim, lim) == "ok"
assert fx_status(lim + pd.Timedelta(microseconds=1), lim) == "stale"

q5 = pd.DataFrame({"currency": ["USD"], "to_eur": [1.0], "q": pd.to_datetime(["2026-05-01 00:00:00"], utc=True)})
l5 = pd.DataFrame(
    {"id": ["at", "past"], "currency": ["USD", "USD"],
     "t": pd.to_datetime(["2026-05-03 00:00:00", "2026-05-03 00:00:01"], utc=True)}
)
r5 = pd.merge_asof(l5.sort_values("t"), q5, left_on="t", right_on="q", by="currency", tolerance=lim).set_index("id")
print(r5["to_eur"])
assert r5.loc["at", "to_eur"] == 1.0 and pd.isna(r5.loc["past", "to_eur"])
```

<!-- output -->
```text
id
at      1.0
past    NaN
Name: to_eur, dtype: float64
```

</details>

## Senior 2: prove the invariant checker can fail

Build a ledger, show the zero-sum check passes, then corrupt it (drop only the inbound side of one row by making its payee a name outside the id list) and show the check fails. Then fix by building ids from data and reporting unknown ids.

<details>
<summary>Solution</summary>

```python
ex6 = pd.DataFrame({"payer": ["u", "v", "w"], "payee": ["v", "w", "u"], "amount": [5.0, 3.0, 1.0]})
members6 = ["u", "v", "w"]

def nets6(d, ids):
    return d.groupby("payee")["amount"].sum().reindex(ids, fill_value=0.0) - d.groupby("payer")["amount"].sum().reindex(ids, fill_value=0.0)

assert nets6(ex6, members6).sum() == 0
corrupt = ex6.copy()
corrupt.loc[0, "payee"] = "typo"
bad_sum = nets6(corrupt, members6).sum()
print("bad sum:", bad_sum)
assert bad_sum == -5.0

ids_data = sorted(set(corrupt["payer"]) | set(corrupt["payee"]))
fixed = nets6(corrupt, ids_data)
unknown = sorted(set(ids_data) - set(members6))
print(fixed.sum(), unknown)
assert fixed.sum() == 0 and unknown == ["typo"]
```

<!-- output -->
```text
bad sum: -5.0
0.0 ['typo']
```

</details>

## Explain it to an interviewer

Out loud, in under a minute: "Why does `inbound - outbound` give a wrong answer for an account that only sends, and how do you show the final numbers are right?" Use the words union of ids, `reindex`, `fill_value`, and invariant.

---

# Cheat sheet

- Ledger row = one movement. Output grain = one row per account (or per account per day).
- Net = inbound - outbound. Build both with `groupby`, then `reindex(all_ids, fill_value=0)`. All ids come from the data (union of payers and payees), then compare with the member list.
- Self-transfers: net unaffected; volume affected. Choose, state, test.
- Convert currency before summing. Keep a status column (`eur`, `ok`, `stale`, `no_quote`) and count each.
- `pd.merge_asof(left.sort_values(t), right.sort_values(t), left_on=t, right_on=t, by=key, direction="backward", tolerance=Timedelta)`. Both sorted. Backward = no future. Tolerance gap equal to the limit is accepted.
- Daily flow: convert to the reporting time zone, `resample("D").sum()`, `reindex(full_date_range, fill_value=0)`, `cumsum()`.
- Invariants: nets sum to 0 (single currency); daily flows sum to net; row ledger in = kept + dropped; no unknown ids.
- A checker that cannot fail is not a check: corrupt the data once to see it fail.
- Cross join is n x m rows; as-of join is sort plus one pass.
- Docs habit: Parameters, Returns, first Example; test on three rows.
