# Lesson: data-quality checks in pandas - profiling, dirty values, duplicates, findings reports and quarantine

This lesson is self-contained. You do not need any other file to follow it. Every table used here is defined in the lesson itself, and every output shown was produced by running the code with pandas 3.0 and NumPy 2.5.

**Who it is for:** you, preparing for a data-science live-coding interview where the interviewer says "here is a messy export, tell me what is wrong with it". It starts from "what does `info()` print" and ends with how a senior person builds a checker that can be tested, run before and after a join, and explained to an analyst who does not code.

**Example world:** an online shop. The `orders` table is an export from the order system. It is deliberately dirty: amounts stored as text, currency codes in mixed case with stray spaces, ids that repeat, negative amounts, dates in the future.

## Why this gets asked

Real data is never clean, and almost every analysis starts by finding out how dirty it is. The interviewer is not checking that you know `isna()`. They are checking four habits:

1. You look before you transform (profile first, clean second).
2. You can tell **different kinds of duplicate** apart, because each needs a different fix.
3. You never silently throw data away. Every dropped row is counted and has a reason.
4. You report in a form somebody can act on: what is wrong, how many rows, which ids, how bad, what to do.

A strong answer sounds like: "Before I fix anything I will profile the table: nulls, types, duplicates. I will return a findings table, one row per check, with the number of rows, a few example ids, a severity and a suggested action. Bad rows go to a quarantine frame, not into the bin, and I will assert that good plus bad equals the input. If the table is later joined to users, I will run the same report after the join so I can say which problems were in the source and which the join created."

## Glossary (read once, refer back)

- **Data quality:** how fit the data is for the question you want to answer. Usually described with five dimensions:
  - **Validity:** values follow the rules (an amount is a number, a currency is a known code, a date is not in the future).
  - **Completeness:** required values are present (few nulls where you need a value).
  - **Uniqueness:** one real-world thing appears once (one order is one row).
  - **Consistency:** the same fact is written the same way (`USD`, not `usd` and ` USD`), and tables agree with each other.
  - **Timeliness:** the data is recent enough and arrives on time.
- **Profiling:** looking at a table to learn its shape, types, nulls, ranges and value frequencies before changing anything.
- **Primary key:** the column that should be unique per row (here `order_id`).
- **Duplicate key:** the same `order_id` appears on more than one row. The rows may or may not be identical.
- **Duplicate full row:** every column is equal. A pure copy.
- **Duplicate logical row:** two rows with **different** ids that describe the same real event (same customer, item, amount, day). Typical cause: a double click that created two orders.
- **Coercion:** converting a value to another type and turning failures into a missing value (`NaN`) instead of raising an error.
- **Normalization:** writing the same fact in one standard form (`" usd "` becomes `"USD"`).
- **Impossible value:** a value that cannot be true under the business rules (negative price, order dated next year). Different from an **outlier**, which is unusual but possible.
- **Finding:** one line in a report: a check that was run and what it found.
- **Severity:** how bad a finding is (for example `low`, `medium`, `high`).
- **Quarantine:** setting suspicious rows aside in a separate table for review, instead of deleting or silently keeping them.
- **Reconciliation:** proving that nothing was lost: rows in = rows kept + rows quarantined.
- **Join artifact:** a problem that appears only after a join (extra rows from a duplicated key, nulls from an unmatched row). It is not in either source table.
- **Fan-out:** a join that multiplies rows because the key is duplicated on the other side.
- **Orphan:** a row whose foreign key has no match in the other table.
- **Rate:** a count divided by the number of rows (`3 / 1,000,000`). Alerts should use rates, because a count means nothing without the table size.

---

# Level 1: Foundations

Goal: look at a table, say what is wrong with it in plain words, and know which pandas call shows each kind of problem.

## 1.1 A tiny dirty export

Eight rows, small enough to check by eye.

```python
import numpy as np
import pandas as pd

raw = pd.DataFrame(
    {
        "order_id": ["A1", "A2", "A3", "A4", "A5", "A5", "A6", "A7"],
        "amount": ["19.99", "5.00", "abc", "12.50", "30.00", "30.00", "-4.00", None],
        "currency": ["USD", "usd", " EUR", "EUR", "GBP", "GBP", "USD", None],
        "placed_at": [
            "2026-01-03", "2026-01-03", "2026-01-04", "2026-01-05",
            "2026-01-05", "2026-01-05", "2026-01-06", "2026-01-07",
        ],
    }
)
print(raw)
```

<!-- output -->
```text
  order_id amount currency   placed_at
0       A1  19.99      USD  2026-01-03
1       A2   5.00      usd  2026-01-03
2       A3    abc      EUR  2026-01-04
3       A4  12.50      EUR  2026-01-05
4       A5  30.00      GBP  2026-01-05
5       A5  30.00      GBP  2026-01-05
6       A6  -4.00      USD  2026-01-06
7       A7    NaN      NaN  2026-01-07
```

Look at it as an analyst before running any function. Possible problems you can already see:

- `A3` has the amount `"abc"`. Not a number.
- `A5` appears twice with identical content.
- `A6` has a negative amount.
- `A7` has no amount and no currency.
- The currency codes are written `USD`, `usd` and ` EUR` (with a leading space).

The goal of profiling is to make the computer show you the same things, so it still works on 8 million rows.

## 1.2 `info()`: shape, types, non-null counts

```python
raw.info()
```

<!-- output -->
```text
<class 'pandas.DataFrame'>
RangeIndex: 8 entries, 0 to 7
Data columns (total 4 columns):
 #   Column     Non-Null Count  Dtype
---  ------     --------------  -----
 0   order_id   8 non-null      str  
 1   amount     7 non-null      str  
 2   currency   7 non-null      str  
 3   placed_at  8 non-null      str  
dtypes: str(4)
memory usage: 388.0 bytes
```

Read it line by line:

- `8 entries` is the row count.
- The `Non-Null Count` column tells you how many values are present. `amount` has 7 of 8, so one is missing. `currency` also has 7.
- `Dtype` is the storage type. In pandas 3 text columns show as `str`. **`amount` is `str`, not a number.** That is already a finding: an amount that cannot be summed or compared.

## 1.3 `isna().sum()`: nulls per column

```python
print(raw.isna().sum())
print(raw.isna().mean().round(3))
```

<!-- output -->
```text
order_id     0
amount       1
currency     1
placed_at    0
dtype: int64
order_id     0.000
amount       0.125
currency     0.125
placed_at    0.000
dtype: float64
```

`isna()` gives a True/False table the same shape as the data. `sum()` counts the True values per column, `mean()` gives the **share** (True counts as 1). Both are useful: the count for debugging, the share for judging how serious it is.

## 1.4 `describe()`: what is in a column

```python
print(raw.describe(include="all"))
```

<!-- output -->
```text
       order_id amount currency   placed_at
count         8      7        7           8
unique        7      6        5           5
top          A5  30.00      USD  2026-01-05
freq          2      2        2           3
```

For text columns `describe` shows `count` (non-null), `unique` (distinct values), `top` (most common) and `freq` (how often). Notice that `amount` gets text statistics, not `mean` and `min`. If you expected a numeric summary and did not get one, the column is not numeric. Compare with the output after converting:

```python
amount_num = pd.to_numeric(raw["amount"], errors="coerce")
print(amount_num.describe())
```

<!-- output -->
```text
count     6.000000
mean     15.581667
std      13.712185
min      -4.000000
25%       6.875000
50%      16.245000
75%      27.497500
max      30.000000
Name: amount, dtype: float64
```

`describe` ignores the missing values, so `count` is 6 (8 rows minus `"abc"` minus the missing amount). The `min` of `-4.0` is the negative amount. You would not have seen that from the text version.

## 1.5 `value_counts()`: the spelling of categories

```python
print(raw["currency"].value_counts(dropna=False))
```

<!-- output -->
```text
currency
USD     2
GBP     2
usd     1
 EUR    1
EUR     1
NaN     1
Name: count, dtype: int64
```

`dropna=False` keeps the missing values in the table. Without it you would never see how many are missing. The table shows `USD` and `usd` as two different values, and ` EUR` (with a space) as its own value. For `groupby`, these are different groups, so a total per currency would be split.

## 1.6 `duplicated()`: repeated rows

```python
print(raw.duplicated())
print(raw[raw.duplicated(keep=False)])
print(raw["order_id"].duplicated().sum(), "rows repeat an earlier order_id")
```

<!-- output -->
```text
0    False
1    False
2    False
3    False
4    False
5     True
6    False
7    False
dtype: bool
  order_id amount currency   placed_at
4       A5  30.00      GBP  2026-01-05
5       A5  30.00      GBP  2026-01-05
1 rows repeat an earlier order_id
```

`duplicated()` returns True for a row that is identical to a **previous** row. The first copy is False. `keep=False` marks all copies, which is what you want when you are inspecting them.

## 1.7 Five dimensions applied to this table

| Dimension    | Question                       | What we found in `raw`                       |
|--------------|--------------------------------|----------------------------------------------|
| Validity     | Are values legal?              | `"abc"` amount, `-4.00` amount               |
| Completeness | Are required values present?   | `A7` has no amount and no currency           |
| Uniqueness   | Is each order once?            | `A5` twice                                   |
| Consistency  | Same fact, same spelling?      | `USD` / `usd` / ` EUR`; text amounts          |
| Timeliness   | Is it recent and on time?      | Not testable without load times; we check dates for the future later |

Say it like this in an interview: "I check validity, completeness, uniqueness, consistency, and where I can, timeliness."

## 1.8 Warning: a text column can be "summed"

```python
print(raw["amount"].sum())
```

<!-- output -->
```text
19.995.00abc12.5030.0030.00-4.00
```

It did not fail. On a text column, `sum()` glues the strings together, the way Python adds strings. The result is a long string of digits and letters, not a number. A result that is not an error can still be nonsense. **Fix:** check `dtypes` first and convert with `pd.to_numeric` (Level 2).

## Level 1 self-check

- Can you name the three pandas calls that show types, nulls and spelling of categories?
- Can you tell why `describe()` printed no `mean` for `amount`?
- Can you explain the difference between `duplicated()` and `duplicated(keep=False)`?
- Can you name the five data-quality dimensions and give one example of each?

---

# Level 2: Working practitioner

Goal: handle real messiness. Tell the three kinds of duplicate apart, convert types safely, normalize spelling, apply rules for impossible values, and produce a findings report an analyst can act on.

## 2.1 A messier table

Sixteen orders. Today's date, for the "future" rule, is fixed at 2026-03-01.

```python
orders = pd.DataFrame(
    {
        "order_id": [
            "O-100", "O-100", "O-101", "O-102", "O-103", "O-104", "O-105", "O-106",
            "O-107", "O-107", "O-108", "O-108", "O-109", "O-110", "O-111", "O-112",
        ],
        "customer_id": [
            "C1", "C1", "C2", "C2", "C3", "C4", "C5", "C5",
            "C6", "C6", "C7", "C7", "C8", "C1", "C9", None,
        ],
        "sku": [
            "tee", "tee", "mug", "mug", "cap", "tee", "cap", "tee",
            "mug", "mug", "tee", "tee", "cap", "tee", "mug", "cap",
        ],
        "amount": [
            "25.00", "25.00", "9.50", "9.50", "1,299.50", "abc", "0", "-15.00",
            "12.00", "12.00", "30.00", "45.00", "18.00", None, "7.25", "20.00",
        ],
        "currency": [
            "USD", "USD", "usd", "usd", "EUR", "EUR", "GBP", "GBP",
            " EUR ", "EUR", "USD", "USD", "usd", "USD", "XYZ", "GBP",
        ],
        "placed_at": [
            "2026-02-01", "2026-02-01", "2026-02-01", "2026-02-01", "2026-02-02", "2026-02-02",
            "2026-02-03", "2026-02-03", "2026-02-04", "2026-02-04", "2026-02-05", "2026-02-06",
            "2027-01-15", "2026-02-06", "2026-02-06", "2026-02-07",
        ],
    }
)
TODAY = pd.Timestamp("2026-03-01")
print(orders.shape)
print(orders.dtypes)
print(orders.isna().sum())
```

<!-- output -->
```text
(16, 6)
order_id       str
customer_id    str
sku            str
amount         str
currency       str
placed_at      str
dtype: object
order_id       0
customer_id    1
sku            0
amount         1
currency       0
placed_at      0
dtype: int64
```

The grain: **one row should be one order**, key `order_id`. Every check below is a statement about that sentence.

## 2.2 Three kinds of duplicate

These are different problems. Mixing them up leads to the wrong fix.

1. **Duplicate key:** the same `order_id` on more than one row. The system promised uniqueness, so this is a contract violation.
2. **Duplicate full row:** every column is identical. Pure copy, safe to drop one.
3. **Duplicate logical row:** different ids, same business content. A double click, or two systems both recording the sale. Not safe to drop without asking.

```python
dup_key = orders["order_id"].duplicated(keep=False)
dup_full = orders.duplicated(keep=False)
print("dup key rows :", int(dup_key.sum()))
print("dup full rows:", int(dup_full.sum()))
print(orders[dup_key])
```

<!-- output -->
```text
dup key rows : 6
dup full rows: 2
   order_id customer_id  sku amount currency   placed_at
0     O-100          C1  tee  25.00      USD  2026-02-01
1     O-100          C1  tee  25.00      USD  2026-02-01
8     O-107          C6  mug  12.00     EUR   2026-02-04
9     O-107          C6  mug  12.00      EUR  2026-02-04
10    O-108          C7  tee  30.00      USD  2026-02-05
11    O-108          C7  tee  45.00      USD  2026-02-06
```

Three ids are repeated before any cleaning (6 rows). `O-100` is a pure copy, both rows are identical (`dup_full` is True for them). The `O-107` pair looks different (`" EUR "` with spaces versus `"EUR"`), so the raw full-row check misses it, but it is the same order. `O-108` is the worst: same id, **different** amount (30.00 versus 45.00) and date. Dropping "the duplicate" would pick an answer arbitrarily. That needs a human or a rule such as "latest update wins".

We will see the O-107 pair become a full duplicate after normalization (2.4). The logical duplicates need cleaned values first, so we come back to them in 2.5.

## 2.3 Converting text to numbers: `astype(float)` versus `to_numeric`

```python
print(pd.to_numeric(orders["amount"], errors="coerce").tolist())
```

<!-- output -->
```text
[25.0, 25.0, 9.5, 9.5, nan, nan, 0.0, -15.0, 12.0, 12.0, 30.0, 45.0, 18.0, nan, 7.25, 20.0]
```

`errors="coerce"` turns anything it cannot parse into `NaN`. Two different things become `NaN` and you must tell them apart:

- the value was **already missing** (`None`) - a completeness problem;
- the value was **present but unparseable** (`"abc"`, `"1,299.50"`) - a validity problem.

```python
amount_num = pd.to_numeric(orders["amount"], errors="coerce")
unparseable = orders["amount"].notna() & amount_num.isna()
print(orders.loc[unparseable, ["order_id", "amount"]])
print("already missing:", int(orders["amount"].isna().sum()))
```

<!-- output -->
```text
  order_id    amount
4    O-103  1,299.50
5    O-104       abc
already missing: 1
```

The key expression is `original.notna() & converted.isna()`: present before, missing after. That is "failed to parse". Without it, coercion hides the failures.

Notice `"1,299.50"`. It is a perfectly good number written with a thousands separator, and `to_numeric` rejects it. A more careful cleaner removes the commas first and then converts, but only if you know the format. In some countries `"12,50"` means 12.5. Do not guess a locale: report the rows and ask.

```python
amount_try2 = pd.to_numeric(orders["amount"].str.replace(",", "", regex=False), errors="coerce")
print(amount_try2.tolist())
```

<!-- output -->
```text
[25.0, 25.0, 9.5, 9.5, 1299.5, nan, 0.0, -15.0, 12.0, 12.0, 30.0, 45.0, 18.0, nan, 7.25, 20.0]
```

Now only `"abc"` and the missing value remain `NaN`. We will use the plain `amount_num` (no comma stripping) in the report, and flag `"1,299.50"` as a parse failure with an action of "confirm format with the source team".

## 2.4 Normalizing case and whitespace

```python
cur_clean = orders["currency"].str.strip().str.upper()
print(orders["currency"].value_counts(dropna=False).to_dict())
print(cur_clean.value_counts(dropna=False).to_dict())
```

<!-- output -->
```text
{'USD': 5, 'usd': 3, 'EUR': 3, 'GBP': 3, ' EUR ': 1, 'XYZ': 1}
{'USD': 8, 'EUR': 4, 'GBP': 3, 'XYZ': 1}
```

Before: `usd`, `USD`, ` EUR ` and `EUR` are four spellings of two currencies. After `strip()` and `upper()` there are fewer groups. `str.strip()` removes spaces at both ends, `str.upper()` makes the case the same. The `.str` accessor works on a whole column at once and keeps `NaN` as missing.

Normalization is **not** validation. `XYZ` is cleanly spelled but not a currency we accept. So we keep a list of allowed codes:

```python
ALLOWED = {"USD", "EUR", "GBP"}
unknown_cur = cur_clean.notna() & ~cur_clean.isin(ALLOWED)
print(orders.loc[unknown_cur, ["order_id", "currency"]])
```

<!-- output -->
```text
   order_id currency
14    O-111      XYZ
```

Now the `O-107` pair after cleaning:

```python
tmp = orders.assign(currency=cur_clean)
print(tmp[tmp["order_id"] == "O-107"])
print(int(tmp.duplicated(keep=False).sum()), "rows are full duplicates after cleaning")
```

<!-- output -->
```text
  order_id customer_id  sku amount currency   placed_at
8    O-107          C6  mug  12.00      EUR  2026-02-04
9    O-107          C6  mug  12.00      EUR  2026-02-04
4 rows are full duplicates after cleaning
```

The raw check found `O-100` only (2 rows). After cleaning, `O-107` joins it (4 rows). The order matters: **normalize first, then look for duplicates**.

## 2.5 Logical duplicates

Different ids, same business content. Pick the columns that define "the same event": customer, item, amount, currency, day.

```python
placed = pd.to_datetime(orders["placed_at"], format="%Y-%m-%d", errors="coerce")
logical_cols = ["customer_id", "sku", "amount_num", "cur", "day"]
work = pd.DataFrame(
    {
        "order_id": orders["order_id"],
        "customer_id": orders["customer_id"],
        "sku": orders["sku"],
        "amount_num": amount_num,
        "cur": cur_clean,
        "day": placed,
    }
)
logical = work.duplicated(logical_cols, keep=False) & ~dup_key
print(work[logical])
```

<!-- output -->
```text
  order_id customer_id  sku  amount_num  cur        day
2    O-101          C2  mug         9.5  USD 2026-02-01
3    O-102          C2  mug         9.5  USD 2026-02-01
```

`& ~dup_key` removes rows that are already caught as duplicate keys, so we only list pairs with **different ids**. Here, `O-101` and `O-102` are the same customer buying the same mug for 9.50 on the same day. Maybe a double click, maybe a family buying two mugs. The data cannot tell you. The finding says "possible double order", severity medium, action "ask the product team whether two identical orders per day can be legitimate".

## 2.6 Rules for impossible values

Write the rules as a table before writing code. It makes the discussion with the interviewer (or the business) concrete.

| Rule                     | Condition                         | Severity | Suggested action                          |
|--------------------------|-----------------------------------|----------|-------------------------------------------|
| `negative_amount`        | amount < 0                        | high     | quarantine; may be a refund, ask          |
| `zero_amount`            | amount == 0                       | medium   | quarantine; free order or a bug?          |
| `future_date`            | placed_at > today                 | high     | quarantine; check clock or typo           |
| `unknown_currency`       | clean code not in allowed list    | high     | quarantine; do not convert               |

```python
neg = amount_num < 0
zero = amount_num == 0
future = placed > TODAY
print(orders.loc[neg, ["order_id", "amount"]])
print(orders.loc[zero, ["order_id", "amount"]])
print(orders.loc[future, ["order_id", "placed_at"]])
```

<!-- output -->
```text
  order_id  amount
7    O-106  -15.00
  order_id amount
6    O-105      0
   order_id   placed_at
12    O-109  2027-01-15
```

Why `amount_num < 0` is safe with `NaN`: comparing `NaN < 0` gives `False`, so unparseable amounts are not double-counted as negative. That is a pleasant property, but it also means these rules are **blind to the rows they cannot parse**. The parse-failure check must exist separately.

Negative is not always wrong. A refund can legitimately be negative. The point of the severity and action columns is to write down the **assumption** ("this system does not use negative amounts for refunds") so somebody can correct it.

## 2.7 A findings report

One row per check. Columns: `check`, `n_rows`, `example_ids`, `severity`, `suggested_action`.

```python
def finding(df, mask, check, severity, action):
    mask = mask.fillna(False).astype(bool)
    ids = df.loc[mask, "order_id"].astype(str).head(3).tolist()
    return {
        "check": check,
        "n_rows": int(mask.sum()),
        "example_ids": ", ".join(ids),
        "severity": severity,
        "suggested_action": action,
    }

rows = [
    finding(orders, orders["order_id"].isna(), "null_order_id", "high", "reject; cannot identify the order"),
    finding(orders, orders["customer_id"].isna(), "null_customer_id", "medium", "keep for revenue; exclude from per-user metrics"),
    finding(orders, orders["amount"].isna(), "null_amount", "high", "quarantine; ask source why amount is missing"),
    finding(orders, unparseable, "unparseable_amount", "high", "quarantine; confirm number format with source"),
    finding(orders, neg, "negative_amount", "high", "quarantine; confirm whether refunds are negative"),
    finding(orders, zero, "zero_amount", "medium", "quarantine; free order or bug?"),
    finding(orders, future, "future_date", "high", "quarantine; check clock or typo"),
    finding(orders, unknown_cur, "unknown_currency", "high", "quarantine; do not convert"),
    finding(orders, orders["currency"].notna() & (orders["currency"] != cur_clean), "currency_needs_normalizing", "low", "normalize with strip().upper()"),
    finding(orders, dup_key, "duplicate_key", "high", "dedupe identical copies; escalate conflicting ones"),
    finding(work, logical, "duplicate_logical_row", "medium", "ask product whether repeat orders are legitimate"),
]
report = pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)
print(report)
```

<!-- output -->
```text
                         check  n_rows          example_ids severity                                    suggested_action
0                null_order_id       0                          high                   reject; cannot identify the order
1             null_customer_id       1                O-112   medium     keep for revenue; exclude from per-user metrics
2                  null_amount       1                O-110     high        quarantine; ask source why amount is missing
3           unparseable_amount       2         O-103, O-104     high       quarantine; confirm number format with source
4              negative_amount       1                O-106     high    quarantine; confirm whether refunds are negative
5                  zero_amount       1                O-105   medium                      quarantine; free order or bug?
6                  future_date       1                O-109     high                     quarantine; check clock or typo
7             unknown_currency       1                O-111     high                          quarantine; do not convert
8   currency_needs_normalizing       4  O-101, O-102, O-107      low                      normalize with strip().upper()
9                duplicate_key       6  O-100, O-100, O-107     high  dedupe identical copies; escalate conflicting ones
10       duplicate_logical_row       2         O-101, O-102   medium    ask product whether repeat orders are legitimate
```

A report like this can go straight into a ticket. Order the rows by severity when you present it:

```python
sev_order = pd.CategoricalDtype(["high", "medium", "low"], ordered=True)
shown = report[report["n_rows"] > 0].astype({"severity": sev_order}).sort_values(["severity", "n_rows"], ascending=[True, False])
print(shown[["check", "n_rows", "example_ids", "severity"]].to_string(index=False))
```

<!-- output -->
```text
                     check  n_rows         example_ids severity
             duplicate_key       6 O-100, O-100, O-107     high
        unparseable_amount       2        O-103, O-104     high
               null_amount       1               O-110     high
           negative_amount       1               O-106     high
               future_date       1               O-109     high
          unknown_currency       1               O-111     high
     duplicate_logical_row       2        O-101, O-102   medium
          null_customer_id       1               O-112   medium
               zero_amount       1               O-105   medium
currency_needs_normalizing       4 O-101, O-102, O-107      low
```

### Notes at this level

- Normalize before you test for duplicates and before you test categories.
- Keep the original column untouched and make the cleaned version a new column or a new frame. The original is evidence.
- Every rule is a business assumption. Name it, then confirm it.
- `example_ids` is what makes a report actionable: the analyst can open three rows and see the problem.

### Warnings at this level

**Warning 1: `astype(float)` crashes, `to_numeric(errors="coerce")` silently hides.**

```python
# raises
orders["amount"].astype(float)
```

<!-- output -->
```text
ValueError: could not convert string to float: '1,299.50'
```

`astype(float)` raises on the first bad string. That is annoying but **honest**: you know something is wrong. The opposite failure is quieter:

```python
total_silent = pd.to_numeric(orders["amount"], errors="coerce").sum()
print(total_silent)
print(int(unparseable.sum()), "unparseable and", int(orders["amount"].isna().sum()), "missing amounts were skipped in that total")
```

<!-- output -->
```text
198.25
2 unparseable and 1 missing amounts were skipped in that total
```

The total is a clean number. Nothing tells you that the 1,299.50 order was dropped from it. Coercion is fine, **if you count the failures right away** with `notna() & isna()`. Never coerce without that count.

**Warning 2: `duplicated()` marks only the later copies by default.**

```python
print(orders.duplicated().sum(), "marked by default")
print(orders.duplicated(keep=False).sum(), "marked with keep=False")
print(orders[orders.duplicated()]["order_id"].tolist())
```

<!-- output -->
```text
1 marked by default
2 marked with keep=False
['O-100']
```

By default, the first copy is False, so "the duplicates" excludes the row you will keep. If you want to look at the whole group (to see whether the copies agree), you need `keep=False`. If you want a **count of problems** versus a **count of extra rows**, know which one you are reporting. "2 rows involved" and "1 extra row" are both true; say which.

**Warning 3: `object` columns hide mixed types.**

```python
mixed = pd.Series([10, "20", 30.5, None, "x"], dtype="object")
print(mixed.dtype)
print(mixed.map(type).value_counts())
```

<!-- output -->
```text
object
<class 'str'>         2
<class 'int'>         1
<class 'float'>       1
<class 'NoneType'>    1
Name: count, dtype: int64
```

The dtype says `object` which means "anything". The `map(type)` trick shows what is really inside: ints, strings, floats, and `None`. A column like this works until you sum it:

```python
# raises
mixed.sum()
```

<!-- output -->
```text
TypeError: unsupported operand type(s) for +: 'int' and 'str'
```

Real exports do this when different systems write to the same column. Check `map(type).value_counts()` on any suspicious `object` column. In pandas 3 a clean text column is `str`; an `object` column is a sign that something other than pure text is inside.

**Warning 4: whitespace and case split groups silently.**

```python
print(orders.groupby("currency")["order_id"].count().to_dict())
print(orders.assign(currency=cur_clean).groupby("currency")["order_id"].count().to_dict())
```

<!-- output -->
```text
{' EUR ': 1, 'EUR': 3, 'GBP': 3, 'USD': 5, 'XYZ': 1, 'usd': 3}
{'EUR': 4, 'GBP': 3, 'USD': 8, 'XYZ': 1}
```

The first result has more groups than there are currencies. A revenue-per-currency report built on it would show `usd` and `USD` as separate currencies. Fix: normalize first, then group.

## Level 2 self-check

- Can you give an example for each of: duplicate key, duplicate full row, duplicate logical row?
- Can you write the expression for "failed to parse" (not the same as "was missing")?
- Can you explain why `normalize` comes before `duplicated`?
- Can you list the five columns of a findings report and say why `example_ids` matters?
- Can you say why `amount_num < 0` ignores unparseable rows, and what that means for your rule list?

---

# Level 3: Senior / Lead

Goal: make the checks reusable, testable and safe. Split good and bad rows without losing any. Tell source problems from join problems. Alert on rates. Explain it to a person who does not write code.

## 3.1 A reusable checker that does not mutate the input

Everything from Level 2 goes into functions. Two design rules:

1. **Never change the caller's frame.** Cleaning happens on a copy.
2. **Separate masks from the report.** A function that returns the boolean masks per rule can be used twice: to build the report (counts) and to quarantine (rows).

```python
ALLOWED = {"USD", "EUR", "GBP"}
BASE_CONTENT = ["customer_id", "sku", "amount", "currency", "placed_at"]

def prepare(df, today):
    d = df.copy()
    d["_amount"] = pd.to_numeric(d["amount"], errors="coerce")
    d["_cur"] = d["currency"].str.strip().str.upper()
    d["_day"] = pd.to_datetime(d["placed_at"], format="%Y-%m-%d", errors="coerce")
    return d

def compute_masks(df, today="2026-03-01"):
    today = pd.Timestamp(today)
    d = prepare(df, today)
    key_dup = d["order_id"].notna() & d.duplicated("order_id", keep=False)
    content = [c for c in ["customer_id", "sku", "_amount", "_cur", "_day"] if c in d.columns]
    full_clean = d.duplicated(["order_id"] + content, keep=False)
    # number of distinct contents per id: more than one means the copies disagree
    sig = d[content].astype(str).fillna("NA").agg("|".join, axis=1)
    variants = sig.groupby(d["order_id"]).transform("nunique")
    conflict = key_dup & (variants > 1)
    copy_after_first = key_dup & ~conflict & d.duplicated(["order_id"] + content, keep="first")
    masks = {
        "null_order_id": d["order_id"].isna(),
        "unparseable_amount": d["amount"].notna() & d["_amount"].isna(),
        "null_amount": d["amount"].isna(),
        "negative_amount": d["_amount"] < 0,
        "zero_amount": d["_amount"] == 0,
        "unparseable_date": d["placed_at"].notna() & d["_day"].isna(),
        "future_date": d["_day"] > today,
        "unknown_currency": d["_cur"].notna() & ~d["_cur"].isin(ALLOWED),
        "currency_needs_normalizing": d["currency"].notna() & (d["currency"] != d["_cur"]),
        "duplicate_key_conflict": conflict,
        "duplicate_key_exact_copy": copy_after_first,
        "duplicate_key_any": key_dup,
        "duplicate_full_row_raw": d.duplicated(list(df.columns), keep=False),
        "duplicate_full_row_clean": full_clean,
    }
    if "customer_id" in d.columns:
        masks["null_customer_id"] = d["customer_id"].isna()
    return {k: v.fillna(False).astype(bool) for k, v in masks.items()}

RULES = {
    # check: (severity, action)
    "null_order_id": ("high", "reject; cannot identify the order"),
    "null_customer_id": ("medium", "keep for revenue; exclude from per-user metrics"),
    "null_amount": ("high", "quarantine; ask source why amount is missing"),
    "unparseable_amount": ("high", "quarantine; confirm number format with source"),
    "negative_amount": ("high", "quarantine; confirm whether refunds are negative"),
    "zero_amount": ("medium", "quarantine; free order or bug?"),
    "unparseable_date": ("high", "quarantine; fix date format upstream"),
    "future_date": ("high", "quarantine; check clock or typo"),
    "unknown_currency": ("high", "quarantine; do not convert"),
    "currency_needs_normalizing": ("low", "normalize with strip().upper()"),
    "duplicate_key_conflict": ("high", "quarantine all copies; escalate to source"),
    "duplicate_key_exact_copy": ("medium", "keep the first copy, drop the rest"),
    "duplicate_key_any": ("high", "investigate; key contract broken"),
    "duplicate_full_row_raw": ("medium", "drop later copies"),
    "duplicate_full_row_clean": ("medium", "drop later copies after normalizing"),
}
```

A note on `compute_masks`: `duplicate_key_exact_copy` flags **later** copies only (the ones we would drop), while `duplicate_key_conflict` flags **every** row of an id whose copies disagree (we keep none, a human decides).

Now the report. Severity can escalate with the **rate**. A check that touches under 1% of rows keeps its base severity; one that touches 5% or more becomes `critical` because it is not an incident any more, it is a broken pipeline.

```python
def severity_for(base, rate, critical_rate=0.05):
    if rate == 0:
        return "ok"
    return "critical" if rate >= critical_rate else base

def run_checks(df, today="2026-03-01"):
    masks = compute_masks(df, today)
    n = len(df)
    out = []
    for check, mask in masks.items():
        base, action = RULES[check]
        rate = mask.sum() / n if n else 0.0
        ids = df.loc[mask, "order_id"].astype(str).head(3).tolist()
        out.append(
            {
                "check": check,
                "n_rows": int(mask.sum()),
                "rate": round(float(rate), 4),
                "example_ids": ", ".join(ids),
                "severity": severity_for(base, rate),
                "suggested_action": action,
            }
        )
    return pd.DataFrame(out)

before_copy = orders.copy()
rep = run_checks(orders)
assert orders.equals(before_copy), "the checker must not change its input"
print(rep[rep["n_rows"] > 0][["check", "n_rows", "rate", "example_ids", "severity"]].to_string(index=False))
```

<!-- output -->
```text
                     check  n_rows   rate         example_ids severity
        unparseable_amount       2 0.1250        O-103, O-104 critical
               null_amount       1 0.0625               O-110 critical
           negative_amount       1 0.0625               O-106 critical
               zero_amount       1 0.0625               O-105 critical
               future_date       1 0.0625               O-109 critical
          unknown_currency       1 0.0625               O-111 critical
currency_needs_normalizing       4 0.2500 O-101, O-102, O-107 critical
    duplicate_key_conflict       2 0.1250        O-108, O-108 critical
  duplicate_key_exact_copy       2 0.1250        O-100, O-107 critical
         duplicate_key_any       6 0.3750 O-100, O-100, O-107 critical
    duplicate_full_row_raw       2 0.1250        O-100, O-100 critical
  duplicate_full_row_clean       4 0.2500 O-100, O-100, O-107 critical
          null_customer_id       1 0.0625               O-112 critical
```

The `assert orders.equals(before_copy)` line is the "does not mutate the input" test. We will see what happens without it in Warning 2.

Read the output against Level 2: `duplicate_full_row_raw` finds the `O-100` pair; after cleaning, `duplicate_full_row_clean` also finds the `O-107` pair; `duplicate_key_conflict` finds `O-108`. Because 16 rows is a tiny table, every finding is above 5% and shows `critical`: one row is 6.25% of the data. That is the point of rates. The same single row in a table of a million would be 0.0001% and keep its base severity. (On a table this small the rate rule is not informative; the rule is for real loads.)

## 3.2 Quarantine: split into good and bad, and reconcile

Do not filter in place. Build two frames and prove that nothing disappeared.

```python
REJECT_REASONS = [
    "null_order_id", "null_amount", "unparseable_amount", "negative_amount", "zero_amount",
    "unparseable_date", "future_date", "unknown_currency",
    "duplicate_key_conflict", "duplicate_key_exact_copy",
]

def quarantine(df, today="2026-03-01"):
    masks = compute_masks(df, today)
    reasons = pd.DataFrame({r: masks[r] for r in REJECT_REASONS}, index=df.index)
    bad_mask = reasons.any(axis=1)
    first_reason = reasons.idxmax(axis=1)
    bad = df[bad_mask].assign(reason=first_reason[bad_mask])
    good = df[~bad_mask]
    # reconciliation: nothing lost, nothing duplicated
    assert len(good) + len(bad) == len(df), "rows were lost"
    assert good.index.intersection(bad.index).empty, "a row is in both frames"
    return good, bad

good, bad = quarantine(orders)
print(len(orders), "=", len(good), "good +", len(bad), "bad")
print(bad[["order_id", "amount", "currency", "placed_at", "reason"]].to_string())
print(bad["reason"].value_counts().to_dict())
```

<!-- output -->
```text
16 = 5 good + 11 bad
   order_id    amount currency   placed_at                    reason
1     O-100     25.00      USD  2026-02-01  duplicate_key_exact_copy
4     O-103  1,299.50      EUR  2026-02-02        unparseable_amount
5     O-104       abc      EUR  2026-02-02        unparseable_amount
6     O-105         0      GBP  2026-02-03               zero_amount
7     O-106    -15.00      GBP  2026-02-03           negative_amount
9     O-107     12.00      EUR  2026-02-04  duplicate_key_exact_copy
10    O-108     30.00      USD  2026-02-05    duplicate_key_conflict
11    O-108     45.00      USD  2026-02-06    duplicate_key_conflict
12    O-109     18.00      usd  2027-01-15               future_date
13    O-110       NaN      USD  2026-02-06               null_amount
14    O-111      7.25      XYZ  2026-02-06          unknown_currency
{'duplicate_key_exact_copy': 2, 'unparseable_amount': 2, 'duplicate_key_conflict': 2, 'zero_amount': 1, 'negative_amount': 1, 'future_date': 1, 'null_amount': 1, 'unknown_currency': 1}
```

Three points about this function:

- A row can break several rules. `reasons.idxmax(axis=1)` picks the **first** reason in `REJECT_REASONS` order. That is a choice; state it. The reconciliation counts rows, not reasons, so it stays valid.
- The reconciliation is two asserts. The first guards against losing rows, the second against a row landing in both frames (which would double count if you later concatenated them).
- Good rows that merely need tidying (`" EUR "`) stay in `good` with their original text. A later clean step applies `strip().upper()`. Quarantine decides *who goes in*; it does not rewrite values.

Check the good side is really good by running the same report on it:

```python
rep_good = run_checks(good)
hard = rep_good[rep_good["check"].isin(REJECT_REASONS)]
print(int(hard["n_rows"].sum()), "reject-class findings left in good")
```

<!-- output -->
```text
0 reject-class findings left in good
```

Zero is the target. That is a **self-check of the rule set**: re-running the checker on its own output must be quiet for every rejecting rule.

## 3.3 Before and after a join: source defect or join artifact?

In the interview follow-up you merge the orders with a customers table and the report changes. You need to say **which problems were already in the orders**, and which the join created.

```python
customers = pd.DataFrame(
    {
        "customer_id": ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C7"],
        "country": ["ES", "PT", "PL", "ES", "PT", "PL", "ES", "FR"],
    }
)
print(customers)
print("customer ids that appear more than once:", customers.loc[customers["customer_id"].duplicated(keep=False), "customer_id"].unique().tolist())
```

<!-- output -->
```text
  customer_id country
0          C1      ES
1          C2      PT
2          C3      PL
3          C4      ES
4          C5      PT
5          C6      PL
6          C7      ES
7          C7      FR
customer ids that appear more than once: ['C7']
```

`C7` appears twice with different countries (a data-entry slip in the customers table). `C8` and `C9` (in orders) are missing from customers entirely: they are orphans.

```python
merged = orders.merge(customers, on="customer_id", how="left")
print("rows before join:", len(orders), "rows after join:", len(merged))

before = run_checks(orders)[["check", "n_rows"]].rename(columns={"n_rows": "before"})
after = run_checks(merged)[["check", "n_rows"]].rename(columns={"n_rows": "after"})
cmp = before.merge(after, on="check")
cmp["delta"] = cmp["after"] - cmp["before"]
print(cmp[(cmp["before"] > 0) | (cmp["after"] > 0)].to_string(index=False))
print("null country after join:", int(merged["country"].isna().sum()))
```

<!-- output -->
```text
rows before join: 16 rows after join: 18
                     check  before  after  delta
        unparseable_amount       2      2      0
               null_amount       1      1      0
           negative_amount       1      1      0
               zero_amount       1      1      0
               future_date       1      1      0
          unknown_currency       1      1      0
currency_needs_normalizing       4      4      0
    duplicate_key_conflict       2      4      2
  duplicate_key_exact_copy       2      2      0
         duplicate_key_any       6      8      2
    duplicate_full_row_raw       2      2      0
  duplicate_full_row_clean       4      8      4
          null_customer_id       1      1      0
null country after join: 3
```

Read it in three steps.

1. **Row count.** The join grew the table from 16 to 18 rows. The two orders of `C7` (both are the conflicting `O-108` rows) matched two customers rows each, so each appears twice. That is fan-out.
2. **Checks whose count went up** (`delta > 0`) are the suspects: `duplicate_key_conflict` and `duplicate_key_any` rose by 2, `duplicate_full_row_clean` by 4. All of that increase is created by the join, because the source table did not change. Notice also that `duplicate_full_row_raw` did **not** rise: the copies now differ in `country` (`ES` versus `FR`), so a raw full-row check no longer sees them as copies. The same fan-out can make one check go up and another stay flat.
3. **Unchanged checks** (bad amounts, currencies, dates) are source defects. The join cannot create them.
4. **New nulls.** `country` is null for 3 of the 18 rows: the two orphans (`C8`, `C9`) and the order with no `customer_id`. A null country is not a defect of the orders table; it comes from the **lookup** failing.

To make the verdict mechanical, count the problems by their cause:

```python
orphans = merged["customer_id"].notna() & merged["country"].isna()
print("orphan orders (id present, no customer):", int(orphans.sum()))
print("orders with no customer_id at all:", int(merged["customer_id"].isna().sum()))
extra_rows = len(merged) - len(orders)
print("extra rows from fan-out:", extra_rows)
assert extra_rows == int(orders["customer_id"].isin(["C7"]).sum())
```

<!-- output -->
```text
orphan orders (id present, no customer): 2
orders with no customer_id at all: 1
extra rows from fan-out: 2
```

The last assertion proves the story: the number of extra rows equals the number of orders belonging to the duplicated customer. If it fails, the fan-out is coming from somewhere you have not identified.

The habit is: **run the same report before and after, compare, and attribute every difference.** The quick prevention is `merge(..., validate="many_to_one")`, which raises when the right side has a duplicate key:

```python
# raises
orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
```

<!-- output -->
```text
MergeError: Merge keys are not unique in right dataset; not a many-to-one merge

Duplicates in right:
 customer_id
         C7 ...
```

## 3.4 Alert on rates, not counts

The same count means different things on different table sizes. The report already has `rate`; here is why it matters.

```python
for n_total in [100, 10_000, 1_000_000]:
    bad_count = 5
    print(f"{bad_count} bad rows of {n_total:>9,} -> rate {bad_count / n_total:.6f}  severity: {severity_for('medium', bad_count / n_total)}")
```

<!-- output -->
```text
5 bad rows of       100 -> rate 0.050000  severity: critical
5 bad rows of    10,000 -> rate 0.000500  severity: medium
5 bad rows of 1,000,000 -> rate 0.000005  severity: medium
```

Five bad rows are a crisis in a 100-row table and noise in a million-row table. In practice you keep thresholds per check (for example "negative amount: page the owner above 0.5%"), and you also track the **trend**: a rate that moves from 0.01% to 0.4% in a day is news even if both are below the threshold. Treat thresholds as a starting point and revise them when the false-alarm rate is too high.

Also report rates on the right **denominator**. "Null customer_id: 2%" of all orders is different from 2% of orders that need a customer.

## 3.5 Test the checker with seeded bad rows

A checker nobody tests is a checker nobody trusts. Build a clean table, inject a **known** number of defects of each kind, run the checker and assert the counts. Fixed seeds make the test repeatable.

```python
def make_clean(n, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=40, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "order_id": [f"T-{i:04d}" for i in range(n)],
            "customer_id": [f"C{int(x)}" for x in rng.integers(1, 1000, n)],
            "sku": rng.choice(["tee", "mug", "cap"], n),
            "amount": [f"{x:.2f}" for x in rng.uniform(5, 100, n)],
            "currency": rng.choice(["USD", "EUR", "GBP"], n),
            "placed_at": rng.choice(days, n),
        }
    )

clean = make_clean(200)
clean_rep = run_checks(clean)
print("defects in the clean table:", int(clean_rep["n_rows"].sum()))
```

<!-- output -->
```text
defects in the clean table: 0
```

First: on clean data the checker must report nothing. Then inject defects at known row positions:

```python
bad_df = clean.copy()
bad_df.loc[[3, 4, 5], "amount"] = ["-1.00", "-2.00", "-3.00"]      # 3 negatives
bad_df.loc[[10, 11], "amount"] = ["n/a", "12,5"]                      # 2 unparseable
bad_df.loc[20, "amount"] = None                                       # 1 null
bad_df.loc[[30, 31, 32, 33], "currency"] = ["usd", " EUR", "gbp ", "ZZZ"]  # 3 spelling, 1 unknown
bad_df.loc[40, "placed_at"] = "2030-01-01"                            # 1 future
bad_df.loc[51, "order_id"] = bad_df.loc[50, "order_id"]               # same id, different content: 2 conflict rows
bad_df = pd.concat([bad_df, bad_df.iloc[[60]]], ignore_index=True)    # an exact copy: 1 later copy, 2 rows by key

r = run_checks(bad_df).set_index("check")["n_rows"]
expected = {
    "negative_amount": 3,
    "unparseable_amount": 2,
    "null_amount": 1,
    "currency_needs_normalizing": 3,
    "unknown_currency": 1,
    "future_date": 1,
    "duplicate_key_conflict": 2,
    "duplicate_key_exact_copy": 1,
    "duplicate_key_any": 4,
}
for k, v in expected.items():
    assert r[k] == v, (k, r[k], v)
print("all", len(expected), "seeded counts matched")
print(r[r > 0].to_dict())
```

<!-- output -->
```text
all 9 seeded counts matched
{'unparseable_amount': 2, 'null_amount': 1, 'negative_amount': 3, 'future_date': 1, 'unknown_currency': 1, 'currency_needs_normalizing': 3, 'duplicate_key_conflict': 2, 'duplicate_key_exact_copy': 1, 'duplicate_key_any': 4, 'duplicate_full_row_raw': 2, 'duplicate_full_row_clean': 2}
```

The tests prove two things: each rule finds what it should, and rules do not trample each other. The "negative amount" rule is not triggered by unparseable rows, for instance. If you change a rule later, this test tells you immediately.

Two extra test ideas worth mentioning in an interview:

- **Idempotence:** running the checker twice gives the same report.
- **Input untouched:** `before.equals(after)` after the call (done in 3.1).

```python
snapshot = bad_df.copy()
r1 = run_checks(bad_df)
r2 = run_checks(bad_df)
assert r1.equals(r2) and bad_df.equals(snapshot)
print("idempotent and non-mutating")
```

<!-- output -->
```text
idempotent and non-mutating
```

## 3.6 Sampling on large data

On 50 million rows you may not run every check on every row on every run. A sample can estimate **rates**; it cannot find rare defects reliably.

```python
rng = np.random.default_rng(7)
N = 500_000
true_rate = 0.004          # 0.4% bad rows in the full table
is_bad = rng.random(N) < true_rate
exact = is_bad.mean()

n = 5_000
sample = rng.choice(is_bad, size=n, replace=False)
p_hat = sample.mean()
se = np.sqrt(p_hat * (1 - p_hat) / n)
print(f"exact rate in the full table: {exact:.4%}")
print(f"sample rate (n={n}):          {p_hat:.4%}  +/- {1.96 * se:.4%} (approx 95%)")

# chance a sample of size n sees zero bad rows when the true rate is p
for p in [0.004, 0.0004, 0.00004]:
    print(f"true rate {p:.5f}: P(no bad row in sample of {n}) = {(1 - p) ** n:.3f}")
```

<!-- output -->
```text
exact rate in the full table: 0.3938%
sample rate (n=5000):          0.2800%  +/- 0.1465% (approx 95%)
true rate 0.00400: P(no bad row in sample of 5000) = 0.000
true rate 0.00040: P(no bad row in sample of 5000) = 0.135
true rate 0.00004: P(no bad row in sample of 5000) = 0.819
```

How to read this:

- A rate of about 0.4% is estimated roughly right by a sample of 5,000: the sample gave 0.28%, the truth is 0.39%, and the interval printed above covers it. The "give or take" is wide (about half of the rate itself), so a sample is good for "is it near 0.4% or near 4%", not for fine comparisons.
- A defect with rate 0.004% (4 in 100,000) is **invisible** in a sample that size most of the time. If a rule is for "rare but catastrophic" values (negative payouts), check **every** row. That check is cheap (a vectorized comparison), unlike an expensive fuzzy-duplicate search.
- Cheap checks on everything, expensive checks on a sample. Sample **by day or by partition** (stratify), so a bad day is not averaged out.

## 3.7 Where a schema library fits

Hand-written checks are good for learning and for custom logic such as "conflicting duplicates". For a team, a declarative library is better at what it does: you describe the expected schema once, and the library reports violations, integrates with pipelines, stores history and produces reports. Two common choices:

- **pandera:** a Python library to declare DataFrame schemas (types, ranges, allowed values, nullability) and validate frames.
- **Great Expectations:** a framework of "expectations" (named checks) with documentation and result storage, often run in orchestration.

They are not run in this lesson, so no output is shown. The way to speak about them: "I would write the checks by hand to find out what the rules are. Once they are stable I would move the stable ones into pandera or Great Expectations so they run on every load, and keep custom checks, like conflicting duplicates, as code." A sketch only:

```python
# skip
# Optional, not executed in this lesson's environment (pandera is not installed).
# import pandera.pandas as pa
# schema = pa.DataFrameSchema({
#     "order_id": pa.Column(str, unique=True),
#     "amount": pa.Column(float, pa.Check.gt(0)),
#     "currency": pa.Column(str, pa.Check.isin(["USD", "EUR", "GBP"])),
# })
# schema.validate(clean_orders)   # raises SchemaError with the failing rows
```

The exact import path and options differ between versions, so check the library docs before relying on this sketch.

## 3.8 Questions to ask before you code

- What is the grain? Is `order_id` supposed to be unique, and who guarantees it?
- Can an amount legitimately be negative (refunds)? Zero (free orders)?
- Which currencies are valid? Is there a reference list?
- What time zone are `placed_at` values in, and are they allowed to be in the future (scheduled orders)?
- What happens to bad rows: block the load, quarantine and continue, or just warn?
- Who owns the source system, so findings have somewhere to go?

## 3.9 How to explain the findings to an analyst

Use action language: say what to do, not what the function printed.

- Instead of: "`duplicate_key_conflict` has n_rows=2." Say: "Order O-108 appears twice with different amounts (30.00 and 45.00). I have not used either. Can you ask the orders team which one is right? Until then it is excluded from revenue, so the total is short by 30 or 45, depending on which row is right."
- Instead of: "currency_needs_normalizing 4." Say: "Four rows had lowercase or padded currency codes. I fixed the spelling; nothing to do on your side."
- Instead of: "null country 3 after join." Say: "Three of the 18 joined rows have no country: two orders belong to customers C8 and C9 who are not in the customers table, and one order has no customer at all. That is a lookup gap, not an orders problem. Revenue is intact; only the country split is incomplete."

State the **impact** (revenue affected, share of rows), the **decision you made** (excluded, fixed, kept), and the **ask** (who has to do what).

### Warnings at this level

**Warning 1: alerting on counts.** Shown in 3.4. A threshold of "alert if more than 10 bad rows" fires every day on a large table and never on a small one. Fix: rates per check, plus a trend.

**Warning 2: the checker mutates its input.**

```python
def sloppy_check(df):
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")   # overwrites the caller's column
    return int(df["amount"].isna().sum())

victim = pd.DataFrame({"order_id": ["x1", "x2"], "amount": ["5.00", "oops"]})
print(sloppy_check(victim))
print(victim)
```

<!-- output -->
```text
1
  order_id  amount
0       x1     5.0
1       x2     NaN
```

The report says "1 bad amount", and the caller's data has silently lost the text `"oops"`. The evidence is gone and the analyst will never know what the value was. Fix: work on `df.copy()` or on new Series, and assert `equals` in a test (done in 3.1).

**Warning 3: reading a join artifact as a source defect.**

```python
naive = orders.merge(customers, on="customer_id", how="left")
print("duplicate order_ids in the source:", int(orders["order_id"].duplicated().sum()))
print("duplicate order_ids after the join:", int(naive["order_id"].duplicated().sum()))
```

<!-- output -->
```text
duplicate order_ids in the source: 3
duplicate order_ids after the join: 5
```

The source has 3 repeated ids; after the join there are 5. If you only ran the report after the join, you would tell the source team they have more duplicate ids than they do. Fix: always profile each input **before** joining, and compare (3.3).

**Warning 4: `drop_duplicates()` as the whole dedupe plan.**

```python
naive_dedup = orders.drop_duplicates()
print(len(orders), "->", len(naive_dedup))
print(naive_dedup["order_id"].duplicated().sum(), "duplicate order_ids still present")
```

<!-- output -->
```text
16 -> 15
2 duplicate order_ids still present
```

It removed the one exact copy (`O-100`) and nothing else. The padded-currency pair `O-107` and the conflicting `O-108` are still there, so the "deduplicated" table still has repeated ids. Fix: normalize, then dedupe by key with a stated rule, and quarantine the conflicts.

**Warning 5: sampling for a rare-defect check.** See 3.6: a sample of 5,000 rows sees a 0.004% defect almost never. Fix: full-scan the cheap rules.

## Level 3 self-check

- Can you explain why the checker returns masks, and what two things use them?
- Can you write the two asserts of a quarantine reconciliation and say what each guards against?
- Can you attribute the extra rows after a join to a specific duplicated key?
- Can you say why severity is based on rates and give one example of a trend alert?
- Can you describe how you would test the checker, without using real data?
- Can you explain a finding to an analyst without using column names?

---

# Say it out loud (60-90 seconds)

"I would start by saying what one row should be: one order, keyed by `order_id`. Then I profile before I clean: dtypes, nulls per column, value counts for categories, and duplicates. I treat three kinds of duplicate separately: repeated keys, fully identical rows, and different ids with the same business content. For text amounts I use `to_numeric(errors="coerce")` but I immediately count what failed, as present-before and missing-after, so coercion never hides anything. I normalize case and whitespace before looking for duplicates. For impossible values I write a rule table with a severity and an action and I name the assumption, for example 'negative means refund?'. The output is a findings table: check, number of rows, a few example ids, severity and suggested action. Bad rows go into a quarantine frame with a reason, and I assert that good plus bad equals the input. If we join to users I run the same report before and after, and I can say how many extra rows came from fan-out and how many nulls from orphans. I alert on rates, not counts, and I test the checker by injecting a known number of defects into a clean table."

---

# Practice ladder

## Easy 1: profile a small table

Given the table below, print the shape, the number of nulls per column, and the number of distinct statuses (include missing). State in a comment which dtype looks wrong.

<details>
<summary>Solution</summary>

```python
import pandas as pd

e1 = pd.DataFrame(
    {
        "order_id": [1, 2, 3, 4],
        "total": ["10.5", "7", None, "3.2"],
        "status": ["paid", "Paid", "refunded", None],
    }
)
print(e1.shape)
print(e1.isna().sum().to_dict())
print(e1["status"].nunique(dropna=False))
print(e1.dtypes)   # total is str: should be numeric

assert e1.shape == (4, 3)
assert e1.isna().sum().to_dict() == {"order_id": 0, "total": 1, "status": 1}
assert e1["status"].nunique(dropna=False) == 4   # paid, Paid, refunded, missing
```

<!-- output -->
```text
(4, 3)
{'order_id': 0, 'total': 1, 'status': 1}
4
order_id    int64
total         str
status        str
dtype: object
```

</details>

## Easy 2: find the failed parses

Convert the `price` column to numbers and list the rows that were present but failed to parse. Verify by hand.

<details>
<summary>Solution</summary>

```python
import pandas as pd

e2 = pd.DataFrame({"sku": ["a", "b", "c", "d", "e"], "price": ["3.5", "free", None, "1e2", "4,5"]})
num = pd.to_numeric(e2["price"], errors="coerce")
failed = e2["price"].notna() & num.isna()
print(e2[failed])
print(num.tolist())

# by hand: "free" and "4,5" fail; None was missing; "1e2" parses to 100.0
assert e2.loc[failed, "sku"].tolist() == ["b", "e"]
assert num.iloc[3] == 100.0
```

<!-- output -->
```text
  sku price
1   b  free
4   e   4,5
[3.5, nan, nan, 100.0, nan]
```

</details>

## Medium 1: three kinds of duplicate

Build a table with one example of each (duplicate key with conflicting content, an exact copy, and a logical duplicate with different ids). Print the number of rows flagged by each definition and check them.

<details>
<summary>Solution</summary>

```python
import pandas as pd

m1 = pd.DataFrame(
    {
        "id": ["a", "a", "b", "b", "c", "d"],
        "who": ["u1", "u1", "u2", "u2", "u3", "u3"],
        "amt": [5, 5, 7, 8, 9, 9],
        "day": ["d1", "d1", "d1", "d1", "d2", "d2"],
    }
)
key = m1["id"].duplicated(keep=False)
full = m1.duplicated(keep=False)
logical = m1.duplicated(["who", "amt", "day"], keep=False) & ~key
print("key:", int(key.sum()), "full:", int(full.sum()), "logical only:", int(logical.sum()))

# a,a: exact copy (full). b,b: same key, amounts differ (key but not full). c,d: different ids, same content (logical).
assert key.sum() == 4 and full.sum() == 2 and logical.sum() == 2
assert m1[logical]["id"].tolist() == ["c", "d"]
```

<!-- output -->
```text
key: 4 full: 2 logical only: 2
```

</details>

## Medium 2: a findings report for a custom rule set

For the table below write a function `report(df)` returning columns `check, n_rows, example_ids, severity, suggested_action` for: null email, email without "@", negative age, age over 120. Verify the counts.

<details>
<summary>Solution</summary>

```python
import pandas as pd

m2 = pd.DataFrame(
    {
        "user_id": ["u1", "u2", "u3", "u4", "u5"],
        "email": ["a@x.com", None, "bad.mail", "c@y.org", "d@z.net"],
        "age": [30, 41, -2, 150, 25],
    }
)

def report(df):
    rules = [
        ("null_email", df["email"].isna(), "medium", "ask for the email at next login"),
        ("email_without_at", df["email"].notna() & ~df["email"].fillna("").str.contains("@"), "medium", "quarantine"),
        ("negative_age", df["age"] < 0, "high", "quarantine; likely a parsing bug"),
        ("age_over_120", df["age"] > 120, "high", "quarantine; likely a typo"),
    ]
    out = []
    for name, mask, sev, act in rules:
        out.append(
            {
                "check": name,
                "n_rows": int(mask.sum()),
                "example_ids": ", ".join(df.loc[mask, "user_id"].head(3)),
                "severity": sev,
                "suggested_action": act,
            }
        )
    return pd.DataFrame(out)

r = report(m2)
print(r[["check", "n_rows", "example_ids"]].to_string(index=False))
assert r.set_index("check")["n_rows"].to_dict() == {
    "null_email": 1, "email_without_at": 1, "negative_age": 1, "age_over_120": 1,
}
```

<!-- output -->
```text
           check  n_rows example_ids
      null_email       1          u2
email_without_at       1          u3
    negative_age       1          u3
    age_over_120       1          u4
```

</details>

## Senior 1: quarantine with reconciliation

Write `split_good_bad(df)` that quarantines rows with a null id, a non-positive amount or a repeated id (keep the first copy). Add a `reason` column, assert reconciliation, and show that a row breaking two rules appears once.

<details>
<summary>Solution</summary>

```python
import pandas as pd

s1 = pd.DataFrame(
    {
        "id": ["a", "b", "b", None, "c", "d"],
        "amount": [10.0, -5.0, -5.0, 3.0, 0.0, 8.0],
    }
)

def split_good_bad(df):
    reasons = pd.DataFrame(
        {
            "null_id": df["id"].isna(),
            "non_positive_amount": df["amount"] <= 0,
            "repeated_id": df["id"].notna() & df.duplicated("id", keep="first"),
        },
        index=df.index,
    )
    bad_mask = reasons.any(axis=1)
    bad = df[bad_mask].assign(reason=reasons.idxmax(axis=1)[bad_mask])
    good = df[~bad_mask]
    assert len(good) + len(bad) == len(df)
    assert good.index.intersection(bad.index).empty
    return good, bad

g, b = split_good_bad(s1)
print(g)
print(b)
assert g["id"].tolist() == ["a", "d"]
assert len(b) == 4
# row 2 ("b" again, amount -5) breaks two rules but appears once
assert (b.index == 2).sum() == 1
```

<!-- output -->
```text
  id  amount
0  a    10.0
5  d     8.0
    id  amount               reason
1    b    -5.0  non_positive_amount
2    b    -5.0  non_positive_amount
3  NaN     3.0              null_id
4    c     0.0  non_positive_amount
```

</details>

## Senior 2: attribute the join artifacts

Orders are joined to a users table where one user id is duplicated. Run a duplicate-key count before and after, then prove that the extra rows equal the number of orders of the duplicated user. Show that `validate="many_to_one"` catches it.

<details>
<summary>Solution</summary>

```python
import pandas as pd

o_s2 = pd.DataFrame({"order_id": ["o1", "o2", "o3", "o4"], "user_id": ["u1", "u2", "u2", "u9"]})
u_s2 = pd.DataFrame({"user_id": ["u1", "u2", "u2"], "plan": ["free", "pro", "plus"]})

merged_s2 = o_s2.merge(u_s2, on="user_id", how="left")
dup_before = int(o_s2["order_id"].duplicated().sum())
dup_after = int(merged_s2["order_id"].duplicated().sum())
print("dup order_id before/after:", dup_before, dup_after)
print("rows before/after:", len(o_s2), len(merged_s2))

extra = len(merged_s2) - len(o_s2)
orders_of_dup_user = int(o_s2["user_id"].isin(u_s2.loc[u_s2["user_id"].duplicated(), "user_id"]).sum())
assert extra == orders_of_dup_user == 2
assert dup_before == 0 and dup_after == 2
print("orphans:", int(merged_s2["plan"].isna().sum()))

try:
    o_s2.merge(u_s2, on="user_id", how="left", validate="many_to_one")
except pd.errors.MergeError as err:
    print("blocked by validate")
```

<!-- output -->
```text
dup order_id before/after: 0 2
rows before/after: 4 6
orphans: 1
blocked by validate
```

</details>

## Explain it to an interviewer

Out loud, in under a minute: "You ran the quality report after joining orders to users and the duplicate count went up. What happened, how do you prove it, and what do you tell the owner of each table?" Use the words fan-out, orphan, before and after, and rate.

---

# Cheat sheet

- Say the grain first. Profile before cleaning: `info()`, `isna().sum()`, `describe(include="all")`, `value_counts(dropna=False)`, `duplicated()`.
- Five dimensions: validity, completeness, uniqueness, consistency, timeliness.
- Three duplicates: duplicate key, duplicate full row, duplicate logical row (different ids). Normalize before testing.
- `duplicated()` marks later copies only; `keep=False` marks all.
- `to_numeric(errors="coerce")` then count `orig.notna() & num.isna()`. `astype(float)` raises; coerce hides.
- `str.strip().str.upper()` for codes; validate against an allowed list after.
- `object` column? `s.map(type).value_counts()`.
- Rule table: condition, severity, action. Name the assumption (negative = refund?).
- Report columns: `check`, `n_rows`, `example_ids`, `severity`, `suggested_action` (+ `rate`).
- Quarantine: good + bad == input, no overlap, reason column, never mutate the input.
- Report before and after a join; extra rows = rows of the duplicated key; orphans = id present, no match; `validate="many_to_one"` prevents it.
- Alert on rates and trends. Full-scan cheap rules; sample expensive ones; samples miss rare defects.
- Test the checker with seeded defects and a clean table that must report zero.
- Pandera or Great Expectations for stable rules; custom code for special logic.
- Explain in action language: what happened, impact, what you did, what you need from them.
