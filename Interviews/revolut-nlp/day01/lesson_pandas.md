# Lesson: pandas tables, grain, joins, nulls, FX and duplicates

This lesson is self-contained. You do not need any other file to follow it. Every table used here is defined in the lesson itself, and every output shown was produced by running the code with pandas 3.0.

**Who it is for:** you, preparing for a data-science live-coding interview. It starts from "what is a DataFrame" and ends with how a senior person structures, tests and explains a small data pipeline.

**Example world:** a coffee chain with a loyalty app. There are `customers` (people with a loyalty account) and `orders` (each time someone pays for a coffee).

## Why this gets asked

The interviewer gives you two or three tables and one metric ("spend per country", "orders per city"). They are not testing whether you remember a function name. They are testing four habits:

1. You ask what one row means before you write code.
2. You choose join direction on purpose.
3. You treat nulls, duplicates and mixed units as decisions, not accidents.
4. You check your own answer (row counts, one hand-computed row).

A strong answer sounds like: "One row in orders is one payment. I want every city to appear even with zero orders, so I start from customers and left join. I will drop orders with a null amount and tell you how many. Let me check the counts."

## Glossary (read once, refer back)

- **DataFrame:** a table in memory. Rows are records, columns are fields, each column has one type (`dtype`).
- **Grain:** what one row of a table represents. "One row per payment" or "one row per customer". The most important word in this lesson.
- **Key:** a column (or columns) that identifies a row. A **primary key** is unique per row. A **foreign key** points to the primary key of another table (`orders.customer_id` points to `customers.customer_id`).
- **Join / merge:** combining two tables by matching key values.
- **Cardinality:** how many rows on one side match how many on the other. "One-to-many": one customer, many orders.
- **Fan-out:** a join that makes the result have more rows than the table you care about, so sums get counted more than once.
- **Orphan:** a row whose foreign key has no match in the other table (an order for customer 9 who is not in `customers`).
- **NaN / null:** "value is missing". pandas shows it as `NaN` (numbers) or `<NA>`/`NaN` (other types). Not the same as zero and not the same as an empty string.
- **Aggregation:** collapsing many rows into one number per group (sum, count, mean).
- **Near-duplicate:** two rows that are almost certainly the same real-world event (a double-tapped payment), but are not identical row for row.

---

# Level 1: Foundations

Goal: read a table, say what a row means, filter, group, and combine two tables without losing rows by accident.

## 1.1 Build two tiny tables

```python
import pandas as pd

customers = pd.DataFrame(
    {
        "customer_id": [1, 2, 3, 4, 5],
        "city": ["Madrid", "Madrid", "Lisbon", "Porto", "Warsaw"],
    }
)

orders = pd.DataFrame(
    {
        "order_id": ["o1", "o2", "o3", "o4", "o5", "o6"],
        "customer_id": [1, 1, 2, 3, 3, 9],
        "amount": [4.5, 6.0, 3.0, 8.0, 2.5, 5.0],
    }
)

print(customers)
print(orders)
print(customers.shape, orders.shape)
print(orders.dtypes)
```

<!-- output -->
```text
   customer_id    city
0            1  Madrid
1            2  Madrid
2            3  Lisbon
3            4   Porto
4            5  Warsaw
  order_id  customer_id  amount
0       o1            1     4.5
1       o2            1     6.0
2       o3            2     3.0
3       o4            3     8.0
4       o5            3     2.5
5       o6            9     5.0
(5, 2) (6, 3)
order_id           str
customer_id      int64
amount         float64
dtype: object
```

Read it like an analyst:

- `shape` is `(rows, columns)`. `customers` has 5 rows, `orders` has 6.
- `dtypes` tells you the type of each column. In pandas 3, text columns show as `str`.

**Grain, said out loud:**

- `customers`: one row is one customer. Key: `customer_id`.
- `orders`: one row is one paid order. Key: `order_id`. `customer_id` is a foreign key.
- The question "how much did each city spend?" has an output with one row per **city**.

If you cannot say these three sentences, stop and ask the interviewer.

## 1.2 Filter and aggregate one table

```python
big = orders[orders["amount"] > 4]
print(big)

print(orders["amount"].sum(), orders["amount"].mean(), orders["amount"].count())

per_customer = orders.groupby("customer_id")["amount"].sum()
print(per_customer)
```

<!-- output -->
```text
  order_id  customer_id  amount
0       o1            1     4.5
1       o2            1     6.0
3       o4            3     8.0
5       o6            9     5.0
29.0 4.833333333333333 6
customer_id
1    10.5
2     3.0
3    10.5
9     5.0
Name: amount, dtype: float64
```

`groupby("customer_id")["amount"].sum()` means: split rows by customer, then sum amounts inside each group. The result has one row per customer **that appears in orders**. Customers 4 and 5 never ordered, so they are not there. Remember that, it comes back in the next section.

## 1.3 The four ways to combine tables

`merge` matches rows where the key columns are equal. The `how=` argument decides which unmatched rows survive.

```python
inner = customers.merge(orders, on="customer_id", how="inner")
left = customers.merge(orders, on="customer_id", how="left")
right = customers.merge(orders, on="customer_id", how="right")
outer = customers.merge(orders, on="customer_id", how="outer")

for name, frame in [("inner", inner), ("left", left), ("right", right), ("outer", outer)]:
    print(name, len(frame))

print(left)
```

<!-- output -->
```text
inner 5
left 7
right 6
outer 8
   customer_id    city order_id  amount
0            1  Madrid       o1     4.5
1            1  Madrid       o2     6.0
2            2  Madrid       o3     3.0
3            3  Lisbon       o4     8.0
4            3  Lisbon       o5     2.5
5            4   Porto      NaN     NaN
6            5  Warsaw      NaN     NaN
```

Hand-check the left join row count: customer 1 has two orders, customer 2 has one, customer 3 has two, customers 4 and 5 have none but still get one row each. That is 2 + 1 + 2 + 1 + 1 = 7 rows, which matches. Order `o6` belongs to customer 9, who is not in `customers`, so it does not appear in a left join from customers at all.

> Note: doing this arithmetic on every join is the "hand check" habit interviewers look for. Row count before, row count after, and a sentence explaining the difference.

How to remember the four types (left table is `customers`):

- `inner`: only customers who have at least one order, and only orders that have a customer. 5 rows.
- `left`: every customer survives. Customers with no orders get `NaN` in the order columns. 7 rows.
- `right`: every order survives. Orders with no customer (order for customer 9) get `NaN` in the customer columns. 6 rows.
- `outer`: everything survives from both sides. 8 rows.

The rule that matters in interviews: **you keep the grain of the side you are protecting.** If the output must list every city, the table that holds the cities must be the surviving side.

## 1.4 Total spend per city, the right way

```python
spend = (
    customers.merge(orders, on="customer_id", how="left")
    .groupby("city", as_index=False)
    .agg(order_count=("order_id", "count"), total_amount=("amount", "sum"))
)
print(spend)
```

<!-- output -->
```text
     city  order_count  total_amount
0  Lisbon            2          10.5
1  Madrid            3          13.5
2   Porto            0           0.0
3  Warsaw            0           0.0
```

Hand check Madrid: customer 1 spent 4.5 + 6.0 = 10.5, customer 2 spent 3.0. Total 13.5, three orders. Matches.

Two small but important details:

- `count` on `order_id` counts only non-null ids. Porto has one row after the left join, but that row has a null `order_id`, so the count is 0. This is what you want.
- `sum` of only-missing values gives `0.0` in pandas. Whether "0" or "unknown" is the right answer is a product decision. Section 2.3 returns to that.

Customer 9's order `o6` (5.0) is **not** in this table. The left join starts from customers, and customer 9 does not exist there. That is a legitimate result, but a senior engineer *says* it: "one order, 5.0 total, belongs to an unknown customer and is excluded from city totals".

## 1.5 Warning: the inner-join trap

```python
wrong = (
    customers.merge(orders, on="customer_id", how="inner")
    .groupby("city", as_index=False)
    .agg(order_count=("order_id", "count"), total_amount=("amount", "sum"))
)
print(wrong)
```

<!-- output -->
```text
     city  order_count  total_amount
0  Lisbon            2          10.5
1  Madrid            3          13.5
```

Porto and Warsaw vanished. The numbers for the cities that remain are right, so nothing looks broken. This is the most common silent bug in this kind of question. **Always check that the set of groups in the output equals the set of groups you promised.**

```python
assert set(spend["city"]) == set(customers["city"])
print("all cities present")
```

<!-- output -->
```text
all cities present
```

## Level 1 self-check

- Can you say the grain of a table in one sentence?
- Can you predict whether `inner`, `left`, `right` or `outer` keeps a given row?
- Do you know why `count("order_id")` is correct but counting rows is wrong after a left join?
- Do you know how to check that no group was lost?

If one of these is a "no", redo section 1.3 and 1.4 with a different small table before moving on.

---

# Level 2: Working practitioner

Goal: real data is messy. Nulls, mixed currencies, repeated rows. Make each of those an explicit, explainable decision.

## 2.1 A messier table

```python
import numpy as np

customers = pd.DataFrame(
    {
        "customer_id": [1, 2, 3, 4, 5],
        "city": ["Madrid", "Madrid", "Lisbon", "Porto", "Warsaw"],
    }
)

orders = pd.DataFrame(
    {
        "order_id": [f"o{i}" for i in range(1, 12)],
        "customer_id": [1, 1, 1, 2, 2, 3, 3, 3, 4, 9, 1],
        "amount": [4.5, 4.5, 6.0, np.nan, 3.0, 8.0, 8.0, 2.5, 0.0, 5.0, 7.0],
        "currency": ["EUR", "EUR", "EUR", "EUR", None, "PLN", "PLN", "USD", "EUR", "EUR", "CHF"],
        "ordered_at": pd.to_datetime(
            [
                "2025-03-01 09:00", "2025-03-01 09:03", "2025-03-02 10:00",
                "2025-03-01 12:00", "2025-03-01 13:00",
                "2025-03-02 08:00", "2025-03-02 08:05", "2025-03-03 18:00",
                "2025-03-03 19:00", "2025-03-03 20:00", "2025-03-04 11:00",
            ]
        ),
    }
)

fx = pd.DataFrame({"currency": ["EUR", "PLN", "USD"], "to_eur": [1.0, 0.23, 0.92]})

print(orders)
print(orders.isna().sum())
```

<!-- output -->
```text
   order_id  customer_id  amount currency          ordered_at
0        o1            1     4.5      EUR 2025-03-01 09:00:00
1        o2            1     4.5      EUR 2025-03-01 09:03:00
2        o3            1     6.0      EUR 2025-03-02 10:00:00
3        o4            2     NaN      EUR 2025-03-01 12:00:00
4        o5            2     3.0      NaN 2025-03-01 13:00:00
5        o6            3     8.0      PLN 2025-03-02 08:00:00
6        o7            3     8.0      PLN 2025-03-02 08:05:00
7        o8            3     2.5      USD 2025-03-03 18:00:00
8        o9            4     0.0      EUR 2025-03-03 19:00:00
9       o10            9     5.0      EUR 2025-03-03 20:00:00
10      o11            1     7.0      CHF 2025-03-04 11:00:00
order_id       0
customer_id    0
amount         1
currency       1
ordered_at     0
dtype: int64
```

What is deliberately wrong with this data (you should be able to list these in an interview within one minute):

| Row | Problem |
| --- | --- |
| o1, o2 | Same customer, same amount, 3 minutes apart: probably a double tap. |
| o4 | `amount` is null. |
| o5 | `currency` is null. |
| o6, o7 | Same customer and amount, exactly 5 minutes apart: the boundary case. |
| o9 | Amount is `0.0`. Not null. |
| o10 | Orphan: customer 9 does not exist. |
| o11 | Currency `CHF` is not in the FX table. |

## 2.2 Null policy: one column at a time

Never call `orders.dropna()` on the whole frame. That deletes a row if *any* column is null, including columns you do not care about.

| Column | Question to ask | Typical rule |
| --- | --- | --- |
| `amount` null | Was a payment made? | Not a usable payment. Exclude from both sum and count. Tell the interviewer how many. |
| `currency` null | Can we convert to EUR? | No. Quarantine (set aside and report), do not guess. |
| `amount == 0` | A real observation: paid nothing | Keep unless the product says a zero payment is not an order. |
| `city` null | Which group? | Put in an explicit "UNKNOWN" bucket or quarantine. |

**Zero is not null.** Zero means "we know it was nothing". Null means "we do not know". Mixing them produces wrong averages.

```python
usable = orders.dropna(subset=["amount", "currency"])
dropped = orders[orders[["amount", "currency"]].isna().any(axis=1)]
print(len(orders), len(usable), len(dropped))
print(dropped[["order_id", "amount", "currency"]])
```

<!-- output -->
```text
11 9 2
  order_id  amount currency
3       o4     NaN      EUR
4       o5     3.0      NaN
```

`subset=` limits `dropna` to the columns that matter. We keep the dropped rows in a separate frame so we can report them instead of losing them silently.

## 2.3 count, size, nunique, and the sum of nothing

```python
g = pd.DataFrame({"k": ["a", "a", "b"], "v": [1.0, np.nan, np.nan]})
print(g.groupby("k")["v"].count())   # non-null values
print(g.groupby("k").size())         # rows, including nulls
print(g.groupby("k")["v"].sum())     # b: sum of only-NaN
print(g.groupby("k")["v"].sum(min_count=1))
```

<!-- output -->
```text
k
a    1
b    0
Name: v, dtype: int64
k
a    2
b    1
dtype: int64
k
a    1.0
b    0.0
Name: v, dtype: float64
k
a    1.0
b    NaN
Name: v, dtype: float64
```

- `count()` counts non-null values. `size()` counts rows.
- Group `b` has one row with a null. `size` says 1, `count` says 0.
- `sum()` of only-null values is `0.0`. With `min_count=1` it is `NaN`: "no real value, so no sum".

Which one is right depends on the question. "How many orders did this city have?" is a `count` of order ids. "How many rows did the join produce?" is `size`. "How many different stores?" is `nunique`.

## 2.4 Currency conversion without a nasty surprise

Summing 8 PLN and 4.5 EUR is meaningless. Convert first.

Option A: `map` a currency to its rate.

```python
rate = usable["currency"].map(fx.set_index("currency")["to_eur"])
converted = usable.assign(amount_eur=usable["amount"] * rate)
print(converted[["order_id", "amount", "currency", "amount_eur"]])
print("unknown currencies:", converted["amount_eur"].isna().sum())
```

<!-- output -->
```text
   order_id  amount currency  amount_eur
0        o1     4.5      EUR        4.50
1        o2     4.5      EUR        4.50
2        o3     6.0      EUR        6.00
5        o6     8.0      PLN        1.84
6        o7     8.0      PLN        1.84
7        o8     2.5      USD        2.30
8        o9     0.0      EUR        0.00
9       o10     5.0      EUR        5.00
10      o11     7.0      CHF         NaN
unknown currencies: 1
```

`CHF` has no rate, so `map` gives `NaN`. Without this check, `CHF` would silently vanish from sums (a sum skips NaN). Always count unknowns.

Option B: `merge` the rate table and let `indicator` tell you what failed.

```python
m = usable.merge(fx, on="currency", how="left", indicator=True)
print(m["_merge"].value_counts())
print(m.loc[m["_merge"] == "left_only", ["order_id", "currency"]])
```

<!-- output -->
```text
_merge
both          8
left_only     1
right_only    0
Name: count, dtype: int64
  order_id currency
8      o11      CHF
```

`indicator=True` adds a column `_merge` that says, for each row, whether it matched (`both`), existed only on the left (`left_only`) or only on the right. It is the cheapest audit tool pandas has.

**Policy for the unknown currency:** quarantine it (set it aside, report it, do not guess a rate). Say so out loud.

```python
quarantined = m[m["_merge"] == "left_only"]
priced = m[m["_merge"] == "both"].assign(amount_eur=lambda d: d["amount"] * d["to_eur"])
print(len(priced), len(quarantined))
```

<!-- output -->
```text
8 1
```

## 2.5 Named aggregation (the readable way to aggregate)

```python
city_totals = (
    customers.merge(priced, on="customer_id", how="left")
    .groupby("city", as_index=False)
    .agg(order_count=("order_id", "count"), total_eur=("amount_eur", "sum"))
)
print(city_totals)
```

<!-- output -->
```text
     city  order_count  total_eur
0  Lisbon            3       5.98
1  Madrid            3      15.00
2   Porto            1       0.00
3  Warsaw            0       0.00
```

`agg(output_name=("input_column", "function"))` is the form interviewers like: the output column name is next to what produced it. Porto's single order is the zero-amount order, so it counts as 1 order with 0.0 spend. That is a correct and honest result.

## 2.6 Near-duplicates: two different definitions

A near-duplicate is "the same customer paying the same amount at the same shop within a few minutes", usually a double tap. `drop_duplicates()` cannot see it because the timestamps differ.

You must fix three choices out loud:

1. **The key:** which columns must be equal (customer and amount and currency).
2. **The window:** how close in time (5 minutes).
3. **Which row survives:** the first in time.

There are two ways to apply a window, and they disagree on chains. Take three payments of 4.0 by the same person at minutes 0, 4 and 8.

```python
chain = pd.DataFrame(
    {
        "customer_id": [1, 1, 1],
        "amount": [4.0, 4.0, 4.0],
        "t": pd.to_datetime(["2025-03-01 10:00", "2025-03-01 10:04", "2025-03-01 10:08"]),
    }
)

# Sliding rule: a row is a duplicate if the previous row (same key) is less than 5 minutes before it.
chain = chain.sort_values(["customer_id", "amount", "t"])
gap = chain.groupby(["customer_id", "amount"])["t"].diff()
chain["dup_sliding"] = gap < pd.Timedelta(minutes=5)
print(chain)
```

<!-- output -->
```text
   customer_id  amount                   t  dup_sliding
0            1     4.0 2025-03-01 10:00:00        False
1            1     4.0 2025-03-01 10:04:00         True
2            1     4.0 2025-03-01 10:08:00         True
```

Sliding says rows 1 and 2 are duplicates: row 2 is only 4 minutes after row 1. That chains: the second duplicate "extends" the window and a long burst collapses to one row.

Tumbling rule: compare each row with the last row we **kept**, not the previous row. Row 2 is 8 minutes after the kept original (row 0), so it is a new payment.

```python
def flag_tumbling(df, keys, ts, window, inclusive=False):
    """Return a boolean Series: True where a row is a near-duplicate of the last kept row."""
    df = df.sort_values(keys + [ts])
    flags = pd.Series(False, index=df.index)
    for _, grp in df.groupby(keys, dropna=False, sort=False):
        anchor = None
        for idx, t in grp[ts].items():
            inside = anchor is not None and (
                (t - anchor) <= window if inclusive else (t - anchor) < window
            )
            if inside:
                flags.loc[idx] = True
            else:
                anchor = t
    return flags.reindex(df.index)

chain["dup_tumbling"] = flag_tumbling(chain, ["customer_id", "amount"], "t", pd.Timedelta(minutes=5))
print(chain[["t", "dup_sliding", "dup_tumbling"]])
```

<!-- output -->
```text
                    t  dup_sliding  dup_tumbling
0 2025-03-01 10:00:00        False         False
1 2025-03-01 10:04:00         True          True
2 2025-03-01 10:08:00         True         False
```

Same input, different result for the third payment. There is no universally correct choice. Ask which one the product wants ("is a burst of three taps within eight minutes one purchase or two?"). Write the decision into the function name or a docstring.

### The boundary: `<` versus `<=`

Earlier, `o6` and `o7` (8 PLN, same customer) were exactly 5 minutes apart. Under "within 5 minutes", are they duplicates?

```python
pair = orders[orders["order_id"].isin(["o6", "o7"])]
for inclusive in (False, True):
    flags = flag_tumbling(pair, ["customer_id", "amount"], "ordered_at", pd.Timedelta(minutes=5), inclusive=inclusive)
    print("inclusive =", inclusive, "->", flags.tolist())
```

<!-- output -->
```text
inclusive = False -> [False, False]
inclusive = True -> [False, True]
```

Strictly less than 5 minutes: not a duplicate. At most 5 minutes: duplicate. Decide the rule **before** coding, say it out loud, and write a test at exactly the boundary. Interviewers love asking "what happens at exactly 5:00?".

Also notice the keys: `["customer_id", "amount"]`. A `NaN` in a key column would normally drop that row out of the groupby; `dropna=False` keeps those rows, and null keys then match other nulls only. Add `currency` and `store` to the keys if "same payment" requires them.

## 2.7 Putting the cleaning in the right order

The order of steps changes the answer:

1. Remove rows that are not usable payments (null amount, null currency). Report the count.
2. Remove near-duplicates **on the original amount and currency**, not on converted values. Two payments that differ by rounding after conversion are still the same real charge.
3. Convert to EUR. Quarantine unknown currencies.
4. Left join from `customers`.
5. Aggregate.

```python
step1 = orders.dropna(subset=["amount", "currency"])
dups = flag_tumbling(step1, ["customer_id", "amount", "currency"], "ordered_at", pd.Timedelta(minutes=5))
step2 = step1[~dups.reindex(step1.index)]
step3 = step2.merge(fx, on="currency", how="inner")
print(len(orders), len(step1), len(step2), len(step3))
final = (
    customers.merge(step3.assign(amount_eur=step3["amount"] * step3["to_eur"]), on="customer_id", how="left")
    .groupby("city", as_index=False)
    .agg(order_count=("order_id", "count"), total_eur=("amount_eur", "sum"))
)
print(final)
```

<!-- output -->
```text
11 9 8 7
     city  order_count  total_eur
0  Lisbon            3       5.98
1  Madrid            2      10.50
2   Porto            1       0.00
3  Warsaw            0       0.00
```

Read the counts: 11 rows, 9 after removing incomplete rows, 8 after removing the near-duplicate, 7 after dropping the unknown currency. Madrid's `o2` (a double tap) is gone, and `CHF` (`o11`) is excluded because it has no rate.

### Warnings at this level

**Warning 1: the inner join silently dropping zero-spend groups.** Shown in 1.5. Fix: start from the table that has the groups you promised, `how="left"`.

**Warning 2: `dropna()` on the whole frame.** It would also have deleted rows with a null in a column you do not use.

**Warning 3: summing mixed currencies.**

```python
bad = orders.groupby("customer_id")["amount"].sum()
print(bad)
```

<!-- output -->
```text
customer_id
1    22.0
2     3.0
3    18.5
4     0.0
9     5.0
Name: amount, dtype: float64
```

Customer 3's 18.5 adds PLN and USD as if they were the same unit. The number looks reasonable, which is why it is dangerous.

**Warning 4: counting rows after a left join.** `size()` would report 1 for a customer with no orders, `count("order_id")` reports 0.

## Level 2 self-check

- Can you explain why `subset=` matters in `dropna`?
- Can you explain `count` vs `size` with an example?
- Can you describe sliding vs tumbling windows with the 0, 4, 8 minute example?
- Can you state your rule at exactly 5 minutes and show a test for it?
- Do you know why dedupe comes before FX conversion?

---

# Level 3: Senior / Lead

Goal: make the work reviewable, testable and safe, and be able to explain it to a person who does not code.

## 3.1 Join contracts: `validate` and `indicator`

A join should state what you believe about the data. `validate` makes pandas check it.

```python
dup_customers = pd.concat([customers, customers.iloc[[0]]], ignore_index=True)  # customer 1 twice
try:
    dup_customers.merge(orders, on="customer_id", how="left", validate="one_to_many")
except Exception as e:
    print(type(e).__name__, "-", e)
```

<!-- output -->
```text
MergeError - Merge keys are not unique in left dataset; not a one-to-many merge
Duplicates in left:
  customer_id
           1 ...
```

`validate="one_to_many"` says the left key must be unique. When someone later introduces a duplicate customer row (very common in real warehouses), the code crashes loudly instead of silently doubling every number. That is a good outcome.

The options are `one_to_one`, `one_to_many`, `many_to_one`, `many_to_many`.

## 3.2 Fan-out: the silent double count

Suppose you also join a table where one order has several rows (for example payment attempts or line items).

```python
items = pd.DataFrame(
    {
        "order_id": ["o1", "o1", "o3"],
        "item": ["latte", "cookie", "latte"],
    }
)
base = orders[orders["order_id"].isin(["o1", "o3"])][["order_id", "amount"]]
fanned = base.merge(items, on="order_id", how="left")
print(base["amount"].sum(), fanned["amount"].sum())
print(fanned)
```

<!-- output -->
```text
10.5 15.0
  order_id  amount    item
0       o1     4.5   latte
1       o1     4.5  cookie
2       o3     6.0   latte
```

The true total is 10.5. After the join it is 15.0, because order `o1` appears twice. Rule: before summing an amount, make sure the grain of the frame is still one row per order. Fix by aggregating the many-side first:

```python
items_per_order = items.groupby("order_id", as_index=False).agg(n_items=("item", "count"))
safe = base.merge(items_per_order, on="order_id", how="left")
print(safe["amount"].sum(), len(safe) == len(base))
```

<!-- output -->
```text
10.5 True
```

## 3.3 A pipeline of small functions with a row ledger

A senior-quality answer is not one long function. It is small steps, each of which returns the kept rows and tells you what it removed and why. The invariant:

`rows_in = rows_kept + rows_dropped_for_reason_1 + rows_dropped_for_reason_2 + ...`

```python
from dataclasses import dataclass, field

@dataclass
class Ledger:
    start: int = 0
    dropped: dict = field(default_factory=dict)

    def drop(self, reason, n):
        self.dropped[reason] = self.dropped.get(reason, 0) + int(n)

def clean_incomplete(df, ledger):
    keep = df["amount"].notna() & df["currency"].notna()
    ledger.drop("incomplete", (~keep).sum())
    return df[keep]

def dedupe(df, ledger, window=pd.Timedelta(minutes=5)):
    flags = flag_tumbling(df, ["customer_id", "amount", "currency"], "ordered_at", window)
    ledger.drop("near_duplicate", flags.sum())
    return df[~flags.reindex(df.index)]

def to_eur(df, fx, ledger):
    m = df.merge(fx, on="currency", how="left")
    unknown = m["to_eur"].isna()
    ledger.drop("unknown_currency", unknown.sum())
    m = m[~unknown]
    return m.assign(amount_eur=m["amount"] * m["to_eur"])

def spend_by_city(customers, priced):
    return (
        customers.merge(priced, on="customer_id", how="left")
        .groupby("city", as_index=False)
        .agg(order_count=("order_id", "count"), total_eur=("amount_eur", "sum"))
    )

ledger = Ledger(start=len(orders))
priced = to_eur(dedupe(clean_incomplete(orders, ledger), ledger), fx, ledger)
result = spend_by_city(customers, priced)

kept = len(priced)
assert ledger.start == kept + sum(ledger.dropped.values()), "rows went missing"
assert set(result["city"]) == set(customers["city"])
orphans = (~priced["customer_id"].isin(customers["customer_id"])).sum()
assert result["order_count"].sum() == kept - orphans
print(ledger)
print(result)
```

<!-- output -->
```text
Ledger(start=11, dropped={'incomplete': 2, 'near_duplicate': 1, 'unknown_currency': 1})
     city  order_count  total_eur
0  Lisbon            3       5.98
1  Madrid            2      10.50
2   Porto            1       0.00
3  Warsaw            0       0.00
```

Read the ledger: 11 rows in, 2 incomplete, 1 near-duplicate, 1 unknown currency, so 7 kept. The last assert says the sum of city order counts equals the kept rows **minus the orphan** (customer 9), because the orphan has no city. Naming every row is the point: nothing disappears without a reason.

Why a ledger matters when explaining: "of 11 payments, 7 are in the numbers; here is each exclusion" is an answer a finance partner can audit.

## 3.4 Warning: chained assignment and pandas 3

```python
df = pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
df[df["a"] > 1]["b"] = 0     # chained assignment
print(df)
df.loc[df["a"] > 1, "b"] = 0  # correct
print(df)
```

<!-- output -->
```text
   a   b
0  1  10
1  2  20
2  3  30
   a   b
0  1  10
1  2   0
2  3   0
```

In pandas 3 (copy-on-write is always on), `df[mask]["b"] = 0` changes a temporary copy and the original is untouched (the first print shows no change). pandas also emits a `ChainedAssignmentError` warning on stderr to tell you so. Older versions sometimes modified the original, sometimes not. Use `.loc[row_mask, "col"] = value` for assignment, always.

Other pandas 3 notes:

- Text columns default to a `str` dtype, not `object`. Missing text values show as `NaN` and the dtype is preserved.
- Many operations return new objects; do not rely on in-place mutation of a slice.

## 3.5 Vectorized versus loops

`flag_tumbling` above loops in Python per group. That is fine for thousands of rows and slow for millions. The dedupe rule is inherently sequential (each decision depends on the last kept row), so it is the one place a loop (or a compiled helper) is acceptable. Everywhere else prefer vectorized operations.

```python
big = pd.DataFrame({"x": np.arange(300_000, dtype="float64")})
import time
t0 = time.perf_counter(); a = big["x"] * 2; t1 = time.perf_counter()
b = big["x"].apply(lambda v: v * 2); t2 = time.perf_counter()
print("vectorized faster than apply:", (t1 - t0) < (t2 - t1))
```

<!-- output -->
```text
vectorized faster than apply: True
```

The habit to show: reach for column operations (`*`, `.map`, `.merge`, `.groupby`) first. Say that you would only drop to a loop for the sequential dedupe, and that you would test it on the boundary case.

## 3.6 Questions to ask before you code

1. What is the grain of each input, and of the output?
2. Which entity must survive (all customers, or only active ones)?
3. What is "spend": gross, or net of refunds? Do cancelled orders count?
4. Which currency is the reporting currency, and where do rates come from (rate at order time, or daily)?
5. What time zone defines a "day"?
6. How should I treat null amount, null currency, zero amount, orphan orders?
7. What is a near-duplicate: keys, window, strict or inclusive, first or last survives?

Asking three of these well beats writing code for ten minutes on the wrong assumption.

## 3.7 How to explain it to a non-technical stakeholder

> "Spend per city, in euros. I started from the list of customers so every city appears, even ones with no orders. Of 11 payments, 7 are counted. I excluded 2 with a missing amount or currency, 1 likely double-tap, and 1 in a currency we have no rate for. One more order belongs to a customer who is not in our customer list, so it has no city. If you want that amount counted, we need to decide where it goes."

It names the grain, the exclusions and their counts, and the open decision. That is what "senior" sounds like.

## Level 3 self-check

- Can you add `validate=` and explain what failure it prevents?
- Can you show fan-out on a 3-row example?
- Can you write the ledger equation and say which assert protects it?
- Do you know why `df[mask]["col"] = x` is wrong in pandas 3?
- Can you give the 60-second stakeholder explanation?

---

# Say it out loud (60-90 seconds)

"Before I write code: one row in orders is one payment and one row in customers is one customer. The output is one row per city, and every city must appear, so I start from customers and left join to orders. Nulls: I will drop rows with a null amount or currency, and I will count them. Different currencies: I convert to EUR before summing, and I will report currencies with no rate. Duplicates: I define a near-duplicate as the same customer, amount and currency within five minutes, strictly less than, keeping the first. After the code I will check that every city is present, that the kept rows plus the dropped rows equal the input rows, and I will verify one city by hand."

---

# Practice ladder

Each exercise uses its own data, so you can run each solution on its own.

## Easy 1: orders per city including empty cities

Given the `customers` and `orders` of Level 1, produce `city`, `order_count` for every city. Verify with an assertion.

<details>
<summary>Solution</summary>

```python
c = pd.DataFrame({"customer_id": [1, 2, 3], "city": ["A", "A", "B"]})
o = pd.DataFrame({"order_id": ["x1", "x2"], "customer_id": [1, 1], "amount": [1.0, 2.0]})
out = (
    c.merge(o, on="customer_id", how="left")
    .groupby("city", as_index=False)
    .agg(order_count=("order_id", "count"))
)
assert set(out["city"]) == set(c["city"])
print(out)
```

<!-- output -->
```text
  city  order_count
0    A            2
1    B            0
```

Why it works: left join from customers keeps city B; `count` of `order_id` gives 0 for B.

</details>

## Easy 2: which customers never ordered?

<details>
<summary>Solution</summary>

```python
c = pd.DataFrame({"customer_id": [1, 2, 3], "city": ["A", "A", "B"]})
o = pd.DataFrame({"order_id": ["x1"], "customer_id": [1]})
m = c.merge(o, on="customer_id", how="left", indicator=True)
never = m[m["_merge"] == "left_only"]["customer_id"].tolist()
print(never)
```

<!-- output -->
```text
[2, 3]
```

`indicator=True` marks unmatched left rows as `left_only`. Another valid answer is `c[~c["customer_id"].isin(o["customer_id"])]`.

</details>

## Medium 1: spend in EUR with an unknown-currency quarantine

Orders: amounts 10 USD, 20 EUR, 5 GBP. Rates: USD 0.9, EUR 1.0 (no GBP). Return the total in EUR and the quarantined rows.

<details>
<summary>Solution</summary>

```python
o = pd.DataFrame({"id": [1, 2, 3], "amount": [10.0, 20.0, 5.0], "currency": ["USD", "EUR", "GBP"]})
r = pd.DataFrame({"currency": ["USD", "EUR"], "to_eur": [0.9, 1.0]})
m = o.merge(r, on="currency", how="left", indicator=True)
good = m[m["_merge"] == "both"]
quarantine = m[m["_merge"] == "left_only"]
total = (good["amount"] * good["to_eur"]).sum()
assert len(good) + len(quarantine) == len(o)
print(total, quarantine["id"].tolist())
```

<!-- output -->
```text
29.0 [3]
```

Hand check: 10 x 0.9 + 20 = 29.0, GBP row quarantined.

</details>

## Medium 2: boundary test for the duplicate rule

Two payments, same customer and amount, exactly 5 minutes apart. Show that the strict rule keeps both and the inclusive rule drops the second.

<details>
<summary>Solution</summary>

```python
p = pd.DataFrame(
    {
        "customer_id": [1, 1],
        "amount": [3.0, 3.0],
        "t": pd.to_datetime(["2025-01-01 10:00", "2025-01-01 10:05"]),
    }
)
strict = flag_tumbling(p, ["customer_id", "amount"], "t", pd.Timedelta(minutes=5), inclusive=False)
incl = flag_tumbling(p, ["customer_id", "amount"], "t", pd.Timedelta(minutes=5), inclusive=True)
assert strict.tolist() == [False, False]
assert incl.tolist() == [False, True]
print("boundary behaves as specified")
```

<!-- output -->
```text
boundary behaves as specified
```

</details>

## Senior 1: add a `validate` contract and prove it fires

Write a function `safe_city_totals(customers, orders)` that refuses to run when `customers` has duplicate ids.

<details>
<summary>Solution</summary>

```python
def safe_city_totals(customers, orders):
    m = customers.merge(orders, on="customer_id", how="left", validate="one_to_many")
    return m.groupby("city", as_index=False).agg(n=("order_id", "count"))

c = pd.DataFrame({"customer_id": [1, 1], "city": ["A", "A"]})
o = pd.DataFrame({"order_id": ["x"], "customer_id": [1]})
try:
    safe_city_totals(c, o)
except pd.errors.MergeError as e:
    print("blocked:", e)
```

<!-- output -->
```text
blocked: Merge keys are not unique in left dataset; not a one-to-many merge
Duplicates in left:
  customer_id
           1 ...
```

</details>

## Senior 2: fix a fan-out

`orders` has two lines for order `x1` in a `lines` table (a coffee and a muffin). Show the inflated total, then fix it.

<details>
<summary>Solution</summary>

```python
o = pd.DataFrame({"order_id": ["x1", "x2"], "amount": [10.0, 5.0]})
lines = pd.DataFrame({"order_id": ["x1", "x1", "x2"], "sku": ["coffee", "muffin", "tea"]})
bad = o.merge(lines, on="order_id")
print(o["amount"].sum(), bad["amount"].sum())
good = o.merge(lines.groupby("order_id", as_index=False).agg(n_lines=("sku", "count")), on="order_id")
assert good["amount"].sum() == o["amount"].sum()
print(good)
```

<!-- output -->
```text
15.0 25.0
  order_id  amount  n_lines
0       x1    10.0        2
1       x2     5.0        1
```

</details>

## Explain it to an interviewer

Out loud, in under a minute: "Why does an inner join make a metric look right while missing groups, and how do you prove you did not lose any?" Use the words grain, left join, and set comparison.

---

# Cheat sheet

- Say the grain of each table and the output before coding.
- Protect the grain you need: start from that table and `how="left"`.
- `merge(..., indicator=True)` and `validate="one_to_many"` are your join audits.
- `count(col)` counts non-null, `size()` counts rows, `nunique()` distinct.
- `sum` of all-null is `0.0`; use `min_count=1` if "unknown" must stay unknown.
- Nulls per column, never `dropna()` on everything. Zero is not null.
- Convert currency before summing. Count unknown rates.
- Near-duplicates: decide key, window, strict or inclusive, sliding or tumbling, which row survives. Test the boundary.
- Order: drop incomplete, dedupe, convert, join, aggregate.
- Ledger invariant: rows in = rows kept + rows dropped by reason.
- Assignment: `df.loc[mask, "col"] = value`. Chained assignment does nothing in pandas 3.
