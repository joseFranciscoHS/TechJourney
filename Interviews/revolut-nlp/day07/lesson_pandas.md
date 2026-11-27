# Lesson: multi-table joins, join QA, top-N per group, and working with GenAI in a live-coding mock

This lesson is self-contained. You do not need any other file to follow it. Every table used here is defined in the lesson itself, and every output shown was produced by running the code with pandas 3.0.

**Who it is for:** you, preparing for a timed data-science live-coding round where an interviewer hands you three tables, unlocks tasks one at a time, and lets you use an AI assistant as long as you can explain and verify everything it writes. It starts from "how do I join three tables" and ends with how a senior person runs the whole hour.

**Example world:** an online marketplace. `sellers` are the shops (each in a country, on a subscription plan), `categories` are the product groups, and `orders` are the sales.

## Why this gets asked

A multi-table task looks easy: "merge, group, sort." The interviewer is watching for what happens around those three verbs:

1. You say what one row of each table means (the grain) before joining.
2. You know which orders will not find a category (orphans, nulls) and you count them instead of letting them vanish.
3. You pick "top one per group" tools on purpose and you have a rule for ties.
4. When an AI assistant writes code, you read it, reject anything you cannot explain, and hand-check at least one row.
5. You finish the hour with working, tested functions and a short honest summary.

A strong answer sounds like: "I will left join orders to sellers and categories, because I want to keep every order. I will check with `indicator=True` and `validate=` that no key duplicates, count orphan categories, then aggregate. For top seller per country I will sort with a tie-break so the answer is deterministic."

## Glossary (read once, refer back)

- **Grain:** what one row of a table represents. "One row per order" or "one row per seller".
- **Primary key / foreign key:** a primary key is unique per row. A foreign key in another table points to it (`orders.seller_id` points to `sellers.seller_id`).
- **Merge / join:** matching rows of two tables on key columns. `how="inner"` keeps matches only, `"left"` keeps every left row, `"right"` every right row, `"outer"` everything.
- **Orphan key:** a foreign key value with no match in the parent table (an order whose `category_id` is 99 and no category 99 exists).
- **Null key:** a foreign key that is missing (NaN). It never matches anything in a merge on the other side's real values, and `groupby` drops it by default.
- **Fan-out:** a join that multiplies rows because the key is duplicated on one side, so sums are counted more than once.
- **Join QA:** the habit of checking row counts before and after, counting unmatched rows, and asserting key uniqueness.
- **`indicator=True`:** an option of `merge` that adds a `_merge` column saying `both`, `left_only` or `right_only` for each row.
- **`validate=`:** an option of `merge` that raises an error if the key relationship is not what you declared (`"one_to_one"`, `"one_to_many"`, `"many_to_one"`, `"many_to_many"`).
- **Top-N per group:** the N best rows inside each group (best seller per country, top 2 orders per seller).
- **Tie:** two rows with the same value in the column you rank by.
- **`rank(method=...)`:** assigns a position to each row. `"min"` gives tied rows the same lowest rank (1, 1, 3), `"dense"` gives 1, 1, 2, `"first"` breaks ties by order of appearance (1, 2, 3).
- **Function boundary:** splitting code into small functions (`load`, `join`, `summarize`) so a new task reuses earlier work instead of rewriting it.
- **Hallucinated API:** a function or argument that the assistant invented. It looks plausible and does not exist.

---

# Level 1: Foundations

Goal: chain two merges, aggregate with several functions at once, count distinct things, and say the grain after each step.

## 1.1 Three tiny tables

```python
import pandas as pd
import numpy as np

sellers = pd.DataFrame(
    {
        "seller_id": ["S1", "S2", "S3", "S4"],
        "country": ["ES", "ES", "PT", "PL"],
        "plan": ["pro", "basic", "pro", "basic"],
    }
)

categories = pd.DataFrame(
    {
        "category_id": [1, 2, 3],
        "name": ["Books", "Toys", "Garden"],
    }
)

orders = pd.DataFrame(
    {
        "order_id": ["o1", "o2", "o3", "o4", "o5", "o6", "o7"],
        "seller_id": ["S1", "S1", "S2", "S3", "S3", "S3", "S4"],
        "category_id": [1, 2, 1, 3, 3, 1, 2],
        "amount": [20.0, 35.0, 12.0, 50.0, 30.0, 18.0, 25.0],
        "ordered_at": pd.to_datetime(
            ["2025-03-01", "2025-03-02", "2025-03-02", "2025-03-03", "2025-03-05", "2025-03-06", "2025-03-07"]
        ),
    }
)

print(sellers)
print(categories)
print(orders)
print(sellers.shape, categories.shape, orders.shape)
```

<!-- output -->
```text
  seller_id country   plan
0        S1      ES    pro
1        S2      ES  basic
2        S3      PT    pro
3        S4      PL  basic
   category_id    name
0            1   Books
1            2    Toys
2            3  Garden
  order_id seller_id  category_id  amount ordered_at
0       o1        S1            1    20.0 2025-03-01
1       o2        S1            2    35.0 2025-03-02
2       o3        S2            1    12.0 2025-03-02
3       o4        S3            3    50.0 2025-03-03
4       o5        S3            3    30.0 2025-03-05
5       o6        S3            1    18.0 2025-03-06
6       o7        S4            2    25.0 2025-03-07
(4, 3) (3, 2) (7, 5)
```

Grain, said out loud:

- `sellers`: one row per seller. Key `seller_id`.
- `categories`: one row per category. Key `category_id`.
- `orders`: one row per order. Key `order_id`. `seller_id` and `category_id` are foreign keys.

## 1.2 Chain two merges

`orders` is the table at the centre: every order has one seller and one category. So we start from `orders` and attach the descriptions. Each merge is "many orders to one parent row", which cannot multiply rows if the parent key is unique.

```python
enriched = (
    orders
    .merge(sellers, on="seller_id", how="left")
    .merge(categories, on="category_id", how="left")
)
print(enriched)
print(len(orders), len(enriched))
```

<!-- output -->
```text
  order_id seller_id  category_id  amount ordered_at country   plan    name
0       o1        S1            1    20.0 2025-03-01      ES    pro   Books
1       o2        S1            2    35.0 2025-03-02      ES    pro    Toys
2       o3        S2            1    12.0 2025-03-02      ES  basic   Books
3       o4        S3            3    50.0 2025-03-03      PT    pro  Garden
4       o5        S3            3    30.0 2025-03-05      PT    pro  Garden
5       o6        S3            1    18.0 2025-03-06      PT    pro   Books
6       o7        S4            2    25.0 2025-03-07      PL  basic    Toys
7 7
```

The row count stays at 7 because each parent key is unique. That equality is the first QA check you should run after any merge. Column names matter here. `categories.name` is the only column called `name`, so no suffix is added. If both parent tables had a `name` column, pandas would rename them `name_x` and `name_y`; pass `suffixes=("_seller", "_cat")` to the merge to choose clear names, or rename before merging.

## 1.3 Groupby with several aggregations

Named aggregation (`out_name=(column, function)`) is the readable way. Each keyword becomes an output column.

```python
by_country = (
    enriched
    .groupby("country", as_index=False)
    .agg(
        n_orders=("order_id", "count"),
        revenue=("amount", "sum"),
        avg_order=("amount", "mean"),
        biggest=("amount", "max"),
    )
)
print(by_country)
```

<!-- output -->
```text
  country  n_orders  revenue  avg_order  biggest
0      ES         3     67.0  22.333333     35.0
1      PL         1     25.0  25.000000     25.0
2      PT         3     98.0  32.666667     50.0
```

The output has one row per **country**. Check one by hand: Spain has sellers S1 (20 + 35) and S2 (12), so 3 orders and 67 revenue.

## 1.4 Distinct counts with `nunique`

`count` counts non-null values, `size` counts rows, and `nunique` counts distinct non-null values. Distinct counts answer "how many different sellers sold something in each category?"

```python
by_cat = (
    enriched
    .groupby("name", as_index=False)
    .agg(n_orders=("order_id", "count"), n_sellers=("seller_id", "nunique"))
)
print(by_cat)
print(enriched["seller_id"].nunique(), enriched["category_id"].nunique())
```

<!-- output -->
```text
     name  n_orders  n_sellers
0   Books         3          3
1  Garden         2          1
2    Toys         2          2
4 3
```

Books has 3 orders by 3 different sellers (S1, S2, S3). Garden has 2 orders but only one seller (S3). Same row count, different `nunique`.

## 1.5 Warning: the silent inner join

An inner join silently throws away any order whose key does not match. Add one order with an unknown category and compare.

```python
orders_bad = pd.concat(
    [orders, pd.DataFrame({"order_id": ["o8"], "seller_id": ["S1"], "category_id": [99], "amount": [100.0],
                           "ordered_at": pd.to_datetime(["2025-03-08"])})],
    ignore_index=True,
)
inner = orders_bad.merge(categories, on="category_id", how="inner")
left = orders_bad.merge(categories, on="category_id", how="left")
print(len(orders_bad), len(inner), len(left))
print(inner["amount"].sum(), left["amount"].sum())
```

<!-- output -->
```text
8 7 8
190.0 290.0
```

The inner join "works", no error, and loses the biggest order (100.0) from the total. The left join keeps it with a null category name. Rule: start from the table whose rows you must not lose and use `how="left"`; then count the nulls.

## Level 1 self-check

- Can you say the grain of `orders`, `sellers` and the output of the country summary?
- Can you say why the row count did not change after the two left merges?
- Can you tell `count`, `size` and `nunique` apart on one example?
- Can you explain what an inner join would have dropped in 1.5?

---

# Level 2: Working practitioner

Goal: real data has orphan keys and null keys. You will audit joins, build a quality report, pick top-N per group, and decide what to do with ties.

## 2.1 A messier orders table

New data with: an order for a category that does not exist (99), an order with a null category, an order with an unknown seller, a seller with no orders, and ties on amount.

```python
sellers2 = pd.DataFrame(
    {
        "seller_id": ["S1", "S2", "S3", "S4", "S5"],
        "country": ["ES", "ES", "PT", "PT", "PL"],
        "plan": ["pro", "basic", "pro", "basic", "pro"],
    }
)
categories2 = pd.DataFrame({"category_id": [1, 2, 3], "name": ["Books", "Toys", "Garden"]})

orders2 = pd.DataFrame(
    {
        "order_id": [f"o{i}" for i in range(1, 13)],
        "seller_id": ["S1", "S1", "S2", "S2", "S3", "S3", "S3", "S4", "S1", "S9", "S3", "S2"],
        "category_id": [1, 2, 1, 99, 3, 3, 1, 2, np.nan, 1, 3, 1],
        "amount": [20.0, 35.0, 12.0, 40.0, 50.0, 50.0, 18.0, 25.0, 15.0, 60.0, 30.0, 12.0],
        "ordered_at": pd.to_datetime(
            ["2025-03-01", "2025-03-02", "2025-03-02", "2025-03-03", "2025-03-03", "2025-03-04",
             "2025-03-05", "2025-03-06", "2025-03-06", "2025-03-07", "2025-03-08", "2025-03-09"]
        ),
    }
)
print(orders2)
print(orders2.dtypes)
```

<!-- output -->
```text
   order_id seller_id  category_id  amount ordered_at
0        o1        S1          1.0    20.0 2025-03-01
1        o2        S1          2.0    35.0 2025-03-02
2        o3        S2          1.0    12.0 2025-03-02
3        o4        S2         99.0    40.0 2025-03-03
4        o5        S3          3.0    50.0 2025-03-03
5        o6        S3          3.0    50.0 2025-03-04
6        o7        S3          1.0    18.0 2025-03-05
7        o8        S4          2.0    25.0 2025-03-06
8        o9        S1          NaN    15.0 2025-03-06
9       o10        S9          1.0    60.0 2025-03-07
10      o11        S3          3.0    30.0 2025-03-08
11      o12        S2          1.0    12.0 2025-03-09
order_id                  str
seller_id                 str
category_id           float64
amount                float64
ordered_at     datetime64[us]
dtype: object
```

Notice `category_id` became `float64`: a column of integers with one NaN cannot stay `int64` in plain NumPy-backed pandas. This matters in section 2.5.

## 2.2 Join QA with `indicator=True`

Instead of trusting a merge, ask it to label each row.

```python
m = orders2.merge(categories2, on="category_id", how="left", indicator=True)
print(m[["order_id", "category_id", "name", "_merge"]])
print(m["_merge"].value_counts())
```

<!-- output -->
```text
   order_id  category_id    name     _merge
0        o1          1.0   Books       both
1        o2          2.0    Toys       both
2        o3          1.0   Books       both
3        o4         99.0     NaN  left_only
4        o5          3.0  Garden       both
5        o6          3.0  Garden       both
6        o7          1.0   Books       both
7        o8          2.0    Toys       both
8        o9          NaN     NaN  left_only
9       o10          1.0   Books       both
10      o11          3.0  Garden       both
11      o12          1.0   Books       both
_merge
both          10
left_only      2
right_only     0
Name: count, dtype: int64
```

Read it: `both` means the order found a category. `left_only` means it did not. There are two kinds of `left_only` rows and they need different explanations: the category 99 order is an **orphan** (key present, parent missing), the null-category order is a **null key** (key absent). Separate them.

```python
unmatched = m[m["_merge"] == "left_only"]
print("orphan category ids:", unmatched.loc[unmatched["category_id"].notna(), "category_id"].tolist())
print("null category rows :", int(unmatched["category_id"].isna().sum()))
```

<!-- output -->
```text
orphan category ids: [99.0]
null category rows : 1
```

## 2.3 Join QA with `validate=` and row counts

`validate="many_to_one"` says: the left side may repeat keys, the right side must not. If the parent table gets a duplicate row later, the merge fails loudly instead of silently double counting.

```python
ok = orders2.merge(categories2, on="category_id", how="left", validate="many_to_one")
print(len(orders2), len(ok))

categories_dup = pd.concat([categories2, pd.DataFrame({"category_id": [1], "name": ["Books (old)"]})], ignore_index=True)
try:
    orders2.merge(categories_dup, on="category_id", how="left", validate="many_to_one")
except pd.errors.MergeError as e:
    print("blocked:", str(e).splitlines()[0])

fan = orders2.merge(categories_dup, on="category_id", how="left")
print("without validate:", len(orders2), "->", len(fan), "rows")
```

<!-- output -->
```text
12 12
blocked: Merge keys are not unique in right dataset; not a many-to-one merge
without validate: 12 -> 17 rows
```

## 2.4 A join-quality report as a dict

Put the checks in one function that returns a dict. It is easy to print in an interview, easy to assert on, and easy to log.

```python
def join_report(left, right, key, how="left"):
    """Audit merging `right` into `left` on `key`. Left is the table we must not lose rows from."""
    merged = left.merge(right, on=key, how=how, indicator=True)
    null_keys = int(left[key].isna().sum())
    unmatched = merged["_merge"] == "left_only"
    orphan_mask = unmatched & merged[key].notna()
    return {
        "rows_left": len(left),
        "rows_merged": len(merged),
        "right_key_unique": bool(right[key].is_unique),
        "null_keys": null_keys,
        "orphan_rows": int(orphan_mask.sum()),
        "orphan_values": sorted(merged.loc[orphan_mask, key].unique().tolist()),
        "matched_rows": int((merged["_merge"] == "both").sum()),
    }

print(join_report(orders2, categories2, "category_id"))
print(join_report(orders2, sellers2, "seller_id"))
```

<!-- output -->
```text
{'rows_left': 12, 'rows_merged': 12, 'right_key_unique': True, 'null_keys': 1, 'orphan_rows': 1, 'orphan_values': [99.0], 'matched_rows': 10}
{'rows_left': 12, 'rows_merged': 12, 'right_key_unique': True, 'null_keys': 0, 'orphan_rows': 1, 'orphan_values': ['S9'], 'matched_rows': 11}
```

The invariant you can assert: `rows_left == rows_merged` (no fan-out), and `matched + orphan + null == rows_left`. For categories the dict says 10 matched + 1 orphan + 1 null = 12, which is exactly the 12 orders. Turn that into an assertion so it is checked every time.

```python
r = join_report(orders2, categories2, "category_id")
assert r["rows_left"] == r["rows_merged"]
assert r["matched_rows"] + r["orphan_rows"] + r["null_keys"] == r["rows_left"]
print("category join invariant holds")
```

<!-- output -->
```text
category join invariant holds
```

## 2.5 Warning: merging on columns with different dtypes

Keys must have comparable types. A key stored as text on one side and as a number on the other either raises or matches nothing, depending on the types.

```python
# raises
cats_text = categories2.assign(category_id=categories2["category_id"].astype(str))
orders2.merge(cats_text, on="category_id", how="left")
```

<!-- output -->
```text
ValueError: You are trying to merge on float64 and str columns for key 'category_id'. If you wish to proceed you should use pd.concat
```

pandas refuses to merge a number and a string, which is the friendly outcome. The nastier case is `float64` vs `int64`, which merges fine, and `object`/`str` keys that differ by whitespace or case, which merge fine and match nothing:

```python
cats_space = categories2.assign(category_id=categories2["category_id"].astype(str))
orders_text = orders2.assign(category_id=orders2["category_id"].astype("Int64").astype("string"))
m_ok = orders_text.merge(cats_space, on="category_id", how="left", indicator=True)
print(m_ok["_merge"].value_counts().to_dict())

cats_padded = cats_space.assign(category_id=cats_space["category_id"] + " ")
m_pad = orders_text.merge(cats_padded, on="category_id", how="left", indicator=True)
print(m_pad["_merge"].value_counts().to_dict())
```

<!-- output -->
```text
{'both': 10, 'left_only': 2, 'right_only': 0}
{'left_only': 12, 'right_only': 0, 'both': 0}
```

The padded keys matched zero orders and no error appeared: only the `indicator` count tells you. Fix: normalise the type once, at load time (`astype("Int64")` for ids with nulls, `.str.strip()` for text keys), and run the join report.

## 2.6 Top-N per group: four tools

Task: "the single biggest order in each country". First attach country, using a left join from orders.

```python
full = (
    orders2
    .merge(sellers2, on="seller_id", how="left")
    .merge(categories2, on="category_id", how="left")
)
print(full[["order_id", "seller_id", "country", "name", "amount"]])
```

<!-- output -->
```text
   order_id seller_id country    name  amount
0        o1        S1      ES   Books    20.0
1        o2        S1      ES    Toys    35.0
2        o3        S2      ES   Books    12.0
3        o4        S2      ES     NaN    40.0
4        o5        S3      PT  Garden    50.0
5        o6        S3      PT  Garden    50.0
6        o7        S3      PT   Books    18.0
7        o8        S4      PT    Toys    25.0
8        o9        S1      ES     NaN    15.0
9       o10        S9     NaN   Books    60.0
10      o11        S3      PT  Garden    30.0
11      o12        S2      ES   Books    12.0
```

Tool 1: **sort plus `groupby.head`**. Sort the whole table by the ranking column (descending), then take the first N rows of each group.

```python
top2 = (
    full.sort_values(["country", "amount"], ascending=[True, False])
    .groupby("country")
    .head(2)
)
print(top2[["country", "order_id", "amount"]])
```

<!-- output -->
```text
  country order_id  amount
3      ES       o4    40.0
1      ES       o2    35.0
4      PT       o5    50.0
5      PT       o6    50.0
```

The order from the unknown seller `S9` has a null country, and `groupby` dropped it silently (see Warning 2 in 2.8). Spain's top two are 40.0 and 35.0; Portugal's top two are the tied 50.0 orders.

Tool 2: **`idxmax`** returns the index label of the maximum in each group, and then `.loc` pulls those rows. It returns exactly one row per group.

```python
idx = full.groupby("country")["amount"].idxmax()
print(idx)
print(full.loc[idx, ["country", "order_id", "amount"]])
```

<!-- output -->
```text
country
ES    3
PT    4
Name: amount, dtype: int64
  country order_id  amount
3      ES       o4    40.0
4      PT       o5    50.0
```

Tool 3: **`nlargest`** on a grouped column returns the N largest values with their original index.

```python
print(full.groupby("country")["amount"].nlargest(2))
```

<!-- output -->
```text
country   
ES       3    40.0
         1    35.0
PT       4    50.0
         5    50.0
Name: amount, dtype: float64
```

The result is a Series with a two-level index (country, original row label). Use `.reset_index(level=0, drop=True)` or `.reset_index()` when you need flat columns back.

Tool 4: **`rank`** adds a position column you can filter on. This is the most flexible because you choose what ties do.

```python
full["rank_min"] = full.groupby("country")["amount"].rank(method="min", ascending=False)
full["rank_dense"] = full.groupby("country")["amount"].rank(method="dense", ascending=False)
full["rank_first"] = full.groupby("country")["amount"].rank(method="first", ascending=False)
print(full.loc[full["country"] == "PT", ["order_id", "amount", "rank_min", "rank_dense", "rank_first"]].sort_values("amount", ascending=False))
```

<!-- output -->
```text
   order_id  amount  rank_min  rank_dense  rank_first
4        o5    50.0       1.0         1.0         1.0
5        o6    50.0       1.0         1.0         2.0
10      o11    30.0       3.0         2.0         3.0
7        o8    25.0       4.0         3.0         4.0
6        o7    18.0       5.0         4.0         5.0
```

In Portugal two orders have amount 50.0. With `"min"` and `"dense"` both are rank 1; with `"first"` the earlier row gets rank 1 and the other rank 2. Filtering `rank_min == 1` returns both tied rows; `rank_first == 1` returns one.

## 2.7 Ties: report all or pick one deterministically

Two honest policies, and you must say which one you chose.

**Report all tied rows** when the interviewer says "which orders are the biggest": keep `rank(method="min") == 1`.

```python
all_ties = full[full["rank_min"] == 1][["country", "order_id", "amount"]].sort_values(["country", "order_id"])
print(all_ties)
```

<!-- output -->
```text
  country order_id  amount
3      ES       o4    40.0
4      PT       o5    50.0
5      PT       o6    50.0
```

**Pick exactly one** when the output must have one row per group (for example a dashboard). Then add a tie-break column so the result does not depend on the row order of the input. Sort by amount descending, then by a stable unique column, then take the first.

```python
one_each = (
    full.sort_values(["country", "amount", "ordered_at", "order_id"], ascending=[True, False, True, True])
    .groupby("country", as_index=False)
    .head(1)[["country", "order_id", "amount", "ordered_at"]]
)
print(one_each)
```

<!-- output -->
```text
  country order_id  amount ordered_at
3      ES       o4    40.0 2025-03-03
4      PT       o5    50.0 2025-03-03
```

Rule here: highest amount; if tied, the earlier order; if still tied, the smaller `order_id`. Say it aloud, put it in a comment, and the answer is the same whatever the input order.

## 2.8 Warnings at this level

**Warning 1: `idxmax` returns one row, so ties vanish silently.**

```python
pt = full[full["country"] == "PT"]
print(pt.loc[pt["amount"] == pt["amount"].max(), ["order_id", "amount"]])
print(pt.loc[[pt["amount"].idxmax()], ["order_id", "amount"]])
```

<!-- output -->
```text
  order_id  amount
4       o5    50.0
5       o6    50.0
  order_id  amount
4       o5    50.0
```

Two orders tie at the maximum, `idxmax` shows only the first. Fix: compare with the group max (or `rank(method="min")`) if every tied row should be shown, or add an explicit tie-break if you want one.

**Warning 2: `groupby` drops NaN keys by default.**

```python
print(full.groupby("country")["amount"].sum())
print(full.groupby("country", dropna=False)["amount"].sum())
print(full["amount"].sum())
```

<!-- output -->
```text
country
ES    134.0
PT    173.0
Name: amount, dtype: float64
country
ES     134.0
PT     173.0
NaN     60.0
Name: amount, dtype: float64
367.0
```

The first total adds up to less than the overall sum: the order from unknown seller S9 (60.0) has a null country and disappeared. With `dropna=False` it appears as a `NaN` group. Fix: decide whether null groups are an error (assert none), a labelled bucket (`fillna("UNKNOWN")`), or dropped on purpose and reported.

**Warning 3: float keys after a null.** A key column with NaN becomes `float64` (see 2.1). Merging a `float64` key with an `int64` key works because 1.0 equals 1, but printing and string formatting will show `1.0`, and converting the key to text gives `"1.0"` which will not match `"1"`.

```python
as_text = orders2["category_id"].astype(str).head(3).tolist()
print(as_text)
fixed = orders2["category_id"].astype("Int64").astype(str).head(3).tolist()
print(fixed)
```

<!-- output -->
```text
['1.0', '2.0', '1.0']
['1', '2', '1']
```

Fix: use the nullable integer type `Int64` for ids that can be missing.

**Warning 4: `nlargest` on a group keeps the index you did not ask for.** If you try to assign its result back as a column, it will not align one to one. Use `rank` or `head` when you need to filter rows, `nlargest` when you only need the values.

## Level 2 self-check

- Can you separate "orphan key" from "null key" and count each?
- Can you say what `validate="many_to_one"` protects against?
- Can you pick between `head(1)`, `idxmax` and `rank` and say what each does on ties?
- Do you know the three-line check (row count, `_merge` counts, unique right key) after every merge?
- Can you say why a total by group can be lower than the overall total?

---

# Level 3: Senior / Lead

Goal: run the hour. Structure the first two minutes, unlock tasks incrementally, use a GenAI assistant without losing control of correctness, and finish with a summary.

## 3.1 The timed mock, minute by minute

A typical 45-60 minute round has an introduction, a schema sketch, and three tasks that unlock one after another. Here is a plan that works.

**First two minutes (before any code):**

1. Say who you are in one sentence and one relevant project line.
2. Repeat the schema back: tables, grain, keys. "One row per order, `seller_id` and `category_id` are foreign keys."
3. Ask 3 questions: Can keys be null or unknown? Can the same order appear twice? What should happen to unmatched rows (drop, keep, flag)?
4. Say the plan: "I will load, check joins, then build the first metric, and keep each step in a function."

**During the tasks (incremental unlocking):**

- Do the smallest correct version of task 1 and show output before polishing.
- When task 2 arrives, you want to reuse task 1's joined table, not rewrite it. That is why you use function boundaries (3.5).
- After each task: one assertion (row count or total) and one hand-checked row, spoken aloud.

**Last five minutes:** stop adding features. Summarise: what works, what is tested, what is known-wrong or unfinished, and what you would do next. A calm honest summary scores better than a rushed half-feature.

## 3.2 Working with GenAI: the protocol

Interviews that allow an assistant are testing your judgement, not your typing. Use this five-step loop for every prompt and say each step out loud.

1. **State the goal and constraints** in your own words: "I need one row per country with the biggest order; ties by earlier date; orphans must stay visible."
2. **Prompt with the schema and the constraints**, including column names, dtypes and what must not happen ("do not use inner join; do not drop rows silently").
3. **Read the answer line by line.** You must be able to explain every line.
4. **Reject what you do not recognise.** An unfamiliar function or argument is a reason to look it up or replace it with something you know, not to run it and hope.
5. **Hand-check one row** and one total against the raw data.

Narrating a prompt and a rejection sounds like this:

> "I am asking: given these three DataFrames, write code that returns seller-level revenue with a left join from orders, and keeps orders without a category. ... It used `how='inner'`, that would drop the orphan order. I am rejecting that line and changing it to `left`. It also called `df.groupby(..., observed_only=True)`, I do not know that argument, so I am removing it. Now let me check seller S3 by hand: 50 + 50 + 18 + 30 = 148."

## 3.3 Typical AI mistakes, reproduced

Below are the mistakes assistants make most often in this kind of task. Each is shown with real runnable code so you recognise it quickly.

### Mistake 1: the silent inner join

An assistant defaults to `merge(..., on=key)`, which is `how="inner"`. Using the `full` table's orders:

```python
ai_style = orders2.merge(categories2, on="category_id")
print(len(orders2), len(ai_style))
print(round(orders2["amount"].sum() - ai_style["amount"].sum(), 2))
```

<!-- output -->
```text
12 10
55.0
```

Two orders vanished (12 rows became 10) and 55.0 of revenue with them: the orphan category 99 (40.0) and the null category (15.0). Those are exactly the two `left_only` rows found in 2.2. Nothing raised an error, which is why this is the first thing to look for in AI-written code.

### Mistake 2: `count` vs `size`

```python
g = full.groupby("country", dropna=False)
print(g["name"].count().to_dict())
print(g.size().to_dict())
```

<!-- output -->
```text
{'ES': 4, 'PT': 5, nan: 1}
{'ES': 6, 'PT': 5, nan: 1}
```

`count` of `name` skips the orders whose category is missing, `size` counts them. If the question is "how many orders", the assistant's `count("name")` under-counts. Use `count("order_id")` or `size()` and know which you mean.

### Mistake 3: deprecated or nonexistent arguments

Assistants often produce arguments that existed in older pandas versions, or never existed. Check by running a minimal example; do not trust it.

```python
# raises
full.drop_duplicates(subset=["order_id"], keep_first=True)
```

<!-- output -->
```text
TypeError: DataFrame.drop_duplicates() got an unexpected keyword argument 'keep_first'
```

`keep_first` is invented; the real argument is `keep="first"`. Another case is `fillna(method="ffill")`, which was deprecated and removed in pandas 3:

```python
# raises
full["amount"].fillna(method="ffill")
```

<!-- output -->
```text
TypeError: NDFrame.fillna() got an unexpected keyword argument 'method'
```

The modern spelling is `full["amount"].ffill()`.

```python
print(full["amount"].ffill().head(3).tolist())
```

<!-- output -->
```text
[20.0, 35.0, 12.0]
```

And an argument that sounds right but is not part of `merge`:

```python
# raises
orders2.merge(categories2, on="category_id", how="left", on_missing="keep")
```

<!-- output -->
```text
TypeError: DataFrame.merge() got an unexpected keyword argument 'on_missing'
```

Your rule: if you do not recognise an argument, check the docs (or run `help(pd.DataFrame.merge)` in the interview) before accepting it.

### Mistake 4: chained assignment

```python
tmp = full[["order_id", "amount", "country"]].copy()
tmp[tmp["country"] == "ES"]["amount"] = 0.0
print(tmp["amount"].sum() == full["amount"].sum())
tmp.loc[tmp["country"] == "ES", "amount"] = 0.0
print(tmp.groupby("country")["amount"].sum().to_dict())
```

<!-- output -->
```text
True
{'ES': 0.0, 'PT': 173.0}
```

With copy-on-write in pandas 3 the first assignment changes nothing: the first print is `True`, meaning the total is unchanged (pandas also reports a `ChainedAssignmentError` warning on stderr, which is not part of the output shown). The `.loc[mask, col] = value` form is the only correct one.

### Mistake 5: fan-out

The assistant joins to a table with several rows per key and then sums an amount that belongs to the parent. Imagine a `payments` table with two rows for order `o5` (a split payment).

```python
payments = pd.DataFrame({"order_id": ["o1", "o5", "o5"], "method": ["card", "card", "wallet"]})
fanned = orders2.merge(payments, on="order_id", how="left")
print(len(orders2), len(fanned))
print(orders2["amount"].sum(), fanned["amount"].sum())
safe = orders2.merge(payments.groupby("order_id", as_index=False).agg(n_payments=("method", "count")), on="order_id", how="left")
print(len(safe), safe["amount"].sum())
```

<!-- output -->
```text
12 13
367.0 417.0
12 367.0
```

The total is inflated by the extra copy of `o5` (50.0). Prevent it with `validate="one_to_one"` or `"many_to_one"` or by aggregating the child table to the parent grain first.

## 3.4 What to do when the assistant is wrong or unclear

- If the code is long, ask for a smaller version, or write the skeleton yourself and ask the assistant for one sub-step.
- If the output looks plausible, you still check one row. Plausible is not correct.
- If a reject costs you time, say so: "I am replacing that with a version I can verify." Interviewers like this.
- Never paste code you cannot explain. If asked "why `dropna=False`?" the answer must come from you.

## 3.5 Refactoring to function boundaries

Task 1: a seller-level summary. Task 2: quality flags. Task 3: top per group. If your first answer is one long script you must rewrite it twice. Instead build small functions that take and return DataFrames.

```python
def enrich(orders, sellers, categories):
    out = (
        orders
        .merge(sellers, on="seller_id", how="left", validate="many_to_one")
        .merge(categories, on="category_id", how="left", validate="many_to_one")
    )
    assert len(out) == len(orders), "join changed the row count"
    return out

def seller_summary(enriched):
    return (
        enriched.groupby("seller_id", as_index=False, dropna=False)
        .agg(n_orders=("order_id", "count"), revenue=("amount", "sum"), n_categories=("category_id", "nunique"))
    )

def quality_flags(enriched):
    flags = pd.DataFrame(
        {
            "order_id": enriched["order_id"],
            "unknown_seller": enriched["country"].isna(),
            "null_category": enriched["category_id"].isna(),
            "unknown_category": enriched["category_id"].notna() & enriched["name"].isna(),
        }
    )
    return flags

def top_per_country(enriched, n=1):
    ranked = enriched.sort_values(["country", "amount", "order_id"], ascending=[True, False, True])
    return ranked.groupby("country").head(n)[["country", "order_id", "seller_id", "amount"]]

e = enrich(orders2, sellers2, categories2)
print(seller_summary(e))
print(quality_flags(e).sum(numeric_only=True))
print(top_per_country(e))
```

<!-- output -->
```text
  seller_id  n_orders  revenue  n_categories
0        S1         3     70.0             2
1        S2         3     64.0             2
2        S3         4    148.0             2
3        S4         1     25.0             1
4        S9         1     60.0             1
unknown_seller      1
null_category       1
unknown_category    1
dtype: int64
  country order_id seller_id  amount
3      ES       o4        S2    40.0
4      PT       o5        S3    50.0
```

Each function states a contract (input grain, output grain) and the tasks reuse `enrich`. If task 4 appears, you call `enrich` again.

## 3.6 Test the pieces with tiny cases

An assertion on a 3-row table is faster than a debate. Write it before you trust a function.

```python
t_orders = pd.DataFrame({"order_id": ["a", "b", "c"], "seller_id": ["X", "X", "Y"],
                         "category_id": [1, 99, np.nan], "amount": [10.0, 5.0, 7.0]})
t_sellers = pd.DataFrame({"seller_id": ["X", "Y"], "country": ["ES", "PT"], "plan": ["pro", "basic"]})
t_cats = pd.DataFrame({"category_id": [1], "name": ["Books"]})

te = enrich(t_orders, t_sellers, t_cats)
fl = quality_flags(te)
assert fl["unknown_category"].tolist() == [False, True, False]
assert fl["null_category"].tolist() == [False, False, True]
assert seller_summary(te).set_index("seller_id").loc["X", "revenue"] == 15.0
print("tiny-case tests pass")
```

<!-- output -->
```text
tiny-case tests pass
```

## 3.7 Messy table: a final worked example

A larger, messier orders table with duplicate order ids (a re-sent event), a negative amount (a refund), a text amount, and ties. Clean first, then use the functions.

```python
raw = pd.DataFrame(
    {
        "order_id": ["r1", "r2", "r2", "r3", "r4", "r5", "r6", "r7"],
        "seller_id": ["S1", "S2", "S2", "S3", "S3", "S4", "S5", "S1"],
        "category_id": [1, 2, 2, 3, 3, 99, np.nan, 1],
        "amount": ["20.0", "35.5", "35.5", "50", "50", "abc", "-10", "20"],
        "ordered_at": pd.to_datetime(["2025-04-01", "2025-04-01", "2025-04-01", "2025-04-02", "2025-04-02",
                                       "2025-04-03", "2025-04-03", "2025-04-04"]),
    }
)
ledger = {"rows_in": len(raw)}
clean = raw.drop_duplicates(subset=["order_id"], keep="first")
ledger["dropped_duplicate_ids"] = len(raw) - len(clean)
clean = clean.assign(amount=pd.to_numeric(clean["amount"], errors="coerce"))
ledger["unparseable_amount"] = int(clean["amount"].isna().sum())
ledger["refunds"] = int((clean["amount"] < 0).sum())
good = clean[clean["amount"].notna()]
ledger["rows_out"] = len(good)
print(ledger)

e2 = enrich(good, sellers2, categories2)
print(top_per_country(e2, n=2))
print(e2.groupby("country", dropna=False)["amount"].sum())
```

<!-- output -->
```text
{'rows_in': 8, 'dropped_duplicate_ids': 1, 'unparseable_amount': 1, 'refunds': 1, 'rows_out': 6}
  country order_id seller_id  amount
1      ES       r2        S2    35.5
0      ES       r1        S1    20.0
4      PL       r6        S5   -10.0
2      PT       r3        S3    50.0
3      PT       r4        S3    50.0
country
ES     75.5
PL    -10.0
PT    100.0
Name: amount, dtype: float64
```

The ledger turns "I cleaned the data" into numbers you can say: rows in, duplicates removed, unparseable removed, rows out. Refunds are kept but counted; whether they should be netted or excluded is a question for the interviewer.

## 3.8 How to explain it to a Product Owner

Do not say "I left-joined with validate many_to_one". Say: "Every order is kept even when we do not know its category. 2 of 12 orders have no usable category and they total 55 euros, which is 15% of revenue. I report them as a separate bucket so the category numbers are not quietly too low."

Compute such a number with the join report rather than guessing it.

```python
mm = orders2.merge(categories2, on="category_id", how="left", indicator=True)
lost = mm.loc[mm["_merge"] == "left_only", "amount"].sum()
print(lost, round(100 * lost / orders2["amount"].sum(), 1))
```

<!-- output -->
```text
55.0 15.0
```

## 3.9 Questions to ask before you code

- What does one row of each table mean? Can the same order appear twice?
- Can foreign keys be null or unknown, and what is the business rule for them?
- If two rows tie for "top", do you want all of them or exactly one?
- Are amounts in one currency? Are refunds negative rows?
- Should null countries be a visible bucket or removed?

## Level 3 self-check

- Can you describe your first two minutes, and your last five?
- Can you name the five-step loop for using an assistant?
- Can you reproduce, from memory, three typical AI mistakes with joins and groupby?
- Can you show the tie-break rule that makes a top-1 deterministic?
- Can you explain a join-loss number to a non-technical person?

---

# Say it out loud (60-90 seconds)

"One row in orders is one order; sellers is one row per seller, categories one row per category. I start from orders and left join, so I never lose an order. After every merge I check the row count and run `indicator=True` so I can see orphan and null keys, and I use `validate='many_to_one'` so a duplicated parent key fails loudly instead of inflating sums. For top-one per group I sort with an explicit tie-break, ranking by amount, then date, then order id, so the answer is deterministic; if the business wants every tied order I use `rank(method='min')` instead. `groupby` drops null keys by default, so I use `dropna=False` and show the unknown bucket. If I use an assistant I state the goal, give it the schema and constraints, read every line, reject anything I do not recognise, such as an argument I have never seen, and hand-check one row. I keep functions small so task two and three reuse task one, and at the end I summarise what works, what is tested and what I would do next."

---

# Practice ladder

## Easy 1: revenue per plan

Join orders to sellers, then give orders count and revenue per plan.

<details>
<summary>Solution</summary>

```python
ex_sellers_e1 = pd.DataFrame({"seller_id": ["A", "B", "C"], "plan": ["pro", "basic", "pro"]})
ex_orders_e1 = pd.DataFrame({"order_id": [1, 2, 3, 4], "seller_id": ["A", "A", "B", "C"], "amount": [10.0, 5.0, 8.0, 7.0]})
res_e1 = (
    ex_orders_e1.merge(ex_sellers_e1, on="seller_id", how="left")
    .groupby("plan", as_index=False)
    .agg(n_orders=("order_id", "count"), revenue=("amount", "sum"))
)
print(res_e1)
assert res_e1.set_index("plan").loc["pro", "revenue"] == 22.0
assert res_e1["n_orders"].sum() == len(ex_orders_e1)
```

<!-- output -->
```text
    plan  n_orders  revenue
0  basic         1      8.0
1    pro         3     22.0
```

Hand check: pro = A (10 + 5) + C (7) = 22.

</details>

## Easy 2: distinct sellers per category

For each category name give the number of distinct sellers and the number of orders. Keep categories with zero orders.

<details>
<summary>Solution</summary>

```python
ex_cats_e2 = pd.DataFrame({"category_id": [1, 2, 3], "name": ["X", "Y", "Z"]})
ex_orders_e2 = pd.DataFrame({"order_id": [1, 2, 3], "seller_id": ["A", "B", "A"], "category_id": [1, 1, 2]})
res_e2 = (
    ex_cats_e2.merge(ex_orders_e2, on="category_id", how="left")
    .groupby("name", as_index=False)
    .agg(n_orders=("order_id", "count"), n_sellers=("seller_id", "nunique"))
)
print(res_e2)
assert res_e2.set_index("name").loc["Z", "n_orders"] == 0
assert res_e2.set_index("name").loc["X", "n_sellers"] == 2
```

<!-- output -->
```text
  name  n_orders  n_sellers
0    X         2          2
1    Y         1          1
2    Z         0          0
```

`count("order_id")` gives 0 for category Z because its only row after the left join has a null order id.

</details>

## Medium 1: join report with orphans and nulls

Write a check that returns the number of matched, orphan and null-key rows for a left join and asserts they add up.

<details>
<summary>Solution</summary>

```python
ex_orders_m1 = pd.DataFrame({"order_id": list("abcde"), "category_id": [1, 2, 99, np.nan, 1]})
ex_cats_m1 = pd.DataFrame({"category_id": [1, 2], "name": ["P", "Q"]})
mm1 = ex_orders_m1.merge(ex_cats_m1, on="category_id", how="left", indicator=True)
matched = int((mm1["_merge"] == "both").sum())
nulls = int(ex_orders_m1["category_id"].isna().sum())
orphans = int(((mm1["_merge"] == "left_only") & mm1["category_id"].notna()).sum())
print({"matched": matched, "orphans": orphans, "nulls": nulls})
assert matched + orphans + nulls == len(ex_orders_m1)
```

<!-- output -->
```text
{'matched': 3, 'orphans': 1, 'nulls': 1}
```

</details>

## Medium 2: top 2 orders per seller with ties

For each seller show the 2 highest orders. Where two orders tie for second place, show both.

<details>
<summary>Solution</summary>

```python
ex_o_m2 = pd.DataFrame(
    {
        "order_id": ["a", "b", "c", "d", "e", "f"],
        "seller_id": ["S", "S", "S", "S", "T", "T"],
        "amount": [30.0, 20.0, 20.0, 5.0, 9.0, 1.0],
    }
)
ex_o_m2["r"] = ex_o_m2.groupby("seller_id")["amount"].rank(method="dense", ascending=False)
res_m2 = ex_o_m2[ex_o_m2["r"] <= 2].sort_values(["seller_id", "r", "order_id"])
print(res_m2)
assert res_m2[res_m2["seller_id"] == "S"]["order_id"].tolist() == ["a", "b", "c"]
```

<!-- output -->
```text
  order_id seller_id  amount    r
0        a         S    30.0  1.0
1        b         S    20.0  2.0
2        c         S    20.0  2.0
4        e         T     9.0  1.0
5        f         T     1.0  2.0
```

`dense` ranking returns three rows for S (30, 20, 20) because the tied second place counts as one rank. With `head(2)` you would have silently lost order `c`.

</details>

## Senior 1: a deterministic top-1 independent of input order

Show that your top-1 per country gives the same answer if the input is shuffled.

<details>
<summary>Solution</summary>

```python
ex_o_s1 = pd.DataFrame(
    {
        "order_id": ["a", "b", "c", "d"],
        "country": ["ES", "ES", "ES", "PT"],
        "amount": [10.0, 10.0, 4.0, 3.0],
        "ordered_at": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-01", "2025-01-01"]),
    }
)

def top1_s1(df):
    return (
        df.sort_values(["country", "amount", "ordered_at", "order_id"], ascending=[True, False, True, True])
        .groupby("country").head(1).sort_values("country")["order_id"].tolist()
    )

base = top1_s1(ex_o_s1)
for seed in range(5):
    shuffled = ex_o_s1.sample(frac=1.0, random_state=seed)
    assert top1_s1(shuffled) == base
print(base)
```

<!-- output -->
```text
['b', 'd']
```

Ties on amount (a and b) resolve to the earlier date, `b`. The same answer in five shuffles is the proof.

</details>

## Senior 2: a merge that refuses fan-out, with a proof

Write `safe_enrich(orders, parents, key)` that raises on a duplicated parent key and asserts the row count is unchanged. Show both behaviours.

<details>
<summary>Solution</summary>

```python
def safe_enrich_s2(orders_df, parents_df, key):
    out = orders_df.merge(parents_df, on=key, how="left", validate="many_to_one")
    assert len(out) == len(orders_df)
    return out

ex_o_s2 = pd.DataFrame({"order_id": [1, 2], "seller_id": ["A", "B"]})
good_p = pd.DataFrame({"seller_id": ["A", "B"], "country": ["ES", "PT"]})
bad_p = pd.DataFrame({"seller_id": ["A", "A", "B"], "country": ["ES", "ES", "PT"]})
print(len(safe_enrich_s2(ex_o_s2, good_p, "seller_id")))
try:
    safe_enrich_s2(ex_o_s2, bad_p, "seller_id")
except pd.errors.MergeError:
    print("duplicate parent key rejected")
```

<!-- output -->
```text
2
duplicate parent key rejected
```

</details>

## Explain it to an interviewer

Out loud, in under a minute: "The assistant gave you a merge and groupby that runs and prints a plausible table. What do you do before accepting it, and what are the three most likely silent errors?" Use the words grain, inner join, count versus size, and tie-break.

---

# Cheat sheet

- Say the grain of every table and of the output before coding.
- Start from the table whose rows you must keep; `how="left"`.
- After every merge: `len` before and after, `indicator=True` counts, `validate="many_to_one"`.
- Orphan key = present but no parent. Null key = missing. Count both.
- Keys with nulls turn to float; use `Int64`. Keys of different types: normalise at load.
- `count` skips nulls, `size` counts rows, `nunique` counts distinct.
- `groupby(dropna=False)` to keep null groups; reconcile group totals with the overall total.
- Top-N: sort + `head(n)`; `idxmax` (one row, ties lost); `nlargest`; `rank(method="min"/"dense"/"first")`.
- Ties: say "all" or "exactly one with tie-break (amount desc, date asc, id asc)".
- AI loop: state goal, prompt with constraints, read, reject unfamiliar APIs, hand-check one row.
- Typical AI errors: silent inner join, `count` vs `size`, invented/removed arguments, chained assignment, fan-out.
- Keep functions small: `enrich`, `summary`, `flags`, `top_per_group`.
- Close the hour with a summary: works, tested, known gaps, next step.
