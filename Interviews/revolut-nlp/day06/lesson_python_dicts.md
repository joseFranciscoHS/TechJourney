# Lesson: Python dicts as a data tool - group, join, average, and know when to stop

This lesson is self-contained. Every data structure is created inside the lesson and every output shown was produced by running the code with Python's standard library (plus `numpy` in one place). No pandas is needed, on purpose: many live-coding interviews ask you to solve a "data" problem in plain Python, and the dictionary is the tool they want to see you use.

**Who it is for:** you, preparing for a Python live-coding round. It starts at "what is a dict" and ends at how a senior person states complexity, handles data that does not fit in memory, and decides when plain Python is the wrong tool.

**Example world:** a public library. `members` are people with a library card. `loans` are books they borrowed, with a late `fee` that may be missing. Both tables are plain Python **lists of dicts**, the shape you get from `json.load` or `csv.DictReader`.

## Why this gets asked

Plain-Python data questions test whether you can think in terms of **keys**. A typical prompt: "Given a list of loans and a list of members, return the average fee per branch." The interviewer is not checking that you remember syntax. They listen for:

1. Do you ask what one row means (the grain) and what to do with missing values?
2. Do you reach for a dict (a hash map) so each lookup is O(1), instead of scanning a list each time?
3. Do you carry `(sum, count)` instead of averaging averages?
4. Do you handle empty groups, divide-by-zero, and orphan keys without crashing?
5. Can you state time and space complexity, and test with edge cases?

A strong answer is short, correct, and narrated: "I will build an index of members by id, then make one pass over the loans, accumulating sum and count per branch."

## Glossary

- **dict (dictionary, hash map):** a mapping from **keys** to **values**. Lookup, insert and delete by key are O(1) on average.
- **Hashable:** a value that can be a dict key. Strings, numbers and tuples of hashables are hashable; lists and dicts are not.
- **Grain:** what one row represents. One row per loan, or one row per member.
- **Index (in this lesson):** a dict built once so you can find a record by key without scanning. Not a database index, but the same idea.
- **Join:** combine rows from two collections that share a key (here `member_id`).
- **Orphan:** a row whose foreign key matches nothing (a loan for a member who is not in `members`).
- **O(n):** work grows in proportion to the number of items. **O(n x m):** work grows with the product of two sizes. **O(1):** work does not grow.
- **Running aggregate:** a small piece of state (such as `sum` and `count`) updated as each item arrives, so you never need the full list again.
- **Streaming / single pass:** processing items one at a time and discarding them, so memory does not depend on the input size.
- **Generator:** a function that `yield`s items lazily, one at a time.
- **None:** Python's "no value". Not 0 and not an empty string.
- **Decimal:** exact decimal arithmetic from the standard library, used for money.

## The data used in this lesson

```python
members = [
    {"member_id": 1, "name": "Ana",   "branch": "North"},
    {"member_id": 2, "name": "Ben",   "branch": "North"},
    {"member_id": 3, "name": "Chloe", "branch": "South"},
    {"member_id": 4, "name": "Dev",   "branch": "South"},
    {"member_id": 5, "name": "Eli",   "branch": "East"},
]

loans = [
    {"loan_id": "L1", "member_id": 1, "fee": 2.50, "days": 7},
    {"loan_id": "L2", "member_id": 1, "fee": 0.00, "days": 14},
    {"loan_id": "L3", "member_id": 2, "fee": 4.00, "days": 21},
    {"loan_id": "L4", "member_id": 3, "fee": None, "days": 10},
    {"loan_id": "L5", "member_id": 3, "fee": 1.50, "days": 5},
    {"loan_id": "L6", "member_id": 9, "fee": 3.00, "days": 8},
    {"loan_id": "L7", "member_id": 2, "fee": 1.00, "days": 3},
    {"loan_id": "L8", "member_id": 4, "fee": 6.00, "days": 30},
]

print(len(members), "members,", len(loans), "loans")
print(loans[3])
```

<!-- output -->
```text
5 members, 8 loans
{'loan_id': 'L4', 'member_id': 3, 'fee': None, 'days': 10}
```

Things planted on purpose:

- `L4` has `fee = None`: the fee is unknown (not zero).
- `L2` has `fee = 0.0`: a known zero. These two are different facts.
- `L6` belongs to member 9, who does not exist: an **orphan**.
- Member 5 (Eli, East) has no loans at all.

Grain in one sentence each: `members` has one row per member, `loans` has one row per loan. A question like "fees per branch" has one output row per **branch**.

---

# Level 1: Foundations

## 1.1 What a dict is and the five operations you need

A dict maps keys to values. You build one with braces, read with `d[key]`, write with `d[key] = value`, test membership with `key in d`, and delete with `del d[key]`.

```python
ages = {"ana": 31, "ben": 27}
ages["chloe"] = 45           # insert
ages["ben"] = 28             # overwrite
print(ages)
print("ana" in ages, "zoe" in ages)
del ages["ana"]
print(ages, len(ages))
```

<!-- output -->
```text
{'ana': 31, 'ben': 28, 'chloe': 45}
True False
{'ben': 28, 'chloe': 45} 2
```

Since Python 3.7, a dict remembers insertion order. Iteration gives keys in the order they were first inserted. That is a language guarantee, not an accident of the implementation.

Iterating has three forms:

```python
stock = {"novel": 3, "poetry": 1, "comic": 0}
for key in stock:
    print("key:", key)
for value in stock.values():
    print("value:", value)
for key, value in stock.items():
    print(key, "->", value)
```

<!-- output -->
```text
key: novel
key: poetry
key: comic
value: 3
value: 1
value: 0
novel -> 3
poetry -> 1
comic -> 0
```

`.items()` is the form you use most in data questions: it gives you the key and the value together.

## 1.2 `.get` and `setdefault`: not crashing on a missing key

Reading a key that is not there raises `KeyError`. `.get(key, default)` returns the default instead and does not change the dict.

```python
stock = {"novel": 3, "poetry": 1, "comic": 0}
print(stock.get("novel", 0))
print(stock.get("atlas", 0))     # missing: returns the default
print("atlas" in stock)          # .get did not insert anything
```

<!-- output -->
```text
3
0
False
```

`setdefault(key, default)` returns the value if the key exists; otherwise it **inserts** the default and returns it. It is how you write "get the list for this key, creating it if needed":

```python
by_branch = {}
for m in members:
    by_branch.setdefault(m["branch"], []).append(m["name"])
print(by_branch)
```

<!-- output -->
```text
{'North': ['Ana', 'Ben'], 'South': ['Chloe', 'Dev'], 'East': ['Eli']}
```

## 1.3 `defaultdict`: a dict that creates missing values for you

`collections.defaultdict(factory)` calls `factory()` the first time you touch a missing key. `defaultdict(list)` gives an empty list, `defaultdict(int)` gives 0, `defaultdict(float)` gives 0.0.

```python
from collections import defaultdict

names_by_branch = defaultdict(list)
for m in members:
    names_by_branch[m["branch"]].append(m["name"])
print(dict(names_by_branch))

loans_per_member = defaultdict(int)
for loan in loans:
    loans_per_member[loan["member_id"]] += 1
print(dict(loans_per_member))
```

<!-- output -->
```text
{'North': ['Ana', 'Ben'], 'South': ['Chloe', 'Dev'], 'East': ['Eli']}
{1: 2, 2: 2, 3: 2, 9: 1, 4: 1}
```

Read it as: "for each loan, add one to that member's counter". There is no `if key not in d` ceremony.

## 1.4 Sum and count by key in one loop

The most common data-question shape is "for each X, give me the total and the count of Y". One pass, two dicts (or one dict of pairs):

```python
fee_sum = defaultdict(float)
fee_cnt = defaultdict(int)

for loan in loans:
    fee_sum[loan["member_id"]] += loan["fee"] if loan["fee"] is not None else 0.0
    fee_cnt[loan["member_id"]] += 1

for member_id in sorted(fee_sum):
    print(member_id, fee_sum[member_id], fee_cnt[member_id])
```

<!-- output -->
```text
1 2.5 2
2 5.0 2
3 1.5 2
4 6.0 1
9 3.0 1
```

Hand check against the table: member 1 has fees 2.5 and 0.0 (sum 2.5, 2 loans). Member 2 has 4.0 and 1.0 (sum 5.0, 2 loans). Member 3 has `None` and 1.5, so sum 1.5 and 2 loans. Member 4 has 6.0 (1 loan). Member 9 has 3.0 (1 loan, the orphan). The total across members is 2.5 + 5.0 + 1.5 + 6.0 + 3.0 = 18.0 and the count is 2 + 2 + 2 + 1 + 1 = 8, which equals `len(loans)`. That last equality is a cheap invariant: **the group counts must add up to the number of rows**.

Notice a decision hidden in that code: the `None` fee was counted as a loan but added 0.0 to the sum. Level 2 asks whether that is right when we compute an average.

### Notes

- Prefer `defaultdict` for accumulation, plain `dict` + `.get` for one-off lookups.
- Always say aloud what the key is: "I am keying by `member_id`."
- After building group counts, check that they add up to the input size.

### Level 1 self-check

- Can you say the difference between `d[k]`, `d.get(k)` and `d.setdefault(k, v)`?
- Can you explain why a list cannot be a dict key but a tuple can?
- Can you write sum-and-count by key with `defaultdict` from memory?
- Do you know that insertion order is guaranteed?

---

# Level 2: Working practitioner

## 2.1 Joining two lists with an index: O(n + m) instead of O(n x m)

Question: "for each loan, attach the member's branch". The naive way scans `members` for every loan:

```python
def join_nested(loans, members):
    out = []
    comparisons = 0
    for loan in loans:
        branch = None
        for m in members:
            comparisons += 1
            if m["member_id"] == loan["member_id"]:
                branch = m["branch"]
                break
        out.append({**loan, "branch": branch})
    return out, comparisons

joined_nested, comps = join_nested(loans, members)
print(comps, "comparisons for", len(loans), "loans x", len(members), "members")
print(joined_nested[5])
```

<!-- output -->
```text
21 comparisons for 8 loans x 5 members
{'loan_id': 'L6', 'member_id': 9, 'fee': 3.0, 'days': 8, 'branch': None}
```

Each loan costs up to m comparisons, so the total is O(n x m) where n is the number of loans and m the number of members. Now build the **index** once (O(m)), then look each loan up in O(1) (O(n) total):

```python
def join_indexed(loans, members):
    by_id = {m["member_id"]: m for m in members}   # O(m) build
    return [
        {**loan, "branch": by_id[loan["member_id"]]["branch"]
                 if loan["member_id"] in by_id else None}
        for loan in loans                          # O(n) lookups
    ]

joined_idx = join_indexed(loans, members)
print(joined_idx == joined_nested)
print([row["branch"] for row in joined_idx])
```

<!-- output -->
```text
True
['North', 'North', 'North', 'South', 'South', None, 'North', 'South']
```

Both give the same answer; the orphan loan `L6` gets `branch = None` (a left join: keep every loan). Total cost is O(n + m) time and O(m) extra space for the index.

Does the difference matter in practice? A measured comparison on synthetic data (4,000 members, 6,000 loans). Timing numbers vary by machine, so we print the deterministic comparison count and only whether the index version was faster:

```python
import random, time

rng = random.Random(0)
big_members = [{"member_id": i, "branch": f"B{i % 7}"} for i in range(4000)]
big_loans = [{"loan_id": j, "member_id": rng.randrange(4000), "fee": 1.0} for j in range(6000)]

t0 = time.perf_counter()
res_nested, big_comps = join_nested(big_loans, big_members)
t_nested = time.perf_counter() - t0

t0 = time.perf_counter()
res_index = join_indexed(big_loans, big_members)
t_index = time.perf_counter() - t0

print("same result:", res_nested == res_index)
print("nested comparisons:", big_comps)
print("index lookups:", len(big_loans), "plus", len(big_members), "to build")
print("index faster:", t_index < t_nested, "| at least 20x faster:", t_nested / t_index > 20)
```

<!-- output -->
```text
same result: True
nested comparisons: 12022373
index lookups: 6000 plus 4000 to build
index faster: True | at least 20x faster: True
```

The nested loop did millions of comparisons; the indexed version did 10,000 dictionary operations in total (4,000 inserts plus 6,000 lookups). The exact speed-up depends on the machine, which is why we only assert a safe lower bound.

Some of that gap is **early exit** (`break` stops at the matching member), so the nested loop averaged about half of m per loan. The asymptotic story is unchanged: O(n x m) against O(n + m).

## 2.2 Average as running (sum, count), not average of averages

The average of a group is `sum / count` over **all rows in the group**. Carry the pair; divide once at the end.

```python
by_id = {m["member_id"]: m for m in members}

stats = {}   # branch -> [sum, count]
for loan in loans:
    member = by_id.get(loan["member_id"])
    if member is None or loan["fee"] is None:
        continue                          # orphan or unknown fee: skip (policy, see 2.3)
    s = stats.setdefault(member["branch"], [0.0, 0])
    s[0] += loan["fee"]
    s[1] += 1

for branch, (total, n) in sorted(stats.items()):
    print(branch, "sum", total, "count", n, "avg", total / n)
```

<!-- output -->
```text
North sum 7.5 count 4 avg 1.875
South sum 7.5 count 2 avg 3.75
```

Hand check: North has fees 2.5, 0.0, 4.0, 1.0, sum 7.5, count 4, average 1.875. South has the `None` skipped, so 1.5 and 6.0: sum 7.5, count 2, average 3.75. East has no loans, so it does not appear at all (see 2.3).

Why not average the averages? Because groups of different sizes should carry different weight. A counterexample with two members: Ana has 1 loan with a fee of 10, Ben has 9 loans with a fee of 1 each.

```python
ana_fees = [10.0]
ben_fees = [1.0] * 9

avg_ana = sum(ana_fees) / len(ana_fees)
avg_ben = sum(ben_fees) / len(ben_fees)
avg_of_avgs = (avg_ana + avg_ben) / 2
true_avg = (sum(ana_fees) + sum(ben_fees)) / (len(ana_fees) + len(ben_fees))

print("average of averages:", avg_of_avgs)
print("true average over all 10 loans:", true_avg)
```

<!-- output -->
```text
average of averages: 5.5
true average over all 10 loans: 1.9
```

The average of averages (5.5) treats Ana's single loan as if it carried as much weight as Ben's nine, and overstates the typical fee. The true average is 1.9. When the two groups happen to be the same size the answers agree, which is why this bug survives small tests.

The same rule works across levels: to combine groups, **add their sums and counts**, then divide.

```python
def merge_stats(a, b):
    """Combine two (sum, count) pairs. Associative, so it works for partial results."""
    return (a[0] + b[0], a[1] + b[1])

north = (7.5, 4)
south = (7.5, 2)
total, n = merge_stats(north, south)
print("overall:", total / n)
```

<!-- output -->
```text
overall: 2.5
```

That merge is also how a distributed system combines partial results from several machines.

## 2.3 Null amounts, groups with no data, and division by zero

Three separate questions, each needing a stated policy.

**Null amounts.** A `None` fee is unknown. Options: treat as 0 (changes the average), skip it (average over known fees only), or fail loudly. The right choice depends on meaning. Here "unknown" is not "free", so for an average we **skip** `None` and report how many were skipped.

**Groups with no data.** East has a member but no loans. For its average there are three honest choices:

| Choice | When it is right | Risk |
|---|---|---|
| Omit the group | a report of groups that had activity | the consumer may think East does not exist |
| `None` | "average is undefined" | every caller must handle `None` |
| `0` | only for a **sum** or **count** (zero loans means zero fees) | for an **average**, 0 pretends fees were observed to be 0 |

The rule of thumb: sums and counts of nothing are 0; an average of nothing is undefined (`None`), not 0.

**Division by zero.** `total / n` with `n == 0` raises `ZeroDivisionError`. Guard it explicitly:

```python
def safe_avg(total, n):
    return total / n if n else None

branches = sorted({m["branch"] for m in members})
by_id = {m["member_id"]: m for m in members}

acc = {b: [0.0, 0, 0] for b in branches}     # sum, count of known fees, count of None fees
for loan in loans:
    m = by_id.get(loan["member_id"])
    if m is None:
        continue
    cell = acc[m["branch"]]
    if loan["fee"] is None:
        cell[2] += 1
    else:
        cell[0] += loan["fee"]
        cell[1] += 1

for b in branches:
    total, n, n_null = acc[b]
    print(b, "avg:", safe_avg(total, n), "| known:", n, "| null fees:", n_null)
```

<!-- output -->
```text
East avg: None | known: 0 | null fees: 0
North avg: 1.875 | known: 4 | null fees: 0
South avg: 3.75 | known: 2 | null fees: 1
```

East appears with `avg: None` and known count 0, which is a deliberate, visible answer. South shows one null fee, so the reader can see the average rests on 2 of 3 loans. Reporting the skipped count next to the average is the habit that makes the policy auditable.

## 2.4 `Counter`: counting without writing the loop

`collections.Counter` is a dict subclass specialised for counting.

```python
from collections import Counter

loans_by_member = Counter(loan["member_id"] for loan in loans)
print(loans_by_member)
print(loans_by_member.most_common(2))
print(loans_by_member[99])         # missing key is 0, and it is not inserted
```

<!-- output -->
```text
Counter({1: 2, 2: 2, 3: 2, 9: 1, 4: 1})
[(1, 2), (2, 2)]
0
```

`most_common(k)` returns the `k` largest counts. Ties come out in insertion order (the order keys were first seen), because the sort is stable; do not rely on that in an interview without saying so, and add an explicit tie-break if the output must be deterministic across inputs.

## 2.5 Sorting dict items with a stable tie-break

`sorted(d.items(), key=...)` sorts pairs. Python's sort is **stable**: elements with equal keys keep their original relative order. To sort by count descending and then by name ascending, return a tuple whose first part is negated:

```python
counts = {"novel": 3, "atlas": 3, "poetry": 1, "comic": 3, "zine": 1}

by_count_only = sorted(counts.items(), key=lambda kv: -kv[1])
print(by_count_only)                       # ties keep insertion order

by_count_then_name = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
print(by_count_then_name)                  # ties broken alphabetically
```

<!-- output -->
```text
[('novel', 3), ('atlas', 3), ('comic', 3), ('poetry', 1), ('zine', 1)]
[('atlas', 3), ('comic', 3), ('novel', 3), ('poetry', 1), ('zine', 1)]
```

The first output depends on insertion order for ties; the second is fully determined by the data. When the question says "return the top 3", always say how ties are handled.

## Warnings (Level 2)

### Warning 1: duplicate keys overwrite silently

Building an index from data that has repeated keys keeps only the **last** row, with no error.

```python
members_dirty = members + [{"member_id": 2, "name": "Ben (new card)", "branch": "East"}]
index_dirty = {m["member_id"]: m for m in members_dirty}
print(len(members_dirty), "rows ->", len(index_dirty), "keys")
print(index_dirty[2])
```

<!-- output -->
```text
6 rows -> 5 keys
{'member_id': 2, 'name': 'Ben (new card)', 'branch': 'East'}
```

Six rows went in and only five keys came out, with no error. Member 2 is now "Ben (new card)" in East, and Ben's original North record vanished. Every Ben loan is now credited to East.

Why it is wrong: a dict comprehension has no complaint about duplicates. Fix: decide the rule (keep first, keep last, or reject) and enforce it:

```python
def build_index(rows, key):
    index = {}
    for row in rows:
        k = row[key]
        if k in index:
            raise ValueError(f"duplicate {key}={k!r}")
        index[k] = row
    return index

try:
    build_index(members_dirty, "member_id")
except ValueError as e:
    print("caught:", e)
```

<!-- output -->
```text
caught: duplicate member_id=2
```

### Warning 2: a missing key raises `KeyError`

```python
# raises
orphan_branch = by_id[9]["branch"]
```

<!-- output -->
```text
KeyError: 9
```

The orphan loan `L6` points to member 9, who is not in the index. Indexing with `[]` crashes the whole job for one bad row. Fix: use `.get` and decide the policy (skip, label as "unknown", or count orphans separately):

```python
orphans = 0
branch_counts = Counter()
for loan in loans:
    member = by_id.get(loan["member_id"])
    if member is None:
        orphans += 1
        continue
    branch_counts[member["branch"]] += 1
print(dict(branch_counts), "orphans:", orphans)
```

<!-- output -->
```text
{'North': 4, 'South': 3} orphans: 1
```

### Warning 3: mutating a dict while iterating over it

```python
# raises
inventory = {"novel": 3, "poetry": 0, "comic": 0}
for title, qty in inventory.items():
    if qty == 0:
        del inventory[title]
```

<!-- output -->
```text
RuntimeError: dictionary changed size during iteration
```

Python refuses because deleting changes the size mid-iteration, so the iteration order would be undefined. Fix: iterate over a **copy** of the keys, or build a new dict:

```python
inventory = {"novel": 3, "poetry": 0, "comic": 0}
for title in list(inventory):
    if inventory[title] == 0:
        del inventory[title]
print(inventory)

inventory2 = {"novel": 3, "poetry": 0, "comic": 0}
print({t: q for t, q in inventory2.items() if q != 0})
```

<!-- output -->
```text
{'novel': 3}
{'novel': 3}
```

The comprehension is usually the cleaner choice because it does not mutate anything.

### Warning 4: float arithmetic for money

```python
fees = [0.10] * 10
running = 0.0
for f in fees:                 # what every accumulation loop does
    running += f
print(running)
print(running == 1.0)
print(0.1 + 0.2)
print(sum(fees))               # newer Pythons compensate inside sum(); do not rely on it
```

<!-- output -->
```text
0.9999999999999999
False
0.30000000000000004
1.0
```

Binary floating point cannot represent 0.1 exactly. Small errors appear in a running total, and equality checks on money fail. (In Python 3.12 the built-in `sum` of floats uses compensated summation, so `sum(fees)` happens to print exactly 1.0; a `+=` loop, which is what group-by code does, gets no such help.) Fix: for money use `decimal.Decimal` built from **strings** (not floats), or integer cents.

```python
from decimal import Decimal

fees_exact = [Decimal("0.10")] * 10
print(sum(fees_exact), sum(fees_exact) == Decimal("1.00"))

# Building a Decimal from a float copies the float's error:
print(Decimal(0.1))

cents = [10] * 10                  # integer cents never drift
print(sum(cents) / 100)
```

<!-- output -->
```text
1.00 True
0.1000000000000000055511151231257827021181583404541015625
1.0
```

For a quick average that you only display rounded, floats are fine; for balances and anything compared with `==`, use `Decimal` or cents.

### Level 2 self-check

- Can you explain why the join with an index costs O(n + m) and the nested loop O(n x m)?
- Can you show a numeric example where the average of averages is wrong?
- Do you have a stated policy for `None`, for empty groups, and for `n == 0`?
- Do you know that a stable sort keeps tied items in input order?
- Can you name two ways a dict index can silently lose data?

---

# Level 3: Senior / Lead

## 3.1 Complexity, stated for each approach

Say these out loud. Let n = number of loans, m = number of members, g = number of groups (branches).

| Approach | Time | Extra space | Comment |
|---|---|---|---|
| Nested loop join | O(n x m) | O(1) beyond output | simple, fine for tiny inputs |
| Index join (dict of members) | O(m) build + O(n) probes = O(n + m) | O(m) for the index | the standard answer |
| Group sum and count | O(n) | O(g) | one pass, one small dict |
| Sort groups for output | O(g log g) | O(g) | usually g is small |
| Top-k by count with `most_common(k)` | O(g log k) roughly | O(k) | uses a heap internally |
| Median per group (store values) | O(n log n) or O(n) with selection | O(n) | needs all values |

Two nuances a senior person adds. First, dict operations are O(1) **on average**; the worst case is O(n) for adversarial hash collisions, which in practice is not a concern for ordinary keys. Second, "build the index on the smaller side" is the usual rule: the index costs memory proportional to what you index, while the other side is streamed.

## 3.2 Single-pass streaming and generators

When data does not fit in memory, you cannot hold a list of loans. But the running-aggregate pattern needs only one pass and O(g) memory. A **generator** yields rows lazily, so only one row exists at a time. Below we simulate a file with `io.StringIO` and `csv.DictReader`.

```python
import csv, io

raw = io.StringIO(
    "loan_id,member_id,fee,days\n"
    "L1,1,2.50,7\n"
    "L2,1,0.00,14\n"
    "L3,2,4.00,21\n"
    "L4,3,,10\n"
    "L5,3,1.50,5\n"
    "L6,9,3.00,8\n"
    "L7,2,1.00,3\n"
    "L8,4,6.00,30\n"
)

def read_loans(fileobj):
    """Generator: yields one parsed loan at a time. Nothing is stored."""
    for row in csv.DictReader(fileobj):
        yield {
            "loan_id": row["loan_id"],
            "member_id": int(row["member_id"]),
            "fee": float(row["fee"]) if row["fee"] != "" else None,
            "days": int(row["days"]),
        }

def branch_stats(loan_iter, by_id):
    acc = defaultdict(lambda: [0.0, 0])
    unknown = 0
    for loan in loan_iter:                       # one row in memory at a time
        m = by_id.get(loan["member_id"])
        if m is None or loan["fee"] is None:
            unknown += 1
            continue
        cell = acc[m["branch"]]
        cell[0] += loan["fee"]
        cell[1] += 1
    return dict(acc), unknown

stream_stats, skipped = branch_stats(read_loans(raw), by_id)
print(stream_stats, "skipped:", skipped)
```

<!-- output -->
```text
{'North': [7.5, 4], 'South': [7.5, 2]} skipped: 2
```

The streaming result matches the in-memory result from 2.2 (North 7.5 over 4, South 7.5 over 2), and `skipped` is 2: the orphan loan and the `None` fee. The `members` side (the index) stays in memory because it is the smaller table; the large `loans` side streams.

Two traps with generators: a generator can be consumed **once** (a second loop sees nothing), and an exception halfway leaves partial state. For production, write partial results to a checkpoint.

```python
g = (x * x for x in range(3))
print(list(g))
print(list(g))          # already exhausted
```

<!-- output -->
```text
[0, 1, 4]
[]
```

## 3.3 Why the median needs more state than the mean

The mean needs two numbers, (sum, count), and they **merge**: the sum of two sums is a sum. That is why streaming and distributed averages are easy.

The median is the middle value of the sorted data. Knowing the medians of two halves does not give the median of the whole. To get an exact median you must keep enough information to find the middle: in the worst case, all the values.

```python
import statistics

part_a = [1, 2, 100]
part_b = [3, 4, 5, 6]
median_a, median_b = statistics.median(part_a), statistics.median(part_b)
print("medians of parts:", median_a, median_b)
print("average of part medians:", (median_a + median_b) / 2)
print("true median of all:", statistics.median(part_a + part_b))
```

<!-- output -->
```text
medians of parts: 2 4.5
average of part medians: 3.25
true median of all: 4
```

The streaming median can be done exactly with two heaps (a max-heap for the lower half and a min-heap for the upper half), at O(n) memory and O(log n) per item:

```python
import heapq

class RunningMedian:
    def __init__(self):
        self.low = []    # max-heap via negated values
        self.high = []   # min-heap

    def add(self, x):
        heapq.heappush(self.low, -x)
        heapq.heappush(self.high, -heapq.heappop(self.low))
        if len(self.high) > len(self.low):
            heapq.heappush(self.low, -heapq.heappop(self.high))

    def median(self):
        if not self.low:
            return None
        if len(self.low) > len(self.high):
            return float(-self.low[0])
        return (-self.low[0] + self.high[0]) / 2

rm = RunningMedian()
seen = []
for x in [5, 2, 9, 1, 7]:
    rm.add(x)
    seen.append(x)
    assert rm.median() == statistics.median(seen)
    print("after", seen, "median", rm.median())
```

<!-- output -->
```text
after [5] median 5.0
after [5, 2] median 3.5
after [5, 2, 9] median 5.0
after [5, 2, 9, 1] median 3.5
after [5, 2, 9, 1, 7] median 5.0
```

If an approximate answer is acceptable, say so: histogram buckets or sketches (such as t-digest) give an approximate median in bounded memory. Do not claim exactness for them.

## 3.4 When to stop hand-rolling: pandas or SQL

Plain-Python dicts are the right tool when: the input is small, the interviewer asked for it, the data arrives as a stream, or you need a custom accumulator. Switch when:

- the data is already in a table or a database (use SQL: `GROUP BY`, `JOIN`; the engine optimises for you);
- you need many group-wise statistics, joins on several keys, or time windows (use pandas `groupby`, `merge`);
- the data is larger than memory but lives in files (use a database engine, or chunked pandas, or a distributed engine);
- correctness matters more than control (a tested library join is more trustworthy than a handwritten one).

The same logic as a one-liner in each tool, shown as text because pandas is not used in this lesson:

```sql
-- skip
SELECT m.branch, SUM(l.fee) AS total_fee, COUNT(l.fee) AS n_known, AVG(l.fee) AS avg_fee
FROM loans l
JOIN members m ON m.member_id = l.member_id
GROUP BY m.branch;
```

SQL's `AVG(fee)` already ignores NULLs, so it matches our "skip `None`" policy. Say that explicitly if asked to compare.

## 3.5 Typed structures: `TypedDict` and `dataclass`

A list of dicts has no schema; a typo in a key is found only at runtime. Two light ways to document the shape:

```python
from dataclasses import dataclass
from typing import Optional, TypedDict

class LoanRow(TypedDict):
    loan_id: str
    member_id: int
    fee: Optional[float]
    days: int

@dataclass(frozen=True)
class BranchStat:
    branch: str
    total: float
    n: int

    @property
    def avg(self) -> Optional[float]:
        return self.total / self.n if self.n else None

row: LoanRow = {"loan_id": "L9", "member_id": 1, "fee": None, "days": 2}
print(row)

stats_objs = [BranchStat(b, t, n) for b, (t, n) in sorted(stream_stats.items())]
for s in stats_objs:
    print(s, "avg =", s.avg)
print(BranchStat("East", 0.0, 0).avg)
```

<!-- output -->
```text
{'loan_id': 'L9', 'member_id': 1, 'fee': None, 'days': 2}
BranchStat(branch='North', total=7.5, n=4) avg = 1.875
BranchStat(branch='South', total=7.5, n=2) avg = 3.75
None
```

`TypedDict` is only a hint for type checkers (it is a plain dict at runtime), so it does not validate anything by itself. A `dataclass` gives a real class with attributes and `frozen=True` makes it immutable. Use `TypedDict` when your data is already dicts (JSON); use `dataclass` when you want behaviour such as the `avg` property.

## 3.6 A tested function with edge cases

Put the policy in one function, then test the edges. Each assert documents a decision.

```python
def avg_fee_by_branch(members, loans):
    """Return {branch: (avg_or_None, n_known, n_null)}. Orphans are ignored.
    Branches with members but no known fees map to (None, 0, n_null)."""
    by_id = {}
    for m in members:
        if m["member_id"] in by_id:
            raise ValueError(f"duplicate member_id {m['member_id']}")
        by_id[m["member_id"]] = m
    acc = {m["branch"]: [0.0, 0, 0] for m in members}
    for loan in loans:
        m = by_id.get(loan["member_id"])
        if m is None:
            continue
        cell = acc[m["branch"]]
        if loan["fee"] is None:
            cell[2] += 1
        else:
            cell[0] += loan["fee"]
            cell[1] += 1
    return {b: ((t / n) if n else None, n, k) for b, (t, n, k) in acc.items()}

result = avg_fee_by_branch(members, loans)
print(result)

# edge cases
assert avg_fee_by_branch([], []) == {}                                   # empty input
assert avg_fee_by_branch(members, []) ["East"] == (None, 0, 0)           # group, no loans
only_null = [{"loan_id": "x", "member_id": 5, "fee": None, "days": 1}]
assert avg_fee_by_branch(members, only_null)["East"] == (None, 0, 1)     # only null fees
assert avg_fee_by_branch(members, [loans[5]]) == avg_fee_by_branch(members, [])  # orphan only
assert abs(result["North"][0] - 1.875) < 1e-12                           # hand-checked
assert result["South"] == (3.75, 2, 1)
print("all edge cases pass")
```

<!-- output -->
```text
{'North': (1.875, 4, 0), 'South': (3.75, 2, 1), 'East': (None, 0, 0)}
all edge cases pass
```

### How to explain the choice to an interviewer

"I used a dict index for the members because the join is the expensive part and a hash lookup makes it linear. I carry a sum and a count per branch rather than averaging member averages, since groups differ in size. Unknown fees are skipped and counted, because unknown is not zero. Empty groups return `None` so nobody mistakes them for a zero-fee branch. Time is O(n + m), space is O(m + g). If the data grew past memory I would stream the loans through a generator, since the aggregate state is only O(g). If this lived in a database I would do it in SQL."

## Warnings (Level 3)

### Warning 5: reusing a generator

```python
loan_stream = read_loans(io.StringIO("loan_id,member_id,fee,days\nL1,1,2.5,7\nL2,2,1.0,3\n"))
first_pass = sum(1 for _ in loan_stream)
second_pass = sum(1 for _ in loan_stream)
print(first_pass, second_pass)
```

<!-- output -->
```text
2 0
```

The second pass sees nothing and no error is raised. A report that reads the same stream twice (once for a total, once for a count) would silently give a wrong answer. Fix: compute everything in one pass, or re-create the generator, or materialise with `list` when it fits in memory.

### Warning 6: median of group medians

```python
import numpy as np

g1 = [1, 2, 100]
g2 = [3, 4, 5, 6]
print(np.median([np.median(g1), np.median(g2)]))
print(np.median(g1 + g2))
```

<!-- output -->
```text
3.25
4.0
```

Combining medians is not valid. Fix: keep the values (or a histogram/sketch if approximate is acceptable) and compute the median on the merged data.

### Warning 7: a mutable default that persists between calls

```python
def add_loan(loan, bucket=[]):
    bucket.append(loan)
    return bucket

print(add_loan("L1"))
print(add_loan("L2"))       # surprise: the same list is reused
```

<!-- output -->
```text
['L1']
['L1', 'L2']
```

The default list is created once, when the function is defined, so all calls share it. This is a classic dict/list accumulation bug. Fix: use `None` as the default and create the container inside.

```python
def add_loan_safe(loan, bucket=None):
    bucket = [] if bucket is None else bucket
    bucket.append(loan)
    return bucket

print(add_loan_safe("L1"))
print(add_loan_safe("L2"))
```

<!-- output -->
```text
['L1']
['L2']
```

### Level 3 self-check

- Can you state time and space complexity for the index join and for the streaming aggregate?
- Can you explain why (sum, count) merges but a median does not?
- Do you know when a generator is exhausted and what that breaks?
- Can you say when you would switch to SQL or pandas, and why?
- Can you list the edge cases you would test before sending the code?

---

# Say it out loud (60-90 seconds)

"Before I code: what is one row in each input, and what should I do with a missing fee and with a loan whose member does not exist? I will assume fees that are `None` are unknown, so I skip them and count them, and orphan loans are ignored and counted. I will build a dict from `member_id` to member, because looking up a member in a list for every loan would be O(n times m). Then I make one pass over the loans and keep `[sum, count]` per branch. I do not average member averages, because members with more loans should weigh more. At the end I divide, and for a branch with no known fees I return `None` rather than zero, since zero would claim we saw free loans. Complexity is O(n plus m) time and O(m plus branches) space. I would check it on a tiny example by hand: a branch with a known fee, one with only null fees, and an orphan. If this were large and sitting in a database I would write it as a join and a group-by in SQL instead."

---

# Practice ladder

Each exercise defines its own data, so solutions run independently.

## Easy 1: count loans per member

Given `ex1_loans`, return a dict `{member_id: number of loans}`, and print the member with the most loans (lowest id on ties).

<details><summary>Solution</summary>

```python
from collections import Counter

ex1_loans = [
    {"member_id": 4}, {"member_id": 2}, {"member_id": 4},
    {"member_id": 7}, {"member_id": 2}, {"member_id": 4},
]
ex1_counts = Counter(l["member_id"] for l in ex1_loans)
print(dict(ex1_counts))
ex1_top = min(ex1_counts, key=lambda k: (-ex1_counts[k], k))
print("top member:", ex1_top)

# verification
assert sum(ex1_counts.values()) == len(ex1_loans)
assert ex1_counts == {4: 3, 2: 2, 7: 1}
assert ex1_top == 4
```

<!-- output -->
```text
{4: 3, 2: 2, 7: 1}
top member: 4
```

</details>

## Easy 2: invert a dict with duplicate values

Given `ex2_branch_of = {"Ana": "North", "Ben": "North", "Chloe": "South"}`, return `{branch: [names]}` with names in alphabetical order.

<details><summary>Solution</summary>

```python
from collections import defaultdict

ex2_branch_of = {"Ana": "North", "Ben": "North", "Chloe": "South"}
ex2_inv = defaultdict(list)
for name, branch in ex2_branch_of.items():
    ex2_inv[branch].append(name)
ex2_inv = {b: sorted(names) for b, names in ex2_inv.items()}
print(ex2_inv)

# verification: no one lost or duplicated
assert sum(len(v) for v in ex2_inv.values()) == len(ex2_branch_of)
assert ex2_inv == {"North": ["Ana", "Ben"], "South": ["Chloe"]}
```

<!-- output -->
```text
{'North': ['Ana', 'Ben'], 'South': ['Chloe']}
```

</details>

## Medium 1: join and total with orphans reported

Given `ex3_members` and `ex3_loans`, return total fee per city (skip `None` fees), the number of orphan loans, and include cities with members but no fees with total 0.0.

<details><summary>Solution</summary>

```python
ex3_members = [
    {"id": 1, "city": "Oslo"}, {"id": 2, "city": "Oslo"}, {"id": 3, "city": "Bergen"},
]
ex3_loans = [
    {"member": 1, "fee": 2.0}, {"member": 2, "fee": None},
    {"member": 5, "fee": 9.0}, {"member": 1, "fee": 1.5},
]
ex3_idx = {m["id"]: m["city"] for m in ex3_members}
ex3_total = {city: 0.0 for city in ex3_idx.values()}
ex3_orphans = 0
for l in ex3_loans:
    city = ex3_idx.get(l["member"])
    if city is None:
        ex3_orphans += 1
    elif l["fee"] is not None:
        ex3_total[city] += l["fee"]
print(ex3_total, "orphans:", ex3_orphans)

# verification: hand check Oslo = 2.0 + 1.5; Bergen has no loans
assert ex3_total == {"Oslo": 3.5, "Bergen": 0.0}
assert ex3_orphans == 1
```

<!-- output -->
```text
{'Oslo': 3.5, 'Bergen': 0.0} orphans: 1
```

</details>

## Medium 2: average per group, with the average-of-averages bug exposed

Given `ex4_rows` of `(group, value)`, compute the correct average per group and the overall average, and show that averaging the group averages gives a different overall answer.

<details><summary>Solution</summary>

```python
ex4_rows = [("a", 10.0), ("b", 1.0), ("b", 1.0), ("b", 1.0), ("b", 4.0)]
ex4_acc = {}
for g, v in ex4_rows:
    s = ex4_acc.setdefault(g, [0.0, 0])
    s[0] += v
    s[1] += 1
ex4_avg = {g: s / n for g, (s, n) in ex4_acc.items()}
ex4_overall = sum(s for s, _ in ex4_acc.values()) / sum(n for _, n in ex4_acc.values())
ex4_wrong = sum(ex4_avg.values()) / len(ex4_avg)
print(ex4_avg, "overall", ex4_overall, "wrong", ex4_wrong)

# verification
assert ex4_avg == {"a": 10.0, "b": 1.75}
assert abs(ex4_overall - 17 / 5) < 1e-12      # (10 + 1 + 1 + 1 + 4) / 5 = 3.4
assert ex4_wrong != ex4_overall                # 5.875 vs 3.4
```

<!-- output -->
```text
{'a': 10.0, 'b': 1.75} overall 3.4 wrong 5.875
```

</details>

## Senior 1: streaming top-k with bounded memory

A generator `ex5_stream()` yields `(user, amount)` pairs. Return the 2 users with the largest **total** amount, using memory proportional to the number of distinct users (not the number of rows), and handle ties by user name.

<details><summary>Solution</summary>

```python
import heapq
from collections import defaultdict

def ex5_stream():
    for pair in [("u1", 5.0), ("u2", 3.0), ("u1", 1.0), ("u3", 6.0), ("u2", 3.0), ("u4", 0.5)]:
        yield pair

ex5_totals = defaultdict(float)
for user, amount in ex5_stream():
    ex5_totals[user] += amount

ex5_top = heapq.nsmallest(2, ex5_totals.items(), key=lambda kv: (-kv[1], kv[0]))
print(ex5_top)

# verification: u1 = 6.0, u2 = 6.0, u3 = 6.0, u4 = 0.5 -> three-way tie, broken by name
assert ex5_top == [("u1", 6.0), ("u2", 6.0)]
assert ex5_totals == {"u1": 6.0, "u2": 6.0, "u3": 6.0, "u4": 0.5}
```

<!-- output -->
```text
[('u1', 6.0), ('u2', 6.0)]
```

</details>

## Senior 2: exact money totals with a tested function

Write `total_by_key(rows)` where `rows` hold `{"key", "amount"}` with amount as a string (such as `"0.10"`) or `None`. Return `Decimal` totals, skipping `None`, raising `ValueError` on a malformed string. Test: ten rows of `"0.10"` sum to exactly `Decimal("1.00")`.

<details><summary>Solution</summary>

```python
from decimal import Decimal, InvalidOperation

def total_by_key(rows):
    out = {}
    for r in rows:
        out.setdefault(r["key"], Decimal("0"))
        if r["amount"] is None:
            continue
        try:
            out[r["key"]] += Decimal(r["amount"])
        except InvalidOperation:
            raise ValueError(f"bad amount {r['amount']!r}") from None
    return out

ex6_rows = [{"key": "k", "amount": "0.10"}] * 10 + [{"key": "k", "amount": None}, {"key": "z", "amount": None}]
ex6_out = total_by_key(ex6_rows)
print(ex6_out)

# verification
assert ex6_out["k"] == Decimal("1.00")
assert ex6_out["z"] == Decimal("0")
try:
    total_by_key([{"key": "k", "amount": "abc"}])
    raise AssertionError("should have raised")
except ValueError as e:
    print("caught:", e)
ex6_float = 0.0
for _ in range(10):
    ex6_float += 0.1
assert ex6_float != 1.0           # a float running total would not have passed
```

<!-- output -->
```text
{'k': Decimal('1.00'), 'z': Decimal('0')}
caught: bad amount 'abc'
```

</details>

## Explain it to an interviewer

"Explain why you would build a dict from the smaller table before joining two lists, and what could go wrong with that dict." Cover: O(n + m) against O(n x m), the memory cost O(m), duplicate keys overwriting silently, orphan keys, and what you would report.

<details><summary>Model answer</summary>

"A join needs, for each row on one side, the matching row on the other. If I scan the other list each time it costs the product of the sizes. If I first put the smaller side in a dict keyed by the join key, each lookup is constant time on average, so the whole thing is linear in the sum of the sizes, at the cost of memory for the index. Two things can go wrong. If the key is not unique, building the dict keeps only the last row without any warning, so I check for duplicates and decide a rule. If a key is missing from the index, a plain lookup raises an error, so I use `get`, and I count the orphans so that the loss is visible instead of silent."

</details>

---

# Cheat sheet

- **Missing key:** `d.get(k, default)`; `defaultdict(int/list/float)`; `setdefault`.
- **Count:** `Counter(iterable)`, `.most_common(k)`; missing key reads as 0.
- **Group sum + count:** one pass, `acc.setdefault(k, [0.0, 0])`. Group counts must add up to `len(rows)`.
- **Join:** index the smaller side `{key: row}`, probe with the other: O(n + m), O(m) space. Check duplicate keys, count orphans.
- **Average:** carry `(sum, count)`; merge by adding; divide once; guard `n == 0` and return `None`, not 0. Never average averages.
- **Nulls:** unknown is not zero. Skip and count them, or fail loudly. State the policy.
- **Sort items:** `sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))`. Sorting is stable.
- **Do not:** mutate a dict while iterating, use `[]` on keys that may be missing, use float for money, reuse a generator, use mutable default arguments.
- **Median:** needs all the values (or two heaps, or an approximate sketch); medians do not merge.
- **Streaming:** generator in, O(groups) state out.
- **Tools:** SQL `GROUP BY` / pandas `groupby` when data is tabular, large, or needs many statistics.
- **Typing:** `TypedDict` for dict-shaped data (hint only), `dataclass` for behaviour.
