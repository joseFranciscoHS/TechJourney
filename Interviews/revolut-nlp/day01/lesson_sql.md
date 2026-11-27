# Lesson: SQL joins, NULLs, aggregation and the traps behind them

This lesson is self-contained. Every table is created inside the lesson and every query output shown was produced by running it in SQLite 3.45. The ideas are the same in Postgres, MySQL, BigQuery and Snowflake; where syntax differs, a note says so.

**Who it is for:** you, preparing for a data-science SQL interview. It starts at `SELECT` and ends at how a senior person checks that a query is correct.

**Example world:** a bike-share service. `riders` are people with an account. `rides` are trips they paid for.

## Why this gets asked

Almost every data-science interview has a SQL block, and it is rarely about exotic syntax. It is about:

1. Knowing what one row of each table means (the **grain**).
2. Joining so the right rows survive.
3. Handling `NULL` correctly.
4. Saying your assumptions out loud, then checking the result.

Interviewers also listen for alternatives: "how would you do it without a window function?" is a common follow-up.

## Glossary

- **Grain:** what one row represents. One row per ride, or one row per rider.
- **Primary key:** column that uniquely identifies a row. **Foreign key:** column that points to another table's primary key.
- **NULL:** "unknown or missing". Not zero, not an empty string. Comparisons with `NULL` are never true.
- **Aggregate:** a function that collapses many rows into one value (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`).
- **Fan-out:** a join that repeats a row from one side because several rows on the other side match it. Sums on the repeated side get inflated.
- **Anti-join:** "rows in A that have no match in B".
- **CTE (common table expression):** a named temporary result written with `WITH name AS (...)`. Makes long queries readable.
- **Window function:** an aggregate-like calculation that keeps all rows (covered in depth in the Day 02 SQL lesson; used a little here).

## The data used in this lesson

```sql
CREATE TABLE riders (
  rider_id    INTEGER PRIMARY KEY,
  city        TEXT,
  signup_date TEXT
);

CREATE TABLE rides (
  ride_id    TEXT PRIMARY KEY,
  rider_id   INTEGER,
  fare       REAL,
  status     TEXT,
  started_at TEXT
);

INSERT INTO riders VALUES
  (1, 'Madrid', '2025-01-10'),
  (2, 'Madrid', '2025-02-01'),
  (3, 'Lisbon', '2025-02-15'),
  (4, 'Porto',  '2025-03-01'),
  (5, 'Warsaw', '2025-03-05');

INSERT INTO rides VALUES
  ('r1', 1, 4.5,  'completed', '2025-03-01 09:00:00'),
  ('r2', 1, 6.0,  'completed', '2025-03-02 10:00:00'),
  ('r3', 2, 3.0,  'completed', '2025-03-02 12:00:00'),
  ('r4', 3, 8.0,  'completed', '2025-03-03 08:00:00'),
  ('r5', 3, NULL, 'completed', '2025-03-03 18:00:00'),
  ('r6', 9, 5.0,  'completed', '2025-03-03 20:00:00'),
  ('r7', 1, 7.0,  'cancelled', '2025-03-10 11:00:00'),
  ('r8', 2, 2.0,  'completed', '2025-04-20 11:00:00');

SELECT * FROM rides;
```

<!-- output -->
```text
ride_id  rider_id  fare  status     started_at
-------  --------  ----  ---------  -------------------
r1       1         4.5   completed  2025-03-01 09:00:00
r2       1         6     completed  2025-03-02 10:00:00
r3       2         3     completed  2025-03-02 12:00:00
r4       3         8     completed  2025-03-03 08:00:00
r5       3         NULL  completed  2025-03-03 18:00:00
r6       9         5     completed  2025-03-03 20:00:00
r7       1         7     cancelled  2025-03-10 11:00:00
r8       2         2     completed  2025-04-20 11:00:00
```

Things planted on purpose:

- `r5` has a `NULL` fare.
- `r6` belongs to rider 9, who does not exist in `riders` (an **orphan**).
- `r7` is cancelled.
- Riders 4 (Porto) and 5 (Warsaw) have no rides.

Grain in one sentence each: `riders`: one row per rider. `rides`: one row per ride. A question like "spend per city" has one output row per **city**.

---

# Level 1: Foundations

## 1.1 SELECT, WHERE, GROUP BY, ORDER BY

```sql
SELECT ride_id, fare
FROM rides
WHERE status = 'completed' AND fare > 3
ORDER BY fare DESC
LIMIT 3;
```

<!-- output -->
```text
ride_id  fare
-------  ----
r4       8
r2       6
r6       5
```

```sql
SELECT status, COUNT(*) AS n_rides, SUM(fare) AS total_fare
FROM rides
GROUP BY status;
```

<!-- output -->
```text
status     n_rides  total_fare
---------  -------  ----------
cancelled  1        7
completed  7        28.5
```

`WHERE` filters **rows** before grouping. `GROUP BY` makes one output row per distinct value of the column(s) you list. Every column in `SELECT` must either be in `GROUP BY` or inside an aggregate.

Notice the `completed` group: it has 7 rides but `SUM(fare)` ignores the `NULL` fare. Aggregates skip `NULL`s (except `COUNT(*)`).

## 1.2 The real order of execution

You write `SELECT` first, but the database logically processes in a different order:

1. `FROM` and `JOIN`: build the working rows.
2. `WHERE`: drop rows.
3. `GROUP BY`: form groups.
4. `HAVING`: drop groups.
5. `SELECT`: compute output columns (and aliases).
6. `ORDER BY`: sort.
7. `LIMIT`: cut.

Consequences you must know:

- You cannot use a `SELECT` alias in `WHERE` (the alias does not exist yet). Some engines allow it in `GROUP BY` or `ORDER BY`; do not rely on it.
- `WHERE` cannot contain aggregates. Use `HAVING` for conditions on aggregated values.

## 1.3 Joins on a 4-row picture

`INNER JOIN` keeps only matches. `LEFT JOIN` keeps every row of the left table, filling right columns with `NULL` when there is no match.

```sql
SELECT r.rider_id, r.city, x.ride_id, x.fare
FROM riders r
INNER JOIN rides x ON x.rider_id = r.rider_id
ORDER BY r.rider_id, x.ride_id;
```

<!-- output -->
```text
rider_id  city    ride_id  fare
--------  ------  -------  ----
1         Madrid  r1       4.5
1         Madrid  r2       6
1         Madrid  r7       7
2         Madrid  r3       3
2         Madrid  r8       2
3         Lisbon  r4       8
3         Lisbon  r5       NULL
```

```sql
SELECT r.rider_id, r.city, x.ride_id, x.fare
FROM riders r
LEFT JOIN rides x ON x.rider_id = r.rider_id
ORDER BY r.rider_id, x.ride_id;
```

<!-- output -->
```text
rider_id  city    ride_id  fare
--------  ------  -------  ----
1         Madrid  r1       4.5
1         Madrid  r2       6
1         Madrid  r7       7
2         Madrid  r3       3
2         Madrid  r8       2
3         Lisbon  r4       8
3         Lisbon  r5       NULL
4         Porto   NULL     NULL
5         Warsaw  NULL     NULL
```

The inner join has no Porto or Warsaw (no rides). The left join has them with `NULL` ride columns. Ride `r6` (rider 9) appears in neither, because both start from `riders` and rider 9 is not there. A `RIGHT JOIN` (or starting from `rides`) would keep `r6`.

**Rule of thumb: put the table whose rows you need to keep on the left.** If the answer must list every city, `riders` is the left table.

## 1.4 Spend and ride count per city

```sql
SELECT
  r.city,
  COUNT(x.ride_id)        AS ride_count,
  COALESCE(SUM(x.fare), 0) AS total_fare
FROM riders r
LEFT JOIN rides x ON x.rider_id = r.rider_id
GROUP BY r.city
ORDER BY r.city;
```

<!-- output -->
```text
city    ride_count  total_fare
------  ----------  ----------
Lisbon  2           8
Madrid  5           22.5
Porto   0           0
Warsaw  0           0
```

Hand check Lisbon: rider 3 has `r4` (8.0) and `r5` (NULL fare). Two rides, total 8.0. The query returns ride_count 2, total 8.

Madrid shows 5 rides because this query also counts the cancelled ride `r7` (and `r3`, `r8` of rider 2). Whether a cancelled ride is a "ride" is a definition question, and section 2.3 shows how to filter it without losing cities.

Two details every interviewer notices:

- `COUNT(x.ride_id)` and not `COUNT(*)`. After a left join Porto has one joined row, but its `ride_id` is `NULL`, so `COUNT(x.ride_id)` is 0 and `COUNT(*)` would say 1.
- `SUM` of nothing is `NULL`. `COALESCE(SUM(...), 0)` turns it into 0 **if** zero is the honest answer for the product. If "no data" must stay distinct from "zero", leave it `NULL`.

## Level 1 self-check

- Can you list the logical order `FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT`?
- Can you say why `COUNT(col)` and `COUNT(*)` differ after a left join?
- Can you say which table goes on the left when every city must appear?

---

# Level 2: Working practitioner

## 2.1 COUNT(*), COUNT(col), COUNT(DISTINCT col)

```sql
SELECT
  COUNT(*)               AS all_rows,
  COUNT(fare)            AS non_null_fares,
  COUNT(DISTINCT rider_id) AS distinct_riders
FROM rides;
```

<!-- output -->
```text
all_rows  non_null_fares  distinct_riders
--------  --------------  ---------------
8         7               4
```

- `COUNT(*)` counts rows.
- `COUNT(fare)` counts rows where `fare` is not `NULL`.
- `COUNT(DISTINCT rider_id)` counts different non-null values. Use it to ask "how many people", as opposed to "how many rides".

## 2.2 NULL logic is three-valued

Any comparison with `NULL` yields `NULL` (unknown), and `WHERE` keeps only rows where the condition is true.

```sql
SELECT
  (NULL = NULL)        AS null_equals_null,
  (NULL IS NULL)       AS null_is_null,
  (1 = 1 AND NULL)     AS true_and_null,
  (1 = 1 OR NULL)      AS true_or_null;
```

<!-- output -->
```text
null_equals_null  null_is_null  true_and_null  true_or_null
----------------  ------------  -------------  ------------
NULL              1             NULL           1
```

```sql
SELECT ride_id, fare FROM rides WHERE fare <> 5;
```

<!-- output -->
```text
ride_id  fare
-------  ----
r1       4.5
r2       6
r3       3
r4       8
r7       7
r8       2
```

The second query does not return `r5`, because `NULL <> 5` is unknown, not true. If you wanted "fare is not 5 or is missing", write it:

```sql
SELECT ride_id, fare FROM rides WHERE fare <> 5 OR fare IS NULL;
```

<!-- output -->
```text
ride_id  fare
-------  ----
r1       4.5
r2       6
r3       3
r4       8
r5       NULL
r7       7
r8       2
```

Use `IS NULL` / `IS NOT NULL`, never `= NULL`.

## 2.3 The left-join `WHERE` trap

Goal: spend per city counting only completed rides, but still listing every city.

Wrong:

```sql
SELECT r.city, COUNT(x.ride_id) AS ride_count
FROM riders r
LEFT JOIN rides x ON x.rider_id = r.rider_id
WHERE x.status = 'completed'
GROUP BY r.city
ORDER BY r.city;
```

<!-- output -->
```text
city    ride_count
------  ----------
Lisbon  2
Madrid  4
```

Porto and Warsaw disappeared. For them `x.status` is `NULL`, `NULL = 'completed'` is unknown, so `WHERE` drops those rows. The left join was undone by the filter; it behaves like an inner join.

Correct option 1: put the filter in the join condition.

```sql
SELECT r.city, COUNT(x.ride_id) AS ride_count
FROM riders r
LEFT JOIN rides x ON x.rider_id = r.rider_id AND x.status = 'completed'
GROUP BY r.city
ORDER BY r.city;
```

<!-- output -->
```text
city    ride_count
------  ----------
Lisbon  2
Madrid  4
Porto   0
Warsaw  0
```

Correct option 2: filter the right table first in a subquery or CTE.

```sql
WITH done AS (SELECT * FROM rides WHERE status = 'completed')
SELECT r.city, COUNT(d.ride_id) AS ride_count
FROM riders r
LEFT JOIN done d ON d.rider_id = r.rider_id
GROUP BY r.city
ORDER BY r.city;
```

<!-- output -->
```text
city    ride_count
------  ----------
Lisbon  2
Madrid  4
Porto   0
Warsaw  0
```

Both give all four cities. Remember: **a filter on the right table of a left join belongs in `ON` (or in a pre-filtered subquery), not in `WHERE`**, unless you really want inner-join behavior.

## 2.4 HAVING versus WHERE, and conditional aggregation

`WHERE` filters rows before grouping; `HAVING` filters groups after.

```sql
SELECT rider_id, COUNT(*) AS n, SUM(fare) AS total
FROM rides
WHERE status = 'completed'
GROUP BY rider_id
HAVING COUNT(*) >= 2
ORDER BY rider_id;
```

<!-- output -->
```text
rider_id  n  total
--------  -  -----
1         2  10.5
2         2  5
3         2  8
```

Conditional aggregation puts a `CASE` inside an aggregate, so several different counts come from one pass:

```sql
SELECT
  rider_id,
  SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
  SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled,
  SUM(CASE WHEN status = 'completed' THEN fare END)     AS completed_fare
FROM rides
GROUP BY rider_id
ORDER BY rider_id;
```

<!-- output -->
```text
rider_id  completed  cancelled  completed_fare
--------  ---------  ---------  --------------
1         2          1          10.5
2         2          0          5
3         2          0          8
9         1          0          5
```

Note the last column has no `ELSE`, so non-matching rows contribute `NULL`, which `SUM` ignores.

## 2.5 Predict the size of a join

A classic question: "how many rows does this join return?" Duplicate keys and `NULL` keys are what make it tricky. Two throwaway tables:

```sql
CREATE TABLE ja (k INTEGER);
CREATE TABLE jb (k INTEGER);
INSERT INTO ja VALUES (1), (1), (2), (NULL);
INSERT INTO jb VALUES (1), (1), (1), (NULL), (3);

SELECT 'inner' AS join_type, COUNT(*) AS n FROM ja JOIN jb ON ja.k = jb.k
UNION ALL
SELECT 'left',  COUNT(*) FROM ja LEFT JOIN jb ON ja.k = jb.k
UNION ALL
SELECT 'right', COUNT(*) FROM jb LEFT JOIN ja ON ja.k = jb.k
UNION ALL
SELECT 'full',  COUNT(*) FROM ja FULL OUTER JOIN jb ON ja.k = jb.k;
```

<!-- output -->
```text
join_type  n
---------  --
inner      6
left       8
right      8
full       10
```

How to compute these by hand:

- Key `1`: 2 rows in `ja` times 3 rows in `jb` = **6** matching pairs. This multiplication is the fan-out.
- Key `2` (only in `ja`) and key `3` (only in `jb`) have no partner.
- `NULL` never equals `NULL`, so the `NULL` rows match nothing.
- Inner = 6. Left adds the unmatched `ja` rows (key 2 and the NULL) = 6 + 2 = 8. The "right" row above is `jb LEFT JOIN ja`, the unmatched `jb` rows are key 3 and the NULL = 8. Full = 6 + 2 + 2 = 10.

Remember "rows = (matches per key on A) x (matches per key on B), summed over keys, plus unmatched rows for outer sides".

## 2.6 "Last 30 days" per rider, including riders with none

Business question: ride count and fare in the 30 days up to a reporting date, listing every rider.

```sql
SELECT
  r.rider_id,
  COUNT(x.ride_id)          AS rides_30d,
  COALESCE(SUM(x.fare), 0)  AS fare_30d
FROM riders r
LEFT JOIN rides x
  ON  x.rider_id   = r.rider_id
  AND x.started_at >= '2025-03-31'
  AND x.started_at <  '2025-05-01'
GROUP BY r.rider_id
ORDER BY r.rider_id;
```

<!-- output -->
```text
rider_id  rides_30d  fare_30d
--------  ---------  --------
1         0          0
2         1          2
3         0          0
4         0          0
5         0          0
```

Two habits: the date filter lives in `ON` (same trap as before) and the range is **half-open** (`>= start AND < end`). Half-open ranges avoid the classic bug where `BETWEEN '2025-03-31' AND '2025-04-30'` silently excludes everything after midnight on the 30th.

```sql
-- skip
-- Postgres / BigQuery style with an anchor date instead of literals:
-- AND x.started_at >= DATE '2025-04-30' - INTERVAL '30 days'
-- AND x.started_at <  DATE '2025-04-30' + INTERVAL '1 day'
```

## 2.7 Warnings

**Warning: `NOT IN` with a `NULL` returns nothing.**

```sql
SELECT rider_id FROM riders
WHERE rider_id NOT IN (SELECT rider_id FROM rides);
```

<!-- output -->
```text
rider_id
--------
4
5
```

This works here because `rides.rider_id` has no NULLs. Add one and see:

```sql
CREATE TABLE rides_nulls AS SELECT * FROM rides;
INSERT INTO rides_nulls VALUES ('r9', NULL, 1.0, 'completed', '2025-05-01 00:00:00');

SELECT rider_id FROM riders
WHERE rider_id NOT IN (SELECT rider_id FROM rides_nulls);
```

<!-- output -->
```text
rider_id
--------
```

The result is empty. `x NOT IN (1, 2, NULL)` expands to `x <> 1 AND x <> 2 AND x <> NULL`, and the last term is unknown, so no row is ever true. Use `NOT EXISTS` instead (Level 3).

**Warning: integer division.**

```sql
SELECT 3 / 2 AS int_div, 3 / 2.0 AS float_div, CAST(3 AS REAL) / 2 AS cast_div;
```

<!-- output -->
```text
int_div  float_div  cast_div
-------  ---------  --------
1        1.5        1.5
```

In SQLite, Postgres and SQL Server, `3 / 2` is `1`. Cast one side when computing a ratio such as a conversion rate.

**Warning: selecting a column that is not grouped.**

```sql
SELECT r.rider_id, r.city, COUNT(x.ride_id)
FROM riders r LEFT JOIN rides x ON x.rider_id = r.rider_id
GROUP BY r.city;
```

<!-- output -->
```text
rider_id  city    COUNT(x.ride_id)
--------  ------  ----------------
3         Lisbon  2
1         Madrid  5
4         Porto   0
5         Warsaw  0
```

SQLite returns an arbitrary `rider_id` per city without complaint. Postgres refuses. Either way, it is wrong: the output grain is a city, so `rider_id` has no single value. Always check that your `SELECT` columns match the `GROUP BY`.

## Level 2 self-check

- Why does a `WHERE` on the right table undo a left join?
- Can you compute the row count of an inner and left join with duplicate keys by hand?
- Can you explain why `NOT IN` is dangerous with `NULL`?
- Do you know why a half-open date range is safer than `BETWEEN`?

---

# Level 3: Senior / Lead

## 3.1 Fan-out when joining two one-to-many tables

Add a second child table: `payments`, with several payment attempts per ride.

```sql
CREATE TABLE payments (
  payment_id TEXT PRIMARY KEY,
  ride_id    TEXT,
  attempt    INTEGER
);
INSERT INTO payments VALUES
  ('p1', 'r1', 1), ('p2', 'r1', 2), ('p3', 'r2', 1), ('p4', 'r4', 1);

SELECT SUM(fare) AS true_total FROM rides WHERE ride_id IN ('r1', 'r2', 'r4');

SELECT SUM(x.fare) AS inflated_total
FROM rides x
JOIN payments p ON p.ride_id = x.ride_id
WHERE x.ride_id IN ('r1', 'r2', 'r4');
```

<!-- output -->
```text
true_total
----------
18.5

inflated_total
--------------
23
```

Ride `r1` has two payment attempts, so its fare (4.5) is counted twice. True total: 18.5. Inflated: 23.0. Nothing errors; the number is just wrong.

Fix: collapse the many-side to the grain you are summing, then join.

```sql
WITH pay AS (
  SELECT ride_id, COUNT(*) AS attempts FROM payments GROUP BY ride_id
)
SELECT SUM(x.fare) AS fixed_total, SUM(pay.attempts) AS attempts
FROM rides x
JOIN pay ON pay.ride_id = x.ride_id
WHERE x.ride_id IN ('r1', 'r2', 'r4');
```

<!-- output -->
```text
fixed_total  attempts
-----------  --------
18.5         4
```

Habit: before trusting a sum after a join, ask "is each row of the table I am summing still unique?" You can test with `COUNT(*)` versus `COUNT(DISTINCT ride_id)` on the joined result.

## 3.2 Cardinality checks as queries

```sql
SELECT
  COUNT(*)                  AS rows_,
  COUNT(DISTINCT ride_id)   AS distinct_rides
FROM (
  SELECT x.ride_id
  FROM rides x JOIN payments p ON p.ride_id = x.ride_id
);
```

<!-- output -->
```text
rows_  distinct_rides
-----  --------------
4      3
```

If `rows_` is bigger than `distinct_rides`, the join fanned out. Run this kind of check once, mentally or literally, on every join in an interview.

Same idea for primary keys:

```sql
SELECT ride_id, COUNT(*) FROM rides GROUP BY ride_id HAVING COUNT(*) > 1;
```

<!-- output -->
```text
ride_id  COUNT(*)
-------  --------
```

No rows means `ride_id` is unique.

## 3.3 Anti-joins: "riders with no rides"

Three equivalent ways. Know all three, and know which one is safe with `NULL`.

```sql
-- 1. NOT EXISTS (safe with NULLs, usually the best choice)
SELECT r.rider_id FROM riders r
WHERE NOT EXISTS (SELECT 1 FROM rides x WHERE x.rider_id = r.rider_id);
```

<!-- output -->
```text
rider_id
--------
4
5
```

```sql
-- 2. LEFT JOIN ... IS NULL (safe, and reads like a picture of the join)
SELECT r.rider_id
FROM riders r
LEFT JOIN rides x ON x.rider_id = r.rider_id
WHERE x.ride_id IS NULL;
```

<!-- output -->
```text
rider_id
--------
4
5
```

```sql
-- 3. NOT IN (breaks if the subquery returns any NULL)
SELECT rider_id FROM riders
WHERE rider_id NOT IN (SELECT rider_id FROM rides WHERE rider_id IS NOT NULL);
```

<!-- output -->
```text
rider_id
--------
4
5
```

In option 3 the extra `IS NOT NULL` makes it safe. In option 2 test a column that is `NOT NULL` in the right table (the key), not a nullable one.

This is the pattern behind "all neighborhoods that have zero users", "customers who never purchased" and "products never sold".

## 3.4 Latest ride per rider, four ways

A very common question, with a follow-up: "now do it without window functions".

```sql
-- 1. ROW_NUMBER (cleanest, handles ties deterministically if you add a tiebreak)
WITH ranked AS (
  SELECT *,
         ROW_NUMBER() OVER (
           PARTITION BY rider_id
           ORDER BY started_at DESC, ride_id DESC
         ) AS rn
  FROM rides
)
SELECT rider_id, ride_id, started_at FROM ranked WHERE rn = 1 ORDER BY rider_id;
```

<!-- output -->
```text
rider_id  ride_id  started_at
--------  -------  -------------------
1         r7       2025-03-10 11:00:00
2         r8       2025-04-20 11:00:00
3         r5       2025-03-03 18:00:00
9         r6       2025-03-03 20:00:00
```

```sql
-- 2. Correlated subquery: the row whose time equals the rider's max time
SELECT x.rider_id, x.ride_id, x.started_at
FROM rides x
WHERE x.started_at = (
  SELECT MAX(y.started_at) FROM rides y WHERE y.rider_id = x.rider_id
)
ORDER BY x.rider_id;
```

<!-- output -->
```text
rider_id  ride_id  started_at
--------  -------  -------------------
1         r7       2025-03-10 11:00:00
2         r8       2025-04-20 11:00:00
3         r5       2025-03-03 18:00:00
9         r6       2025-03-03 20:00:00
```

```sql
-- 3. Join to a grouped MAX
SELECT x.rider_id, x.ride_id, x.started_at
FROM rides x
JOIN (
  SELECT rider_id, MAX(started_at) AS last_at FROM rides GROUP BY rider_id
) m ON m.rider_id = x.rider_id AND m.last_at = x.started_at
ORDER BY x.rider_id;
```

<!-- output -->
```text
rider_id  ride_id  started_at
--------  -------  -------------------
1         r7       2025-03-10 11:00:00
2         r8       2025-04-20 11:00:00
3         r5       2025-03-03 18:00:00
9         r6       2025-03-03 20:00:00
```

```sql
-- 4. Anti-join: keep a row only if no later row exists for the same rider
SELECT x.rider_id, x.ride_id, x.started_at
FROM rides x
WHERE NOT EXISTS (
  SELECT 1 FROM rides y
  WHERE y.rider_id = x.rider_id AND y.started_at > x.started_at
)
ORDER BY x.rider_id;
```

<!-- output -->
```text
rider_id  ride_id  started_at
--------  -------  -------------------
1         r7       2025-03-10 11:00:00
2         r8       2025-04-20 11:00:00
3         r5       2025-03-03 18:00:00
9         r6       2025-03-03 20:00:00
```

All four agree on this data. They behave differently when two rides share the exact latest timestamp:

```sql
CREATE TABLE tie_rides (ride_id TEXT, rider_id INTEGER, started_at TEXT);
INSERT INTO tie_rides VALUES ('a', 1, '2025-01-01 10:00:00'), ('b', 1, '2025-01-01 10:00:00');

SELECT 'row_number' AS method, COUNT(*) AS rows_returned FROM (
  SELECT ROW_NUMBER() OVER (PARTITION BY rider_id ORDER BY started_at DESC, ride_id DESC) AS rn
  FROM tie_rides) WHERE rn = 1
UNION ALL
SELECT 'subquery_max', COUNT(*) FROM tie_rides x
WHERE x.started_at = (SELECT MAX(y.started_at) FROM tie_rides y WHERE y.rider_id = x.rider_id)
UNION ALL
SELECT 'not_exists', COUNT(*) FROM tie_rides x
WHERE NOT EXISTS (SELECT 1 FROM tie_rides y WHERE y.rider_id = x.rider_id AND y.started_at > x.started_at);
```

<!-- output -->
```text
method        rows_returned
------------  -------------
row_number    1
subquery_max  2
not_exists    2
```

`ROW_NUMBER` with a tiebreaker returns exactly one row per rider. The three methods based on equality or "no later row" return **both** tied rows. If the question says "the" latest ride, decide on a tiebreaker and say so. If your window `ORDER BY` has no tiebreaker, which of the tied rows you get is arbitrary and may change between runs.

## 3.5 Deduplicate with ROW_NUMBER

Suppose an events feed delivered some rows twice with different load times, and you want one row per `ride_id`, keeping the earliest load.

```sql
CREATE TABLE feed (ride_id TEXT, fare REAL, loaded_at TEXT);
INSERT INTO feed VALUES
  ('r1', 4.5, '2025-03-01 09:05:00'),
  ('r1', 4.5, '2025-03-01 09:10:00'),
  ('r2', 6.0, '2025-03-02 10:05:00');

WITH x AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY ride_id ORDER BY loaded_at) AS rn
  FROM feed
)
SELECT ride_id, fare, loaded_at FROM x WHERE rn = 1 ORDER BY ride_id;
```

<!-- output -->
```text
ride_id  fare  loaded_at
-------  ----  -------------------
r1       4.5   2025-03-01 09:05:00
r2       6     2025-03-02 10:05:00
```

The pattern is always: number the rows within the duplicate key, in the order that decides "which one wins", keep `rn = 1`. It is also how you keep the most recent version of a changing record.

## 3.6 CTEs for readability

Break the query into named steps. A reviewer can read each step and check it:

```sql
WITH usable AS (
  SELECT * FROM rides WHERE status = 'completed' AND fare IS NOT NULL
),
per_rider AS (
  SELECT rider_id, COUNT(*) AS n, SUM(fare) AS total FROM usable GROUP BY rider_id
)
SELECT r.city, COALESCE(SUM(p.n), 0) AS rides, COALESCE(SUM(p.total), 0) AS total_fare
FROM riders r
LEFT JOIN per_rider p ON p.rider_id = r.rider_id
GROUP BY r.city
ORDER BY r.city;
```

<!-- output -->
```text
city    rides  total_fare
------  -----  ----------
Lisbon  1      8
Madrid  4      15.5
Porto   0      0
Warsaw  0      0
```

This is the cleaned-then-joined shape: filter in a CTE, left join from the entity you must keep, aggregate once. It also avoids the `WHERE`-after-left-join trap by construction.

## 3.7 Reading a query plan, at a high level

You do not need to be a database expert, but you should be able to say whether a query scans the whole table or uses an index.

```sql
CREATE INDEX idx_rides_rider ON rides(rider_id);
EXPLAIN QUERY PLAN
SELECT * FROM rides WHERE rider_id = 3;
```

<!-- output -->
```text
id  parent  notused  detail
--  ------  -------  -----------------------------------------------------
3   0       0        SEARCH rides USING INDEX idx_rides_rider (rider_id=?)
```

`SEARCH ... USING INDEX` means the engine jumps to matching rows. `SCAN` means it reads every row. In Postgres use `EXPLAIN ANALYZE`; in BigQuery, look at the execution graph. A join on an un-indexed column of a large table, or a function wrapped around a column in `WHERE` (`WHERE DATE(started_at) = ...`), can force full scans.

## 3.8 Dialect notes

- `FULL OUTER JOIN`: SQLite supports it from 3.39. MySQL does not (emulate with a `UNION` of left and right joins).
- Date arithmetic differs: Postgres `date + INTERVAL '30 days'`, BigQuery `DATE_ADD(d, INTERVAL 30 DAY)`, SQLite `date(d, '+30 days')`, MySQL `DATE_ADD(d, INTERVAL 30 DAY)`.
- `DISTINCT ON (col)` exists in Postgres as another way to take one row per group.
- `QUALIFY` in BigQuery/Snowflake filters on window functions without a CTE.
- In an interview, say which dialect you assume.

## Level 3 self-check

- Can you show fan-out on a small example and fix it by aggregating first?
- Can you write an anti-join three ways and say which is unsafe with NULLs?
- Can you do "latest row per group" with and without a window function, and say what changes on ties?
- Can you state the checks you would run on any join (row count, distinct key count)?

---

# Say it out loud (60-90 seconds)

"One row in `rides` is one ride, and one row in `riders` is one rider. I want one output row per city and every city must appear, so I start from `riders` and left join. Filters on rides go in the `ON` clause or a CTE, never in `WHERE`, so cities without rides survive. I use `COUNT(ride_id)` for rides and `COALESCE(SUM(fare), 0)` for spend, and I will tell you that a null fare is not counted. After the query I check that I got every city, and I compare one city by hand: for Lisbon I expect two rides and 8.0."

---

# Practice ladder

Each exercise uses its own table names, so solutions can be run independently.

## Easy 1: rides per rider, including riders with none

<details>
<summary>Solution</summary>

```sql
SELECT r.rider_id, COUNT(x.ride_id) AS n_rides
FROM riders r
LEFT JOIN rides x ON x.rider_id = r.rider_id
GROUP BY r.rider_id
ORDER BY r.rider_id;
```

<!-- output -->
```text
rider_id  n_rides
--------  -------
1         3
2         2
3         2
4         0
5         0
```

Riders 4 and 5 show 0 because `COUNT(x.ride_id)` skips the NULL ids produced by the left join.

</details>

## Easy 2: completed rides above the average fare

<details>
<summary>Solution</summary>

```sql
SELECT ride_id, fare
FROM rides
WHERE status = 'completed'
  AND fare > (SELECT AVG(fare) FROM rides WHERE status = 'completed')
ORDER BY ride_id;
```

<!-- output -->
```text
ride_id  fare
-------  ----
r2       6
r4       8
r6       5
```

`AVG` ignores NULL fares. The scalar subquery is evaluated once.

</details>

## Medium 1: cities where completed spend is at least 8

Include the filter correctly, and list only qualifying cities.

<details>
<summary>Solution</summary>

```sql
SELECT r.city, SUM(x.fare) AS total_fare
FROM riders r
JOIN rides x ON x.rider_id = r.rider_id AND x.status = 'completed'
GROUP BY r.city
HAVING SUM(x.fare) >= 8
ORDER BY r.city;
```

<!-- output -->
```text
city    total_fare
------  ----------
Lisbon  8
Madrid  15.5
```

An inner join is fine here because cities with no rides can never reach 8. Madrid has 13.5 and Lisbon 8.0; both qualify. `HAVING` filters groups after summing.

</details>

## Medium 2: predict a join size, then verify

Table `m1(k)` has values 1,1,2; table `m2(k)` has values 1,2,2,NULL. How many rows for inner and left join? Verify.

<details>
<summary>Solution</summary>

By hand: key 1 gives 2x1 = 2 pairs; key 2 gives 1x2 = 2 pairs. Inner = 4. Left join adds unmatched `m1` rows: none, so 4.

```sql
CREATE TABLE m1 (k INTEGER);
CREATE TABLE m2 (k INTEGER);
INSERT INTO m1 VALUES (1), (1), (2);
INSERT INTO m2 VALUES (1), (2), (2), (NULL);
SELECT
  (SELECT COUNT(*) FROM m1 JOIN m2 ON m1.k = m2.k)      AS inner_rows,
  (SELECT COUNT(*) FROM m1 LEFT JOIN m2 ON m1.k = m2.k) AS left_rows;
```

<!-- output -->
```text
inner_rows  left_rows
----------  ---------
4           4
```

</details>

## Senior 1: the latest completed ride per rider with a deterministic tiebreak

Return `rider_id, ride_id` only for riders who have at least one completed ride.

<details>
<summary>Solution</summary>

```sql
WITH ranked AS (
  SELECT rider_id, ride_id,
         ROW_NUMBER() OVER (
           PARTITION BY rider_id
           ORDER BY started_at DESC, ride_id DESC
         ) AS rn
  FROM rides
  WHERE status = 'completed'
)
SELECT rider_id, ride_id FROM ranked WHERE rn = 1 ORDER BY rider_id;
```

<!-- output -->
```text
rider_id  ride_id
--------  -------
1         r2
2         r8
3         r5
9         r6
```

Filtering to `completed` before ranking matters: rider 1's most recent ride overall is the cancelled `r7`, but their latest completed ride is `r2`. The filter must come first.

</details>

## Senior 2: find and fix an inflated total

A teammate wrote: `SELECT r.city, SUM(x.fare) FROM riders r JOIN rides x ... JOIN payments p ON p.ride_id = x.ride_id GROUP BY r.city`. Explain why it is wrong and rewrite it.

<details>
<summary>Solution</summary>

Joining `payments` (several rows per ride) repeats each ride's fare once per payment attempt. Aggregate payments to ride grain first:

```sql
WITH pay AS (SELECT ride_id, COUNT(*) AS attempts FROM payments GROUP BY ride_id)
SELECT r.city, SUM(x.fare) AS total_fare, SUM(pay.attempts) AS attempts
FROM riders r
JOIN rides x ON x.rider_id = r.rider_id
LEFT JOIN pay ON pay.ride_id = x.ride_id
GROUP BY r.city
ORDER BY r.city;
```

<!-- output -->
```text
city    total_fare  attempts
------  ----------  --------
Lisbon  8           1
Madrid  22.5        3
```

Check: `SUM(total_fare)` across cities must equal `SELECT SUM(fare) FROM rides` restricted to riders that exist.

</details>

## Explain it to an interviewer

"A left join plus a `WHERE` on the right table removed cities from my result. Explain what happened and show two fixes." Use the words NULL, unknown and ON clause.

---

# Cheat sheet

- Logical order: FROM/JOIN, WHERE, GROUP BY, HAVING, SELECT, ORDER BY, LIMIT.
- Keep the grain you need on the **left**; filter the right table in `ON` or a CTE.
- `COUNT(*)` rows, `COUNT(col)` non-null, `COUNT(DISTINCT col)` distinct.
- Aggregates skip `NULL`; `SUM` of nothing is `NULL`; `COALESCE` when zero is correct.
- Comparisons with `NULL` are unknown. Use `IS NULL`. Avoid `NOT IN` against nullable columns; use `NOT EXISTS`.
- Join size = product of matches per key, plus unmatched rows on outer sides; `NULL` keys do not match.
- Fan-out: aggregate the many-side before joining, then verify `COUNT(*)` vs `COUNT(DISTINCT key)`.
- Latest per group: `ROW_NUMBER` with a tiebreaker; alternatives are a correlated `MAX`, a join to grouped `MAX`, or `NOT EXISTS`.
- Date ranges: half-open (`>= start AND < end`).
- State your dialect.
