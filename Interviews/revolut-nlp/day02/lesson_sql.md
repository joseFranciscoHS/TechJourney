# Lesson: SQL window functions, rolling metrics, calendars, streaks and sessions

This lesson is self-contained. Every table is created inside the lesson, and every output shown was produced by running the query in SQLite 3.45. Window functions need SQLite 3.25 or newer (and every mainstream warehouse has them). The ideas are the same in Postgres, BigQuery, Snowflake and MySQL 8; blocks marked as skipped show the syntax that differs.

**Who it is for:** you, preparing for a data-science SQL interview. It starts from "what is a window function" and ends with the checks a senior person runs before trusting a rolling metric.

**Example world:** a ride-hailing service. A `trips` row is one trip that a driver gave to a rider. A `refunds` row is money given back for a trip.

## Why this gets asked

Window functions are the standard way to ask "compare each row with its neighbours or its group": running totals, rankings, change since the previous row, rolling averages, streaks. Interviewers like them because the mistakes are subtle and the answer looks plausible when it is wrong. A strong answer:

1. Says the grain of the input and of the output first.
2. Picks `PARTITION BY`, `ORDER BY` and the frame on purpose, and explains each in a sentence.
3. Notices when "7 rows" is not "7 days", and knows two fixes (a `RANGE` frame, or a calendar table).
4. Defines the metric ("active", "spend", "day") before writing SQL, including refunds and the time zone.
5. Checks one output row by hand.

## Glossary

- **Grain:** what one row represents. One row per trip, or one row per driver per day.
- **Aggregate:** a function that turns many rows into one value (`SUM`, `COUNT`, `AVG`).
- **`GROUP BY`:** collapses rows into one row per group.
- **Window function:** a function that computes over a set of related rows but keeps every input row. Written `function(...) OVER (...)`.
- **Partition:** the group of rows a window function looks at (`PARTITION BY driver_id`). Without it, the whole table is one partition.
- **Frame:** inside the partition and the ordering, the rows the function uses for the current row, such as "this row and the 6 before it".
- **Peers:** rows that tie on the `ORDER BY` value. They matter for the default frame.
- **CTE:** a named temporary result written `WITH name AS (...)`.
- **Calendar table:** a table with one row per day, used to expose days that have no data.
- **Island:** a run of consecutive values (days) with no gap. A **gap** is the break between two islands.
- **Session:** a burst of activity separated from the next burst by an idle gap longer than a threshold.
- **Gross vs net:** gross is before refunds, net is after.

## The data used in this lesson

Level 1 uses a five-row table. Levels 2 and 3 use `trips` (20 rows) and `refunds` (4 rows).

```sql
CREATE TABLE demo (
  trip_id   INTEGER PRIMARY KEY,
  driver_id TEXT,
  fare      REAL
);

INSERT INTO demo VALUES
  (1, 'A', 10),
  (2, 'A', 20),
  (3, 'A', 20),
  (4, 'B', 5),
  (5, 'B', 15);

SELECT * FROM demo;
```

<!-- output -->
```text
trip_id  driver_id  fare
-------  ---------  ----
1        A          10
2        A          20
3        A          20
4        B          5
5        B          15
```

Now the realistic tables. Timestamps are text in `YYYY-MM-DD HH:MM:SS` format, and we assume they are in UTC (we come back to that in Level 3).

```sql
CREATE TABLE trips (
  trip_id      INTEGER PRIMARY KEY,
  driver_id    INTEGER,
  rider_id     INTEGER,
  fare         REAL,
  requested_at TEXT
);

INSERT INTO trips VALUES
  (1,  1, 101, 12.0, '2025-03-01 08:00:00'),
  (2,  1, 102,  8.0, '2025-03-01 08:20:00'),
  (3,  1, 101, 15.0, '2025-03-02 09:00:00'),
  (4,  1, 103,  9.0, '2025-03-03 18:00:00'),
  (5,  1, 104, 20.0, '2025-03-10 07:30:00'),
  (6,  1, 101, 11.0, '2025-03-11 07:45:00'),
  (7,  1, 105,  7.0, '2025-03-11 12:00:00'),
  (8,  2, 102, 10.0, '2025-03-01 10:00:00'),
  (9,  2, 106, 14.0, '2025-03-03 10:30:00'),
  (10, 2, 102,  6.0, '2025-03-03 11:00:00'),
  (11, 2, 103, NULL, '2025-03-04 22:00:00'),
  (12, 2, 104, 18.0, '2025-03-05 23:40:00'),
  (13, 2, 101,  9.0, '2025-03-06 08:00:00'),
  (14, 3, 105, 25.0, '2025-03-02 06:00:00'),
  (15, 3, 105, 13.0, '2025-03-02 06:50:00'),
  (16, 3, 106, 13.0, '2025-03-02 07:30:00'),
  (17, 3, 102, 30.0, '2025-03-08 12:00:00'),
  (18, 3, 103, 22.0, '2025-03-09 12:00:00'),
  (19, 3, 101, 13.0, '2025-03-09 14:00:00'),
  (20, 3, 104, 16.0, '2025-03-10 19:00:00');

CREATE TABLE refunds (
  refund_id   INTEGER PRIMARY KEY,
  trip_id     INTEGER,
  amount      REAL,
  refunded_at TEXT
);

INSERT INTO refunds VALUES
  (1,  3, 15.0, '2025-03-02 10:00:00'),
  (2,  6,  4.0, '2025-03-12 09:00:00'),
  (3,  6,  2.0, '2025-03-13 09:00:00'),
  (4, 17, 30.0, '2025-03-08 13:00:00');

SELECT COUNT(*) AS n_trips, COUNT(fare) AS n_with_fare, SUM(fare) AS gross FROM trips;
```

<!-- output -->
```text
n_trips  n_with_fare  gross
-------  -----------  -----
20       19           271
```

Planted on purpose:

- Trip 11 has a `NULL` fare (a cancelled trip).
- Driver 1 has two trips on 1 March and two on 11 March; and a 6-day silence from 4 to 9 March.
- Driver 3 has three trips on 2 March with a tie: trips 15, 16 and 19 all have fare 13.
- Trip 12 is requested at 23:40 UTC, which is 00:40 the next day in Madrid.
- Trip 6 has two partial refunds on different days; trip 3 is fully refunded the same day.

Grain: `trips` is one row per trip, `refunds` is one row per refund (a trip can have zero, one or several).

---

# Level 1: Foundations

Goal: tell `GROUP BY` from a window function, write `OVER ()`, `OVER (ORDER BY ...)`, and understand the three ranking functions on a tie.

## 1.1 `GROUP BY` collapses rows; a window function keeps them

`GROUP BY` returns one row per group:

```sql
SELECT driver_id, SUM(fare) AS total_fare, COUNT(*) AS n_trips
FROM demo
GROUP BY driver_id
ORDER BY driver_id;
```

<!-- output -->
```text
driver_id  total_fare  n_trips
---------  ----------  -------
A          50          3
B          20          2
```

Five input rows, two output rows. The individual trips are gone. If you also want each trip next to its driver's total (for example to compute each trip's share), a window function does it:

```sql
SELECT trip_id, driver_id, fare,
       SUM(fare) OVER (PARTITION BY driver_id) AS driver_total,
       ROUND(fare / SUM(fare) OVER (PARTITION BY driver_id), 2) AS share_of_driver
FROM demo
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  driver_id  fare  driver_total  share_of_driver
-------  ---------  ----  ------------  ---------------
1        A          10    50            0.2
2        A          20    50            0.4
3        A          20    50            0.4
4        B          5     20            0.25
5        B          15    20            0.75
```

Still five rows. `SUM(fare) OVER (PARTITION BY driver_id)` says: for each row, sum the fares of all rows with the same `driver_id`, and write the answer on this row. Driver A's total is 50 on all three of A's rows, and the first trip is 10 / 50 = 0.2 of it.

## 1.2 `OVER ()` and `OVER (ORDER BY ...)`

An empty `OVER ()` means one partition holding the whole table:

```sql
SELECT trip_id, fare,
       SUM(fare) OVER () AS grand_total,
       COUNT(*) OVER () AS n_rows
FROM demo
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  fare  grand_total  n_rows
-------  ----  -----------  ------
1        10    70           5
2        20    70           5
3        20    70           5
4        5     70           5
5        15    70           5
```

Adding `ORDER BY` inside `OVER` lines the rows up and switches an aggregate from "the whole partition" to "from the start up to here". That is how a **running total** is written:

```sql
SELECT trip_id, fare,
       SUM(fare) OVER (ORDER BY trip_id) AS running_total
FROM demo
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  fare  running_total
-------  ----  -------------
1        10    10
2        20    30
3        20    50
4        5     55
5        15    70
```

Hand check: 10, then 10 + 20 = 30, then 50, then 55, then 70. The last running total equals the grand total (70), which is a good test for any running sum.

Careful with two different `ORDER BY`s. The one inside `OVER (...)` defines the order the window uses. The one at the end of the query only sorts the output. They are independent.

Both together, a running total per driver:

```sql
SELECT trip_id, driver_id, fare,
       SUM(fare) OVER (PARTITION BY driver_id ORDER BY trip_id) AS driver_running
FROM demo
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  driver_id  fare  driver_running
-------  ---------  ----  --------------
1        A          10    10
2        A          20    30
3        A          20    50
4        B          5     5
5        B          15    20
```

The total restarts at trip 4 because driver B is a new partition.

## 1.3 `ROW_NUMBER`, `RANK`, `DENSE_RANK` on a tie

Ranking functions number the rows of a partition in the window's order. They differ only in what they do with ties. In `demo`, driver A has two trips with fare 20.

```sql
SELECT trip_id, driver_id, fare,
       ROW_NUMBER() OVER (PARTITION BY driver_id ORDER BY fare DESC, trip_id) AS row_number,
       RANK()       OVER (PARTITION BY driver_id ORDER BY fare DESC) AS rnk,
       DENSE_RANK() OVER (PARTITION BY driver_id ORDER BY fare DESC) AS dense_rnk
FROM demo
ORDER BY driver_id, fare DESC, trip_id;
```

<!-- output -->
```text
trip_id  driver_id  fare  row_number  rnk  dense_rnk
-------  ---------  ----  ----------  ---  ---------
2        A          20    1           1    1
3        A          20    2           1    1
1        A          10    3           3    2
5        B          15    1           1    1
4        B          5     2           2    2
```

Read driver A's three rows (fares 20, 20, 10):

- `ROW_NUMBER` gives 1, 2, 3. It never ties; to make the choice between the two 20s deterministic we added `trip_id` as a tie-break.
- `RANK` gives 1, 1, 3. The tie shares rank 1, and the next rank skips to 3 (as in a race: two golds, then a bronze).
- `DENSE_RANK` gives 1, 1, 2. The tie shares rank 1 and the next rank is 2 (no gaps).

When to use which: `ROW_NUMBER` for "exactly one row per group" (deduplicate, pick the latest); `RANK` when skipping is natural; `DENSE_RANK` for "top 3 distinct values".

## 1.4 Running total per driver by trip, on the real table

Same idea on the realistic table, using only trips that have a fare:

```sql
SELECT trip_id, driver_id, fare,
       SUM(fare) OVER (PARTITION BY driver_id ORDER BY requested_at) AS running_fare
FROM trips
WHERE fare IS NOT NULL AND driver_id = 1
ORDER BY requested_at;
```

<!-- output -->
```text
trip_id  driver_id  fare  running_fare
-------  ---------  ----  ------------
1        1          12    12
2        1          8     20
3        1          15    35
4        1          9     44
5        1          20    64
6        1          11    75
7        1          7     82
```

Driver 1 earns 12, 8, 15, 9, 20, 11, 7. The running sum goes 12, 20, 35, 44, 64, 75, 82. We filtered in `WHERE`, which runs before windows, so the window never sees the other rows.

## Level 1 self-check

- Can you say, in one sentence, what `GROUP BY` does to the number of rows and what a window function does?
- Can you say what `OVER ()` means, and what adding `ORDER BY` inside it changes?
- Given fares 20, 20, 10, can you say the three outputs of `ROW_NUMBER`, `RANK` and `DENSE_RANK`?
- Do you know that the `ORDER BY` inside `OVER` and the one at the end of the query are different things?

---

# Level 2: Working practitioner

Goal: per-group windows, previous-row comparisons, frames (`ROWS` vs `RANGE`), the default frame, moving averages, top-N per group, and the traps that give wrong but plausible numbers.

## 2.1 A daily table per driver

Most rolling metrics start from a **daily table**: one row per driver per day. We build it as a view so we can reuse it. We only count trips that have a fare (cancelled trips have `NULL`).

```sql
CREATE VIEW daily AS
SELECT driver_id,
       date(requested_at) AS d,
       SUM(fare)          AS revenue,
       COUNT(*)           AS n_trips
FROM trips
WHERE fare IS NOT NULL
GROUP BY driver_id, date(requested_at);

SELECT * FROM daily ORDER BY driver_id, d;
```

<!-- output -->
```text
driver_id  d           revenue  n_trips
---------  ----------  -------  -------
1          2025-03-01  20       2
1          2025-03-02  15       1
1          2025-03-03  9        1
1          2025-03-10  20       1
1          2025-03-11  18       2
2          2025-03-01  10       1
2          2025-03-03  20       2
2          2025-03-05  18       1
2          2025-03-06  9        1
3          2025-03-02  51       3
3          2025-03-08  30       1
3          2025-03-09  35       2
3          2025-03-10  16       1
```

The grain is one row per (driver, day that had a paid trip). Days with no paid trip do not exist in this table. That fact causes most of the bugs below.

## 2.2 `PARTITION BY`, `LAG` and `LEAD`

`LAG(x)` gives the value of `x` from the previous row in the window's order, and `LEAD(x)` from the next one. The first row has no previous row, so `LAG` returns `NULL` there (you can pass a default as the third argument).

Day-over-day change in revenue per driver:

```sql
SELECT driver_id, d, revenue,
       LAG(revenue) OVER (PARTITION BY driver_id ORDER BY d) AS prev_revenue,
       revenue - LAG(revenue) OVER (PARTITION BY driver_id ORDER BY d) AS change
FROM daily
ORDER BY driver_id, d;
```

<!-- output -->
```text
driver_id  d           revenue  prev_revenue  change
---------  ----------  -------  ------------  ------
1          2025-03-01  20       NULL          NULL
1          2025-03-02  15       20            -5
1          2025-03-03  9        15            -6
1          2025-03-10  20       9             11
1          2025-03-11  18       20            -2
2          2025-03-01  10       NULL          NULL
2          2025-03-03  20       10            10
2          2025-03-05  18       20            -2
2          2025-03-06  9        18            -9
3          2025-03-02  51       NULL          NULL
3          2025-03-08  30       51            -21
3          2025-03-09  35       30            5
3          2025-03-10  16       35            -19
```

Notice that "previous" means the previous *existing* row, not the previous calendar day. For driver 1, the row for 2025-03-10 compares with 2025-03-03: a 7-day jump, labelled "day-over-day". Keep that in mind; Level 3 fixes it with a calendar.

`PARTITION BY driver_id` is why each driver's first row shows `NULL`: the previous row of driver 2's first day is not driver 1's last day.

Time since the previous trip, in minutes, per driver. We convert to seconds since 1970 with `strftime('%s', ...)` (SQLite), which gives integer arithmetic:

```sql
SELECT trip_id, driver_id, requested_at,
       (CAST(strftime('%s', requested_at) AS INTEGER)
        - CAST(strftime('%s', LAG(requested_at) OVER (PARTITION BY driver_id ORDER BY requested_at)) AS INTEGER)) / 60
         AS minutes_since_prev
FROM trips
WHERE driver_id IN (1, 3)
ORDER BY driver_id, requested_at;
```

<!-- output -->
```text
trip_id  driver_id  requested_at         minutes_since_prev
-------  ---------  -------------------  ------------------
1        1          2025-03-01 08:00:00  NULL
2        1          2025-03-01 08:20:00  20
3        1          2025-03-02 09:00:00  1480
4        1          2025-03-03 18:00:00  1980
5        1          2025-03-10 07:30:00  9450
6        1          2025-03-11 07:45:00  1455
7        1          2025-03-11 12:00:00  255
14       3          2025-03-02 06:00:00  NULL
15       3          2025-03-02 06:50:00  50
16       3          2025-03-02 07:30:00  40
17       3          2025-03-08 12:00:00  8910
18       3          2025-03-09 12:00:00  1440
19       3          2025-03-09 14:00:00  120
20       3          2025-03-10 19:00:00  1740
```

Driver 3's second trip came 50 minutes after the first, and the third 40 minutes after the second. The first trip of each driver is `NULL`.

```sql
-- skip
-- Postgres: subtract timestamps to get an interval, or extract epoch
SELECT trip_id, driver_id, requested_at,
       EXTRACT(EPOCH FROM requested_at - LAG(requested_at) OVER (PARTITION BY driver_id ORDER BY requested_at)) / 60
         AS minutes_since_prev
FROM trips;

-- BigQuery
SELECT trip_id, driver_id, requested_at,
       TIMESTAMP_DIFF(requested_at, LAG(requested_at) OVER (PARTITION BY driver_id ORDER BY requested_at), MINUTE)
         AS minutes_since_prev
FROM trips;
```

## 2.3 Frames: which rows does the window use?

Inside `OVER (...)` the frame says which rows around the current one are included:

```
ROWS BETWEEN 2 PRECEDING AND CURRENT ROW      -- this row and the 2 rows before it (3 rows)
ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING      -- the row before, this row, the row after
ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW   -- from the start of the partition to here
```

A **moving average** of the last 3 daily revenue values for each driver:

```sql
SELECT driver_id, d, revenue,
       ROUND(AVG(revenue) OVER (
         PARTITION BY driver_id ORDER BY d
         ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS avg_last_3_rows
FROM daily
WHERE driver_id = 1
ORDER BY d;
```

<!-- output -->
```text
driver_id  d           revenue  avg_last_3_rows
---------  ----------  -------  ---------------
1          2025-03-01  20       20
1          2025-03-02  15       17.5
1          2025-03-03  9        14.67
1          2025-03-10  20       14.67
1          2025-03-11  18       15.67
```

Hand check, driver 1: revenue is 20, 15, 9, 20, 18. Row 3: (20 + 15 + 9) / 3 = 14.67. Row 4: (15 + 9 + 20) / 3 = 14.67. Row 5: (9 + 20 + 18) / 3 = 15.67. The first two rows average over what exists (1 and 2 rows), since the window starts at the partition edge. Say that aloud: the early values are averages of fewer points.

## 2.4 `ROWS` versus `RANGE`

`ROWS` counts **rows**. `RANGE` works on the **value** of the `ORDER BY` column: "all rows whose order value is within X of this row's value". With a numeric or date order value, `RANGE BETWEEN 6 PRECEDING AND CURRENT ROW` means "order values from current - 6 to current", which is 7 days when the order value is a day number.

SQLite supports `RANGE` with offsets when you order by one numeric expression. We use `julianday(d)`, the day number:

```sql
SELECT driver_id, d, revenue,
       SUM(revenue) OVER (PARTITION BY driver_id ORDER BY d
                          ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rows_7,
       SUM(revenue) OVER (PARTITION BY driver_id ORDER BY julianday(d)
                          RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS range_7_days
FROM daily
WHERE driver_id = 1
ORDER BY d;
```

<!-- output -->
```text
driver_id  d           revenue  rows_7  range_7_days
---------  ----------  -------  ------  ------------
1          2025-03-01  20       20      20
1          2025-03-02  15       35      35
1          2025-03-03  9        44      44
1          2025-03-10  20       64      20
1          2025-03-11  18       82      38
```

Look at the last two rows (2025-03-10 and 2025-03-11). `rows_7` adds up every existing row back to the start (64 and 82). `range_7_days` adds only rows within the previous 7 days, 20 and 38. The rows version is silently wrong whenever days are missing. The `RANGE` version fixes it without a calendar table, but only in engines that allow offsets in `RANGE`.

```sql
-- skip
-- Postgres: RANGE with an interval over a date column
SELECT driver_id, d, revenue,
       SUM(revenue) OVER (PARTITION BY driver_id ORDER BY d
                          RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW) AS range_7_days
FROM daily;

-- BigQuery: RANGE needs a numeric ORDER BY, so use the day number
SELECT driver_id, d, revenue,
       SUM(revenue) OVER (PARTITION BY driver_id ORDER BY UNIX_DATE(d)
                          RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS range_7_days
FROM daily;
```

Postgres supports interval offsets in `RANGE` from version 11. In BigQuery the `ORDER BY` for a `RANGE` frame must be a single numeric expression, which is why `UNIX_DATE` is used. If you are unsure which your interviewer's engine accepts, say so and fall back to the calendar table in Level 3.

## 2.5 The default frame, and why peers share a running total

When you write `ORDER BY` inside `OVER` and **no frame**, the default is

`RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`

(not `ROWS`). With `RANGE`, rows that tie on the `ORDER BY` value are **peers**, and the frame includes all of them. So peers show the same running total.

```sql
SELECT trip_id, fare,
       SUM(fare) OVER (ORDER BY fare) AS default_frame,
       SUM(fare) OVER (ORDER BY fare ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rows_frame
FROM demo
ORDER BY fare, trip_id;
```

<!-- output -->
```text
trip_id  fare  default_frame  rows_frame
-------  ----  -------------  ----------
4        5     5              5
1        10    15             15
5        15    30             30
2        20    70             50
3        20    70             70
```

Fares sorted: 5, 10, 15, 20, 20. The two 20s are peers. With the default frame, both show 70 (they both include both 20s). With `ROWS`, one of the 20s shows 50 and the other 70 (which one gets which is arbitrary unless you add a tie-break). Most people expect the second behaviour for a "running total". If rows can tie on the order column, either order by something unique or state the frame explicitly.

A famous consequence: `LAST_VALUE` with the default frame returns the *current* row's peer group, not the last row of the partition:

```sql
SELECT trip_id, fare,
       LAST_VALUE(fare) OVER (ORDER BY trip_id) AS last_default,
       LAST_VALUE(fare) OVER (ORDER BY trip_id
                              ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS last_whole
FROM demo
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  fare  last_default  last_whole
-------  ----  ------------  ----------
1        10    10            15
2        20    20            15
3        20    20            15
4        5     5             15
5        15    15            15
```

`last_default` just echoes each row's own fare, because the frame ends at the current row. `last_whole` returns 15 everywhere. If you want a value from the end of the partition, widen the frame.

## 2.6 Top-N per group using a CTE

"The two biggest trips per driver." A window function cannot appear in `WHERE`, because `WHERE` runs before windows are computed. Run it from Python to see the real error message:

```python
# raises
import sqlite3
c = sqlite3.connect(":memory:")
c.execute("CREATE TABLE t (g TEXT, x INTEGER)")
c.execute("INSERT INTO t VALUES ('a', 1), ('a', 2)")
c.execute("SELECT g, x FROM t WHERE ROW_NUMBER() OVER (PARTITION BY g ORDER BY x) <= 1")
```

<!-- output -->
```text
OperationalError: misuse of window function ROW_NUMBER()
```

The fix is to compute the rank in a CTE (or subquery) and filter in the outer query. Here we use `DENSE_RANK` so that ties on fare are all kept; `driver_id` and fare ties are common.

```sql
WITH ranked AS (
  SELECT trip_id, driver_id, fare,
         DENSE_RANK() OVER (PARTITION BY driver_id ORDER BY fare DESC) AS rnk
  FROM trips
  WHERE fare IS NOT NULL
)
SELECT driver_id, trip_id, fare, rnk
FROM ranked
WHERE rnk <= 2
ORDER BY driver_id, rnk, trip_id;
```

<!-- output -->
```text
driver_id  trip_id  fare  rnk
---------  -------  ----  ---
1          5        20    1
1          3        15    2
2          12       18    1
2          9        14    2
3          17       30    1
3          14       25    2
```

Driver 3 shows 30 and 25. Now the *smallest* two fares for driver 3, where three trips tie at 13:

```sql
WITH ranked AS (
  SELECT trip_id, driver_id, fare,
         DENSE_RANK() OVER (PARTITION BY driver_id ORDER BY fare ASC) AS dense_rnk,
         ROW_NUMBER() OVER (PARTITION BY driver_id ORDER BY fare ASC, trip_id) AS rn
  FROM trips
  WHERE fare IS NOT NULL AND driver_id = 3
)
SELECT trip_id, fare, dense_rnk, rn
FROM ranked
WHERE dense_rnk <= 2 OR rn <= 2
ORDER BY rn;
```

<!-- output -->
```text
trip_id  fare  dense_rnk  rn
-------  ----  ---------  --
15       13    1          1
16       13    1          2
19       13    1          3
20       16    2          4
```

Three trips at 13 are rank 1 under `DENSE_RANK`, and the 16 is rank 2: "the two cheapest distinct fares" returns four rows. `ROW_NUMBER <= 2` would return exactly two rows, cutting one of the tied 13s arbitrarily (here by trip id). Ask the interviewer whether ties should be kept, and say which function you chose and why.

## 2.7 Warnings

### Warning 1: 7 rows is not 7 days

The code below reads like "rolling 7-day revenue". It is not, because the daily table has no rows for days without trips.

```sql
SELECT d, revenue,
       SUM(revenue) OVER (ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS wrong_rolling_7d
FROM daily
WHERE driver_id = 1
ORDER BY d;
```

<!-- output -->
```text
d           revenue  wrong_rolling_7d
----------  -------  ----------------
2025-03-01  20       20
2025-03-02  15       35
2025-03-03  9        44
2025-03-10  20       64
2025-03-11  18       82
```

On 2025-03-10 it shows 64: that is every trip since 1 March, nine days earlier. The correct rolling 7-day revenue on that date, which covers 4 to 10 March, is 20. The query passed, ran, and returned a plausible number. Fixes: a `RANGE` frame (2.4), or a calendar table (3.1).

### Warning 2: `COUNT(DISTINCT)` is not allowed in a window

"How many distinct riders has each driver served up to this day?" is natural to write, and most engines reject it.

```python
# raises
import sqlite3
c = sqlite3.connect(":memory:")
c.execute("CREATE TABLE t (g TEXT, x INTEGER, d INTEGER)")
c.execute("SELECT g, COUNT(DISTINCT x) OVER (PARTITION BY g ORDER BY d) FROM t")
```

<!-- output -->
```text
OperationalError: DISTINCT is not supported for window functions
```

SQLite refuses. Postgres refuses too ("DISTINCT is not implemented for window functions"), and several other engines do as well. Treat it as unsupported everywhere unless you have checked. The workarounds are a range join over deduplicated user-days (3.2), or a "first time seen" flag: mark the first row of each (driver, rider) pair with `ROW_NUMBER()` and take a running `SUM` of that flag. Here is the second one, for a cumulative distinct count that never shrinks:

```sql
WITH first_seen AS (
  SELECT trip_id, driver_id, rider_id, requested_at,
         ROW_NUMBER() OVER (PARTITION BY driver_id, rider_id ORDER BY requested_at, trip_id) AS nth_for_pair
  FROM trips
)
SELECT trip_id, driver_id, rider_id,
       SUM(CASE WHEN nth_for_pair = 1 THEN 1 ELSE 0 END)
         OVER (PARTITION BY driver_id ORDER BY requested_at, trip_id) AS distinct_riders_so_far
FROM first_seen
WHERE driver_id = 1
ORDER BY requested_at, trip_id;
```

<!-- output -->
```text
trip_id  driver_id  rider_id  distinct_riders_so_far
-------  ---------  --------  ----------------------
1        1          101       1
2        1          102       2
3        1          101       2
4        1          103       3
5        1          104       4
6        1          101       4
7        1          105       5
```

Driver 1's riders are 101, 102, 101, 103, 104, 101, 105. The distinct count goes 1, 2, 2, 3, 4, 4, 5: it only increases when a rider appears for the first time. This is a cumulative count, not a rolling one; for a rolling one see 3.2.

### Warning 3: NULLs in `ORDER BY` sort differently by engine

Trip 11 has a `NULL` fare. "Rank trips by fare, highest first":

```sql
SELECT trip_id, fare,
       RANK() OVER (ORDER BY fare DESC) AS rnk
FROM trips
WHERE driver_id = 2
ORDER BY rnk, trip_id;
```

<!-- output -->
```text
trip_id  fare  rnk
-------  ----  ---
12       18    1
9        14    2
8        10    3
13       9     4
10       6     5
11       NULL  6
```

In the output, SQLite treats `NULL` as smaller than every number, so it is last in descending order, with the lowest rank. Postgres treats `NULL` as larger than every number, so the same query ranks the `NULL` trip first. The same SQL gives different winners in different engines. Fix: filter the `NULL`s out, or be explicit in every engine that supports it. The output in SQLite is identical to before; the point is that now it is identical in Postgres too:

```sql
SELECT trip_id, fare,
       RANK() OVER (ORDER BY fare DESC NULLS LAST) AS rnk
FROM trips
WHERE driver_id = 2
ORDER BY rnk, trip_id;
```

<!-- output -->
```text
trip_id  fare  rnk
-------  ----  ---
12       18    1
9        14    2
8        10    3
13       9     4
10       6     5
11       NULL  6
```

`NULLS LAST` and `NULLS FIRST` work in SQLite 3.30+, Postgres, Oracle and Snowflake. As far as I know MySQL does not support the syntax, where you would add `ORDER BY fare IS NULL, fare DESC` inside the window instead.

### Warning 4: `LAG` across a gap is not "yesterday"

Shown in 2.2: for driver 1, the previous row of 2025-03-10 is 2025-03-03. If the question says "day-over-day", filter or join so that the previous row is exactly one day before, or build a calendar (3.1). Check it by selecting both dates side by side.

```sql
SELECT driver_id, d,
       LAG(d) OVER (PARTITION BY driver_id ORDER BY d) AS prev_d,
       CAST(julianday(d) - julianday(LAG(d) OVER (PARTITION BY driver_id ORDER BY d)) AS INTEGER) AS days_back
FROM daily
WHERE driver_id = 1
ORDER BY d;
```

<!-- output -->
```text
driver_id  d           prev_d      days_back
---------  ----------  ----------  ---------
1          2025-03-01  NULL        NULL
1          2025-03-02  2025-03-01  1
1          2025-03-03  2025-03-02  1
1          2025-03-10  2025-03-03  7
1          2025-03-11  2025-03-10  1
```

`days_back` of 7 on 10 March exposes the gap.

## Level 2 self-check

- Can you explain what `PARTITION BY` changes in `LAG`?
- Can you say what `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` includes, and when that is not 7 days?
- Can you say what the default frame is when `ORDER BY` is present, and what happens to tied rows?
- Do you know why top-N per group needs a CTE, and when to pick `DENSE_RANK` over `ROW_NUMBER`?
- Can you name two ways around a missing `COUNT(DISTINCT)` in windows?

---

# Level 3: Senior / Lead

Goal: gap-free series, rolling distinct counts, streaks, sessions, and metrics that are defined with care (refunds, time zones), plus how to check them.

## 3.1 A calendar table for gap-free daily series

A calendar table has one row per day. Left-joining the daily data onto it exposes the missing days, and then a 7-row frame really is 7 days. In SQLite we build it with a recursive CTE.

```sql
WITH RECURSIVE cal(d) AS (
  SELECT '2025-03-01'
  UNION ALL
  SELECT date(d, '+1 day') FROM cal WHERE d < '2025-03-13'
)
SELECT COUNT(*) AS n_days, MIN(d) AS first_day, MAX(d) AS last_day FROM cal;
```

<!-- output -->
```text
n_days  first_day   last_day
------  ----------  ----------
13      2025-03-01  2025-03-13
```

13 days, from 1 to 13 March. Let me make it a view and build the per-driver grid with a `CROSS JOIN` (every driver on every day), then a left join to the facts:

```sql
CREATE VIEW calendar AS
WITH RECURSIVE cal(d) AS (
  SELECT '2025-03-01'
  UNION ALL
  SELECT date(d, '+1 day') FROM cal WHERE d < '2025-03-13'
)
SELECT d FROM cal;

CREATE VIEW daily_full AS
SELECT dr.driver_id, c.d,
       COALESCE(dl.revenue, 0) AS revenue,
       dl.revenue IS NOT NULL AS had_trips
FROM (SELECT DISTINCT driver_id FROM trips) dr
CROSS JOIN calendar c
LEFT JOIN daily dl ON dl.driver_id = dr.driver_id AND dl.d = c.d;

SELECT COUNT(*) AS rows_in_grid, SUM(had_trips) AS days_with_trips FROM daily_full;
```

<!-- output -->
```text
rows_in_grid  days_with_trips
------------  ---------------
39            13
```

3 drivers x 13 days = 39 rows, of which 13 have paid trips. (Driver 1 has 5 active days, driver 2 has 4, driver 3 has 4.)

Here we chose `COALESCE(revenue, 0)`: a day without trips earns 0. That is a product decision (see the pandas lesson on whether to fill); for revenue, zero is correct, because an absent day earned nothing. We also kept the `had_trips` flag so you can still tell the difference.

Now the same rolling 7-day sum, with rows that really are days:

```sql
SELECT d, revenue,
       SUM(revenue) OVER (ORDER BY d ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_7d
FROM daily_full
WHERE driver_id = 1
ORDER BY d;
```

<!-- output -->
```text
d           revenue  rolling_7d
----------  -------  ----------
2025-03-01  20       20
2025-03-02  15       35
2025-03-03  9        44
2025-03-04  0        44
2025-03-05  0        44
2025-03-06  0        44
2025-03-07  0        44
2025-03-08  0        24
2025-03-09  0        9
2025-03-10  20       20
2025-03-11  18       38
2025-03-12  0        38
2025-03-13  0        38
```

On 2025-03-10 the answer is 20, matching the `RANGE` result from 2.4. Rolling revenue on 03-11 is 38.

```sql
-- skip
-- Postgres / Redshift-style calendar
SELECT d::date AS d
FROM generate_series(DATE '2025-03-01', DATE '2025-03-13', INTERVAL '1 day') AS g(d);

-- BigQuery
SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2025-03-01', DATE '2025-03-13')) AS d;
```

In real warehouses you usually have a permanent date dimension table; ask for it.

## 3.2 Rolling distinct users with a range join

"How many distinct riders took a trip in the 7 days up to and including each day?" A window function cannot do `COUNT(DISTINCT)`, but a join can. The steps:

1. Deduplicate to **rider-days**: one row per rider per day they rode (the grain).
2. For each calendar day `c`, join all rider-days whose day is in `[c - 6, c]`.
3. `COUNT(DISTINCT rider_id)` per `c`.

Step 2 is a **range join**: the join condition is an inequality, not an equality.

```sql
WITH rider_days AS (
  SELECT DISTINCT rider_id, date(requested_at) AS d
  FROM trips
  WHERE fare IS NOT NULL
)
SELECT c.d,
       COUNT(DISTINCT r.rider_id) AS riders_last_7d
FROM calendar c
LEFT JOIN rider_days r
  ON r.d BETWEEN date(c.d, '-6 days') AND c.d
GROUP BY c.d
ORDER BY c.d;
```

<!-- output -->
```text
d           riders_last_7d
----------  --------------
2025-03-01  2
2025-03-02  4
2025-03-03  5
2025-03-04  5
2025-03-05  6
2025-03-06  6
2025-03-07  6
2025-03-08  6
2025-03-09  5
2025-03-10  4
2025-03-11  5
2025-03-12  5
2025-03-13  5
```

Hand check for 2025-03-03 (window 25 Feb to 3 March). Riders on 1 March: 101, 102 (trips 1, 2 and 8). On 2 March: 101, 105 (trips 3, 14, 15) and 106 (trip 16). On 3 March: 103, 106 and 102 (trips 4, 9, 10). Distinct: 101, 102, 103, 105, 106, which is 5. The output matches.

Notice the `LEFT JOIN` from the calendar: days with no riders in the window would still appear with 0. Notice also that we compare `r.d` strings with `BETWEEN`; ISO dates sort correctly as text, but only because the format is `YYYY-MM-DD`.

**Cost.** Each rider-day row is matched by up to 7 calendar days, so the join produces up to 7 times as many rows as there are rider-days before the distinct count. That is fine at this size. On a big table (hundreds of millions of rider-days) it is expensive, because the range condition cannot use an ordinary hash join. Ways to reduce it: dedupe to rider-days first (we did), restrict the calendar to the dates you need, partition or cluster by date, or use an approximate distinct count (HyperLogLog sketches) when exact numbers are not required. Say this in the interview, even if you do not code it.

## 3.3 Gaps and islands: consecutive-day streaks

An **island** is a run of consecutive days. The classic trick: if you number the distinct days 1, 2, 3, ... in order, and subtract that number from the day, all days in one island produce the same result. A gap changes it.

Take driver 1's days: 1, 2, 3, 10, 11 March. Numbered 1 to 5. Day minus number: 0, 0, 0, 6, 6 (in terms of day-of-month). The first three share one key, the last two another. In SQL we subtract days with `date(d, '-N days')`.

```sql
WITH numbered AS (
  SELECT driver_id, d,
         ROW_NUMBER() OVER (PARTITION BY driver_id ORDER BY d) AS rn
  FROM daily
),
keyed AS (
  SELECT driver_id, d, date(d, '-' || rn || ' days') AS island_key
  FROM numbered
)
SELECT driver_id,
       MIN(d) AS streak_start,
       MAX(d) AS streak_end,
       COUNT(*) AS days_in_streak
FROM keyed
GROUP BY driver_id, island_key
ORDER BY driver_id, streak_start;
```

<!-- output -->
```text
driver_id  streak_start  streak_end  days_in_streak
---------  ------------  ----------  --------------
1          2025-03-01    2025-03-03  3
1          2025-03-10    2025-03-11  2
2          2025-03-01    2025-03-01  1
2          2025-03-03    2025-03-03  1
2          2025-03-05    2025-03-06  2
3          2025-03-02    2025-03-02  1
3          2025-03-08    2025-03-10  3
```

Driver 1 has a 3-day streak (1 to 3 March) and a 2-day streak (10 and 11 March). Driver 2's days are 1, 3, 5, 6 March (the 23:40 UTC trip lands on 5 March in UTC). Streaks: 1 March alone, 3 March alone, and 5 to 6 March. Driver 3: 2 March, then 8 to 10 March.

"Longest streak per driver" is then another aggregation on top (take the max of `days_in_streak`).

## 3.4 Sessionization

A **session** is a group of events with no idle gap above a threshold. Algorithm:

1. Order each driver's trips by time.
2. Use `LAG` to get the previous trip's time.
3. Flag a row as `new_session = 1` if there is no previous trip, or the gap is above the threshold (here 60 minutes).
4. A running `SUM` of the flags gives a session number.

```sql
WITH gaps AS (
  SELECT trip_id, driver_id, requested_at,
         CAST(strftime('%s', requested_at) AS INTEGER) AS ts,
         LAG(CAST(strftime('%s', requested_at) AS INTEGER))
           OVER (PARTITION BY driver_id ORDER BY requested_at, trip_id) AS prev_ts
  FROM trips
),
flagged AS (
  SELECT *,
         CASE WHEN prev_ts IS NULL OR ts - prev_ts > 3600 THEN 1 ELSE 0 END AS new_session
  FROM gaps
),
sessions AS (
  SELECT *,
         SUM(new_session) OVER (PARTITION BY driver_id ORDER BY requested_at, trip_id) AS session_no
  FROM flagged
)
SELECT driver_id, session_no,
       MIN(requested_at) AS session_start,
       COUNT(*) AS n_trips
FROM sessions
GROUP BY driver_id, session_no
ORDER BY driver_id, session_no;
```

<!-- output -->
```text
driver_id  session_no  session_start        n_trips
---------  ----------  -------------------  -------
1          1           2025-03-01 08:00:00  2
1          2           2025-03-02 09:00:00  1
1          3           2025-03-03 18:00:00  1
1          4           2025-03-10 07:30:00  1
1          5           2025-03-11 07:45:00  1
1          6           2025-03-11 12:00:00  1
2          1           2025-03-01 10:00:00  1
2          2           2025-03-03 10:30:00  2
2          3           2025-03-04 22:00:00  1
2          4           2025-03-05 23:40:00  1
2          5           2025-03-06 08:00:00  1
3          1           2025-03-02 06:00:00  3
3          2           2025-03-08 12:00:00  1
3          3           2025-03-09 12:00:00  1
3          4           2025-03-09 14:00:00  1
3          5           2025-03-10 19:00:00  1
```

Read driver 3: the three trips on 2 March at 06:00, 06:50 and 07:30 are 50 and 40 minutes apart, so they are one session of 3 trips; then 8, 9 (two trips two hours apart, so two sessions) and 10 March. Driver 1's first two trips (08:00 and 08:20) form a session; every later trip starts its own.

The threshold (60 minutes) is a product definition. Changing it to 30 minutes would split driver 3's first burst (a 50-minute gap). Say the number out loud and make it a parameter.

```sql
-- skip
-- Postgres / BigQuery: same query, with timestamp arithmetic instead of strftime
SELECT driver_id, trip_id, requested_at,
       CASE WHEN LAG(requested_at) OVER w IS NULL
              OR requested_at - LAG(requested_at) OVER w > INTERVAL '60 minutes'   -- Postgres
            THEN 1 ELSE 0 END AS new_session
FROM trips
WINDOW w AS (PARTITION BY driver_id ORDER BY requested_at, trip_id);
-- BigQuery: TIMESTAMP_DIFF(requested_at, LAG(requested_at) OVER w, MINUTE) > 60
```

## 3.5 Define the metric first: net versus gross, with refunds

Before writing "daily revenue", ask: is it **gross** (fares charged) or **net** (fares minus refunds)? And which date do refunds belong to: the day of the **trip**, or the day of the **refund**?

- Finance (cash view): net by refund date. A refund on 12 March reduces 12 March's revenue.
- Product (trip quality view): net by trip date. A refund goes back to the day the trip happened, so the old day's number changes after the fact.

Both are valid. They give different daily series. Compute gross first:

```sql
SELECT date(requested_at) AS d, ROUND(SUM(fare), 2) AS gross
FROM trips
WHERE fare IS NOT NULL
GROUP BY date(requested_at)
ORDER BY d;
```

<!-- output -->
```text
d           gross
----------  -----
2025-03-01  30
2025-03-02  66
2025-03-03  29
2025-03-05  18
2025-03-06  9
2025-03-08  30
2025-03-09  35
2025-03-10  36
2025-03-11  18
```

Now the join. **Trip 6 has two refunds.** A direct join repeats trip 6's fare twice (fan-out), so the gross doubles:

```sql
SELECT date(t.requested_at) AS d, SUM(t.fare) AS inflated_gross
FROM trips t
LEFT JOIN refunds r ON r.trip_id = t.trip_id
WHERE t.fare IS NOT NULL AND date(t.requested_at) = '2025-03-11'
GROUP BY date(t.requested_at);
```

<!-- output -->
```text
d           inflated_gross
----------  --------------
2025-03-11  29
```

The true gross on 11 March is 11 + 7 = 18, but the query says 29, because trip 6's 11 is counted once per refund row (twice). The fix: aggregate the many side to the grain of the one side *before* joining.

```sql
WITH refund_per_trip AS (
  SELECT trip_id, SUM(amount) AS refunded
  FROM refunds
  GROUP BY trip_id
),
trip_net AS (
  SELECT t.trip_id, date(t.requested_at) AS trip_day, t.fare,
         COALESCE(rp.refunded, 0) AS refunded,
         t.fare - COALESCE(rp.refunded, 0) AS net
  FROM trips t
  LEFT JOIN refund_per_trip rp ON rp.trip_id = t.trip_id
  WHERE t.fare IS NOT NULL
)
SELECT trip_day, ROUND(SUM(fare), 2) AS gross, ROUND(SUM(refunded), 2) AS refunded, ROUND(SUM(net), 2) AS net_by_trip_day
FROM trip_net
GROUP BY trip_day
ORDER BY trip_day;
```

<!-- output -->
```text
trip_day    gross  refunded  net_by_trip_day
----------  -----  --------  ---------------
2025-03-01  30     0         30
2025-03-02  66     15        51
2025-03-03  29     0         29
2025-03-05  18     0         18
2025-03-06  9      0         9
2025-03-08  30     30        0
2025-03-09  35     0         35
2025-03-10  36     0         36
2025-03-11  18     6         12
```

Hand check for 11 March: gross 18, refunds 4 + 2 = 6, net 12. For 2 March: trip 3's 15 is fully refunded, so gross includes 15 + 25 + 13 + 13, net excludes the 15.

The cash view puts refunds on their own dates:

```sql
WITH g AS (
  SELECT date(requested_at) AS d, SUM(fare) AS gross FROM trips WHERE fare IS NOT NULL GROUP BY 1
),
rf AS (
  SELECT date(refunded_at) AS d, SUM(amount) AS refunded FROM refunds GROUP BY 1
)
SELECT c.d,
       COALESCE(g.gross, 0) AS gross,
       COALESCE(rf.refunded, 0) AS refunded,
       COALESCE(g.gross, 0) - COALESCE(rf.refunded, 0) AS net_by_refund_day
FROM calendar c
LEFT JOIN g  ON g.d  = c.d
LEFT JOIN rf ON rf.d = c.d
ORDER BY c.d;
```

<!-- output -->
```text
d           gross  refunded  net_by_refund_day
----------  -----  --------  -----------------
2025-03-01  30     0         30
2025-03-02  66     15        51
2025-03-03  29     0         29
2025-03-04  0      0         0
2025-03-05  18     0         18
2025-03-06  9      0         9
2025-03-07  0      0         0
2025-03-08  30     30        0
2025-03-09  35     0         35
2025-03-10  36     0         36
2025-03-11  18     0         18
2025-03-12  0      4         -4
2025-03-13  0      2         -2
```

On 12 and 13 March there is no gross and there are refunds, so net is negative (-4 and -2): a day can have negative net revenue under the cash view. Both views add up to the same grand total; they only move the amounts between days. A good check: `SUM(net_by_trip_day) = SUM(net_by_refund_day)`.

```sql
SELECT
  (SELECT ROUND(SUM(fare), 2) FROM trips WHERE fare IS NOT NULL) - (SELECT ROUND(SUM(amount), 2) FROM refunds) AS total_net;
```

<!-- output -->
```text
total_net
---------
220
```

Overall gross is 271 and refunds are 51, so net is 220 under either view (both daily series above add up to 220). (The calendar ends on 13 March, so the cash-view series includes all four refund dates.)

## 3.6 Time zone of the day boundary

`date(requested_at)` cuts the day in UTC. A rider in Madrid at 00:40 on 6 March was in the 5 March UTC evening. Trip 12 was requested at 23:40 UTC on 5 March.

```sql
SELECT trip_id, requested_at,
       date(requested_at) AS day_utc,
       date(requested_at, '+1 hours') AS day_madrid_winter
FROM trips
WHERE trip_id IN (12, 13)
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  requested_at         day_utc     day_madrid_winter
-------  -------------------  ----------  -----------------
12       2025-03-05 23:40:00  2025-03-05  2025-03-06
13       2025-03-06 08:00:00  2025-03-06  2025-03-06
```

With a fixed +1 hour offset, trip 12 moves to 6 March. This matches Madrid's winter time (UTC+1), but a fixed offset is wrong after clocks change on 30 March 2025 (UTC+2 in summer). In production use a real time-zone conversion:

```sql
-- skip
-- Postgres (requested_at is timestamptz):
SELECT (requested_at AT TIME ZONE 'Europe/Madrid')::date AS day_madrid FROM trips;
-- BigQuery (requested_at is TIMESTAMP):
SELECT DATE(requested_at, 'Europe/Madrid') AS day_madrid FROM trips;
```

Always state the assumption: "I'll cut days in UTC unless you tell me the business uses local time." This changes streaks: with a Madrid cut, driver 2's active days become 1, 3 and 6 March, so the streak of 5 to 6 March disappears.

## 3.7 Hand-check one day, always

Pick one output row and compute it by hand from raw rows. A short checklist:

1. Grain: did the output have the number of rows you expected (one per driver-day, or per day)?
2. Pick a date. List the raw trips for it, add them, compare.
3. For rolling windows: pick a date and list exactly the days in its window.
4. Compare totals: sum of the daily series equals the sum of the raw table.

```sql
SELECT 'daily_total' AS check_name, ROUND(SUM(revenue), 2) AS value FROM daily
UNION ALL
SELECT 'raw_total', ROUND(SUM(fare), 2) FROM trips WHERE fare IS NOT NULL
UNION ALL
SELECT 'daily_full_total', ROUND(SUM(revenue), 2) FROM daily_full;
```

<!-- output -->
```text
check_name        value
----------------  -----
daily_total       271
raw_total         271
daily_full_total  271
```

All three are 271. If the calendar join had fanned out or dropped days, the totals would differ.

## 3.8 Warnings

### Warning 1: islands with several rows per day

The row-number trick assumes **one row per day**. If a day appears twice, the numbering runs ahead and a single streak is split.

```sql
WITH numbered AS (
  SELECT driver_id, date(requested_at) AS d,
         ROW_NUMBER() OVER (PARTITION BY driver_id ORDER BY date(requested_at)) AS rn
  FROM trips
  WHERE driver_id = 1 AND fare IS NOT NULL
),
keyed AS (
  SELECT d, date(d, '-' || rn || ' days') AS island_key FROM numbered
)
SELECT MIN(d) AS streak_start, MAX(d) AS streak_end, COUNT(*) AS rows_in_group
FROM keyed
GROUP BY island_key
ORDER BY streak_start;
```

<!-- output -->
```text
streak_start  streak_end  rows_in_group
------------  ----------  -------------
2025-03-01    2025-03-03  3
2025-03-01    2025-03-01  1
2025-03-10    2025-03-11  2
2025-03-11    2025-03-11  1
```

Driver 1 had two trips on 1 March and two on 11 March, so the numbering runs ahead of the calendar. The output has four groups instead of the two real streaks: the first streak (1 to 3 March) is reported with 3 rows, a stray group holds the second 1 March row, the 10 to 11 March streak has 2 rows, and a stray group holds the second 11 March row. The `rows_in_group` column counts rows, not days, and the groups no longer match the real streaks. Fix: deduplicate to one row per day first (use the `daily` view or `SELECT DISTINCT`), or use `DENSE_RANK` over the date.

### Warning 2: sessions with identical timestamps and no tie-break

If two events have the same timestamp, `LAG` can pick either as "previous", and the answer can change between runs or engines. The fix is to add a unique tie-break to every window `ORDER BY` (we used `trip_id`). Here is a demonstration where both rows tie:

```sql
CREATE TABLE ties (event_id INTEGER, user_id INTEGER, ts TEXT);
INSERT INTO ties VALUES (1, 7, '2025-03-01 10:00:00'), (2, 7, '2025-03-01 10:00:00'), (3, 7, '2025-03-01 10:30:00');

SELECT event_id, ts,
       LAG(event_id) OVER (PARTITION BY user_id ORDER BY ts) AS prev_event_no_tiebreak,
       LAG(event_id) OVER (PARTITION BY user_id ORDER BY ts, event_id) AS prev_event_tiebreak
FROM ties
ORDER BY event_id;
```

<!-- output -->
```text
event_id  ts                   prev_event_no_tiebreak  prev_event_tiebreak
--------  -------------------  ----------------------  -------------------
1         2025-03-01 10:00:00  NULL                    NULL
2         2025-03-01 10:00:00  1                       1
3         2025-03-01 10:30:00  2                       2
```

The last column is deterministic by construction (events 1, 2, 3 in that order). The column without a tie-break is not guaranteed: for the two events at 10:00 the order is up to the engine. Here both columns happen to agree, which is exactly the danger: it looks right on this machine and can differ in another engine, another plan or after the data grows.

### Warning 3: `RANGE` with `ORDER BY` on a text date

`RANGE BETWEEN 6 PRECEDING ...` does arithmetic on the order value, so it needs a number. If you order by the ISO date *string*, SQLite does not raise an error (at least in the version used here); it returns a result that is silently wrong. Run both versions side by side on three days (1, 2 and 9 March) with values 1, 2 and 3:

```python
import sqlite3
c = sqlite3.connect(":memory:")
c.execute("CREATE TABLE t (d TEXT, x INTEGER)")
c.execute("INSERT INTO t VALUES ('2025-03-01', 1), ('2025-03-02', 2), ('2025-03-09', 3)")
print("text order :", c.execute("SELECT SUM(x) OVER (ORDER BY d RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) FROM t").fetchall())
print("numeric day:", c.execute("SELECT SUM(x) OVER (ORDER BY julianday(d) RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) FROM t").fetchall())
```

<!-- output -->
```text
text order : [(1,), (2,), (3,)]
numeric day: [(1,), (3,), (3,)]
```

With the text order, each row only sees itself: 1, 2, 3. With the numeric day number, 2 March sees 1 March as well: 1, 3, 3. Nothing warned us about the first version. Fix: order by a numeric day number (`julianday(d)` here, `UNIX_DATE(d)` in BigQuery), or use an interval in engines that accept it (Postgres). Test a frame on a date where you know the answer.

### Warning 4: fan-out when joining refunds

Shown in 3.5: joining the one-to-many `refunds` onto `trips` and summing `fare` double counts. Aggregate refunds to one row per trip first, then join.

## Level 3 self-check

- Can you build a gap-free daily series and say why `ROWS` is correct on it?
- Can you describe the range join for rolling distinct users and its cost?
- Can you explain the island trick and why duplicate days break it?
- Can you describe sessionization in four steps, and name the parameter?
- Can you state two decisions to ask about before computing revenue (gross vs net, time zone)?

---

# Say it out loud (60-90 seconds)

"The grain of `trips` is one row per trip. I want a rolling 7-day number per driver, so first I build the daily grain: one row per driver per day. Days without trips do not exist in that table, so a 7-row frame would reach back more than 7 days. I fix it with a calendar table and a left join, or with a RANGE frame where the engine supports it. If the question is about distinct users, window functions cannot do COUNT DISTINCT, so I dedupe to user-days and use a range join from the calendar. Before I write anything I would ask whether revenue is gross or net of refunds, which date a refund belongs to, and which time zone cuts the day. I add a unique tie-break to every window ORDER BY, and at the end I pick one date and recompute it by hand, and check that the daily totals add up to the raw table."

---

# Practice ladder

Each exercise creates its own tables, so solutions can be run independently.

## Easy 1: running total per driver

Using `ex_a(trip_id, driver_id, fare)`, show each trip with the driver's running fare in `trip_id` order. Verify the last running value per driver equals that driver's total.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_a (trip_id INTEGER, driver_id TEXT, fare REAL);
INSERT INTO ex_a VALUES (1, 'x', 4), (2, 'x', 6), (3, 'y', 10), (4, 'x', 5), (5, 'y', 2);

SELECT trip_id, driver_id, fare,
       SUM(fare) OVER (PARTITION BY driver_id ORDER BY trip_id) AS running
FROM ex_a
ORDER BY trip_id;

-- verification: the final running value per driver equals the plain sum
SELECT driver_id, SUM(fare) AS total, MAX(running) AS last_running
FROM (
  SELECT driver_id, fare, SUM(fare) OVER (PARTITION BY driver_id ORDER BY trip_id) AS running FROM ex_a
)
GROUP BY driver_id
ORDER BY driver_id;
```

<!-- output -->
```text
trip_id  driver_id  fare  running
-------  ---------  ----  -------
1        x          4     4
2        x          6     10
3        y          10    10
4        x          5     15
5        y          2     12

driver_id  total  last_running
---------  -----  ------------
x          15     15
y          12     12
```

Driver x: 4, 10, 15. Driver y: 10, 12. Totals 15 and 12 match the last running values (fares are positive, so the running total's maximum is its last value).

</details>

## Easy 2: RANK versus DENSE_RANK

Using `ex_b(player, score)`, rank the scores from highest to lowest with `RANK` and `DENSE_RANK`, and say which player is third under each.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_b (player TEXT, score INTEGER);
INSERT INTO ex_b VALUES ('ana', 90), ('bo', 90), ('cy', 80), ('di', 70);

SELECT player, score,
       RANK() OVER (ORDER BY score DESC) AS rnk,
       DENSE_RANK() OVER (ORDER BY score DESC) AS dense_rnk
FROM ex_b
ORDER BY score DESC, player;
```

<!-- output -->
```text
player  score  rnk  dense_rnk
------  -----  ---  ---------
ana     90     1    1
bo      90     1    1
cy      80     3    2
di      70     4    3
```

Scores 90, 90, 80, 70. `RANK` gives 1, 1, 3, 4, so `cy` has rank 3. `DENSE_RANK` gives 1, 1, 2, 3, so `di` is third. If asked for "the third highest score", `DENSE_RANK = 3` returns 70, not 80.

</details>

## Medium 1: minutes between consecutive trips

Using `ex_c(trip_id, driver_id, requested_at)`, list each trip with minutes since the same driver's previous trip. Verify one value by hand.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_c (trip_id INTEGER, driver_id INTEGER, requested_at TEXT);
INSERT INTO ex_c VALUES
  (1, 1, '2025-04-01 08:00:00'),
  (2, 1, '2025-04-01 08:45:00'),
  (3, 1, '2025-04-01 11:15:00'),
  (4, 2, '2025-04-01 09:00:00');

SELECT trip_id, driver_id,
       (CAST(strftime('%s', requested_at) AS INTEGER)
        - CAST(strftime('%s', LAG(requested_at) OVER (PARTITION BY driver_id ORDER BY requested_at)) AS INTEGER)) / 60
         AS minutes_since_prev
FROM ex_c
ORDER BY trip_id;
```

<!-- output -->
```text
trip_id  driver_id  minutes_since_prev
-------  ---------  ------------------
1        1          NULL
2        1          45
3        1          150
4        2          NULL
```

Trip 2 is 45 minutes after trip 1; trip 3 is 150 minutes after trip 2; trips 1 and 4 are the first for their drivers, so `NULL`.

</details>

## Medium 2: cheapest two distinct fares per driver

Using `ex_d(trip_id, driver_id, fare)`, return all trips whose fare is among the two cheapest distinct fares of their driver, and check the row count.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_d (trip_id INTEGER, driver_id INTEGER, fare REAL);
INSERT INTO ex_d VALUES (1, 1, 5), (2, 1, 5), (3, 1, 7), (4, 1, 9), (5, 2, 3), (6, 2, 8);

WITH ranked AS (
  SELECT trip_id, driver_id, fare,
         DENSE_RANK() OVER (PARTITION BY driver_id ORDER BY fare) AS r
  FROM ex_d
)
SELECT trip_id, driver_id, fare, r
FROM ranked
WHERE r <= 2
ORDER BY driver_id, r, trip_id;
```

<!-- output -->
```text
trip_id  driver_id  fare  r
-------  ---------  ----  -
1        1          5     1
2        1          5     1
3        1          7     2
5        2          3     1
6        2          8     2
```

Driver 1 has fares 5, 5, 7, 9: the two cheapest distinct fares are 5 and 7, which cover trips 1, 2 and 3 (three rows). Driver 2 has 3 and 8: both are kept (two rows). Total: five rows, and trip 4 (fare 9) is excluded.

</details>

## Senior 1: rolling 3-day revenue with gaps, two ways

Using `ex_e(d, revenue)` with missing days, compute rolling 3-day revenue with a calendar and `ROWS`, and with `RANGE`. Verify they agree on the days that exist.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_e (d TEXT, revenue REAL);
INSERT INTO ex_e VALUES ('2025-05-01', 10), ('2025-05-02', 20), ('2025-05-05', 40), ('2025-05-06', 5);

WITH RECURSIVE cal(d) AS (
  SELECT '2025-05-01' UNION ALL SELECT date(d, '+1 day') FROM cal WHERE d < '2025-05-06'
),
full_series AS (
  SELECT c.d, COALESCE(e.revenue, 0) AS revenue
  FROM cal c LEFT JOIN ex_e e ON e.d = c.d
),
via_calendar AS (
  SELECT d, SUM(revenue) OVER (ORDER BY d ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS r3 FROM full_series
),
via_range AS (
  SELECT d, SUM(revenue) OVER (ORDER BY julianday(d) RANGE BETWEEN 2 PRECEDING AND CURRENT ROW) AS r3 FROM ex_e
)
SELECT a.d, a.r3 AS calendar_rows, b.r3 AS range_frame, a.r3 = b.r3 AS agree
FROM via_calendar a
JOIN via_range b ON b.d = a.d
ORDER BY a.d;
```

<!-- output -->
```text
d           calendar_rows  range_frame  agree
----------  -------------  -----------  -----
2025-05-01  10             10           1
2025-05-02  30             30           1
2025-05-05  40             40           1
2025-05-06  45             45           1
```

On 5 May the 3-day window covers 3, 4 and 5 May and contains only the 40. On 6 May it covers 4 to 6 May: 40 + 5 = 45. The `agree` column is 1 on all four existing days. Note the calendar version also yields rows for 3 and 4 May; the join to `via_range` keeps only days that exist in the data.

</details>

## Senior 2: longest streak per driver

Using `ex_f(driver_id, d)` with a duplicate day, find each driver's longest run of consecutive days. Verify with a hand count.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_f (driver_id INTEGER, d TEXT);
INSERT INTO ex_f VALUES
  (1, '2025-06-01'), (1, '2025-06-01'), (1, '2025-06-02'), (1, '2025-06-03'), (1, '2025-06-07'),
  (2, '2025-06-01'), (2, '2025-06-03');

WITH days AS (
  SELECT DISTINCT driver_id, d FROM ex_f
),
numbered AS (
  SELECT driver_id, d, ROW_NUMBER() OVER (PARTITION BY driver_id ORDER BY d) AS rn FROM days
),
islands AS (
  SELECT driver_id, MIN(d) AS s, MAX(d) AS e, COUNT(*) AS len
  FROM (SELECT driver_id, d, date(d, '-' || rn || ' days') AS k FROM numbered)
  GROUP BY driver_id, k
)
SELECT driver_id, MAX(len) AS longest_streak
FROM islands
GROUP BY driver_id
ORDER BY driver_id;
```

<!-- output -->
```text
driver_id  longest_streak
---------  --------------
1          3
2          1
```

Driver 1 has days 1, 2, 3 and 7 June after dedupe: the longest streak is 3. Driver 2 has days 1 and 3 June, which are not consecutive, so the longest is 1. Without `SELECT DISTINCT` the duplicate would have broken driver 1's streak (Warning 1).

</details>

## Explain it to an interviewer

"Your rolling 7-day active-user query returned 5,000 on a day when the real number is 4,100. What do you check?" A good answer: confirm the definition of active and the day boundary (time zone), check whether the frame is rows or days and whether days are missing, check for fan-out from a join (refunds or duplicates), check duplicates in the user-day table, then recompute the one bad date by hand from raw rows.

---

# Cheat sheet

- `GROUP BY` collapses rows. `fn() OVER (...)` keeps rows and adds a column.
- `OVER ()` is the whole table. `PARTITION BY` splits into groups. `ORDER BY` inside `OVER` lines rows up.
- Ranking: `ROW_NUMBER` (unique), `RANK` (ties, gaps), `DENSE_RANK` (ties, no gaps). Add a tie-break to `ROW_NUMBER`.
- `LAG(x, n, default)` / `LEAD(x, n, default)`: neighbours within the partition's order.
- Frame: `ROWS` counts rows; `RANGE` compares order values. With `ORDER BY` and no frame, the default is `RANGE UNBOUNDED PRECEDING TO CURRENT ROW`, so peers share a value.
- 7 rows is not 7 days when days are missing. Use a calendar table or a `RANGE` frame.
- Windows run after `WHERE`, so top-N per group needs a CTE.
- `COUNT(DISTINCT)` over a window is not supported in most engines: use a first-seen flag or a range join on deduped user-days.
- `NULL` sorts first in SQLite, last in Postgres: use `NULLS LAST` or filter.
- Islands: `date - ROW_NUMBER()` is constant within a streak; dedupe days first.
- Sessions: `LAG`, flag `gap > threshold`, running `SUM` of flags.
- Refunds: aggregate the many side first (no fan-out); state gross/net and trip-day/refund-day.
- State the time zone of the day boundary. Pick one date and recompute it by hand.
