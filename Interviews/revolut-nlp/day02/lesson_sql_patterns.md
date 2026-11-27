# Lesson: hard SQL patterns - month-over-month, top-N, streaks, resets and ledgers

This lesson is self-contained. Every table is created inside the lesson, and every output shown was produced by running the query in SQLite 3.45. Window functions need SQLite 3.25 or newer. The patterns are the same in Postgres, BigQuery, Snowflake and MySQL 8; where syntax differs, a skipped block shows it.

**Who it is for:** you, preparing for the SQL questions that show up again and again in data-science interviews (they are the "classic" window-function and date questions). You should know basic `SELECT`, `JOIN` and `GROUP BY`. Window functions are explained from scratch here, but a deeper tour is in the companion lesson [lesson_sql.md](lesson_sql.md) (optional further reading).

**Example world:** a savings app. People have **accounts**, make **deposits** and **purchases**, **log in**, and send **transfers** to each other.

## Why this gets asked

Interview platforms keep reusing a small set of patterns because each one has a trap:

- month-over-month change (trap: division by zero, first month has no previous);
- top 3 per group (trap: ties, `ROW_NUMBER` vs `DENSE_RANK`);
- the n-th purchase (trap: ties in time, users with fewer than n purchases);
- spend grew three months in a row (trap: missing months);
- streaks and runs (trap: duplicates, the row-number difference trick);
- cumulative total that resets (trap: the reset depends on the running value);
- ledgers: money in and out per account (trap: self-transfers, external accounts, double counting).

A strong answer says the grain first, writes the query in small CTE steps, and then **checks the result on a 6-row table by hand**. That last step is what separates a senior answer from a lucky one.

## Glossary

- **Grain:** what one row represents (one purchase, one user-month).
- **Window function:** a function computed over related rows that keeps every row: `fn(...) OVER (PARTITION BY ... ORDER BY ...)`.
- **Partition:** the group of rows a window looks at. **Order:** the line-up of rows inside it.
- **`LAG(x, n)`:** the value of `x` from `n` rows earlier in the order (default `n = 1`). `NULL` when there is no such row.
- **`ROW_NUMBER`, `RANK`, `DENSE_RANK`:** numbering functions. They differ on ties: `ROW_NUMBER` never ties (1, 2, 3), `RANK` skips after a tie (1, 1, 3), `DENSE_RANK` does not skip (1, 1, 2).
- **`NULLIF(a, b)`:** returns `NULL` when `a = b`, otherwise `a`. Used to avoid dividing by zero: `x / NULLIF(y, 0)` gives `NULL` instead of an error or a wrong result.
- **CTE:** a named temporary result: `WITH name AS (...)`.
- **Island / run:** a maximal stretch of consecutive rows that belong together (consecutive days, or consecutive rows with the same sign).
- **Recursive CTE:** a CTE that refers to itself; it computes row n+1 from row n.
- **Ledger:** a table of money movements where one row affects two accounts: money out of one, money in to the other.

## The data used in this lesson

Level 1 and Level 2 use `purchases`, `activity`, `balances` and a tiny `kpi` table. Level 3 adds `daily_net`, `cashback`, `goal_deposits`, `accounts` and `transfers`. All are defined below, next to the place they are first needed, except these shared ones.

```sql
CREATE TABLE purchases (
  purchase_id  INTEGER PRIMARY KEY,
  user_id      INTEGER,
  amount       REAL,
  purchased_at TEXT
);

INSERT INTO purchases VALUES
  (1,  1, 20, '2025-01-05 09:00:00'),
  (2,  1, 30, '2025-02-10 10:00:00'),
  (3,  1, 45, '2025-03-12 11:00:00'),
  (4,  1, 60, '2025-04-02 12:00:00'),
  (5,  2, 50, '2025-01-20 08:00:00'),
  (6,  2, 60, '2025-02-14 08:00:00'),
  (7,  2, 90, '2025-04-18 08:00:00'),
  (8,  3, 10, '2025-01-05 07:00:00'),
  (9,  3, 15, '2025-01-25 07:00:00'),
  (10, 3, 20, '2025-02-11 07:00:00'),
  (11, 3, 30, '2025-03-09 07:00:00'),
  (12, 4,  5, '2025-02-03 20:00:00'),
  (13, 4,  8, '2025-03-04 20:00:00'),
  (14, 4, 12, '2025-04-05 20:00:00'),
  (15, 4,  3, '2025-05-06 20:00:00');

SELECT user_id, COUNT(*) AS n_purchases, SUM(amount) AS total FROM purchases GROUP BY user_id ORDER BY user_id;
```

<!-- output -->
```text
user_id  n_purchases  total
-------  -----------  -----
1        4            155
2        3            200
3        4            75
4        4            28
```

The grain of `purchases` is one row per purchase. Planted on purpose: user 2 has **no purchase in March**; user 3 has two purchases in January; user 4's spend rises for three months, then drops.

---

# Level 1: Foundations

Goal: month-over-month change, top-N per group with ties, the n-th purchase, and daily logins. Every example is small enough to check by hand.

## 1.1 Month-over-month change with `LAG` and `NULLIF`

Start with a tiny table: monthly totals of money deposited.

```sql
CREATE TABLE kpi (month TEXT, total REAL);
INSERT INTO kpi VALUES ('2025-01', 100), ('2025-02', 120), ('2025-03', 0), ('2025-04', 50), ('2025-05', 60);

SELECT month, total,
       LAG(total) OVER (ORDER BY month) AS prev_total,
       total - LAG(total) OVER (ORDER BY month) AS change,
       ROUND(100.0 * (total - LAG(total) OVER (ORDER BY month)) / LAG(total) OVER (ORDER BY month), 1) AS pct_change_naive
FROM kpi
ORDER BY month;
```

<!-- output -->
```text
month    total  prev_total  change  pct_change_naive
-------  -----  ----------  ------  ----------------
2025-01  100    NULL        NULL    NULL
2025-02  120    100         20      20
2025-03  0      120         -120    -100
2025-04  50     0           50      NULL
2025-05  60     50          10      20
```

Read it row by row:

- January has no previous month, so `prev_total`, `change` and the percentage are `NULL`. That is correct: there is nothing to compare with.
- February: 120 - 100 = 20, which is 20 percent.
- March: 0 - 120 = -120, which is -100 percent.
- April: the previous total is **0**. `50 / 0` is a division by zero. SQLite returns `NULL` for this, but Postgres raises an error ("division by zero"), and some engines return infinity. The query gave a result here only because of how SQLite behaves.

The portable fix is `NULLIF`: if the denominator is 0, turn it into `NULL`, and anything divided by `NULL` is `NULL`.

```sql
SELECT month, total,
       ROUND(100.0 * (total - LAG(total) OVER (ORDER BY month)) / NULLIF(LAG(total) OVER (ORDER BY month), 0), 1) AS pct_change
FROM kpi
ORDER BY month;
```

<!-- output -->
```text
month    total  pct_change
-------  -----  ----------
2025-01  100    NULL
2025-02  120    20
2025-03  0      -100
2025-04  50     NULL
2025-05  60     20
```

Now April is `NULL` in every engine ("undefined: growth from zero"). Say that in the interview: a percentage change from zero has no meaning, and you return `NULL` and mention it rather than showing 0 or infinity.

Note `100.0 *` first: it forces decimal arithmetic. In SQLite and Postgres, integer divided by integer truncates (`1 / 2` is 0). Multiplying by `100.0` before dividing avoids that.

## 1.2 Top 3 per group: `DENSE_RANK` versus `ROW_NUMBER`

"Find the top 3 balances in each segment" (this is the shape of "Top Three Salaries" and "Top 3 users"). First a decision: if two accounts tie, do they both count?

```sql
CREATE TABLE balances (account_id INTEGER PRIMARY KEY, segment TEXT, balance REAL);
INSERT INTO balances VALUES
  (1, 'basic', 900), (2, 'basic', 900), (3, 'basic', 800), (4, 'basic', 700), (5, 'basic', 600),
  (6, 'premium', 5000), (7, 'premium', 4000), (8, 'premium', 4000);

SELECT account_id, segment, balance,
       ROW_NUMBER() OVER (PARTITION BY segment ORDER BY balance DESC, account_id) AS row_number,
       RANK()       OVER (PARTITION BY segment ORDER BY balance DESC) AS rnk,
       DENSE_RANK() OVER (PARTITION BY segment ORDER BY balance DESC) AS dense_rnk
FROM balances
ORDER BY segment, balance DESC, account_id;
```

<!-- output -->
```text
account_id  segment  balance  row_number  rnk  dense_rnk
----------  -------  -------  ----------  ---  ---------
1           basic    900      1           1    1
2           basic    900      2           1    1
3           basic    800      3           3    2
4           basic    700      4           4    3
5           basic    600      5           5    4
6           premium  5000     1           1    1
7           premium  4000     2           2    2
8           premium  4000     3           2    2
```

In the `basic` segment, balances are 900, 900, 800, 700, 600:

- `ROW_NUMBER` gives 1, 2, 3, 4, 5 (we added `account_id` as a tie-break, otherwise the two 900s could swap).
- `RANK` gives 1, 1, 3, 4, 5.
- `DENSE_RANK` gives 1, 1, 2, 3, 4.

A window function cannot appear in `WHERE`, so we filter in an outer query:

```sql
WITH ranked AS (
  SELECT account_id, segment, balance,
         DENSE_RANK() OVER (PARTITION BY segment ORDER BY balance DESC) AS dr,
         ROW_NUMBER() OVER (PARTITION BY segment ORDER BY balance DESC, account_id) AS rn
  FROM balances
)
SELECT segment, account_id, balance, dr, rn
FROM ranked
WHERE dr <= 3
ORDER BY segment, dr, account_id;
```

<!-- output -->
```text
segment  account_id  balance  dr  rn
-------  ----------  -------  --  --
basic    1           900      1   1
basic    2           900      1   2
basic    3           800      2   3
basic    4           700      3   4
premium  6           5000     1   1
premium  7           4000     2   2
premium  8           4000     2   3
```

`dr <= 3` keeps the top 3 **distinct values**: in `basic` that is 900, 900, 800, 700: four accounts. That matches "Top Three Salaries" (the three highest distinct salaries). If the question was "the top 3 accounts" with exactly 3 rows per segment, you would filter `rn <= 3` instead and exactly 3 rows come back per segment: in `basic`, accounts 1, 2 and 3 (the tie-break decides which 900 comes first), and account 4 with 700 is dropped. Always ask: "if two accounts tie for third place, do I return both?"

## 1.3 The n-th purchase per user

"Find the third purchase of each user." Number each user's purchases in time order, then keep number 3.

```sql
WITH numbered AS (
  SELECT purchase_id, user_id, amount, purchased_at,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY purchased_at, purchase_id) AS nth
  FROM purchases
)
SELECT user_id, purchase_id, amount, purchased_at
FROM numbered
WHERE nth = 3
ORDER BY user_id;
```

<!-- output -->
```text
user_id  purchase_id  amount  purchased_at
-------  -----------  ------  -------------------
1        3            45      2025-03-12 11:00:00
2        7            90      2025-04-18 08:00:00
3        10           20      2025-02-11 07:00:00
4        14           12      2025-04-05 20:00:00
```

All four users have at least three purchases, so each appears once. A user with only two purchases would simply be absent: there is no third row. (If you need them listed with `NULL`, left join from the users table.) The tie-break `purchase_id` makes the answer deterministic when two purchases share a timestamp. If "third" should mean third *distinct day*, use `DENSE_RANK` over the date instead; ask.

## 1.4 Daily logins

An activity log: one row per login.

```sql
CREATE TABLE activity (user_id INTEGER, login_at TEXT);
INSERT INTO activity VALUES
  (1, '2025-03-01 08:00:00'), (1, '2025-03-01 20:00:00'), (1, '2025-03-02 08:30:00'), (1, '2025-03-03 09:00:00'),
  (2, '2025-03-01 12:00:00'), (2, '2025-03-03 12:00:00'), (2, '2025-03-03 13:00:00'),
  (3, '2025-03-02 07:00:00'), (3, '2025-03-02 18:00:00'), (3, '2025-03-04 07:00:00'),
  (1, '2025-03-06 10:00:00');

SELECT date(login_at) AS day,
       COUNT(*) AS logins,
       COUNT(DISTINCT user_id) AS active_users
FROM activity
GROUP BY date(login_at)
ORDER BY day;
```

<!-- output -->
```text
day         logins  active_users
----------  ------  ------------
2025-03-01  3       2
2025-03-02  3       2
2025-03-03  3       2
2025-03-04  1       1
2025-03-06  1       1
```

Two different numbers: `logins` counts rows (one per event) and `active_users` counts people. On 1 March user 1 logged in twice, so 3 logins but 2 users. Always say which one you report: "daily logins" and "daily active users" are not the same metric. There is also no row for 5 March: `GROUP BY` only produces days that exist (the gap problem from the companion lesson).

## Level 1 self-check

- Can you explain why the first month's change is `NULL` and what `NULLIF(x, 0)` protects against?
- Can you say what `RANK`, `DENSE_RANK` and `ROW_NUMBER` return for 900, 900, 800?
- Can you explain why you cannot write `WHERE ROW_NUMBER() OVER (...) <= 3`?
- Can you say the difference between `COUNT(*)` and `COUNT(DISTINCT user_id)` for daily logins?

---

# Level 2: Working practitioner

Goal: monthly buckets, rolling averages, and "spending grew three months in a row" including why missing months break the obvious solution.

## 2.1 Monthly bucketing

To report by month, convert each timestamp to a month label. In SQLite that is `strftime('%Y-%m', ts)`. The result is text like `2025-03` that sorts correctly.

```sql
SELECT strftime('%Y-%m', purchased_at) AS month,
       COUNT(*) AS n_purchases,
       SUM(amount) AS total
FROM purchases
GROUP BY strftime('%Y-%m', purchased_at)
ORDER BY month;
```

<!-- output -->
```text
month    n_purchases  total
-------  -----------  -----
2025-01  4            95
2025-02  4            115
2025-03  3            83
2025-04  3            162
2025-05  1            3
```

Hand check: January has purchases 1, 5, 8 and 9: 20 + 50 + 10 + 15 = 95. The month label must include the year (`%Y-%m`). Using only `%m` would merge January 2025 with January 2026.

```sql
-- skip
-- Postgres
SELECT DATE_TRUNC('month', purchased_at) AS month, SUM(amount) FROM purchases GROUP BY 1 ORDER BY 1;
-- BigQuery
SELECT DATE_TRUNC(DATE(purchased_at), MONTH) AS month, SUM(amount) FROM purchases GROUP BY 1 ORDER BY 1;
-- MySQL
SELECT DATE_FORMAT(purchased_at, '%Y-%m') AS month, SUM(amount) FROM purchases GROUP BY 1 ORDER BY 1;
```

`DATE_TRUNC` returns a real date (the first of the month), which is better to join on and sort than a text label. Interviewers usually accept either; say which dialect you assume.

Next, build a reusable per-user monthly spend view. We will use it for the rest of this level.

```sql
CREATE VIEW user_month AS
SELECT user_id,
       strftime('%Y-%m', purchased_at) AS month,
       SUM(amount) AS spend
FROM purchases
GROUP BY user_id, strftime('%Y-%m', purchased_at);

SELECT * FROM user_month ORDER BY user_id, month;
```

<!-- output -->
```text
user_id  month    spend
-------  -------  -----
1        2025-01  20
1        2025-02  30
1        2025-03  45
1        2025-04  60
2        2025-01  50
2        2025-02  60
2        2025-04  90
3        2025-01  25
3        2025-02  20
3        2025-03  30
4        2025-02  5
4        2025-03  8
4        2025-04  12
4        2025-05  3
```

The grain is one row per user per month **that had a purchase**. Months with no purchase do not exist as rows. That is the root of the "missing month" problem in 2.3.

## 2.2 Rolling averages

The platform-wide monthly totals, with a 3-month rolling average:

```sql
WITH monthly AS (
  SELECT month, SUM(spend) AS total FROM user_month GROUP BY month
)
SELECT month, total,
       ROUND(AVG(total) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS avg_3_months,
       COUNT(total) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS months_in_window
FROM monthly
ORDER BY month;
```

<!-- output -->
```text
month    total  avg_3_months  months_in_window
-------  -----  ------------  ----------------
2025-01  95     95            1
2025-02  115    105           2
2025-03  83     97.67         3
2025-04  162    120           3
2025-05  3      82.67         3
```

`ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` means this row and the two before it: 3 rows. Check March by hand: (95 + 115 + 83) / 3 = 97.67. The first two rows average over what exists (1 and 2 months): `months_in_window` shows it. Say that aloud, or filter them out with `WHERE months_in_window = 3` in an outer query.

This works because here every month has data, so 3 rows really are 3 months. If a month were missing, "3 rows" would reach back 4 months. The fix is the same as for days: a calendar of months, or a `RANGE` frame on a numeric month index.

A 7-day rolling average on the login data has the same issue. Here the rolling average over *rows* gives a wrong picture, because 5 March has no row:

```sql
WITH daily AS (
  SELECT date(login_at) AS day, COUNT(*) AS logins FROM activity GROUP BY date(login_at)
)
SELECT day, logins,
       ROUND(AVG(logins) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS avg_last_3_rows
FROM daily
ORDER BY day;
```

<!-- output -->
```text
day         logins  avg_last_3_rows
----------  ------  ---------------
2025-03-01  3       3
2025-03-02  3       3
2025-03-03  3       3
2025-03-04  1       2.33
2025-03-06  1       1.67
```

On 6 March the window is 3, 4 and 6 March (rows), not 4, 5, 6 March (days). The 5th had zero logins and its zero is missing from the average. We fix this with a calendar below.

```sql
WITH RECURSIVE cal(day) AS (
  SELECT '2025-03-01' UNION ALL SELECT date(day, '+1 day') FROM cal WHERE day < '2025-03-06'
),
daily AS (
  SELECT date(login_at) AS day, COUNT(*) AS logins FROM activity GROUP BY date(login_at)
)
SELECT c.day, COALESCE(d.logins, 0) AS logins,
       ROUND(AVG(COALESCE(d.logins, 0)) OVER (ORDER BY c.day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS avg_last_3_days
FROM cal c
LEFT JOIN daily d ON d.day = c.day
ORDER BY c.day;
```

<!-- output -->
```text
day         logins  avg_last_3_days
----------  ------  ---------------
2025-03-01  3       3
2025-03-02  3       3
2025-03-03  3       3
2025-03-04  1       2.33
2025-03-05  0       1.33
2025-03-06  1       0.67
```

On 6 March: days 4, 5, 6 have 1, 0 and 1 logins, so the average is 0.67. Compare with the row version, which averaged 3, 4 and 6 March.

## 2.3 Spending grew three months in a row

Definition first (ask the interviewer): "in month `m`, spend is higher than in `m-1`, which was higher than in `m-2`". That is three consecutive months with two increases. (If they mean three consecutive increases, that needs four months; it is just one more `LAG`.)

The obvious solution chains `LAG`:

```sql
SELECT user_id, month, spend,
       LAG(spend, 1) OVER (PARTITION BY user_id ORDER BY month) AS prev1,
       LAG(spend, 2) OVER (PARTITION BY user_id ORDER BY month) AS prev2
FROM user_month
ORDER BY user_id, month;
```

<!-- output -->
```text
user_id  month    spend  prev1  prev2
-------  -------  -----  -----  -----
1        2025-01  20     NULL   NULL
1        2025-02  30     20     NULL
1        2025-03  45     30     20
1        2025-04  60     45     30
2        2025-01  50     NULL   NULL
2        2025-02  60     50     NULL
2        2025-04  90     60     50
3        2025-01  25     NULL   NULL
3        2025-02  20     25     NULL
3        2025-03  30     20     25
4        2025-02  5      NULL   NULL
4        2025-03  8      5      NULL
4        2025-04  12     8      5
4        2025-05  3      12     8
```

Now filter in an outer query where `spend > prev1 AND prev1 > prev2`. Window functions are not allowed in `WHERE`, so use a CTE:

```sql
WITH lagged AS (
  SELECT user_id, month, spend,
         LAG(spend, 1) OVER (PARTITION BY user_id ORDER BY month) AS prev1,
         LAG(spend, 2) OVER (PARTITION BY user_id ORDER BY month) AS prev2
  FROM user_month
)
SELECT user_id, month, spend, prev1, prev2
FROM lagged
WHERE spend > prev1 AND prev1 > prev2
ORDER BY user_id, month;
```

<!-- output -->
```text
user_id  month    spend  prev1  prev2
-------  -------  -----  -----  -----
1        2025-03  45     30     20
1        2025-04  60     45     30
2        2025-04  90     60     50
4        2025-04  12     8      5
```

The result lists user 1 in March and April (20, 30, 45, then 30, 45, 60), user 2 in April, and user 4 in April. User 2 is a **false positive**: they spent 50 in January, 60 in February, and 90 in April, with **no purchase in March**. The three rows are consecutive *rows*, but not consecutive *months*. `LAG` looks at the previous row, not the previous month.

The fix: also require that the month numbers are consecutive. Convert each month to a single integer (`year * 12 + month`) and check that the differences are 1 and 2.

```sql
WITH idx AS (
  SELECT user_id, month, spend,
         CAST(substr(month, 1, 4) AS INTEGER) * 12 + CAST(substr(month, 6, 2) AS INTEGER) AS m
  FROM user_month
),
lagged AS (
  SELECT user_id, month, spend, m,
         LAG(spend, 1) OVER (PARTITION BY user_id ORDER BY m) AS prev1,
         LAG(spend, 2) OVER (PARTITION BY user_id ORDER BY m) AS prev2,
         LAG(m, 2)     OVER (PARTITION BY user_id ORDER BY m) AS m_prev2
  FROM idx
)
SELECT user_id, month, spend
FROM lagged
WHERE spend > prev1 AND prev1 > prev2
  AND m - m_prev2 = 2
ORDER BY user_id, month;
```

<!-- output -->
```text
user_id  month    spend
-------  -------  -----
1        2025-03  45
1        2025-04  60
4        2025-04  12
```

`m - m_prev2 = 2` says that the row two positions back is exactly two months back. If both rows are in between and consecutive, then the middle one is the previous month too (month numbers are strictly increasing and unique per user). User 2 disappears. Users 1 (March, April) and 4 (April) remain.

The user-level view: "which users ever had this?" Group the qualifying rows by user:

```sql
WITH idx AS (
  SELECT user_id, month, spend,
         CAST(substr(month, 1, 4) AS INTEGER) * 12 + CAST(substr(month, 6, 2) AS INTEGER) AS m
  FROM user_month
),
lagged AS (
  SELECT user_id, month, spend, m,
         LAG(spend, 1) OVER (PARTITION BY user_id ORDER BY m) AS prev1,
         LAG(spend, 2) OVER (PARTITION BY user_id ORDER BY m) AS prev2,
         LAG(m, 2)     OVER (PARTITION BY user_id ORDER BY m) AS m_prev2
  FROM idx
)
SELECT user_id, COUNT(*) AS qualifying_months
FROM lagged
WHERE spend > prev1 AND prev1 > prev2 AND m - m_prev2 = 2
GROUP BY user_id
ORDER BY user_id;
```

<!-- output -->
```text
user_id  qualifying_months
-------  -----------------
1        2
4        1
```

## 2.4 A user-level `HAVING` on counts

`HAVING` filters groups after aggregation, the way `WHERE` filters rows before it. "Users with at least two purchases in the same month":

```sql
SELECT user_id, month, COUNT(*) AS n
FROM (SELECT user_id, strftime('%Y-%m', purchased_at) AS month FROM purchases)
GROUP BY user_id, month
HAVING COUNT(*) >= 2
ORDER BY user_id, month;
```

<!-- output -->
```text
user_id  month    n
-------  -------  -
3        2025-01  2
```

Only user 3 in January. Use `HAVING` for conditions on aggregates (`COUNT(*) >= 2`), and `WHERE` for conditions on raw rows. And "users who bought in at least 3 different months":

```sql
SELECT user_id, COUNT(DISTINCT strftime('%Y-%m', purchased_at)) AS active_months
FROM purchases
GROUP BY user_id
HAVING COUNT(DISTINCT strftime('%Y-%m', purchased_at)) >= 3
ORDER BY user_id;
```

<!-- output -->
```text
user_id  active_months
-------  -------------
1        4
2        3
3        3
4        4
```

Users 1 and 4 have four months; user 3 has three (January, February and March); user 2 has three (January, February and April).

## 2.5 Warnings

### Warning 1: percentage change by integer division

```sql
SELECT 50 / 100 AS integer_division, 50 / 100.0 AS decimal_division, (150 - 100) / 100 AS growth_integer, 100.0 * (150 - 100) / 100 AS pct_scaled_first;
```

<!-- output -->
```text
integer_division  decimal_division  growth_integer  pct_scaled_first
----------------  ----------------  --------------  ----------------
0                 0.5               0               50
```

`50 / 100` is 0 in SQLite and Postgres because both numbers are integers. `(150 - 100) / 100` is also 0, so a growth from 100 to 150 comes out as 0 instead of 0.5. With `100.0 *` first, the same growth is 50.0 percent. Multiply by `100.0` (a decimal) before dividing, or cast one side. In BigQuery `/` always returns a decimal, which hides the bug until you move engines.

### Warning 2: `LAG` is the previous row, not the previous month

Shown in 2.3: user 2 appears as a three-month streak because March is absent. This is the central trap of the "three months in a row" question. The fix is a month index check, or a calendar join.

Another way to see how many rows would be falsely accepted:

```sql
WITH lagged AS (
  SELECT user_id, month, spend,
         LAG(spend, 1) OVER (PARTITION BY user_id ORDER BY month) AS prev1,
         LAG(spend, 2) OVER (PARTITION BY user_id ORDER BY month) AS prev2
  FROM user_month
)
SELECT COUNT(*) AS rows_flagged_by_naive_query FROM lagged WHERE spend > prev1 AND prev1 > prev2;
```

<!-- output -->
```text
rows_flagged_by_naive_query
---------------------------
4
```

Four rows are flagged, while the correct answer has three. The incorrect row is user 2, April.

### Warning 3: month labels that do not sort or mix years

`strftime('%m', ...)` without the year buckets January 2025 with January 2026. And month labels built by hand without zero padding sort wrongly as text:

```sql
SELECT label FROM (SELECT '2025-9' AS label UNION ALL SELECT '2025-10' UNION ALL SELECT '2025-11') ORDER BY label;
```

<!-- output -->
```text
label
-------
2025-10
2025-11
2025-9
```

`2025-10` and `2025-11` sort before `2025-9` as text, because `1` comes before `9`. Always use zero-padded `YYYY-MM` (`%Y-%m`) or a real date.

### Warning 4: a rolling average over rows with missing periods

Shown in 2.2: on 6 March the three-row average used 3, 4 and 6 March. Use a calendar table (which adds zeros) or a `RANGE` frame on a numeric day, and decide whether a missing day counts as zero.

## Level 2 self-check

- Can you write a monthly bucket in SQLite and in Postgres?
- Can you say how many months `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` covers, and when that is wrong?
- Can you explain why the chained-`LAG` answer for "three months in a row" is wrong when a month is missing, and fix it?
- Can you say when to use `HAVING` and when `WHERE`?

---

# Level 3: Senior / Lead

Goal: general run detection, cumulative totals that reset (two ways), and ledger-style in-and-out totals per account. Each ends with a check on a small table.

## 3.1 Run detection with a row-number difference

A **run** is a maximal stretch of consecutive rows with the same property. The trick: number all rows in order (`rn_all`), number rows within each property value (`rn_in_group`), and subtract. Rows in the same run share the same difference, because both counters go up by one together; a break changes only one of them.

Example: runs of days where net savings were positive or negative.

```sql
CREATE TABLE daily_net (d TEXT PRIMARY KEY, net REAL);
INSERT INTO daily_net VALUES
  ('2025-03-01', 10), ('2025-03-02', 5), ('2025-03-03', -3), ('2025-03-04', -8),
  ('2025-03-05', -1), ('2025-03-06', 7), ('2025-03-07', 2), ('2025-03-08', -4);

WITH signed AS (
  SELECT d, net, CASE WHEN net >= 0 THEN 'up' ELSE 'down' END AS sign FROM daily_net
),
numbered AS (
  SELECT d, sign,
         ROW_NUMBER() OVER (ORDER BY d) AS rn_all,
         ROW_NUMBER() OVER (PARTITION BY sign ORDER BY d) AS rn_sign
  FROM signed
)
SELECT sign, MIN(d) AS run_start, MAX(d) AS run_end, COUNT(*) AS run_length, rn_all - rn_sign AS run_key
FROM numbered
GROUP BY sign, rn_all - rn_sign
ORDER BY run_start;
```

<!-- output -->
```text
sign  run_start   run_end     run_length  run_key
----  ----------  ----------  ----------  -------
up    2025-03-01  2025-03-02  2           0
down  2025-03-03  2025-03-05  3           2
up    2025-03-06  2025-03-07  2           3
down  2025-03-08  2025-03-08  1           4
```

Hand check on 8 days: up, up, down, down, down, up, up, down. The runs are: up (2 days), down (3), up (2), down (1). The output matches. Note that `run_key` values are only unique **within** a sign, which is why we group by both.

Consecutive **days** is the same idea with a date: day minus a row number (or `julianday(d) - rn`) is constant within a streak. For logins, per user, over distinct login days:

```sql
WITH days AS (
  SELECT DISTINCT user_id, date(login_at) AS d FROM activity
),
numbered AS (
  SELECT user_id, d, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY d) AS rn FROM days
)
SELECT user_id, MIN(d) AS streak_start, MAX(d) AS streak_end, COUNT(*) AS days
FROM numbered
GROUP BY user_id, date(d, '-' || rn || ' days')
ORDER BY user_id, streak_start;
```

<!-- output -->
```text
user_id  streak_start  streak_end  days
-------  ------------  ----------  ----
1        2025-03-01    2025-03-03  3
1        2025-03-06    2025-03-06  1
2        2025-03-01    2025-03-01  1
2        2025-03-03    2025-03-03  1
3        2025-03-02    2025-03-02  1
3        2025-03-04    2025-03-04  1
```

User 1 logged in on 1, 2, 3 and 6 March: a 3-day streak and a 1-day streak. User 2: 1 March, then 3 March: two streaks of 1. User 3: 2 March, then 4 March. The `SELECT DISTINCT` is essential (Warning 1 below).

## 3.2 Cumulative total that resets: on a flag

The first kind of reset: the table says where a new cycle begins (a statement period, a new cashback cycle). Sum within each cycle.

```sql
CREATE TABLE cashback (seq INTEGER PRIMARY KEY, amount REAL, new_cycle INTEGER);
INSERT INTO cashback VALUES
  (1, 10, 0), (2, 20, 0), (3, 30, 0),
  (4, 40, 1), (5, 50, 0),
  (6,  5, 1), (7,  5, 0);
```

Idea: a running sum of the reset flag gives each row a **cycle number**; then sum within each cycle.

```sql
WITH cycles AS (
  SELECT seq, amount,
         SUM(new_cycle) OVER (ORDER BY seq) AS cycle_no
  FROM cashback
)
SELECT seq, amount, cycle_no,
       SUM(amount) OVER (PARTITION BY cycle_no ORDER BY seq) AS cycle_running
FROM cycles
ORDER BY seq;
```

<!-- output -->
```text
seq  amount  cycle_no  cycle_running
---  ------  --------  -------------
1    10      0         10
2    20      0         30
3    30      0         60
4    40      1         40
5    50      1         90
6    5       2         5
7    5       2         10
```

Hand check: cycle 0 is rows 1 to 3: 10, 30, 60. Cycle 1 starts at row 4: 40, 90. Cycle 2 starts at row 6: 5, 10. The output matches. This is the "window plus islands" pattern: one window to label the islands, a second window to sum inside each. Note the first cycle gets number 0 because it starts with flag 0; that is fine as a label.

## 3.3 Cumulative total that resets: when the reset depends on the running value

The second kind: reset when the running total reaches a threshold. Example: a savings goal. Every time the running total reaches 100 or more, the goal is paid out and the counter restarts from 0 (the next deposit starts a new count).

The reset decision depends on the running total, which itself depends on earlier resets. A window function cannot see its own previous output, so this cannot be a pure window query. Use a **recursive CTE**: it computes row `n+1` from row `n`.

```sql
CREATE TABLE goal_deposits (seq INTEGER PRIMARY KEY, amount REAL);
INSERT INTO goal_deposits VALUES (1, 40), (2, 30), (3, 50), (4, 20), (5, 90), (6, 10);

WITH RECURSIVE run(seq, amount, running, hit) AS (
  SELECT seq, amount, amount, CASE WHEN amount >= 100 THEN 1 ELSE 0 END
  FROM goal_deposits WHERE seq = 1
  UNION ALL
  SELECT g.seq, g.amount,
         CASE WHEN r.hit = 1 THEN g.amount ELSE r.running + g.amount END,
         CASE WHEN (CASE WHEN r.hit = 1 THEN g.amount ELSE r.running + g.amount END) >= 100 THEN 1 ELSE 0 END
  FROM run r
  JOIN goal_deposits g ON g.seq = r.seq + 1
)
SELECT seq, amount, running, hit FROM run ORDER BY seq;
```

<!-- output -->
```text
seq  amount  running  hit
---  ------  -------  ---
1    40      40       0
2    30      70       0
3    50      120      1
4    20      20       0
5    90      110      1
6    10      10       0
```

Read it as a loop. The first (anchor) part starts at `seq = 1`. The recursive part takes the previous result row `r` and the next deposit `g`: if the previous row was a hit, the counter restarts at this deposit's amount, otherwise it adds to the running total. Then it flags a hit when the new total reaches 100.

Hand check: 40, 70, then 70 + 50 = 120 (hit, payout), then restart: 20, then 20 + 90 = 110 (hit), then restart: 10. The output is 40, 70, 120, 20, 110, 10 with hits at seq 3 and 5.

Costs and limits to mention: the recursion goes one row at a time, so it is slow for millions of rows; it needs a gap-free sequence number (`seq + 1`) per partition (create one with `ROW_NUMBER` if you need); and per-user versions need the user in the join (`g.user_id = r.user_id`). Syntax is `WITH RECURSIVE` in SQLite, Postgres and MySQL 8; some engines such as SQL Server omit the word `RECURSIVE`.

```sql
-- skip
-- SQL Server style: no RECURSIVE keyword, and UNION ALL the same way
WITH run(seq, amount, running, hit) AS (
  SELECT seq, amount, amount, CASE WHEN amount >= 100 THEN 1 ELSE 0 END FROM goal_deposits WHERE seq = 1
  UNION ALL
  SELECT g.seq, g.amount,
         CASE WHEN r.hit = 1 THEN g.amount ELSE r.running + g.amount END,
         CASE WHEN CASE WHEN r.hit = 1 THEN g.amount ELSE r.running + g.amount END >= 100 THEN 1 ELSE 0 END
  FROM run r JOIN goal_deposits g ON g.seq = r.seq + 1
)
SELECT * FROM run ORDER BY seq;
```

## 3.4 Ledger-style totals: "payments received" per account

A **ledger** row such as "account 1 sends 100 to account 2" affects two accounts: it is money out for the sender and money in for the receiver. The goal: for each account, total received, total sent, and net.

Two good approaches. Approach A: turn every transfer into two signed rows (one per side) with `UNION ALL`, then group.

```sql
CREATE TABLE accounts (account_id INTEGER PRIMARY KEY, owner TEXT);
INSERT INTO accounts VALUES (1, 'Ana'), (2, 'Ben'), (3, 'Cleo'), (4, 'Dev'), (5, 'Eli');

CREATE TABLE transfers (transfer_id INTEGER PRIMARY KEY, from_account INTEGER, to_account INTEGER, amount REAL);
INSERT INTO transfers VALUES
  (1, 1, 2, 100),
  (2, 2, 3,  40),
  (3, 3, 3,  25),
  (4, 1, 3,  60),
  (5, 4, 99, 10),
  (6, 99, 1, 15);

WITH movements AS (
  SELECT to_account   AS account_id,  amount AS received, 0      AS sent FROM transfers
  UNION ALL
  SELECT from_account AS account_id,  0      AS received, amount AS sent FROM transfers
)
SELECT a.account_id, a.owner,
       COALESCE(SUM(m.received), 0) AS received,
       COALESCE(SUM(m.sent), 0)     AS sent,
       COALESCE(SUM(m.received), 0) - COALESCE(SUM(m.sent), 0) AS net
FROM accounts a
LEFT JOIN movements m ON m.account_id = a.account_id
GROUP BY a.account_id, a.owner
ORDER BY a.account_id;
```

<!-- output -->
```text
account_id  owner  received  sent  net
----------  -----  --------  ----  ----
1           Ana    15        160   -145
2           Ben    100       40    60
3           Cleo   125       25    100
4           Dev    0         10    -10
5           Eli    0         0     0
```

Hand check, account by account:

- Account 1 (Ana): sent 100 and 60, received 15 from outside: net 15 - 160 = -145.
- Account 2 (Ben): received 100, sent 40: net +60.
- Account 3 (Cleo): received 40, 60 and 25 (her own transfer to herself), sent 25 (the same transfer): received 125, sent 25, net +100. The self-transfer adds 25 to both columns and nothing to the net.
- Account 4 (Dev): sent 10 to account 99, received nothing: net -10.
- Account 5 (Eli): no movements at all. `LEFT JOIN` from `accounts` keeps Eli with zeros.

**Check with an invariant.** Money is conserved inside the system, so the sum of net over all accounts should be zero, except for the money that crossed the boundary through accounts outside our table (account 99):

```sql
SELECT
  (SELECT SUM(received) - SUM(sent) FROM (
     SELECT to_account AS account_id, amount AS received, 0 AS sent FROM transfers WHERE to_account IN (SELECT account_id FROM accounts)
     UNION ALL
     SELECT from_account, 0, amount FROM transfers WHERE from_account IN (SELECT account_id FROM accounts)
  )) AS sum_of_nets,
  (SELECT COALESCE(SUM(amount), 0) FROM transfers WHERE from_account NOT IN (SELECT account_id FROM accounts)) -
  (SELECT COALESCE(SUM(amount), 0) FROM transfers WHERE to_account   NOT IN (SELECT account_id FROM accounts)) AS net_from_outside;
```

<!-- output -->
```text
sum_of_nets  net_from_outside
-----------  ----------------
5            5
```

Both are 5: 15 came in from the outside and 10 went out, so our accounts together gained 5. If the two numbers disagreed, a transfer would be double counted or lost.

Approach B: aggregate each direction separately and join. This avoids building the union and makes the logic of "in" and "out" explicit:

```sql
WITH inbound AS (
  SELECT to_account AS account_id, SUM(amount) AS received FROM transfers GROUP BY to_account
),
outbound AS (
  SELECT from_account AS account_id, SUM(amount) AS sent FROM transfers GROUP BY from_account
)
SELECT a.account_id,
       COALESCE(i.received, 0) AS received,
       COALESCE(o.sent, 0) AS sent,
       COALESCE(i.received, 0) - COALESCE(o.sent, 0) AS net
FROM accounts a
LEFT JOIN inbound i ON i.account_id = a.account_id
LEFT JOIN outbound o ON o.account_id = a.account_id
ORDER BY a.account_id;
```

<!-- output -->
```text
account_id  received  sent  net
----------  --------  ----  ----
1           15        160   -145
2           100       40    60
3           125       25    100
4           0         10    -10
5           0         0     0
```

Same result. Each side is aggregated to one row per account **before** joining, so there is no fan-out. Write down what a self-transfer should mean for the business: here it is received and sent, net zero. Some teams exclude self-transfers entirely (`WHERE from_account <> to_account`); that is a definition to agree on.

## 3.5 Checking each answer on a 6-row table

A habit worth having: before trusting a pattern on the real table, run it on 6 rows where you know the answer. For each pattern in this lesson:

- Month-over-month: 3 months, one with zero. Expect `NULL`, a number, `NULL`.
- Top-N: 5 balances with a tie. Count the rows you expect for both tie rules.
- n-th purchase: one user with exactly two purchases. Expect no row.
- Three months in a row: one user with a missing month between rising values. Expect no row.
- Runs: 6 rows with alternating signs. Expect 6 runs of length 1.
- Reset: a table where the threshold is hit exactly (equal, not above). Does it reset?
- Ledger: add a self-transfer and an external account. Check the invariant.

```sql
CREATE TABLE tiny_ledger (id INTEGER, src TEXT, dst TEXT, amt REAL);
INSERT INTO tiny_ledger VALUES (1, 'a', 'b', 10), (2, 'b', 'a', 4), (3, 'a', 'a', 7), (4, 'c', 'a', 1), (5, 'b', 'c', 2), (6, 'x', 'c', 3);

WITH m AS (
  SELECT dst AS acct, amt AS received, 0 AS sent FROM tiny_ledger
  UNION ALL
  SELECT src, 0, amt FROM tiny_ledger
)
SELECT acct, SUM(received) AS received, SUM(sent) AS sent, SUM(received) - SUM(sent) AS net
FROM m
WHERE acct IN ('a', 'b', 'c')
GROUP BY acct
ORDER BY acct;
```

<!-- output -->
```text
acct  received  sent  net
----  --------  ----  ---
a     12        17    -5
b     10        6     4
c     5         1     4
```

Hand check: account `a` received 4 + 7 + 1 = 12 and sent 10 + 7 = 17, net -5. Account `b` received 10 and sent 4 + 2 = 6, net +4. Account `c` received 2 + 3 = 5 and sent 1, net +4. Check by hand against the table; the sum of nets is 3, which equals the 3 that came in from the outside account `x`.

## 3.6 Warnings

### Warning 1: duplicates break the row-number difference

The trick assumes one row per period. If one user logs in twice on the same day and you number the raw rows, the numbering outruns the calendar and one streak splits.

```sql
WITH numbered AS (
  SELECT user_id, date(login_at) AS d,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY login_at) AS rn
  FROM activity
  WHERE user_id = 1
)
SELECT MIN(d) AS streak_start, MAX(d) AS streak_end, COUNT(*) AS rows_in_group
FROM numbered
GROUP BY date(d, '-' || rn || ' days')
ORDER BY streak_start;
```

<!-- output -->
```text
streak_start  streak_end  rows_in_group
------------  ----------  -------------
2025-03-01    2025-03-03  3
2025-03-01    2025-03-01  1
2025-03-06    2025-03-06  1
```

User 1's real days are 1, 2, 3 and 6 March (a three-day streak and a one-day streak). Because 1 March has two login rows, the output has three groups with 3, 1 and 1 rows: the 1 to 3 March streak is reported with three rows, a stray group holds the second 1 March row, and the real streak and the extra group overlap in dates. It counts rows instead of days. Fix: `SELECT DISTINCT user_id, date(login_at)` first, or number with `DENSE_RANK` over the date.

### Warning 2: a threshold reset done with modulo or floor division

The tempting shortcut for the savings-goal reset is `running_total % 100`. It treats the overshoot as carried over and ignores that the counter restarts.

```sql
SELECT seq, amount,
       SUM(amount) OVER (ORDER BY seq) AS plain_running,
       SUM(amount) OVER (ORDER BY seq) % 100 AS modulo_running
FROM goal_deposits
ORDER BY seq;
```

<!-- output -->
```text
seq  amount  plain_running  modulo_running
---  ------  -------------  --------------
1    40      40             40
2    30      70             70
3    50      120            20
4    20      140            40
5    90      230            30
6    10      240            40
```

The modulo column goes 40, 70, 20, 40, 30, 40; the true reset-on-hit sequence from 3.3 is 40, 70, 120, 20, 110, 10. They disagree from row 3: the modulo version "hits" at 100 and keeps the 20 overshoot, while the rule says the counter restarts. Window functions alone cannot express "restart depends on my own previous output". Use the recursive CTE, and write the rule down (is the overshoot carried over or discarded?).

### Warning 3: ledger joined on `from OR to` double counts

A single join with `OR` seems to give "all transfers of this account":

```sql
SELECT a.account_id, SUM(t.amount) AS touched
FROM accounts a
JOIN transfers t ON t.from_account = a.account_id OR t.to_account = a.account_id
GROUP BY a.account_id
ORDER BY a.account_id;
```

<!-- output -->
```text
account_id  touched
----------  -------
1           175
2           140
3           125
4           10
```

This sums money in and money out together as a single positive number. It also counts the self-transfer once, so Cleo's `touched` of 125 mixes received and sent, and tells you nothing about the net. Eli (account 5) vanishes entirely because the inner join drops accounts with no transfers. A real "net per account" needs signs. Fix: two signed rows per transfer (3.4), or two aggregated sides joined to the account table.

### Warning 4: a running total with a tied `ORDER BY`

If the flag-reset cycle number or the running sum is computed `ORDER BY` a column that has ties, the default frame treats tied rows as peers and gives them the same running value. Order by a unique key (`seq`) or give the frame in `ROWS` explicitly.

```sql
CREATE TABLE tied (id INTEGER, ts TEXT, amount REAL);
INSERT INTO tied VALUES (1, '2025-01-01', 10), (2, '2025-01-01', 20), (3, '2025-01-02', 5);

SELECT id, ts, amount,
       SUM(amount) OVER (ORDER BY ts) AS default_frame,
       SUM(amount) OVER (ORDER BY ts, id) AS unique_order
FROM tied
ORDER BY id;
```

<!-- output -->
```text
id  ts          amount  default_frame  unique_order
--  ----------  ------  -------------  ------------
1   2025-01-01  10      30             10
2   2025-01-01  20      30             30
3   2025-01-02  5       35             35
```

With the default frame, rows 1 and 2 are peers (same `ts`), so both show 30. With a unique order they show 10 and 30.

## Level 3 self-check

- Can you explain the row-number difference in one sentence, and why you group by the property as well?
- Can you reset a running total on a flag, with two window functions?
- Can you say why a threshold-based reset needs a recursive CTE?
- Can you produce received, sent and net per account, including accounts with no movements and self-transfers?
- Can you state an invariant to check a ledger query?

---

# Say it out loud (60-90 seconds)

"I would first fix the grain and the definition. For month-over-month I build a monthly table, use LAG for the previous month, and divide by NULLIF of the previous value so that a zero month gives NULL instead of an error. For top three per group I ask whether ties count: DENSE_RANK keeps ties, ROW_NUMBER gives an exact count. For 'grew three months in a row' I chain LAG, but LAG is the previous row, not the previous month, so I also check that the month index differs by exactly two; otherwise a missing month creates a false positive. For streaks I use the row-number difference on deduplicated days. For a total that resets on a flag, I label cycles with a running sum of the flag, then sum within each cycle; when the reset depends on the running value itself, I use a recursive CTE. For account ledgers I turn each transfer into signed in and out rows and check that the nets sum to the money that crossed the system boundary. Then I verify on a six-row table."

---

# Practice ladder

Each exercise creates its own tables, so solutions can be run independently.

## Easy 1: month-over-month percent with a zero month

Using `ex_mom(month, total)`, return the percent change vs the previous month, `NULL` when the previous month is zero or missing.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_mom (month TEXT, total REAL);
INSERT INTO ex_mom VALUES ('2025-01', 200), ('2025-02', 0), ('2025-03', 30), ('2025-04', 45);

SELECT month, total,
       ROUND(100.0 * (total - LAG(total) OVER (ORDER BY month)) / NULLIF(LAG(total) OVER (ORDER BY month), 0), 1) AS pct_change
FROM ex_mom
ORDER BY month;
```

<!-- output -->
```text
month    total  pct_change
-------  -----  ----------
2025-01  200    NULL
2025-02  0      -100
2025-03  30     NULL
2025-04  45     50
```

January: no previous month, `NULL`. February: (0 - 200) / 200 = -100.0. March: previous is 0, so `NULL`. April: (45 - 30) / 30 = 50.0. Four rows, two `NULL`s from the first month and from the zero denominator, as expected.

</details>

## Easy 2: daily logins and daily active users

Using `ex_log(user_id, ts)`, return per day the number of logins and the number of distinct users.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_log (user_id INTEGER, ts TEXT);
INSERT INTO ex_log VALUES (1, '2025-02-01 09:00:00'), (1, '2025-02-01 21:00:00'), (2, '2025-02-01 10:00:00'), (2, '2025-02-02 10:00:00');

SELECT date(ts) AS day, COUNT(*) AS logins, COUNT(DISTINCT user_id) AS users
FROM ex_log
GROUP BY date(ts)
ORDER BY day;
```

<!-- output -->
```text
day         logins  users
----------  ------  -----
2025-02-01  3       2
2025-02-02  1       1
```

1 February: 3 logins, 2 users. 2 February: 1 login, 1 user. The totals check: 4 rows in the table, 3 + 1 = 4 logins.

</details>

## Medium 1: the third purchase, with a tie-break

Using `ex_buy(buy_id, user_id, ts, amount)`, return each user's third purchase. Two purchases of user 1 share a timestamp.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_buy (buy_id INTEGER, user_id INTEGER, ts TEXT, amount REAL);
INSERT INTO ex_buy VALUES
  (1, 1, '2025-01-01 10:00:00', 5),
  (2, 1, '2025-01-02 10:00:00', 6),
  (4, 1, '2025-01-03 10:00:00', 8),
  (3, 1, '2025-01-03 10:00:00', 7),
  (5, 2, '2025-01-01 10:00:00', 9),
  (6, 2, '2025-01-05 10:00:00', 4);

WITH n AS (
  SELECT buy_id, user_id, ts, amount,
         ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts, buy_id) AS nth
  FROM ex_buy
)
SELECT user_id, buy_id, amount FROM n WHERE nth = 3 ORDER BY user_id;
```

<!-- output -->
```text
user_id  buy_id  amount
-------  ------  ------
1        3       7
```

User 1's purchases in order are 1, 2, 3, 4 (ties on the timestamp are broken by `buy_id`), so the third is purchase 3 with amount 7. User 2 has only two purchases and does not appear. Without `buy_id` in the order, the answer could be purchase 3 or 4.

</details>

## Medium 2: three months in a row, with a missing month

Using `ex_sp(user_id, month, spend)`, list users and months where spend is higher than last month, which was higher than the month before, with all three months consecutive.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_sp (user_id INTEGER, month TEXT, spend REAL);
INSERT INTO ex_sp VALUES
  (1, '2025-01', 10), (1, '2025-02', 20), (1, '2025-03', 30),
  (2, '2025-01', 10), (2, '2025-02', 20), (2, '2025-04', 30),
  (3, '2024-11', 5),  (3, '2024-12', 6),  (3, '2025-01', 7);

WITH idx AS (
  SELECT user_id, month, spend,
         CAST(substr(month, 1, 4) AS INTEGER) * 12 + CAST(substr(month, 6, 2) AS INTEGER) AS m
  FROM ex_sp
),
l AS (
  SELECT user_id, month, spend, m,
         LAG(spend, 1) OVER (PARTITION BY user_id ORDER BY m) AS p1,
         LAG(spend, 2) OVER (PARTITION BY user_id ORDER BY m) AS p2,
         LAG(m, 2)     OVER (PARTITION BY user_id ORDER BY m) AS m2
  FROM idx
)
SELECT user_id, month FROM l
WHERE spend > p1 AND p1 > p2 AND m - m2 = 2
ORDER BY user_id, month;
```

<!-- output -->
```text
user_id  month
-------  -------
1        2025-03
3        2025-01
```

Users 1 (March) and 3 (January 2025, across a year boundary) qualify. User 2 does not: at April the row two back is January, which is three months earlier, so `m - m2 = 3`. User 3 shows why the month index uses `year * 12 + month`: comparing month numbers alone would see 11, 12, 1 and fail.

</details>

## Senior 1: reset a running total on a flag, and check it

Using `ex_cyc(seq, amount, flag)`, compute a running sum that restarts on rows with `flag = 1`. Add a check that each cycle's last running value equals the cycle total.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_cyc (seq INTEGER PRIMARY KEY, amount REAL, flag INTEGER);
INSERT INTO ex_cyc VALUES (1, 3, 0), (2, 4, 0), (3, 10, 1), (4, 1, 0), (5, 2, 1), (6, 8, 0);

WITH c AS (
  SELECT seq, amount, SUM(flag) OVER (ORDER BY seq) AS cyc FROM ex_cyc
),
r AS (
  SELECT seq, amount, cyc, SUM(amount) OVER (PARTITION BY cyc ORDER BY seq) AS running FROM c
)
SELECT seq, amount, cyc, running FROM r ORDER BY seq;

-- verification: the maximum running value per cycle equals the cycle total (amounts are positive)
WITH c AS (
  SELECT seq, amount, SUM(flag) OVER (ORDER BY seq) AS cyc FROM ex_cyc
)
SELECT cyc, SUM(amount) AS cycle_total
FROM c
GROUP BY cyc
ORDER BY cyc;
```

<!-- output -->
```text
seq  amount  cyc  running
---  ------  ---  -------
1    3       0    3
2    4       0    7
3    10      1    10
4    1       1    11
5    2       2    2
6    8       2    10

cyc  cycle_total
---  -----------
0    7
1    11
2    10
```

Cycle 0: 3, 7. Cycle 1: 10, 11. Cycle 2: 2, 10. The totals 7, 11 and 10 equal the last running value of each cycle.

</details>

## Senior 2: reset when the total reaches a threshold

Using `ex_goal(seq, amount)` and a target of 50, compute the running total that restarts after it reaches 50 or more. Report the sequence numbers where a payout happens.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_goal (seq INTEGER PRIMARY KEY, amount REAL);
INSERT INTO ex_goal VALUES (1, 20), (2, 15), (3, 25), (4, 50), (5, 10), (6, 10), (7, 30);

WITH RECURSIVE run(seq, running, hit) AS (
  SELECT seq, amount, CASE WHEN amount >= 50 THEN 1 ELSE 0 END FROM ex_goal WHERE seq = 1
  UNION ALL
  SELECT g.seq,
         CASE WHEN r.hit = 1 THEN g.amount ELSE r.running + g.amount END,
         CASE WHEN (CASE WHEN r.hit = 1 THEN g.amount ELSE r.running + g.amount END) >= 50 THEN 1 ELSE 0 END
  FROM run r JOIN ex_goal g ON g.seq = r.seq + 1
)
SELECT seq, running, hit FROM run ORDER BY seq;
```

<!-- output -->
```text
seq  running  hit
---  -------  ---
1    20       0
2    35       0
3    60       1
4    50       1
5    10       0
6    20       0
7    50       1
```

By hand: 20, 35, 60 (hit at seq 3), then restart: 50 (hit at seq 4, the deposit alone reaches the target), then 10, 20, 50 (hit at seq 7: 10 + 10 + 30). The payouts are at seq 3, 4 and 7. The edge case to state out loud: a single deposit that meets the target resets by itself, and a total that lands exactly on 50 counts as a hit (`>=`).

</details>

## Senior 3: net per account with a self-transfer and an outside account

Using `ex_tx(id, src, dst, amt)` and `ex_acc(acc)`, return received, sent and net per account, including an account with no movements, and prove the nets add up to the money crossing the boundary.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE ex_acc (acc TEXT PRIMARY KEY);
INSERT INTO ex_acc VALUES ('p'), ('q'), ('r');
CREATE TABLE ex_tx (id INTEGER, src TEXT, dst TEXT, amt REAL);
INSERT INTO ex_tx VALUES (1, 'p', 'q', 30), (2, 'q', 'q', 5), (3, 'ext', 'p', 12), (4, 'q', 'ext', 9);

WITH inbound AS (SELECT dst AS acc, SUM(amt) AS received FROM ex_tx GROUP BY dst),
     outbound AS (SELECT src AS acc, SUM(amt) AS sent FROM ex_tx GROUP BY src)
SELECT a.acc,
       COALESCE(i.received, 0) AS received,
       COALESCE(o.sent, 0) AS sent,
       COALESCE(i.received, 0) - COALESCE(o.sent, 0) AS net
FROM ex_acc a
LEFT JOIN inbound i ON i.acc = a.acc
LEFT JOIN outbound o ON o.acc = a.acc
ORDER BY a.acc;

-- verification: sum of nets should equal money in from outside minus money out to outside
SELECT
  (SELECT COALESCE(SUM(amt), 0) FROM ex_tx WHERE src = 'ext') - (SELECT COALESCE(SUM(amt), 0) FROM ex_tx WHERE dst = 'ext') AS crossing;
```

<!-- output -->
```text
acc  received  sent  net
---  --------  ----  ---
p    12        30    -18
q    35        14    21
r    0         0     0

crossing
--------
3
```

Account p: received 12, sent 30, net -18. Account q: received 30 + 5 = 35, sent 5 + 9 = 14, net +21 (the self-transfer adds 5 to both sides). Account r: all zeros. The sum of nets is -18 + 21 + 0 = 3, and the crossing is 12 - 9 = 3.

</details>

## Explain it to an interviewer

"Your 'users whose spend grew three months in a row' query returns a user with a gap in the middle. What happened and how do you prevent it?" A good answer: `LAG` reads the previous row in the user's list, not the previous calendar month; a missing month makes two non-adjacent months look adjacent. Prevent it by adding a month index and requiring consecutive differences, or by joining to a calendar and treating a missing month as zero (or as "not eligible"), depending on the business rule. Then test with a user who skips a month.

---

# Cheat sheet

- Month-over-month: `x - LAG(x) OVER (ORDER BY m)`; percent: `100.0 * (x - LAG(x)) / NULLIF(LAG(x), 0)`. First row is `NULL`.
- Top-N per group: window in a CTE, filter outside. `DENSE_RANK` keeps ties (distinct values), `ROW_NUMBER` gives an exact count; add a tie-break.
- n-th per user: `ROW_NUMBER() OVER (PARTITION BY user ORDER BY ts, id) = n`. Users with fewer rows are absent.
- Daily logins: `COUNT(*)` vs `COUNT(DISTINCT user_id)`; days with no activity do not appear.
- Month bucket: SQLite `strftime('%Y-%m', ts)`, Postgres `DATE_TRUNC('month', ts)`, BigQuery `DATE_TRUNC(DATE(ts), MONTH)`.
- Rolling average over rows only equals "last N periods" when no period is missing. Use a calendar.
- Three months in a row: `spend > LAG1 AND LAG1 > LAG2` plus a month-index check (`m - LAG(m, 2) = 2`).
- Runs: `ROW_NUMBER() OVER (ORDER BY t) - ROW_NUMBER() OVER (PARTITION BY property ORDER BY t)` is constant within a run. Dedupe periods first.
- Reset on a flag: `SUM(flag) OVER (ORDER BY seq)` labels cycles; `SUM(x) OVER (PARTITION BY cycle ORDER BY seq)` sums within.
- Reset on a threshold: recursive CTE (`WITH RECURSIVE`), one row from the previous; define `>=` and overshoot.
- Ledger: two signed rows per transfer (`UNION ALL`) or two aggregated sides; `LEFT JOIN` from `accounts`; decide on self-transfers; check that nets sum to the boundary flow.
- Always check on a 6-row table with a tie, a gap, a zero and a self-transfer.
