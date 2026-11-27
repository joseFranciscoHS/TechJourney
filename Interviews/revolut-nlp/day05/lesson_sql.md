# Lesson: SQL time windows, cohorts, retention and KPI measurement

This lesson is self-contained. Every table is created inside the lesson and every query output shown was produced by running it in SQLite 3.45. The ideas carry over to Postgres, MySQL and BigQuery; where the syntax differs, a clearly marked block shows the other dialect (those blocks are not executed).

**Who it is for:** you, preparing for a data-science SQL interview that asks "users who spent more than X in their first 7 days", "week-1 retention", "DAU / MAU", or "find suspicious card activity". It starts from a date filter and ends with how a senior person fixes definitions, handles late data and checks one row by hand.

**Example world:** a mobile game. `players` sign up. They `purchases` things (in-app purchases) and open the game (`logins`). Later sections add a subscription table and a card-payments table.

## Why this gets asked

"Metric" questions look easy ("how many players spent more than 60 in their first week?") and are full of silent choices: what counts as day 0, is the end of the range included, which time zone, what to do with a NULL amount, and who is in the denominator. The interviewer is checking that you:

1. Say the definitions out loud before writing the query.
2. Use half-open time ranges (`>= start AND < end`) so ranges never overlap or leave gaps.
3. Keep players who have zero qualifying rows (left join, filter in `ON`).
4. Know the denominator of every ratio.
5. Verify one player by hand.

A strong answer sounds like: "I will define the first 7 days as the 168 hours starting at the signup timestamp, start inclusive and end exclusive, all in UTC. A NULL amount is ignored in the sum. I start from players and left join, so players with no purchases still appear. Let me check player 2 by hand."

## Glossary

- **Cohort:** a group of users who share a starting event, usually the signup day or week.
- **Retention (day N):** share of a cohort that came back (did some defined activity) N days after signing up.
- **Half-open range:** `[start, end)`: includes `start`, excludes `end`. In SQL: `ts >= start AND ts < end`.
- **Closed range / `BETWEEN`:** `BETWEEN a AND b` includes both ends. On timestamps this causes off-by-one problems.
- **Day 0:** the signup day. "Day 1" is the next day. Some teams call the signup day "day 1"; always state it.
- **Denominator:** the group you divide by. "Retention" = retained / cohort size. Changing the denominator changes the meaning.
- **Mature cohort:** a cohort old enough that the metric can be fully observed (a day-30 metric needs 30 days of data after signup).
- **Conditional aggregation:** `SUM(CASE WHEN condition THEN value END)` computes several slices in one pass.
- **DAU / WAU / MAU:** distinct active users in a day / trailing 7 days / trailing 30 days. **Stickiness:** DAU divided by MAU.
- **ARPU / ARPPU:** average revenue per user (all users) / per paying user. Same numerator, different denominators.
- **Funnel:** an ordered list of steps; conversion is the share that reaches each step.
- **Late-arriving data:** events that happened earlier but reach the warehouse later, so a metric computed today may be restated tomorrow.
- **Window function:** an aggregate computed over related rows without collapsing them (`COUNT(*) OVER (...)`).
- **Self-join:** joining a table to itself (to compare a row with other rows of the same table).
- **Velocity check:** a fraud rule that counts events in a short period (more than N payments in 10 minutes).
- **Fan-out:** a join that repeats rows, inflating sums.

## The data used in this lesson

Timestamps are stored as text in the form `YYYY-MM-DD HH:MM:SS`, in **UTC**. This is how SQLite represents dates, and ISO text compares correctly as a string. Note the planted problems after the tables.

```sql
CREATE TABLE players (
  player_id     INTEGER PRIMARY KEY,
  country       TEXT,
  tz_offset_min INTEGER,   -- local offset from UTC in minutes (a fixed offset; see the time zone section)
  signed_up_at  TEXT       -- UTC
);

CREATE TABLE purchases (
  purchase_id  INTEGER PRIMARY KEY,
  player_id    INTEGER,
  amount       REAL,
  purchased_at TEXT        -- UTC
);

CREATE TABLE logins (
  login_id  INTEGER PRIMARY KEY,
  player_id INTEGER,
  login_at  TEXT,          -- when it happened, UTC
  loaded_at TEXT           -- when it reached the warehouse
);

INSERT INTO players VALUES
  (1,  'ES',  60, '2026-03-02 09:00:00'),
  (2,  'ES',  60, '2026-03-02 23:30:00'),
  (3,  'PT',   0, '2026-03-03 08:00:00'),
  (4,  'PL',  60, '2026-03-03 12:00:00'),
  (5,  'US',-300, '2026-03-04 02:00:00'),
  (6,  'JP', 540, '2026-03-04 20:00:00'),
  (7,  'ES',  60, '2026-03-09 10:00:00'),
  (8,  'PT',   0, '2026-03-09 18:00:00'),
  (9,  'PL',  60, '2026-03-10 07:00:00'),
  (10, 'US',-300, '2026-03-11 15:00:00'),
  (11, 'ES',  60, '2026-03-16 09:00:00'),
  (12, 'JP', 540, '2026-03-16 01:00:00');

INSERT INTO purchases VALUES
  (1,  1,  4.99, '2026-03-02 09:30:00'),
  (2,  1,  9.99, '2026-03-05 20:00:00'),
  (3,  1, 19.99, '2026-03-09 09:00:00'),
  (4,  1,  2.99, '2026-03-12 10:00:00'),
  (5,  2, 49.99, '2026-03-03 00:10:00'),
  (6,  2,  4.99, '2026-03-08 22:00:00'),
  (7,  2,  9.99, '2026-03-09 12:00:00'),
  (8,  3,  NULL, '2026-03-03 09:00:00'),
  (9,  3, 14.99, '2026-03-06 10:00:00'),
  (10, 5, 99.99, '2026-03-04 03:00:00'),
  (11, 5,  0.99, '2026-03-20 12:00:00'),
  (12, 6,  1.99, '2026-03-05 10:00:00'),
  (13, 6,  1.99, '2026-03-06 10:00:00'),
  (14, 6,  1.99, '2026-03-07 10:00:00'),
  (15, 7, 29.99, '2026-03-10 10:00:00'),
  (16, 7, 29.99, '2026-03-30 10:00:00'),
  (17, 8,  5.00, '2026-03-09 18:00:00'),
  (18, 10, 9.99, '2026-03-12 15:00:00'),
  (19, 11,59.99, '2026-03-17 09:00:00'),
  (20, 12, 0.99, '2026-03-16 01:00:00'),
  (21, 9,  3.99, '2026-03-16 00:00:00'),
  (22, 7,  1.00, '2026-03-09 09:00:00');

INSERT INTO logins VALUES
  (1, 1, '2026-03-02 11:00:00', '2026-03-02 11:00:00'),
  (2, 1, '2026-03-03 11:00:00', '2026-03-03 11:00:00'),
  (3, 1, '2026-03-04 11:00:00', '2026-03-04 11:00:00'),
  (4, 1, '2026-03-09 11:00:00', '2026-03-09 11:00:00'),
  (5, 1, '2026-03-10 11:00:00', '2026-03-10 11:00:00'),
  (6, 1, '2026-03-16 11:00:00', '2026-03-16 11:00:00'),
  (7, 2, '2026-03-02 12:00:00', '2026-03-02 12:00:00'),
  (8, 2, '2026-03-03 12:00:00', '2026-03-03 12:00:00'),
  (9, 2, '2026-03-10 12:00:00', '2026-03-10 12:00:00'),
  (10, 3, '2026-03-03 13:00:00', '2026-03-03 13:00:00'),
  (11, 3, '2026-03-04 13:00:00', '2026-03-04 13:00:00'),
  (12, 3, '2026-03-05 13:00:00', '2026-03-05 13:00:00'),
  (13, 3, '2026-03-06 13:00:00', '2026-03-06 13:00:00'),
  (14, 3, '2026-03-10 13:00:00', '2026-03-13 06:00:00'),
  (15, 3, '2026-03-17 13:00:00', '2026-03-17 13:00:00'),
  (16, 3, '2026-04-02 13:00:00', '2026-04-02 13:00:00'),
  (17, 4, '2026-03-03 14:00:00', '2026-03-03 14:00:00'),
  (18, 5, '2026-03-04 10:00:00', '2026-03-04 10:00:00'),
  (19, 5, '2026-03-05 10:00:00', '2026-03-05 10:00:00'),
  (20, 5, '2026-03-11 10:00:00', '2026-03-12 02:00:00'),
  (21, 6, '2026-03-04 11:00:00', '2026-03-04 11:00:00'),
  (22, 6, '2026-03-05 11:00:00', '2026-03-05 11:00:00'),
  (23, 6, '2026-03-06 11:00:00', '2026-03-06 11:00:00'),
  (24, 6, '2026-03-07 11:00:00', '2026-03-07 11:00:00'),
  (25, 7, '2026-03-09 12:00:00', '2026-03-09 12:00:00'),
  (26, 7, '2026-03-10 12:00:00', '2026-03-10 12:00:00'),
  (27, 7, '2026-03-11 12:00:00', '2026-03-11 12:00:00'),
  (28, 7, '2026-03-15 12:00:00', '2026-03-15 12:00:00'),
  (29, 7, '2026-03-16 12:00:00', '2026-03-16 12:00:00'),
  (30, 8, '2026-03-09 13:00:00', '2026-03-09 13:00:00'),
  (31, 9, '2026-03-10 14:00:00', '2026-03-10 14:00:00'),
  (32, 9, '2026-03-11 14:00:00', '2026-03-11 14:00:00'),
  (33, 10, '2026-03-11 10:00:00', '2026-03-11 10:00:00'),
  (34, 10, '2026-03-14 10:00:00', '2026-03-14 10:00:00'),
  (35, 10, '2026-03-18 10:00:00', '2026-03-18 10:00:00'),
  (36, 10, '2026-03-25 10:00:00', '2026-03-25 10:00:00'),
  (37, 11, '2026-03-16 11:00:00', '2026-03-16 11:00:00'),
  (38, 11, '2026-03-17 11:00:00', '2026-03-17 11:00:00'),
  (39, 11, '2026-03-18 11:00:00', '2026-03-18 11:00:00'),
  (40, 11, '2026-03-19 11:00:00', '2026-03-19 11:00:00'),
  (41, 11, '2026-03-20 11:00:00', '2026-03-20 11:00:00'),
  (42, 11, '2026-03-21 11:00:00', '2026-03-21 11:00:00'),
  (43, 11, '2026-03-22 11:00:00', '2026-03-22 11:00:00'),
  (44, 11, '2026-03-23 11:00:00', '2026-03-23 11:00:00'),
  (45, 11, '2026-03-30 11:00:00', '2026-03-30 11:00:00'),
  (46, 11, '2026-04-05 11:00:00', '2026-04-05 11:00:00'),
  (47, 12, '2026-03-16 12:00:00', '2026-03-16 12:00:00'),
  (48, 12, '2026-03-18 12:00:00', '2026-03-18 12:00:00');

SELECT COUNT(*) AS players FROM players;
SELECT COUNT(*) AS purchases, COUNT(amount) AS non_null_amounts FROM purchases;
SELECT COUNT(*) AS logins, MIN(login_at) AS first_login, MAX(login_at) AS last_login FROM logins;
```

<!-- output -->
```text
players
-------
12

purchases  non_null_amounts
---------  ----------------
22         21

logins  first_login          last_login
------  -------------------  -------------------
48      2026-03-02 11:00:00  2026-04-05 11:00:00
```

Things planted on purpose:

- Purchase 8 has a `NULL` amount (player 3).
- Purchase 3 happens exactly 7 days after player 1 signed up (09:00 on the 9th). Purchase 17 happens exactly at player 8's signup time. Purchase 22 is **before** player 7 signed up (a data problem to detect).
- Player 2 signs up at 23:30, so their day 0 is only 30 minutes long. Purchase 7 is about 11 and a half hours before the end of the 7-day window, but it falls on the 8th calendar day (day 7).
- Purchase 21 is at exactly midnight (`2026-03-16 00:00:00`), a classic boundary row.
- Player 4 never bought anything.
- Login 14 (player 3) and login 20 (player 5) arrived in the warehouse days after they happened (`loaded_at`).
- Player 11 has a login on 5 April, so the last day with data is 5 April.

Grain: `players` one row per player; `purchases` one row per purchase; `logins` one row per login event. A question like "spend in the first 7 days" has one output row per **player**.

---

# Level 1: Foundations

Goal: filter by date correctly and understand why half-open ranges are the default.

## 1.1 Filtering timestamps stored as text

ISO text sorts in time order, so `>=` and `<` work on it directly. To read "all purchases on 9 March", the end of the range is the **start of the next day**:

```sql
SELECT purchase_id, player_id, purchased_at
FROM purchases
WHERE purchased_at >= '2026-03-09'
  AND purchased_at <  '2026-03-10'
ORDER BY purchased_at, purchase_id;
```

<!-- output -->
```text
purchase_id  player_id  purchased_at
-----------  ---------  -------------------
3            1          2026-03-09 09:00:00
22           7          2026-03-09 09:00:00
7            2          2026-03-09 12:00:00
17           8          2026-03-09 18:00:00
```

Hand check from the table: purchases 3 (09:00), 22 (09:00), 7 (12:00) and 17 (18:00) happen on the 9th. Four rows. The comparison `purchased_at >= '2026-03-09'` works because `'2026-03-09 09:00:00'` is greater than `'2026-03-09'` (the longer string starts with the same characters).

## 1.2 The `BETWEEN` trap on timestamps

`BETWEEN a AND b` means `>= a AND <= b`. If you write the end as a date, you silently lose the whole last day, because `'2026-03-09 09:00:00'` is greater than `'2026-03-09'`.

```sql
SELECT COUNT(*) AS between_rows
FROM purchases
WHERE purchased_at BETWEEN '2026-03-09' AND '2026-03-09';

SELECT COUNT(*) AS half_open_rows
FROM purchases
WHERE purchased_at >= '2026-03-09' AND purchased_at < '2026-03-10';
```

<!-- output -->
```text
between_rows
------------
0

half_open_rows
--------------
4
```

The first query returns 0: no purchase happened at exactly midnight. The second returns 4, the correct answer. Some people try to patch it with `BETWEEN '2026-03-09 00:00:00' AND '2026-03-09 23:59:59'`; that loses events in the last second (`23:59:59.500` if fractions exist) and breaks when the column has microseconds.

## 1.3 Why half-open is the default

Cut the time line into two adjacent ranges. With half-open ranges every event falls into exactly one. With `BETWEEN`, an event on the boundary is counted twice.

```sql
SELECT COUNT(*) AS total_rows FROM purchases WHERE purchased_at >= '2026-03-09' AND purchased_at < '2026-03-23';

SELECT 'week of 9 March' AS week, COUNT(*) AS rows_half_open
FROM purchases WHERE purchased_at >= '2026-03-09' AND purchased_at < '2026-03-16'
UNION ALL
SELECT 'week of 16 March', COUNT(*)
FROM purchases WHERE purchased_at >= '2026-03-16' AND purchased_at < '2026-03-23';

SELECT 'week of 9 March' AS week, COUNT(*) AS rows_between
FROM purchases WHERE purchased_at BETWEEN '2026-03-09 00:00:00' AND '2026-03-16 00:00:00'
UNION ALL
SELECT 'week of 16 March', COUNT(*)
FROM purchases WHERE purchased_at BETWEEN '2026-03-16 00:00:00' AND '2026-03-23 00:00:00';
```

<!-- output -->
```text
total_rows
----------
11

week              rows_half_open
----------------  --------------
week of 9 March   7
week of 16 March  4

week              rows_between
----------------  ------------
week of 9 March   8
week of 16 March  4
```

The two half-open weeks add up to the total. The two `BETWEEN` weeks add up to one more than the total, because purchase 21 (exactly `2026-03-16 00:00:00`) lands in both. This is the reason for the recommendation:

- **half-open** ranges tile the time line: no gaps, no overlaps, easy to add `n` days to the end;
- the end bound is always "the start of the next period", never "the last second of this one";
- you can change granularity (day, week, month) without rewriting the logic.

> Note: say "start inclusive, end exclusive" in the interview. It signals you know the trap.

## 1.4 Date functions you need in SQLite

Convert a timestamp to a date with `date(x)`. Add time with modifiers. Take a difference in days with `julianday`.

```sql
SELECT player_id,
       signed_up_at,
       date(signed_up_at)                         AS signup_day,
       datetime(signed_up_at, '+7 days')          AS window_end,
       date(signed_up_at, '+7 days')              AS day7_date,
       julianday('2026-03-12') - julianday(date(signed_up_at)) AS days_since_signup
FROM players
WHERE player_id IN (1, 2)
ORDER BY player_id;
```

<!-- output -->
```text
player_id  signed_up_at         signup_day  window_end           day7_date   days_since_signup
---------  -------------------  ----------  -------------------  ----------  -----------------
1          2026-03-02 09:00:00  2026-03-02  2026-03-09 09:00:00  2026-03-09  10
2          2026-03-02 23:30:00  2026-03-02  2026-03-09 23:30:00  2026-03-09  10
```

Hand check player 2: signup `2026-03-02 23:30:00`, plus 7 days is `2026-03-09 23:30:00`; the date 12 March is 10 days after 2 March.

> Note: `date(column)` on the filtered column prevents an index from being used, so prefer the range form (`>= ... AND < ...`) for the big table filter and use `date()` for grouping.

## Level 1 self-check

- Can you say why `BETWEEN '2026-03-09' AND '2026-03-09'` finds nothing on a timestamp column?
- Can you write "all rows on one day" with a half-open range?
- Can you explain why adjacent half-open ranges never double count?
- Do you know that day 0 is the signup day, and that you must say so?

---

# Level 2: Working practitioner

Goal: per-player windows, HAVING, keeping players with zero qualifying rows, conditional aggregation, KPI measurement and the usual traps.

## 2.1 The per-player 7-day window join

"Players who spent more than 60 in their first 7 days." The window is different for each player, so it lives in the **join condition**: `purchased_at >= signed_up_at AND purchased_at < signed_up_at + 7 days`.

```sql
SELECT pl.player_id, pu.purchase_id, pu.amount, pu.purchased_at
FROM players pl
JOIN purchases pu
  ON pu.player_id = pl.player_id
 AND pu.purchased_at >= pl.signed_up_at
 AND pu.purchased_at <  datetime(pl.signed_up_at, '+7 days')
WHERE pl.player_id IN (1, 2, 7)
ORDER BY pl.player_id, pu.purchased_at;
```

<!-- output -->
```text
player_id  purchase_id  amount  purchased_at
---------  -----------  ------  -------------------
1          1            4.99    2026-03-02 09:30:00
1          2            9.99    2026-03-05 20:00:00
2          5            49.99   2026-03-03 00:10:00
2          6            4.99    2026-03-08 22:00:00
2          7            9.99    2026-03-09 12:00:00
7          15           29.99   2026-03-10 10:00:00
```

Read it per player:

- Player 1 (signup 2 March 09:00): purchases 1 and 2 qualify. Purchase 3 is at exactly `9 March 09:00`, which is the **excluded** end of the half-open window. Purchase 4 is later.
- Player 2 (signup 2 March 23:30): purchases 5, 6, 7 qualify. The window ends 9 March 23:30 and purchase 7 is at 12:00 on the 9th.
- Player 7 (signup 9 March 10:00): purchase 15 qualifies. Purchase 22 (09:00 the same day, **before** signup) is correctly excluded by the `>=` start bound; purchase 16 is 3 weeks later.

## 2.2 Day 0 and day 1: two defensible conventions

There are two ways to say "first 7 days". State which one you use.

1. **Rolling 168 hours** from the signup timestamp: `[signed_up_at, signed_up_at + 7 days)`. Precise, but a player who signs up at 23:30 gets almost no "day 0".
2. **Calendar days**: day 0 is the signup date, days 0..6 are included: `date(purchased_at) >= date(signed_up_at) AND date(purchased_at) < date(signed_up_at, '+7 days')`. Easier to explain, consistent with daily dashboards.

Compare the two per player:

```sql
SELECT pl.player_id,
       ROUND(SUM(CASE WHEN pu.purchased_at >= pl.signed_up_at
                       AND pu.purchased_at <  datetime(pl.signed_up_at, '+7 days')
                      THEN pu.amount END), 2) AS rolling_168h,
       ROUND(SUM(CASE WHEN date(pu.purchased_at) >= date(pl.signed_up_at)
                       AND date(pu.purchased_at) <  date(pl.signed_up_at, '+7 days')
                      THEN pu.amount END), 2) AS calendar_days
FROM players pl
LEFT JOIN purchases pu ON pu.player_id = pl.player_id
GROUP BY pl.player_id
ORDER BY pl.player_id;
```

<!-- output -->
```text
player_id  rolling_168h  calendar_days
---------  ------------  -------------
1          14.98         14.98
2          64.97         54.98
3          14.99         14.99
4          NULL          NULL
5          99.99         99.99
6          5.97          5.97
7          29.99         30.99
8          5             5
9          3.99          3.99
10         9.99          9.99
11         59.99         59.99
12         0.99          0.99
```

Players 2 and 7 differ. Player 2: purchase 7 (9 March 12:00) is inside the rolling window but on calendar day 7, so the calendar convention drops it (64.97 versus 54.98). Player 7: purchase 22 is before signup in time but on the same calendar day, so the calendar convention includes it (30.99 versus 29.99). Which one is right? It is a product decision; the right answer in an interview is to name the choice and show the difference. Also note that the calendar convention lets "before signup" purchases in: a symptom worth investigating, not silently accepting.

## 2.3 `HAVING SUM(amount) > X`

`WHERE` filters rows before grouping, `HAVING` filters groups after aggregation. "Spent more than X" is a condition on the sum, so it belongs in `HAVING`.

```sql
SELECT pl.player_id, ROUND(SUM(pu.amount), 2) AS spend_first_7d
FROM players pl
JOIN purchases pu
  ON pu.player_id = pl.player_id
 AND pu.purchased_at >= pl.signed_up_at
 AND pu.purchased_at <  datetime(pl.signed_up_at, '+7 days')
GROUP BY pl.player_id
HAVING SUM(pu.amount) > 60
ORDER BY pl.player_id;
```

<!-- output -->
```text
player_id  spend_first_7d
---------  --------------
2          64.97
5          99.99
```

Players 2 (64.97) and 5 (99.99) exceed 60 under the rolling window. Under the calendar convention player 2 would be 54.98 and drop out, so the answer to the product question changes with the convention. That is the strongest reason to state it first.

`>` vs `>=` matters too: "more than 60" is strict. A player with exactly 60.00 is not included. (And floating point sums such as 0.1 + 0.2 are not exactly 0.3, so money should be stored as integer cents or `DECIMAL` in a real warehouse.)

## 2.4 Players with zero qualifying purchases: where the filter goes

Suppose the question is "for every player, how many purchases and how much did they spend in the first 7 days (0 if none)?" The result must list all 12 players. Start from `players` with a `LEFT JOIN`. The window condition goes in the `ON` clause; if you put it in `WHERE`, you turn the left join back into an inner join.

```sql
SELECT pl.player_id,
       COUNT(pu.purchase_id)         AS purchases_7d,
       COALESCE(SUM(pu.amount), 0)   AS spend_7d
FROM players pl
LEFT JOIN purchases pu
  ON pu.player_id = pl.player_id
 AND pu.purchased_at >= pl.signed_up_at
 AND pu.purchased_at <  datetime(pl.signed_up_at, '+7 days')
GROUP BY pl.player_id
ORDER BY pl.player_id;
```

<!-- output -->
```text
player_id  purchases_7d  spend_7d
---------  ------------  --------
1          2             14.98
2          3             64.97
3          2             14.99
4          0             0
5          1             99.99
6          3             5.97
7          1             29.99
8          1             5
9          1             3.99
10         1             9.99
11         1             59.99
12         1             0.99
```

All 12 players appear. Player 4 never bought anything, so 0 purchases and spend 0. Player 3 has two purchases in the window but one has a `NULL` amount, so `COUNT(pu.purchase_id)` counts 2 while the sum only uses the non-null one (14.99). Now the wrong version:

```sql
SELECT pl.player_id,
       COUNT(pu.purchase_id)         AS purchases_7d,
       COALESCE(SUM(pu.amount), 0)   AS spend_7d
FROM players pl
LEFT JOIN purchases pu ON pu.player_id = pl.player_id
WHERE pu.purchased_at >= pl.signed_up_at
  AND pu.purchased_at <  datetime(pl.signed_up_at, '+7 days')
GROUP BY pl.player_id
ORDER BY pl.player_id;
```

<!-- output -->
```text
player_id  purchases_7d  spend_7d
---------  ------------  --------
1          2             14.98
2          3             64.97
3          2             14.99
5          1             99.99
6          3             5.97
7          1             29.99
8          1             5
9          1             3.99
10         1             9.99
11         1             59.99
12         1             0.99
```

Player 4 disappears (the `WHERE` condition on `pu` is never true for the null row the left join created), and so would anyone whose only purchases are outside the window. Count the rows: the correct query returns 12, this one 11.

## 2.5 Conditional aggregation: first 7 days vs later

Instead of two queries, aggregate with `CASE` inside the `SUM`. One pass, one row per player.

```sql
SELECT pl.player_id,
       COALESCE(SUM(CASE WHEN pu.purchased_at <  datetime(pl.signed_up_at, '+7 days') THEN pu.amount END), 0) AS first_7d,
       COALESCE(SUM(CASE WHEN pu.purchased_at >= datetime(pl.signed_up_at, '+7 days') THEN pu.amount END), 0) AS later,
       COALESCE(SUM(pu.amount), 0) AS total
FROM players pl
LEFT JOIN purchases pu
  ON pu.player_id = pl.player_id
 AND pu.purchased_at >= pl.signed_up_at
GROUP BY pl.player_id
ORDER BY pl.player_id;
```

<!-- output -->
```text
player_id  first_7d  later  total
---------  --------  -----  ------
1          14.98     22.98  37.96
2          64.97     0      64.97
3          14.99     0      14.99
4          0         0      0
5          99.99     0.99   100.98
6          5.97      0      5.97
7          29.99     29.99  59.98
8          5         0      5
9          3.99      0      3.99
10         9.99      0      9.99
11         59.99     0      59.99
12         0.99      0      0.99
```

Hand check player 1: purchases 1 and 2 (4.99 + 9.99 = 14.98) are in the first 7 days; purchases 3 and 4 (19.99 + 2.99 = 22.98) are later; total 37.96. The pieces add up to the total, which is the check to always run: `first_7d + later = total`. The `ON` clause keeps only purchases at or after signup, so purchase 22 of player 7 does not appear in any bucket. Note the first bucket needs only the upper bound, because the lower bound is already in `ON`.

## 2.6 KPI measurement

Product teams track a handful of KPIs. In an interview, every one of them comes with a question: **what is the denominator?**

### DAU, WAU, MAU and stickiness

- **DAU:** distinct players with at least one login on a day.
- **WAU:** distinct players with a login in the 7 days ending that day (inclusive).
- **MAU:** distinct players in the 30 days ending that day.
- **Stickiness:** DAU / MAU: roughly "on a typical day, what share of monthly players show up".

We need a table of days (a calendar) so that days without activity would still appear. A recursive CTE generates it.

```sql
WITH RECURSIVE cal(d) AS (
  SELECT '2026-03-09'
  UNION ALL
  SELECT date(d, '+1 day') FROM cal WHERE d < '2026-03-17'
)
SELECT d AS day,
       (SELECT COUNT(DISTINCT player_id) FROM logins WHERE date(login_at) = d) AS dau,
       (SELECT COUNT(DISTINCT player_id) FROM logins WHERE date(login_at) BETWEEN date(d, '-6 days')  AND d) AS wau,
       (SELECT COUNT(DISTINCT player_id) FROM logins WHERE date(login_at) BETWEEN date(d, '-29 days') AND d) AS mau,
       ROUND(1.0 * (SELECT COUNT(DISTINCT player_id) FROM logins WHERE date(login_at) = d)
                 / (SELECT COUNT(DISTINCT player_id) FROM logins WHERE date(login_at) BETWEEN date(d, '-29 days') AND d), 2) AS stickiness
FROM cal
ORDER BY d;
```

<!-- output -->
```text
day         dau  wau  mau  stickiness
----------  ---  ---  ---  ----------
2026-03-09  3    8    8    0.38
2026-03-10  5    8    9    0.56
2026-03-11  4    9    10   0.4
2026-03-12  0    9    10   0
2026-03-13  0    9    10   0
2026-03-14  1    8    10   0.1
2026-03-15  1    8    10   0.1
2026-03-16  4    9    12   0.33
2026-03-17  2    8    12   0.17
```

`BETWEEN` is fine here because we compare **dates** (no time part), so there is no last-second problem. It is still safest to read it as "from d-6 to d inclusive": 7 distinct days.

Hand check 10 March: the logins that day are by players 1, 2, 3, 7 and 9, so DAU is 5. WAU covers 4 to 10 March: players 1, 2, 3, 5, 6, 7, 8 and 9 (player 4 last logged in on the 3rd), so WAU is 8. MAU covers 9 February to 10 March: every player who had signed up and logged in by then, players 1 to 9, so MAU is 9. Stickiness is 5/9 = 0.56. Note that 12 and 13 March appear with DAU 0 because the calendar table creates a row for every day; a `GROUP BY` on the logins alone would have skipped them. On 9 March WAU and MAU are both 8 because only 8 players (1 to 8) had signed up by then.

A senior detail: "30 days" is a rolling definition. A "calendar month" MAU is a different number. Say which.

### Conversion funnel

Steps: signed up, finished the tutorial, made a first purchase **after** the tutorial. The word "after" matters: a funnel is ordered. Counting players who bought anything at all would mix people who skipped a step.

```sql
CREATE TABLE milestones (player_id INTEGER, milestone TEXT, reached_at TEXT);
INSERT INTO milestones VALUES
  (1,  'tutorial_done', '2026-03-02 09:20:00'),
  (2,  'tutorial_done', '2026-03-02 23:50:00'),
  (3,  'tutorial_done', '2026-03-03 08:30:00'),
  (5,  'tutorial_done', '2026-03-04 02:30:00'),
  (6,  'tutorial_done', '2026-03-04 20:30:00'),
  (7,  'tutorial_done', '2026-03-09 10:30:00'),
  (9,  'tutorial_done', '2026-03-18 08:00:00'),
  (10, 'tutorial_done', '2026-03-11 15:30:00'),
  (11, 'tutorial_done', '2026-03-16 09:30:00');

WITH step1 AS (SELECT player_id FROM players),
step2 AS (SELECT DISTINCT player_id FROM milestones WHERE milestone = 'tutorial_done'),
step3 AS (
  SELECT DISTINCT m.player_id
  FROM milestones m
  JOIN purchases pu ON pu.player_id = m.player_id AND pu.purchased_at > m.reached_at AND pu.amount IS NOT NULL
  WHERE m.milestone = 'tutorial_done'
),
loose AS (SELECT DISTINCT player_id FROM purchases WHERE amount IS NOT NULL)
SELECT (SELECT COUNT(*) FROM step1) AS signed_up,
       (SELECT COUNT(*) FROM step2) AS tutorial,
       (SELECT COUNT(*) FROM step3) AS bought_after_tutorial,
       (SELECT COUNT(*) FROM loose) AS bought_any_time,
       ROUND(100.0 * (SELECT COUNT(*) FROM step2) / (SELECT COUNT(*) FROM step1), 1) AS pct_tutorial_of_signups,
       ROUND(100.0 * (SELECT COUNT(*) FROM step3) / (SELECT COUNT(*) FROM step2), 1) AS pct_buy_of_tutorial,
       ROUND(100.0 * (SELECT COUNT(*) FROM step3) / (SELECT COUNT(*) FROM step1), 1) AS pct_overall;
```

<!-- output -->
```text
signed_up  tutorial  bought_after_tutorial  bought_any_time  pct_tutorial_of_signups  pct_buy_of_tutorial  pct_overall
---------  --------  ---------------------  ---------------  -----------------------  -------------------  -----------
12         9         8                      11               75                       88.9                 66.7
```

Read the step counts: 12 signed up, 9 finished the tutorial, 8 of those bought afterwards. Two different ratios exist for each step: **step-to-step** (buyers / tutorial finishers) and **overall** (buyers / signups). Say which one you report. The loose count (any purchase at all) is higher, because players 8 and 12 bought without finishing the tutorial and player 9 bought before it. Which is "right" depends on whether the funnel is strictly ordered; define it first.

### ARPU and ARPPU

Same numerator, two denominators.

```sql
WITH rev AS (
  SELECT pl.player_id, COALESCE(SUM(pu.amount), 0) AS revenue_7d
  FROM players pl
  LEFT JOIN purchases pu
    ON pu.player_id = pl.player_id
   AND pu.purchased_at >= pl.signed_up_at
   AND pu.purchased_at <  datetime(pl.signed_up_at, '+7 days')
  GROUP BY pl.player_id
)
SELECT ROUND(SUM(revenue_7d), 2)                              AS revenue,
       COUNT(*)                                               AS players,
       SUM(CASE WHEN revenue_7d > 0 THEN 1 ELSE 0 END)        AS payers,
       ROUND(SUM(revenue_7d) / COUNT(*), 2)                   AS arpu,
       ROUND(SUM(revenue_7d) / SUM(CASE WHEN revenue_7d > 0 THEN 1 ELSE 0 END), 2) AS arppu
FROM rev;
```

<!-- output -->
```text
revenue  players  payers  arpu  arppu
-------  -------  ------  ----  -----
310.85   12       11      25.9  28.26
```

Revenue in the first 7 days is 310.85. ARPU is 310.85 / 12 = 25.90 and ARPPU is 310.85 / 11 = 28.26. ARPU divides by all 12 players (including player 4, who never paid), ARPPU only by the payers. ARPPU is always at least ARPU. Report the denominators next to the ratios; a sudden change in ARPU can be a change in the number of players rather than in revenue.

## 2.7 Warnings

### Warning 1: NULL amounts

`SUM` ignores `NULL`, `COUNT(*)` counts the row, `COUNT(amount)` does not. `AVG` divides by the non-null count. Different treatments give different "average purchase" numbers.

```sql
SELECT COUNT(*) AS rows_all,
       COUNT(amount) AS rows_with_amount,
       SUM(amount) AS total,
       AVG(amount) AS avg_ignoring_null,
       SUM(amount) / COUNT(*) AS avg_treating_null_as_zero
FROM purchases
WHERE player_id = 3;
```

<!-- output -->
```text
rows_all  rows_with_amount  total  avg_ignoring_null  avg_treating_null_as_zero
--------  ----------------  -----  -----------------  -------------------------
2         1                 14.99  14.99              7.495
```

For player 3, `AVG` is 14.99 (one real amount) while "null as zero" gives 7.495. The second is wrong unless a NULL amount really means a free purchase. The fix is a rule: say "a NULL amount is a missing price; I exclude it from sums and averages, and I count how many there are". Also watch `HAVING SUM(amount) > X` for a player whose only purchase has a NULL amount: `SUM` is `NULL`, the comparison is unknown, the player is dropped; use `COALESCE(SUM(amount), 0)` when you need zero.

### Warning 2: mixed time zones

Some sources write the offset in the text (`+01:00`). Text comparison ignores the offset, so a purchase that happened before signup can pass the filter.

```sql
CREATE TABLE purchases_mixed (purchase_id INTEGER, player_id INTEGER, purchased_at TEXT);
INSERT INTO purchases_mixed VALUES
  (1, 1, '2026-03-02 10:00:00+01:00'),
  (2, 1, '2026-03-02 09:30:00+00:00');

SELECT purchase_id, purchased_at, datetime(purchased_at) AS as_utc,
       purchased_at >= '2026-03-02 09:15:00'            AS text_compare_after_signup,
       datetime(purchased_at) >= '2026-03-02 09:15:00'  AS utc_compare_after_signup
FROM purchases_mixed;
```

<!-- output -->
```text
purchase_id  purchased_at               as_utc               text_compare_after_signup  utc_compare_after_signup
-----------  -------------------------  -------------------  -------------------------  ------------------------
1            2026-03-02 10:00:00+01:00  2026-03-02 09:00:00  1                          0
2            2026-03-02 09:30:00+00:00  2026-03-02 09:30:00  1                          1
```

Signup is `09:15 UTC`. Purchase 1 is `10:00` in a `+01:00` zone, which is `09:00 UTC`: **before** signup. The text comparison says it is after (1), because it compares the characters `10:00` with `09:15`. The correct comparison, after converting both to UTC with `datetime()`, says 0. **Fix:** normalise everything to UTC first, in one place, and keep only UTC in the analytics tables. Note that SQLite's `datetime()` understands `+HH:MM` and `Z` suffixes; other dialects have `timestamptz`.

### Warning 3: the same player counted twice after a fan-out

Joining `players` to two one-to-many tables at once (purchases and logins) multiplies rows: every purchase is paired with every login of that player.

```sql
SELECT pl.player_id,
       COUNT(*)                   AS joined_rows,
       SUM(pu.amount)             AS inflated_spend,
       COUNT(DISTINCT pu.purchase_id) AS real_purchases
FROM players pl
JOIN purchases pu ON pu.player_id = pl.player_id
JOIN logins lg    ON lg.player_id = pl.player_id
WHERE pl.player_id = 1
GROUP BY pl.player_id;
```

<!-- output -->
```text
player_id  joined_rows  inflated_spend  real_purchases
---------  -----------  --------------  --------------
1          24           227.76          4
```

Player 1 has 4 purchases (37.96 in total) and 6 logins, so the join produces 24 rows and the sum is six times too large (227.76). The fix is to aggregate each many-side to the player grain first, then join:

```sql
WITH spend AS (SELECT player_id, SUM(amount) AS spend FROM purchases GROUP BY player_id),
     visits AS (SELECT player_id, COUNT(*) AS logins FROM logins GROUP BY player_id)
SELECT pl.player_id, spend.spend, visits.logins
FROM players pl
LEFT JOIN spend  ON spend.player_id  = pl.player_id
LEFT JOIN visits ON visits.player_id = pl.player_id
WHERE pl.player_id = 1;
```

<!-- output -->
```text
player_id  spend  logins
---------  -----  ------
1          37.96  6
```

The related count error: `COUNT(*)` after a join counts joined rows, not players. Use `COUNT(DISTINCT pl.player_id)` or aggregate first.

## Level 2 self-check

- Can you put a per-player window in the `ON` clause and say why it is not in `WHERE`?
- Can you explain the rolling-168-hours vs calendar-days difference with player 2?
- Can you keep players with zero qualifying purchases and say what their spend is?
- Do you know the denominator of ARPU vs ARPPU and of each funnel step?
- Can you spot a fan-out from a sum that is a multiple of the true value?

---

# Level 3: Senior / Lead

Goal: time zones in SQL, retention matrices, late data, dialects, subscription intervals and suspicious activity patterns.

## 3.1 Time zones in SQL

Store UTC. Convert to local time only to **define a day** (for example "signup day in the player's country"). In SQLite there are no named time zones, only fixed offsets, so this lesson stores `tz_offset_min` on the player. A fixed offset ignores DST; real warehouses use zone names.

```sql
SELECT player_id, country, signed_up_at,
       date(signed_up_at)                                          AS utc_day,
       date(signed_up_at, tz_offset_min || ' minutes')             AS local_day
FROM players
WHERE date(signed_up_at) <> date(signed_up_at, tz_offset_min || ' minutes')
ORDER BY player_id;
```

<!-- output -->
```text
player_id  country  signed_up_at         utc_day     local_day
---------  -------  -------------------  ----------  ----------
2          ES       2026-03-02 23:30:00  2026-03-02  2026-03-03
5          US       2026-03-04 02:00:00  2026-03-04  2026-03-03
6          JP       2026-03-04 20:00:00  2026-03-04  2026-03-05
```

Only players whose local day differs from the UTC day are shown: player 2 (signs up at 23:30 UTC, already the next morning in Spain), player 5 (02:00 UTC is the previous evening in the US east), and player 6 (20:00 UTC is already the next morning in Japan). These three players would be put in a different cohort day if you grouped by the UTC date, which is why "which time zone?" is on the checklist.

Other dialects have named zones. These blocks are not executed here.

```sql
-- skip
-- Postgres: timestamp WITHOUT time zone holding UTC -> local wall clock in Madrid
SELECT (signed_up_at AT TIME ZONE 'UTC') AT TIME ZONE 'Europe/Madrid' AS signed_up_local
FROM players;
-- Postgres: timestamptz column -> local wall clock
SELECT signed_up_at AT TIME ZONE 'Europe/Madrid' AS signed_up_local FROM players;

-- BigQuery: TIMESTAMP -> DATE or DATETIME in a zone
SELECT DATE(signed_up_at, 'Europe/Madrid')     AS signup_day_local,
       DATETIME(signed_up_at, 'Europe/Madrid') AS signup_local
FROM players;
```

`AT TIME ZONE` flips meaning depending on whether the column has a time zone (`timestamptz`) or not, which is a classic source of off-by-one-hour bugs. Say which type your column is.

## 3.2 Week-N retention matrix

Definition first (say it aloud):

- **Cohort:** players grouped by the Monday of their signup week.
- **Retained in week N:** the player has at least one login with `7N <= days since signup day < 7N + 7`. Week 0 includes the signup day.
- **Denominator:** players of the cohort for whom week N has been fully observed (mature).
- **Data ends** after 5 April, so the cut-off is `< 2026-04-06`.

Step 1: one row per (player, week they were active). `DISTINCT` is needed because a player can log in several times in a week.

```sql
CREATE VIEW player_week AS
SELECT DISTINCT
       p.player_id,
       date(p.signed_up_at) AS signup_day,
       date(p.signed_up_at, '-' || ((CAST(strftime('%w', p.signed_up_at) AS INTEGER) + 6) % 7) || ' days') AS cohort_week,
       CAST((julianday(date(l.login_at)) - julianday(date(p.signed_up_at))) / 7 AS INTEGER) AS wk
FROM players p
JOIN logins l ON l.player_id = p.player_id
WHERE date(l.login_at) >= date(p.signed_up_at);

SELECT * FROM player_week WHERE player_id = 3 ORDER BY wk;
```

<!-- output -->
```text
player_id  signup_day  cohort_week  wk
---------  ----------  -----------  --
3          2026-03-03  2026-03-02   0
3          2026-03-03  2026-03-02   1
3          2026-03-03  2026-03-02   2
3          2026-03-03  2026-03-02   4
```

Hand check player 3 (signup 3 March): logins on days 0, 1, 2, 3 (week 0), day 7 (10 March, week 1), day 14 (17 March, week 2) and day 30 (2 April, week 4). Week 3 has no login. The view shows exactly weeks 0, 1, 2 and 4.

Step 2: the matrix. For each cohort and each week, show `retained/mature_players`. A player counts as mature for week N when the end of that week is within the data.

```sql
SELECT pw.cohort_week,
       COUNT(DISTINCT pw.player_id) AS cohort_size,
       COUNT(DISTINCT CASE WHEN wk = 0 THEN pw.player_id END) || '/' || COUNT(DISTINCT CASE WHEN date(pw.signup_day, '+7 days')  <= '2026-04-06' THEN pw.player_id END) AS w0,
       COUNT(DISTINCT CASE WHEN wk = 1 THEN pw.player_id END) || '/' || COUNT(DISTINCT CASE WHEN date(pw.signup_day, '+14 days') <= '2026-04-06' THEN pw.player_id END) AS w1,
       COUNT(DISTINCT CASE WHEN wk = 2 THEN pw.player_id END) || '/' || COUNT(DISTINCT CASE WHEN date(pw.signup_day, '+21 days') <= '2026-04-06' THEN pw.player_id END) AS w2,
       COUNT(DISTINCT CASE WHEN wk = 3 THEN pw.player_id END) || '/' || COUNT(DISTINCT CASE WHEN date(pw.signup_day, '+28 days') <= '2026-04-06' THEN pw.player_id END) AS w3
FROM player_week pw
GROUP BY pw.cohort_week
ORDER BY pw.cohort_week;
```

<!-- output -->
```text
cohort_week  cohort_size  w0   w1   w2   w3
-----------  -----------  ---  ---  ---  ---
2026-03-02   6            6/6  4/6  2/6  0/6
2026-03-09   4            4/4  2/4  1/4  0/2
2026-03-16   2            2/2  1/2  1/2  0/0
```

How to read it: `1/2` means "1 retained out of 2 mature players". Week 0 is 100% by construction here (every player logged in on their first day). Now the percentages with a guard against `0/0`, using a CTE for the matrix.

```sql
WITH m AS (
  SELECT cohort_week, signup_day, player_id, wk FROM player_week
)
SELECT cohort_week,
       COUNT(DISTINCT player_id) AS cohort_size,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN wk = 1 THEN player_id END)
             / NULLIF(COUNT(DISTINCT CASE WHEN date(signup_day, '+14 days') <= '2026-04-06' THEN player_id END), 0), 1) AS week1_pct,
       ROUND(100.0 * COUNT(DISTINCT CASE WHEN wk = 2 THEN player_id END)
             / NULLIF(COUNT(DISTINCT CASE WHEN date(signup_day, '+21 days') <= '2026-04-06' THEN player_id END), 0), 1) AS week2_pct
FROM m
GROUP BY cohort_week
ORDER BY cohort_week;
```

<!-- output -->
```text
cohort_week  cohort_size  week1_pct  week2_pct
-----------  -----------  ---------  ---------
2026-03-02   6            66.7       33.3
2026-03-09   4            50         25
2026-03-16   2            50         50
```

> Note: the numerator and the denominator must use the **same** mature filter. A common bug is to divide by the full cohort when part of the cohort is not yet observable.

## 3.3 Late-arriving data and metric restatement

Events can arrive in the warehouse after they happened. A report computed on 12 March at noon sees only what was loaded by then, and the same report computed later gives a different number: the metric is **restated**. We have `loaded_at` to reproduce "what the dashboard said at time T".

Day-7 retention by signup day: share of the cohort with a login exactly 7 calendar days after the signup day. Cohorts signing up on 3 and 4 March are interesting: player 3's day-7 login (10 March) was loaded on 13 March 06:00, player 5's day-7 login (11 March) was loaded on 12 March 02:00.

```sql
CREATE TABLE report_params (cutoff TEXT);
INSERT INTO report_params VALUES ('2026-03-12 12:00:00');

SELECT date(p.signed_up_at) AS signup_day,
       COUNT(*) AS cohort,
       SUM(CASE WHEN EXISTS (
             SELECT 1 FROM logins l
             WHERE l.player_id = p.player_id
               AND date(l.login_at) = date(p.signed_up_at, '+7 days')
               AND l.loaded_at <= (SELECT cutoff FROM report_params)
           ) THEN 1 ELSE 0 END) AS d7_retained
FROM players p
WHERE date(p.signed_up_at) IN ('2026-03-03', '2026-03-04')
GROUP BY date(p.signed_up_at)
ORDER BY signup_day;
```

<!-- output -->
```text
signup_day  cohort  d7_retained
----------  ------  -----------
2026-03-03  2       0
2026-03-04  2       1
```

As of 12 March 12:00 the 3 March cohort (players 3 and 4) shows 0 retained and the 4 March cohort (5 and 6) shows 1. Now move the cutoff to 14 March and re-run:

```sql
UPDATE report_params SET cutoff = '2026-03-14 00:00:00';

SELECT date(p.signed_up_at) AS signup_day,
       COUNT(*) AS cohort,
       SUM(CASE WHEN EXISTS (
             SELECT 1 FROM logins l
             WHERE l.player_id = p.player_id
               AND date(l.login_at) = date(p.signed_up_at, '+7 days')
               AND l.loaded_at <= (SELECT cutoff FROM report_params)
           ) THEN 1 ELSE 0 END) AS d7_retained
FROM players p
WHERE date(p.signed_up_at) IN ('2026-03-03', '2026-03-04')
GROUP BY date(p.signed_up_at)
ORDER BY signup_day;
```

<!-- output -->
```text
signup_day  cohort  d7_retained
----------  ------  -----------
2026-03-03  2       1
2026-03-04  2       1
```

The 3 March cohort was restated from 0 to 1 after player 3's late login landed. This is normal; what matters is the policy:

1. Treat recent days as **provisional** (label them) and wait a defined lateness period (for example 2-3 days) before treating a cohort as final.
2. Keep `loaded_at` so you can reproduce what a past report showed.
3. When a number is restated, say so; do not let two dashboards disagree silently.
4. Never judge a new release on yesterday's day-7 number without allowing for the lateness.

## 3.4 Date arithmetic by dialect

The same operations in different dialects (the SQLite lines run; the others are for reference).

```sql
SELECT '2026-03-02 09:00:00'                                       AS t,
       datetime('2026-03-02 09:00:00', '+7 days')                  AS plus_7d,
       date('2026-03-02', '-1 day')                                AS minus_1d,
       CAST(julianday('2026-03-09') - julianday('2026-03-02') AS INTEGER) AS days_between,
       strftime('%Y-%m', '2026-03-02')                             AS month_label;
```

<!-- output -->
```text
t                    plus_7d              minus_1d    days_between  month_label
-------------------  -------------------  ----------  ------------  -----------
2026-03-02 09:00:00  2026-03-09 09:00:00  2026-03-01  7             2026-03
```

```sql
-- skip
-- Postgres
SELECT signed_up_at + INTERVAL '7 days'                AS plus_7d,
       (DATE '2026-03-09' - DATE '2026-03-02')         AS days_between,   -- integer days for two dates
       date_trunc('week', signed_up_at)                AS week_start,     -- ISO week, Monday
       date_trunc('month', signed_up_at)               AS month_start
FROM players;

-- BigQuery
SELECT TIMESTAMP_ADD(signed_up_at, INTERVAL 7 DAY)     AS plus_7d,
       DATE_DIFF(DATE '2026-03-09', DATE '2026-03-02', DAY) AS days_between,
       DATE_TRUNC(DATE(signed_up_at), WEEK(MONDAY))    AS week_start,
       DATE_TRUNC(DATE(signed_up_at), MONTH)           AS month_start
FROM players;
```

Differences to remember: SQLite uses modifiers (`'+7 days'`), Postgres uses `INTERVAL`, BigQuery uses `TIMESTAMP_ADD`/`DATE_ADD` with `INTERVAL n UNIT`. Week start: Postgres `date_trunc('week')` is Monday; BigQuery `WEEK` defaults to Sunday unless you write `WEEK(MONDAY)`. Say which weekday starts your week.

## 3.5 Daily retention summary: D1, D7, D30 per signup day

A standard table: for every signup day, the cohort size and the share who came back exactly 1, 7 and 30 days later (an "N-day return" definition, as opposed to "any time within N days").

```sql
WITH cohort AS (
  SELECT player_id, date(signed_up_at) AS signup_day FROM players
),
active AS (SELECT DISTINCT player_id, date(login_at) AS d FROM logins),
bounds AS (SELECT MAX(date(login_at)) AS last_day FROM logins)
SELECT c.signup_day,
       COUNT(*) AS cohort_size,
       CASE WHEN date(c.signup_day, '+1 day')   <= b.last_day THEN ROUND(100.0 * COUNT(a1.player_id)  / COUNT(*), 1) END AS d1_pct,
       CASE WHEN date(c.signup_day, '+7 days')  <= b.last_day THEN ROUND(100.0 * COUNT(a7.player_id)  / COUNT(*), 1) END AS d7_pct,
       CASE WHEN date(c.signup_day, '+30 days') <= b.last_day THEN ROUND(100.0 * COUNT(a30.player_id) / COUNT(*), 1) END AS d30_pct
FROM cohort c
CROSS JOIN bounds b
LEFT JOIN active a1  ON a1.player_id  = c.player_id AND a1.d  = date(c.signup_day, '+1 day')
LEFT JOIN active a7  ON a7.player_id  = c.player_id AND a7.d  = date(c.signup_day, '+7 days')
LEFT JOIN active a30 ON a30.player_id = c.player_id AND a30.d = date(c.signup_day, '+30 days')
GROUP BY c.signup_day, b.last_day
ORDER BY c.signup_day;
```

<!-- output -->
```text
signup_day  cohort_size  d1_pct  d7_pct  d30_pct
----------  -----------  ------  ------  -------
2026-03-02  2            100     50      0
2026-03-03  2            50      50      50
2026-03-04  2            100     50      0
2026-03-09  2            50      50      NULL
2026-03-10  1            100     0       NULL
2026-03-11  1            0       100     NULL
2026-03-16  2            50      50      NULL
```

Read the output carefully:

- Each `LEFT JOIN` uses a `DISTINCT` activity table (one row per player and day), so the joins do not multiply rows: `COUNT(*)` is still the cohort size.
- `COUNT(a1.player_id)` counts only matched rows, i.e. retained players.
- A column is `NULL` when the day-N date is after the last day with data: "not yet observable", **not** zero. For the 16 March cohort D30 is `NULL` because 15 April has not happened.
- D30 is `0` (not `NULL`) for the 2 and 4 March cohorts: day 30 (1 and 3 April) is inside the data and nobody from those cohorts logged in. Hand check 3 March: players 3 and 4. Player 3 logged in on 4 March (D1), 10 March (D7) and 2 April (D30). Player 4 only on day 0. So D1 = 1/2 = 50%, D7 = 50%, D30 = 50%.

## 3.6 Subscription retention: intervals, active on a date, churn and resubscribe

Subscriptions are intervals. `started_on` is the first day active. `ended_on` is the first day **not** active (half-open), or `NULL` for "still active".

```sql
CREATE TABLE subscriptions (
  sub_id     INTEGER PRIMARY KEY,
  player_id  INTEGER,
  plan       TEXT,
  started_on TEXT,
  ended_on   TEXT
);

INSERT INTO subscriptions VALUES
  (1, 1, 'monthly', '2026-01-10', '2026-02-10'),
  (2, 1, 'monthly', '2026-03-05', NULL),
  (3, 2, 'monthly', '2026-02-01', '2026-03-01'),
  (4, 3, 'monthly', '2026-02-15', NULL),
  (5, 5, 'monthly', '2026-03-01', '2026-03-15'),
  (6, 5, 'monthly', '2026-03-15', '2026-03-29'),
  (7, 6, 'monthly', '2026-03-10', '2026-03-20'),
  (8, 3, 'addon',   '2026-03-10', NULL);

SELECT sub_id, player_id, plan, started_on, ended_on FROM subscriptions ORDER BY sub_id;
```

<!-- output -->
```text
sub_id  player_id  plan     started_on  ended_on
------  ---------  -------  ----------  ----------
1       1          monthly  2026-01-10  2026-02-10
2       1          monthly  2026-03-05  NULL
3       2          monthly  2026-02-01  2026-03-01
4       3          monthly  2026-02-15  NULL
5       5          monthly  2026-03-01  2026-03-15
6       5          monthly  2026-03-15  2026-03-29
7       6          monthly  2026-03-10  2026-03-20
8       3          addon    2026-03-10  NULL
```

### Active on a date

A subscription is active on date `D` when it started on or before `D` and has not ended by `D`: `started_on <= D AND (ended_on IS NULL OR ended_on > D)`. Count **players**, not subscriptions, because one player can hold two at once.

```sql
SELECT d AS on_date,
       (SELECT COUNT(*) FROM subscriptions s
         WHERE s.started_on <= d AND (s.ended_on IS NULL OR s.ended_on > d)) AS active_subscriptions,
       (SELECT COUNT(DISTINCT s.player_id) FROM subscriptions s
         WHERE s.started_on <= d AND (s.ended_on IS NULL OR s.ended_on > d)) AS active_players
FROM (SELECT '2026-03-01' AS d UNION ALL SELECT '2026-03-12' UNION ALL SELECT '2026-03-15' UNION ALL SELECT '2026-03-31')
ORDER BY d;
```

<!-- output -->
```text
on_date     active_subscriptions  active_players
----------  --------------------  --------------
2026-03-01  2                     2
2026-03-12  5                     4
2026-03-15  5                     4
2026-03-31  3                     2
```

Hand check 15 March: subscription 5 ended on the 15th (not active), subscription 6 starts on the 15th (active). So player 5 is still active on 15 March, exactly once. Active subscriptions that day: 2 (player 1), 4 (player 3), 6 (player 5), 7 (player 6), 8 (player 3's add-on) = 5 subscriptions for 4 players. The renewal on the 15th did not create a gap because the end of one is the start of the next (half-open intervals).

### Churn over March

Define: **retained** = active on 1 March and active again on 1 April (that is, not ended by 31 March). **Churned** = active on 1 March and not on 1 April.

```sql
WITH start_set AS (
  SELECT DISTINCT player_id FROM subscriptions
  WHERE started_on <= '2026-03-01' AND (ended_on IS NULL OR ended_on > '2026-03-01')
),
end_set AS (
  SELECT DISTINCT player_id FROM subscriptions
  WHERE started_on <= '2026-04-01' AND (ended_on IS NULL OR ended_on > '2026-04-01')
)
SELECT (SELECT COUNT(*) FROM start_set) AS active_mar_1,
       (SELECT COUNT(*) FROM start_set WHERE player_id IN (SELECT player_id FROM end_set)) AS still_active_apr_1,
       (SELECT COUNT(*) FROM start_set WHERE player_id NOT IN (SELECT player_id FROM end_set)) AS churned;
```

<!-- output -->
```text
active_mar_1  still_active_apr_1  churned
------------  ------------------  -------
2             1                   1
```

Players 3 and 5 were active on 1 March. Player 3 is still active on 1 April; player 5's last subscription ended on 29 March, so player 5 churned: 1 of 2 retained. (`NOT IN` is safe here because `player_id` is never `NULL`; with a nullable column prefer `NOT EXISTS`.)

### Resubscribe and renewal with `LAG`

For each subscription, compare its start to the end of the previous subscription of the **same plan and player**. A gap larger than 0 days is a resubscribe (the player left and came back); a gap of 0 is a renewal.

```sql
SELECT player_id, plan, sub_id, started_on, ended_on,
       prev_end,
       CAST(julianday(started_on) - julianday(prev_end) AS INTEGER) AS gap_days,
       CASE WHEN prev_end IS NULL THEN 'first'
            WHEN julianday(started_on) - julianday(prev_end) = 0 THEN 'renewal'
            WHEN julianday(started_on) - julianday(prev_end) > 0 THEN 'resubscribe'
            ELSE 'overlap' END AS kind
FROM (
  SELECT s.*, LAG(ended_on) OVER (PARTITION BY player_id, plan ORDER BY started_on) AS prev_end
  FROM subscriptions s
)
ORDER BY player_id, plan, started_on;
```

<!-- output -->
```text
player_id  plan     sub_id  started_on  ended_on    prev_end    gap_days  kind
---------  -------  ------  ----------  ----------  ----------  --------  -----------
1          monthly  1       2026-01-10  2026-02-10  NULL        NULL      first
1          monthly  2       2026-03-05  NULL        2026-02-10  23        resubscribe
2          monthly  3       2026-02-01  2026-03-01  NULL        NULL      first
3          addon    8       2026-03-10  NULL        NULL        NULL      first
3          monthly  4       2026-02-15  NULL        NULL        NULL      first
5          monthly  5       2026-03-01  2026-03-15  NULL        NULL      first
5          monthly  6       2026-03-15  2026-03-29  2026-03-15  0         renewal
6          monthly  7       2026-03-10  2026-03-20  NULL        NULL      first
```

Player 1: the previous subscription ended on 10 February and the next one starts on 5 March, a gap of 23 days: a resubscribe. Player 5: the previous ended on 15 March and the next started on 15 March, gap 0: a renewal, not a churn. The first subscription of each player and plan has no previous row, so it is "first". Because the partition is player and plan, player 3's add-on is not compared with their monthly plan.

> Note: `ended_on IS NULL` means "still active". If you compute durations, replace `NULL` with the report date (`COALESCE(ended_on, '2026-04-01')`), otherwise the subtraction is `NULL`.

## 3.7 Suspicious card activity

Patterns are described in business terms first, then in SQL. We use a table of card payments.

```sql
CREATE TABLE card_payments (
  pay_id     TEXT PRIMARY KEY,
  card_id    TEXT,
  amount     REAL,
  country    TEXT,
  status     TEXT,         -- 'approved' or 'declined'
  created_at TEXT          -- UTC
);

INSERT INTO card_payments VALUES
  ('a1', 'cardA', 20.00, 'GB', 'approved', '2026-03-10 12:00:00'),
  ('a2', 'cardA', 20.00, 'GB', 'approved', '2026-03-10 12:02:00'),
  ('a3', 'cardA', 20.00, 'GB', 'approved', '2026-03-10 12:04:00'),
  ('a4', 'cardA', 20.00, 'GB', 'approved', '2026-03-10 12:06:00'),
  ('a5', 'cardA', 20.00, 'GB', 'approved', '2026-03-10 12:09:00'),
  ('b1', 'cardB',  1.00, 'GB', 'approved', '2026-03-10 14:00:00'),
  ('b2', 'cardB',  1.00, 'GB', 'approved', '2026-03-10 14:00:30'),
  ('b3', 'cardB',  1.00, 'GB', 'approved', '2026-03-10 14:01:00'),
  ('b4', 'cardB',  1.00, 'GB', 'approved', '2026-03-10 14:01:30'),
  ('b5', 'cardB',950.00, 'GB', 'approved', '2026-03-10 14:05:00'),
  ('c1', 'cardC', 40.00, 'GB', 'declined', '2026-03-10 16:00:00'),
  ('c2', 'cardC', 40.00, 'GB', 'declined', '2026-03-10 16:01:00'),
  ('c3', 'cardC', 40.00, 'GB', 'declined', '2026-03-10 16:02:00'),
  ('c4', 'cardC', 40.00, 'GB', 'approved', '2026-03-10 16:03:00'),
  ('d1', 'cardD', 30.00, 'FR', 'approved', '2026-03-10 18:00:00'),
  ('d2', 'cardD', 30.00, 'US', 'approved', '2026-03-10 18:40:00'),
  ('d3', 'cardD', 30.00, 'DE', 'approved', '2026-03-10 21:00:00'),
  ('e1', 'cardE', 30.00, 'GB', 'approved', '2026-03-10 18:00:00'),
  ('e2', 'cardE', 30.00, 'ES', 'approved', '2026-03-10 19:30:00'),
  ('f1', 'cardF', 25.00, 'GB', 'approved', '2026-03-10 09:00:00'),
  ('f2', 'cardF', 25.00, 'GB', 'approved', '2026-03-10 15:00:00');

SELECT COUNT(*) AS payments, COUNT(DISTINCT card_id) AS cards FROM card_payments;
```

<!-- output -->
```text
payments  cards
--------  -----
21        6
```

### Pattern 1: velocity (N payments in 10 minutes)

Rule: flag a payment if it is the 5th or later payment on that card within the last 10 minutes (including itself). With a window function, order by time in **seconds** and use a `RANGE` frame of 600 seconds. `RANGE` works on the value of the ordering column, `ROWS` on row counts.

```sql
SELECT pay_id, card_id, created_at, n_10min
FROM (
  SELECT pay_id, card_id, created_at,
         COUNT(*) OVER (
           PARTITION BY card_id
           ORDER BY CAST(strftime('%s', created_at) AS INTEGER)
           RANGE BETWEEN 600 PRECEDING AND CURRENT ROW
         ) AS n_10min
  FROM card_payments
)
WHERE n_10min >= 5
ORDER BY card_id, created_at;
```

<!-- output -->
```text
pay_id  card_id  created_at           n_10min
------  -------  -------------------  -------
a5      cardA    2026-03-10 12:09:00  5
b5      cardB    2026-03-10 14:05:00  5
```

Card A trips the rule on `a5` (five payments between 12:00:00 and 12:09:00, the first is 9 minutes earlier). Card B trips it on `b5` as well: four 1.00 charges and the big one fall within 5 minutes, which is the next pattern. The frame `600 PRECEDING` includes a row exactly 10 minutes earlier (closed at the lower end). That is a definition to state.

The same rule with a self-join. It is longer, but it works in any dialect without window `RANGE` support, and it shows the neighbours.

```sql
SELECT a.pay_id, a.card_id, COUNT(*) AS n_10min
FROM card_payments a
JOIN card_payments b
  ON b.card_id = a.card_id
 AND b.created_at <= a.created_at
 AND b.created_at >= datetime(a.created_at, '-10 minutes')
GROUP BY a.pay_id, a.card_id
HAVING COUNT(*) >= 5
ORDER BY a.card_id, a.pay_id;
```

<!-- output -->
```text
pay_id  card_id  n_10min
------  -------  -------
a5      cardA    5
b5      cardB    5
```

Same two payments flagged (`a5`, `b5`). If you write `>` instead of `>=` in the lower bound, the self-join silently disagrees with the window version on rows that are exactly 10 minutes apart; make the two share one definition. The self-join has a cost: it compares each payment with all payments of the same card, which is fine per card but grows quadratically if one card has millions of rows.

### Pattern 2: many small test charges, then a large one

Fraudsters test a stolen card with tiny amounts, then try a large one. Rule: a payment of at least 500 that was preceded, within the previous hour on the same card, by at least 3 payments of at most 2.00.

```sql
SELECT big.pay_id, big.card_id, big.amount, COUNT(small.pay_id) AS small_charges_before
FROM card_payments big
JOIN card_payments small
  ON small.card_id = big.card_id
 AND small.amount <= 2.00
 AND small.created_at <  big.created_at
 AND small.created_at >= datetime(big.created_at, '-1 hour')
WHERE big.amount >= 500
GROUP BY big.pay_id, big.card_id, big.amount
HAVING COUNT(small.pay_id) >= 3;
```

<!-- output -->
```text
pay_id  card_id  amount  small_charges_before
------  -------  ------  --------------------
b5      cardB    950     4
```

`b5` (950.00) is preceded by four 1.00 charges within the hour. The thresholds (500, 2.00, 3, one hour) are parameters; in a real system they are tuned on labelled data. The condition `small.created_at < big.created_at` makes sure the large payment does not count itself and that only earlier test charges count.

### Pattern 3: repeated declines

Rule: three declines in a row on the same card. A `ROWS` frame over the last three payments by time, summing a 0/1 flag:

```sql
SELECT pay_id, card_id, created_at, status, declines_last_3
FROM (
  SELECT pay_id, card_id, created_at, status,
         SUM(CASE WHEN status = 'declined' THEN 1 ELSE 0 END) OVER (
           PARTITION BY card_id ORDER BY created_at
           ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
         ) AS declines_last_3
  FROM card_payments
)
WHERE declines_last_3 = 3;
```

<!-- output -->
```text
pay_id  card_id  created_at           status    declines_last_3
------  -------  -------------------  --------  ---------------
c3      cardC    2026-03-10 16:02:00  declined  3
```

Card C is flagged on `c3` (the third decline in a row). The following approved payment `c4` has two declines in its last three rows, so it is not flagged by this rule. Note the difference from velocity: here the frame counts **rows**, not time; add a time condition if you need "three declines within 10 minutes". For streaks of unknown length, use the gaps-and-islands technique.

### Pattern 4: different countries within an hour

Rule: two payments on the same card from different countries less than an hour apart (the card cannot physically be in two places; a travel exception rate is a business matter).

```sql
SELECT a.card_id, a.pay_id AS first_pay, a.country AS first_country,
       b.pay_id AS second_pay, b.country AS second_country,
       CAST((julianday(b.created_at) - julianday(a.created_at)) * 24 * 60 AS INTEGER) AS minutes_apart
FROM card_payments a
JOIN card_payments b
  ON b.card_id = a.card_id
 AND b.country <> a.country
 AND b.created_at >  a.created_at
 AND b.created_at <= datetime(a.created_at, '+1 hour')
ORDER BY a.card_id, a.created_at;
```

<!-- output -->
```text
card_id  first_pay  first_country  second_pay  second_country  minutes_apart
-------  ---------  -------------  ----------  --------------  -------------
cardD    d1         FR             d2          US              40
```

Card D: FR at 18:00 and US at 18:40 are 40 minutes apart, so the pair is flagged. The DE payment at 21:00 is far from both. Card E: GB at 18:00 and ES at 19:30 are 90 minutes apart: not flagged. Using `b.created_at > a.created_at` (not `<>` on the id) reports each pair once instead of twice. A real system also considers how fast the distance could be travelled; this rule is a first filter.

## 3.8 Warnings

### Warning 1: an immature cohort reported as zero retention

```sql
SELECT date(signed_up_at) AS signup_day,
       COUNT(*) AS cohort,
       ROUND(100.0 * SUM(CASE WHEN EXISTS (
          SELECT 1 FROM logins l WHERE l.player_id = p.player_id AND date(l.login_at) = date(p.signed_up_at, '+30 days')
       ) THEN 1 ELSE 0 END) / COUNT(*), 1) AS wrong_d30_pct
FROM players p
WHERE date(signed_up_at) IN ('2026-03-03', '2026-03-16')
GROUP BY date(signed_up_at)
ORDER BY signup_day;
```

<!-- output -->
```text
signup_day  cohort  wrong_d30_pct
----------  ------  -------------
2026-03-03  2       50
2026-03-16  2       0
```

The 16 March cohort shows `0.0` D30. Day 30 of that cohort is 15 April, which is after the last data on 5 April. The zero is not "nobody came back", it is "we cannot know yet". This is a very common way to make a product look like it is collapsing. **Fix:** compare the day-N date with the last day of data and return `NULL` (as in 3.5), or filter to mature cohorts. Display "n/a", never 0.

### Warning 2: a range-end that includes the next period (subscription renewal double count)

If you treat `ended_on` as inclusive (`ended_on >= D`) while the data means exclusive, a renewal on the same day counts twice.

```sql
SELECT COUNT(*) AS wrong_active_subscriptions, COUNT(DISTINCT player_id) AS players
FROM subscriptions
WHERE started_on <= '2026-03-15' AND (ended_on IS NULL OR ended_on >= '2026-03-15');
```

<!-- output -->
```text
wrong_active_subscriptions  players
--------------------------  -------
6                           4
```

On 15 March this reports 6 subscriptions (subscription 5 is wrongly counted because it ended on that day, in addition to its renewal, subscription 6) while the correct number from 3.6 was 5. The number of **players** is unaffected (still 4), which is exactly why the bug survives player-level checks. **Fix:** agree whether the end date is inclusive or exclusive and write it in the table documentation; test with a renewal on the boundary.

### Warning 3: late data silently moves a "final" number

```sql
SELECT COUNT(*) AS d7_logins_visible_at_cutoff
FROM logins l
JOIN players p ON p.player_id = l.player_id
WHERE date(l.login_at) = date(p.signed_up_at, '+7 days')
  AND date(p.signed_up_at) = '2026-03-03';
```

<!-- output -->
```text
d7_logins_visible_at_cutoff
---------------------------
1
```

The query forgot to filter on `loaded_at`: it counts a login that the dashboard could not have shown at the cutoff (player 3's day-7 login, loaded on 13 March). If you use it to explain "why did the number change between Thursday and Friday?" it will show no change, because the filter is missing. **Fix:** keep a `loaded_at` filter parameter in the query that reproduces past reports, as in 3.3, and compare "as of Thursday" with "as of today".

### Warning 4: counting a pair twice in a self-join

```sql
SELECT COUNT(*) AS pairs_reported
FROM card_payments a
JOIN card_payments b
  ON b.card_id = a.card_id
 AND b.country <> a.country
 AND ABS(julianday(b.created_at) - julianday(a.created_at)) * 24 <= 1;
```

<!-- output -->
```text
pairs_reported
--------------
2
```

Card D has a single suspicious pair (FR and US), but without an order condition (`b.created_at > a.created_at`) the join returns it twice (a with b, and b with a): 2 rows. **Fix:** compare in one direction only, as in Pattern 4.

## Level 3 self-check

- Can you explain why you convert to a local time zone only to define a day, and name the dialect difference?
- Can you read a week-N retention matrix and say what its denominator is?
- Do you know why recent cohorts are provisional and how `loaded_at` lets you reproduce an old report?
- Can you state whether subscription end dates are inclusive and test a renewal on the boundary?
- Can you write velocity both with a window and with a self-join and make the two definitions identical?

---

# Say it out loud (60-90 seconds)

"I will define the metric before writing SQL. The first seven days are the half-open interval from the signup timestamp, start inclusive and end exclusive, so a purchase exactly seven days later is not included. Day zero is the signup day, in UTC unless we agree on a local zone, and I would say that a player who signs up at 23:30 gets a short day zero. I start from the players table and left join purchases with the window in the ON clause, so players with no purchases still appear with zero. I sum amounts, ignore NULL amounts and count how many there are. The 'more than X' goes in HAVING on the sum. I check the denominators: retention is retained players divided by the cohort that has had enough time to be observed, so a new cohort shows not-available, not zero. Late data can restate recent days, so I treat them as provisional. I would verify with one player by hand, for example player two, and I would run the same query with the calendar-day convention to show how much the answer depends on the choice. For fraud patterns I would use windows for velocity and a self-join for cross-country checks, in one direction only."

---

# Practice ladder

Every exercise creates its own tables, so each solution runs independently. The solutions print results you can check by hand.

## Easy 1: purchases on one day, half-open

Table `ex1_orders(order_id, amount, placed_at)`. Return the number of orders and their total on 5 June 2026 (UTC).

<details><summary>Solution</summary>

```sql
CREATE TABLE ex1_orders (order_id INTEGER, amount REAL, placed_at TEXT);
INSERT INTO ex1_orders VALUES
  (1, 10.0, '2026-06-04 23:59:59'),
  (2, 20.0, '2026-06-05 00:00:00'),
  (3, 30.0, '2026-06-05 13:30:00'),
  (4, 40.0, '2026-06-06 00:00:00');

SELECT COUNT(*) AS orders, SUM(amount) AS total
FROM ex1_orders
WHERE placed_at >= '2026-06-05' AND placed_at < '2026-06-06';
-- hand check: orders 2 and 3 only (order 4 is exactly the excluded end): 2 orders, total 50
```

<!-- output -->
```text
orders  total
------  -----
2       50
```

</details>

## Easy 2: show the `BETWEEN` bug and fix it

Table `ex2_orders(order_id, placed_at)` holds orders on 5 June 2026 (UTC) including one at `23:59:59.500`. Count the orders for 5 June with `BETWEEN '2026-06-05' AND '2026-06-05 23:59:59'` and with a half-open range, and show the two disagree.

<details><summary>Solution</summary>

```sql
CREATE TABLE ex2_orders (order_id INTEGER, placed_at TEXT);
INSERT INTO ex2_orders VALUES
  (1, '2026-06-04 23:59:59'),
  (2, '2026-06-05 00:00:00'),
  (3, '2026-06-05 13:30:00'),
  (4, '2026-06-05 23:59:59.500'),
  (5, '2026-06-06 00:00:00');

SELECT
  (SELECT COUNT(*) FROM ex2_orders WHERE placed_at BETWEEN '2026-06-05' AND '2026-06-05 23:59:59') AS between_count,
  (SELECT COUNT(*) FROM ex2_orders WHERE placed_at >= '2026-06-05' AND placed_at < '2026-06-06')   AS half_open_count;
-- the fractional row '23:59:59.500' is greater than '23:59:59', so BETWEEN misses it: 2 vs 3 (orders 2, 3 and 4)
```

<!-- output -->
```text
between_count  half_open_count
-------------  ---------------
2              3
```

</details>

## Medium 1: first 3 days, with zero-spend users and a threshold

Table `ex3_users(user_id, joined_at)` and `ex3_spend(user_id, amount, at)`. List every user with their spend in the first 3 days (rolling 72 hours, half-open) as 0 when none, and mark `big = 1` if the spend is strictly greater than 25.

<details><summary>Solution</summary>

```sql
CREATE TABLE ex3_users (user_id INTEGER, joined_at TEXT);
CREATE TABLE ex3_spend (user_id INTEGER, amount REAL, at TEXT);
INSERT INTO ex3_users VALUES (1, '2026-06-01 10:00:00'), (2, '2026-06-01 12:00:00'), (3, '2026-06-02 08:00:00'), (4, '2026-06-02 09:00:00');
INSERT INTO ex3_spend VALUES
  (1, 10.0, '2026-06-01 11:00:00'),
  (1, 15.0, '2026-06-03 09:59:59'),
  (1, 99.0, '2026-06-04 10:00:00'),
  (2, 25.0, '2026-06-02 12:00:00'),
  (3, NULL, '2026-06-02 09:00:00'),
  (3, 30.0, '2026-06-06 09:00:00');

SELECT u.user_id,
       COALESCE(SUM(s.amount), 0) AS spend_3d,
       CASE WHEN COALESCE(SUM(s.amount), 0) > 25 THEN 1 ELSE 0 END AS big
FROM ex3_users u
LEFT JOIN ex3_spend s
  ON s.user_id = u.user_id
 AND s.at >= u.joined_at
 AND s.at <  datetime(u.joined_at, '+3 days')
GROUP BY u.user_id
ORDER BY u.user_id;
-- hand check: user 1 = 25 (the 99 at exactly +72h is excluded; 10 + 15 = 25, not > 25) -> big 0;
-- user 2 = 25 -> big 0; user 3 = 0 (NULL ignored, 30 later); user 4 = 0 (no rows)
```

<!-- output -->
```text
user_id  spend_3d  big
-------  --------  ---
1        25        0
2        25        0
3        0         0
4        0         0
```

</details>

## Medium 2: conditional aggregation and ARPU / ARPPU

Tables `ex4_users(user_id, joined_at)` and `ex4_spend(user_id, amount, at)` hold the data below. Compute in one query: the number of users, the number of paying users in the first 3 days (spend greater than 0), revenue, ARPU and ARPPU.

<details><summary>Solution</summary>

```sql
CREATE TABLE ex4_users (user_id INTEGER, joined_at TEXT);
CREATE TABLE ex4_spend (user_id INTEGER, amount REAL, at TEXT);
INSERT INTO ex4_users VALUES (1, '2026-06-01 10:00:00'), (2, '2026-06-01 12:00:00'), (3, '2026-06-02 08:00:00'), (4, '2026-06-02 09:00:00');
INSERT INTO ex4_spend VALUES
  (1, 10.0, '2026-06-01 11:00:00'),
  (1, 15.0, '2026-06-03 09:59:59'),
  (1, 99.0, '2026-06-04 10:00:00'),
  (2, 25.0, '2026-06-02 12:00:00'),
  (3, NULL, '2026-06-02 09:00:00'),
  (3, 30.0, '2026-06-06 09:00:00');

WITH per_user AS (
  SELECT u.user_id, COALESCE(SUM(s.amount), 0) AS spend
  FROM ex4_users u
  LEFT JOIN ex4_spend s
    ON s.user_id = u.user_id AND s.at >= u.joined_at AND s.at < datetime(u.joined_at, '+3 days')
  GROUP BY u.user_id
)
SELECT COUNT(*) AS users,
       SUM(CASE WHEN spend > 0 THEN 1 ELSE 0 END) AS payers,
       SUM(spend) AS revenue,
       SUM(spend) / COUNT(*) AS arpu,
       SUM(spend) * 1.0 / SUM(CASE WHEN spend > 0 THEN 1 ELSE 0 END) AS arppu
FROM per_user;
-- hand check: spends are 25, 25, 0, 0 -> users 4, payers 2, revenue 50, ARPU 12.5, ARPPU 25
```

<!-- output -->
```text
users  payers  revenue  arpu  arppu
-----  ------  -------  ----  -----
4      2       50       12.5  25
```

</details>

## Senior 1: week-1 retention with a maturity rule

Table `ex5_users(user_id, signup_day)` and `ex5_active(user_id, day)`. Last day of data: `2026-06-20`. Define week-1 retention as "active on any day 7 to 13 after signup" (so days 7..13 inclusive). Return, per signup day, the cohort size, the mature flag and the rate (`NULL` when immature).

<details><summary>Solution</summary>

```sql
CREATE TABLE ex5_users (user_id INTEGER, signup_day TEXT);
CREATE TABLE ex5_active (user_id INTEGER, day TEXT);
INSERT INTO ex5_users VALUES (1, '2026-06-01'), (2, '2026-06-01'), (3, '2026-06-01'), (4, '2026-06-10'), (5, '2026-06-10');
INSERT INTO ex5_active VALUES
  (1, '2026-06-01'), (1, '2026-06-09'), (1, '2026-06-09'),
  (2, '2026-06-01'), (2, '2026-06-14'),
  (3, '2026-06-01'), (3, '2026-06-02'),
  (4, '2026-06-10'), (4, '2026-06-18'),
  (5, '2026-06-10');

SELECT u.signup_day,
       COUNT(DISTINCT u.user_id) AS cohort,
       date(u.signup_day, '+14 days') <= date('2026-06-20', '+1 day') AS mature,
       CASE WHEN date(u.signup_day, '+14 days') <= date('2026-06-20', '+1 day')
            THEN ROUND(100.0 * COUNT(DISTINCT a.user_id) / COUNT(DISTINCT u.user_id), 1) END AS week1_pct
FROM ex5_users u
LEFT JOIN ex5_active a
  ON a.user_id = u.user_id
 AND a.day >= date(u.signup_day, '+7 days')
 AND a.day <  date(u.signup_day, '+14 days')
GROUP BY u.signup_day
ORDER BY u.signup_day;
-- hand check, cohort 1 June (users 1,2,3): user 1 active on the 9th (day 8, inside 7..13), user 2 on the 14th (day 13, inside),
-- user 3 only days 0-1 -> 2/3 = 66.7%. Cohort 10 June: week 1 ends after 24 June > the data, so the rate is NULL (immature),
-- even though user 4 was active on the 18th.
```

<!-- output -->
```text
signup_day  cohort  mature  week1_pct
----------  ------  ------  ---------
2026-06-01  3       1       66.7
2026-06-10  2       0       NULL
```

</details>

## Senior 2: velocity two ways must agree

Table `ex6_pay(pay_id, card, ts)`. Flag payments that are the 3rd or later within 5 minutes (inclusive of a row exactly 5 minutes earlier) using (a) a `RANGE` window and (b) a self-join, and show the results are identical by returning rows that are in one but not the other (expect none).

<details><summary>Solution</summary>

```sql
CREATE TABLE ex6_pay (pay_id TEXT, card TEXT, ts TEXT);
INSERT INTO ex6_pay VALUES
  ('x1', 'k1', '2026-06-01 10:00:00'),
  ('x2', 'k1', '2026-06-01 10:02:00'),
  ('x3', 'k1', '2026-06-01 10:05:00'),
  ('x4', 'k1', '2026-06-01 10:20:00'),
  ('y1', 'k2', '2026-06-01 10:00:00'),
  ('y2', 'k2', '2026-06-01 10:00:00'),
  ('y3', 'k2', '2026-06-01 10:06:00');

WITH win AS (
  SELECT pay_id FROM (
    SELECT pay_id,
           COUNT(*) OVER (PARTITION BY card ORDER BY CAST(strftime('%s', ts) AS INTEGER)
                          RANGE BETWEEN 300 PRECEDING AND CURRENT ROW) AS n
    FROM ex6_pay
  ) WHERE n >= 3
),
sj AS (
  SELECT a.pay_id
  FROM ex6_pay a
  JOIN ex6_pay b ON b.card = a.card AND b.ts <= a.ts AND b.ts >= datetime(a.ts, '-5 minutes')
  GROUP BY a.pay_id
  HAVING COUNT(*) >= 3
)
SELECT 'window_only' AS side, pay_id FROM (SELECT pay_id FROM win EXCEPT SELECT pay_id FROM sj)
UNION ALL
SELECT 'selfjoin_only', pay_id FROM (SELECT pay_id FROM sj EXCEPT SELECT pay_id FROM win);

SELECT pay_id FROM (
  SELECT pay_id,
         COUNT(*) OVER (PARTITION BY card ORDER BY CAST(strftime('%s', ts) AS INTEGER)
                        RANGE BETWEEN 300 PRECEDING AND CURRENT ROW) AS n
  FROM ex6_pay
) WHERE n >= 3 ORDER BY pay_id;
-- hand check: x3 at 10:05 sees x1 (exactly 5 minutes earlier, included), x2 and itself = 3 -> flagged.
-- y2 sees y1 and itself (same timestamp, 2 rows) -> not flagged; y3 at 10:06 sees y1 and y2? they are 6 minutes earlier -> no.
-- The first query returns no rows, which is the verification: both definitions agree.
```

<!-- output -->
```text
side  pay_id
----  ------

pay_id
------
x3
```

</details>

## Explain it to an interviewer

"Walk me through how you would compute week-1 retention and what could make the number misleading." Answer in 6-8 sentences: definition, denominator, maturity, time zone, late data, and one hand check.

<details><summary>Solution</summary>

Model answer: "I would first fix the definition: cohort is the signup week, day 0 is the signup day in UTC, and a player is retained in week 1 if they have at least one login on days 7 to 13 after signup, with half-open day boundaries. The denominator is the cohort size, but only for cohorts that have had the full week 1 observed; a younger cohort is shown as not available instead of zero. I build one row per player and active week with DISTINCT so repeated logins do not inflate anything, then count retained players over the cohort size using COUNT DISTINCT, because joins can multiply rows. Three things can mislead: the time zone (a player signing up near midnight lands in a different day), late-arriving events that restate the last few days, and a changing definition of 'active'. I would check one player by hand, for example a player with logins on days 0, 1, 7 and 30, and confirm the matrix agrees. In the readout I would show the cohort sizes next to the percentages, so a 100% on three players is not mistaken for a trend."

</details>

---

# Cheat sheet

**Say first:** day 0 = signup day? time zone? start inclusive, end exclusive? NULL amounts? denominator?

**Ranges:** `ts >= start AND ts < end`. Never `BETWEEN` on timestamps. Adjacent ranges tile the time line.

**Per-player window:** put it in the join `ON`: `pu.ts >= pl.signup AND pu.ts < datetime(pl.signup, '+7 days')`.

**Zero-qualifying players:** start from `players`, `LEFT JOIN`, window in `ON`, `COALESCE(SUM(...), 0)`; filter in `WHERE` makes it an inner join.

**Threshold on a sum:** `HAVING SUM(amount) > X` (strict `>`); `SUM` ignores NULL; `COUNT(*)` vs `COUNT(col)`.

**Conditional aggregation:** `SUM(CASE WHEN cond THEN amount END)`; pieces must add up to the total.

**Fan-out:** two one-to-many joins multiply rows; aggregate to the key grain first.

**KPIs:** DAU / WAU (7 days) / MAU (30 days); stickiness = DAU / MAU; ARPU = revenue / all players; ARPPU = revenue / payers; funnel steps are ordered, report step-to-step and overall.

**Retention:** N-day return = active exactly on day N; rolling = any time in a range. Denominator = mature cohort; immature = `NULL`, not 0. Show cohort sizes.

**Late data:** keep `loaded_at`; provisional recent days; restate, do not silently change.

**Time zones:** store UTC; convert to local only to define a day. Postgres `AT TIME ZONE`; BigQuery `DATE(ts, 'Zone')`; SQLite fixed offsets only.

**Date arithmetic:** SQLite `date(x, '+7 days')`, Postgres `+ INTERVAL '7 days'`, BigQuery `TIMESTAMP_ADD(x, INTERVAL 7 DAY)`; week start differs (Monday vs Sunday).

**Subscriptions:** interval `[start, end)`; active on D: `start <= D AND (end IS NULL OR end > D)`; count players not subscriptions; `LAG(ended_on)` gives gap: 0 = renewal, positive = resubscribe.

**Suspicious card activity:** velocity = `COUNT(*) OVER (PARTITION BY card ORDER BY epoch RANGE BETWEEN n PRECEDING AND CURRENT ROW)`; test charges then large = self-join with a time lower bound; repeated declines = `ROWS BETWEEN 2 PRECEDING` sum of flags; countries = self-join in one direction with a time bound.

**Always:** check one entity by hand, and reconcile pieces to the total.
