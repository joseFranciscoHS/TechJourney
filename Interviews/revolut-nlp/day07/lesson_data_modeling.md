# Lesson: data modeling and warehouse design - OLTP vs OLAP, star schema, SCD, idempotent loads

This lesson is self-contained. You do not need any other file to follow it. Every table is created inside the lesson, and every output shown was produced by running the SQL (SQLite 3.45) or the Python (pandas 3.0) in this file.

**Who it is for:** you, preparing for a data-science or analytics interview where someone says "design a data warehouse for a retailer" and gives you a whiteboard and ten minutes. It starts from "why can't I just query the app's database" and ends with a script for the full answer.

**Example world:** a retailer with physical stores. It has `stores`, `products`, `customers`, `orders` (with order lines) and `returns`.

## Why this gets asked

Data scientists live downstream of data models. A bad model makes every metric argue with every other metric. The interviewer wants to see that you can:

1. Separate the system that runs the business (OLTP) from the system that answers questions about it (OLAP).
2. Choose the **grain** of each fact table before anything else, and say it out loud.
3. Split data into facts (events and measures) and dimensions (descriptions), with keys that survive change.
4. Write the metric query on your model, and know which measures can be added up and which cannot.
5. Handle change over time (a price changes, a customer moves), late data and re-runs without double counting.
6. Explain trade-offs (star vs snowflake, type 1 vs type 2) in business terms.

A strong answer sounds like: "First, what questions will people ask? Sales by store, product and month, and return rates. The grain of the sales fact is one row per order line. Dimensions are date, store, product and customer, with surrogate keys. Product price and category change, so the product dimension is type 2 with valid-from and valid-to. Loads are idempotent, keyed on the order line, and each night's partition can be re-run safely."

## Glossary (read once, refer back)

- **OLTP (online transaction processing):** the database behind an application. Many small reads and writes, normalized, optimized for correctness of each transaction.
- **OLAP (online analytical processing):** a database or warehouse for analysis. Few large reads that scan and aggregate many rows, denormalized, optimized for query speed and clarity.
- **Normalization:** storing each fact once, in the table where it belongs, and pointing to it with keys. Avoids update anomalies.
- **Denormalization:** copying descriptive columns into wide tables on purpose so queries need fewer joins.
- **Primary key / foreign key:** a primary key uniquely identifies a row; a foreign key refers to a primary key in another table.
- **Natural key:** an identifier that exists in the real world or the source system (a SKU, an order number).
- **Surrogate key:** a meaningless integer the warehouse generates for each dimension row. It does not change when the source changes its mind.
- **Fact table:** one row per event or measurement (an order line sold, a return). Contains foreign keys to dimensions and numeric **measures**.
- **Dimension table:** descriptive context (who, what, where, when) with many attributes to filter and group by.
- **Grain:** what exactly one row of a fact table represents. The most important decision in the design.
- **Star schema:** one central fact table with dimension tables directly around it.
- **Snowflake schema:** like a star, but dimensions are themselves normalized into sub-tables.
- **Degenerate dimension:** an identifier kept in the fact table with no dimension of its own (the order number).
- **Date dimension:** a table with one row per calendar day and attributes (month, weekday, holiday flag).
- **Additive measure:** can be summed across all dimensions (revenue). **Semi-additive:** can be summed across some dimensions but not time (account balance, stock on hand). **Non-additive:** cannot be summed (ratios, distinct counts).
- **SCD (slowly changing dimension):** a dimension attribute that changes rarely. **Type 1** overwrites it. **Type 2** keeps history by adding a new row with `valid_from` / `valid_to`.
- **Point-in-time join:** joining a fact to the dimension row that was valid at the fact's date.
- **Late-arriving data:** a fact or dimension row that reaches the warehouse after the period it belongs to.
- **Idempotent load:** running the same load twice gives the same result as running it once.
- **Partitioning:** splitting a big table by a column (usually date) so queries read only the needed slices and reloads are scoped.
- **Data contract:** an agreement between the producer and the consumers of a dataset about schema, meaning, freshness and quality.

---

# Level 1: Foundations

Goal: understand why an operational database is a poor place to analyse from, read an ER diagram, and see normalization and denormalization on a tiny example.

## 1.1 OLTP vs OLAP

| | OLTP (the app database) | OLAP (the warehouse) |
| --- | --- | --- |
| Typical operation | Insert one order, update one address | Sum revenue by month for all stores |
| Rows touched | A few | Millions |
| Schema style | Normalized, many tables | Denormalized: star or wide tables |
| Optimized for | Correctness of each write, low latency | Scan speed, simple queries |
| History | Current state (rows are overwritten) | Keeps history (snapshots, versions) |
| Users | The application | Analysts, data scientists, dashboards |

Running heavy analytics on the OLTP database slows the app, and the OLTP schema forces long join chains with column names only the developers understand. The warehouse is a copy, reshaped for questions.

## 1.2 The operational schema (OLTP), as an ER diagram in text

```
stores            customers         products
  store_id PK       customer_id PK    product_id PK
  name              name              name
  city              city              category
  country                             list_price
     |                  |                |
     | 1                | 1              | 1
     |                  |                |
     N                  N                N
  orders  -------------- (customer_id, store_id FKs)
  order_id PK                       order_lines
  customer_id FK                      order_id FK  } composite PK
  store_id FK       1 --- N           line_no      }
  ordered_at                          product_id FK
  status                              qty, unit_price
                                           | 1
                                           | N
                                        returns
                                          return_id PK
                                          order_id, line_no FK
                                          returned_at, qty, reason
```

Read it as sentences: one store has many orders; one customer has many orders; one order has many lines; one product appears on many lines; one line may have returns. "Has many" is the relationship; the arrow tells you which table holds the foreign key (the "many" side).

Create it and load a small, hand-checkable data set:

```sql
CREATE TABLE stores (store_id INTEGER PRIMARY KEY, name TEXT, city TEXT, country TEXT);
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE products (product_id INTEGER PRIMARY KEY, name TEXT, category TEXT, list_price REAL);
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers, store_id INTEGER REFERENCES stores,
                     ordered_at TEXT, status TEXT);
CREATE TABLE order_lines (order_id INTEGER REFERENCES orders, line_no INTEGER, product_id INTEGER REFERENCES products,
                          qty INTEGER, unit_price REAL, PRIMARY KEY (order_id, line_no));
CREATE TABLE returns (return_id INTEGER PRIMARY KEY, order_id INTEGER, line_no INTEGER, returned_at TEXT, qty INTEGER, reason TEXT);

INSERT INTO stores VALUES (1, 'Madrid Centro', 'Madrid', 'ES'), (2, 'Lisboa Chiado', 'Lisbon', 'PT'), (3, 'Berlin Mitte', 'Berlin', 'DE');
INSERT INTO customers VALUES (1, 'Ana', 'Madrid'), (2, 'Bruno', 'Lisbon'), (3, 'Carla', 'Berlin'), (4, 'Dani', 'Madrid');
INSERT INTO products VALUES (1, 'Desk Lamp', 'Home', 20.0), (2, 'Notebook', 'Stationery', 5.0), (3, 'Backpack', 'Bags', 40.0), (4, 'Mug', 'Home', 8.0);
INSERT INTO orders VALUES
  (1, 1, 1, '2025-01-05', 'completed'),
  (2, 2, 2, '2025-01-20', 'completed'),
  (3, 1, 1, '2025-02-02', 'completed'),
  (4, 3, 3, '2025-02-10', 'completed'),
  (5, 4, 1, '2025-02-14', 'completed'),
  (6, 2, 2, '2025-02-20', 'cancelled');
INSERT INTO order_lines VALUES
  (1, 1, 1, 2, 20.0), (1, 2, 2, 3, 5.0),
  (2, 1, 3, 1, 40.0),
  (3, 1, 4, 4, 8.0),
  (4, 1, 1, 1, 25.0), (4, 2, 3, 1, 40.0),
  (5, 1, 2, 10, 5.0), (5, 2, 4, 1, 8.0),
  (6, 1, 1, 1, 25.0);
INSERT INTO returns VALUES (1, 1, 1, '2025-01-12', 1, 'defect'), (2, 4, 2, '2025-02-15', 1, 'changed mind');

SELECT 'orders' AS tbl, COUNT(*) AS n FROM orders
UNION ALL SELECT 'order_lines', COUNT(*) FROM order_lines
UNION ALL SELECT 'returns', COUNT(*) FROM returns;
```

<!-- output -->
```text
tbl          n
-----------  -
orders       6
order_lines  9
returns      2
```

Note the lamp: it cost 20.0 in January and 25.0 in February (order 4 and the cancelled order 6). Its `list_price` in `products` says 20.0 because that table holds only the value at some moment. Keep that in mind: it becomes important in Level 3.

## 1.3 Normalization: why the app database looks like this

Imagine one flat table with a row per line and all the store, product and customer details repeated:

| order_id | store_name | store_city | product_name | category | qty |
| --- | --- | --- | --- | --- | --- |
| 1 | Madrid Centro | Madrid | Desk Lamp | Home | 2 |
| 3 | Madrid Centro | Madrid | Mug | Home | 4 |

If the Madrid store is renamed, you must update every row that mentions it; miss one and the data contradicts itself (an **update anomaly**). Normalization stores the store once, in `stores`, and refers to it by `store_id`. Write once, read through joins. That is the right design when thousands of transactions per second modify data.

## 1.4 The cost: analytical questions need many joins

"Revenue by country and product category for completed orders" touches five tables in the OLTP schema.

```sql
SELECT s.country, p.category, ROUND(SUM(l.qty * l.unit_price), 2) AS revenue
FROM order_lines l
JOIN orders o ON o.order_id = l.order_id
JOIN stores s ON s.store_id = o.store_id
JOIN products p ON p.product_id = l.product_id
WHERE o.status = 'completed'
GROUP BY s.country, p.category
ORDER BY s.country, p.category;
```

<!-- output -->
```text
country  category    revenue
-------  ----------  -------
DE       Bags        40
DE       Home        25
ES       Home        80
ES       Stationery  65
PT       Bags        40
```

Hand check one row: ES / Home is the lamps from order 1 (2 x 20 = 40) plus the mugs in orders 3 and 5 (32 + 8 = 40), so 80. Correct and readable here, but with 30 tables, dozens of status codes and slow scans on live data, it hurts. Denormalizing into a purpose-built shape fixes it, which is the next level.

## 1.5 Warning: analysing on the live database

Three reasons not to point dashboards at OLTP: heavy scans compete with customer-facing writes; the schema stores the *current* state (the lamp price, a customer's city) so history is lost; and each analyst re-implements business rules (what counts as a "completed" order?) differently. Move the rules into the warehouse, once.

## Level 1 self-check

- Can you give one sentence each for OLTP and OLAP, and one reason they are separate systems?
- Can you read the ER diagram and say which table holds each foreign key?
- Can you explain an update anomaly with one example?
- Can you say what you pay for normalization (more joins for reads)?

---

# Level 2: Working practitioner

Goal: build a star schema, declare the grain, use surrogate keys and a date dimension, load the facts, and write the metric queries. Know which measures can be summed.

## 2.1 Declare the grain first

Before drawing tables, answer: **what is one row of the main fact table?** Candidates for a retailer are "one row per order", "one row per order line" or "one row per product per store per day". The finest grain you can keep is the most flexible, because you can always aggregate up but never down. We choose:

- `fact_sales`: **one row per order line.** Measures: quantity, line amount. Degenerate dimension: order id and line number.
- `fact_returns`: **one row per returned order line.** Measures: quantity returned, refund amount.
- `fact_inventory_daily`: **one row per product per store per day** (a snapshot). Measure: units on hand.

Three separate fact tables, because they have three different grains. Putting returns into the sales fact (as extra columns) would mix grains and force NULLs or duplicates.

Write the questions the model must answer: revenue by month, store, country, category; best-selling products; return rate by category; distinct customers per month; stock on hand per store.

## 2.2 The dimensions, with surrogate keys

A dimension has a **surrogate key** (the warehouse's own integer) and keeps the **natural key** (the source id) as an ordinary column. Why surrogate keys: the source may reuse or change ids, different source systems may use clashing ids, and Level 3's history needs several rows per product, which a natural key cannot offer.

```sql
CREATE TABLE dim_store (store_key INTEGER PRIMARY KEY, store_id INTEGER, store_name TEXT, city TEXT, country TEXT);
CREATE TABLE dim_customer (customer_key INTEGER PRIMARY KEY, customer_id INTEGER, customer_name TEXT, city TEXT);
CREATE TABLE dim_product (product_key INTEGER PRIMARY KEY, product_id INTEGER, product_name TEXT, category TEXT, list_price REAL);

INSERT INTO dim_store (store_id, store_name, city, country) SELECT store_id, name, city, country FROM stores;
INSERT INTO dim_customer (customer_id, customer_name, city) SELECT customer_id, name, city FROM customers;
INSERT INTO dim_product (product_id, product_name, category, list_price) SELECT product_id, name, category, list_price FROM products;

-- the 'unknown' member: facts that cannot find their dimension row point here instead of being dropped
INSERT INTO dim_product (product_key, product_id, product_name, category, list_price) VALUES (-1, NULL, 'Unknown', 'Unknown', NULL);

SELECT * FROM dim_product ORDER BY product_key;
```

<!-- output -->
```text
product_key  product_id  product_name  category    list_price
-----------  ----------  ------------  ----------  ----------
-1           NULL        Unknown       Unknown     NULL
1            1           Desk Lamp     Home        20
2            2           Notebook      Stationery  5
3            3           Backpack      Bags        40
4            4           Mug           Home        8
```

Using `INTEGER PRIMARY KEY` lets SQLite generate the surrogate keys (1, 2, 3, ...) in insert order. Other databases use identity columns or sequences. The `-1` "unknown" member is a standard trick (used again in the late-arriving data section).

## 2.3 The date dimension

A date dimension has one row per day with every attribute you may want to group or filter by. It avoids repeating `strftime` logic in every query, makes fiscal calendars and holidays easy, and allows days with no activity to appear in reports. The key is an integer `YYYYMMDD`, readable and sortable.

```sql
CREATE TABLE dim_date (date_key INTEGER PRIMARY KEY, full_date TEXT, year INTEGER, month INTEGER, year_month TEXT,
                       day_of_week TEXT, is_weekend INTEGER);

WITH RECURSIVE d(x) AS (
  SELECT '2025-01-01'
  UNION ALL
  SELECT date(x, '+1 day') FROM d WHERE x < '2025-02-28'
)
INSERT INTO dim_date
SELECT CAST(strftime('%Y%m%d', x) AS INTEGER), x, CAST(strftime('%Y', x) AS INTEGER), CAST(strftime('%m', x) AS INTEGER),
       strftime('%Y-%m', x),
       CASE strftime('%w', x) WHEN '0' THEN 'Sun' WHEN '1' THEN 'Mon' WHEN '2' THEN 'Tue' WHEN '3' THEN 'Wed'
                              WHEN '4' THEN 'Thu' WHEN '5' THEN 'Fri' ELSE 'Sat' END,
       CASE WHEN strftime('%w', x) IN ('0', '6') THEN 1 ELSE 0 END
FROM d;

SELECT COUNT(*) AS days, MIN(full_date) AS first_day, MAX(full_date) AS last_day FROM dim_date;
SELECT * FROM dim_date WHERE full_date IN ('2025-01-05', '2025-02-14');
```

<!-- output -->
```text
days  first_day   last_day
----  ----------  ----------
59    2025-01-01  2025-02-28

date_key  full_date   year  month  year_month  day_of_week  is_weekend
--------  ----------  ----  -----  ----------  -----------  ----------
20250105  2025-01-05  2025  1      2025-01     Sun          1
20250214  2025-02-14  2025  2      2025-02     Fri          0
```

Hand check: January has 31 days and February 2025 has 28, so 59 rows.

## 2.4 The fact tables

Facts hold only keys and measures. We resolve each natural key to its surrogate key at load time. `order_id` and `line_no` stay as the degenerate dimension and also form the unique key of the grain.

```sql
CREATE TABLE fact_sales (
  date_key INTEGER, store_key INTEGER, customer_key INTEGER, product_key INTEGER,
  order_id INTEGER, line_no INTEGER, order_status TEXT, quantity INTEGER, line_amount REAL,
  PRIMARY KEY (order_id, line_no)
);

INSERT INTO fact_sales
SELECT CAST(strftime('%Y%m%d', o.ordered_at) AS INTEGER), ds.store_key, dc.customer_key, COALESCE(dp.product_key, -1),
       l.order_id, l.line_no, o.status, l.qty, l.qty * l.unit_price
FROM order_lines l
JOIN orders o ON o.order_id = l.order_id
JOIN dim_store ds ON ds.store_id = o.store_id
JOIN dim_customer dc ON dc.customer_id = o.customer_id
LEFT JOIN dim_product dp ON dp.product_id = l.product_id;

CREATE TABLE fact_returns (
  date_key INTEGER, store_key INTEGER, product_key INTEGER, order_id INTEGER, line_no INTEGER, return_qty INTEGER, refund_amount REAL,
  PRIMARY KEY (order_id, line_no)
);

INSERT INTO fact_returns
SELECT CAST(strftime('%Y%m%d', r.returned_at) AS INTEGER), fs.store_key, fs.product_key, r.order_id, r.line_no, r.qty,
       r.qty * (fs.line_amount * 1.0 / fs.quantity)
FROM returns r
JOIN fact_sales fs ON fs.order_id = r.order_id AND fs.line_no = r.line_no;

SELECT (SELECT COUNT(*) FROM fact_sales) AS sales_rows, (SELECT COUNT(*) FROM order_lines) AS source_lines,
       (SELECT COUNT(*) FROM fact_returns) AS return_rows;
```

<!-- output -->
```text
sales_rows  source_lines  return_rows
----------  ------------  -----------
9           9             2
```

Check your load by counting: the fact table must have exactly as many rows as the grain's source (9 order lines). A mismatch means a join dropped rows (inner join on a missing dimension) or multiplied them (a dimension with duplicate natural keys). That is why the product join is a `LEFT JOIN` with the `-1` fallback.

The refund is `return qty x unit amount of the original line`, which for the two returns is 20.0 (one lamp at 20) and 40.0 (one backpack).

## 2.5 The metric queries become simple

Because everything is one join away from the fact, queries read like the question.

```sql
-- revenue by month and country, completed orders only
SELECT d.year_month, s.country, SUM(f.line_amount) AS revenue
FROM fact_sales f
JOIN dim_date d ON d.date_key = f.date_key
JOIN dim_store s ON s.store_key = f.store_key
WHERE f.order_status = 'completed'
GROUP BY d.year_month, s.country
ORDER BY d.year_month, s.country;
```

<!-- output -->
```text
year_month  country  revenue
----------  -------  -------
2025-01     ES       55
2025-01     PT       40
2025-02     DE       65
2025-02     ES       90
```

Hand check against the source: January ES is order 1 (40 + 15 = 55), January PT is order 2 (40). February ES is order 3 (32) plus order 5 (50 + 8 = 58), so 90. February DE is order 4 (25 + 40 = 65). The cancelled February order in Lisbon is excluded.

```sql
-- top products by revenue, with category
SELECT p.product_name, p.category, SUM(f.quantity) AS units, SUM(f.line_amount) AS revenue
FROM fact_sales f JOIN dim_product p ON p.product_key = f.product_key
WHERE f.order_status = 'completed'
GROUP BY p.product_name, p.category
ORDER BY revenue DESC, p.product_name;

-- weekend share of revenue, using the date dimension
SELECT d.is_weekend, SUM(f.line_amount) AS revenue
FROM fact_sales f JOIN dim_date d ON d.date_key = f.date_key
WHERE f.order_status = 'completed'
GROUP BY d.is_weekend;
```

<!-- output -->
```text
product_name  category    units  revenue
------------  ----------  -----  -------
Backpack      Bags        2      80
Desk Lamp     Home        3      65
Notebook      Stationery  13     65
Mug           Home        5      40

is_weekend  revenue
----------  -------
0           163
1           87
```

## 2.6 Several fact tables: drill across, do not join facts directly

"Return rate by category" needs sales and returns, which are different facts. The tempting query joins the two fact tables directly on a shared dimension key. Let us see why that fails.

```sql
-- WRONG: joining two facts on product_key multiplies rows (many sales rows x many return rows per product)
SELECT p.category, SUM(f.line_amount) AS revenue_wrong, SUM(r.refund_amount) AS refunds_wrong
FROM fact_sales f
JOIN fact_returns r ON r.product_key = f.product_key
JOIN dim_product p ON p.product_key = f.product_key
WHERE f.order_status = 'completed'
GROUP BY p.category;
```

<!-- output -->
```text
category  revenue_wrong  refunds_wrong
--------  -------------  -------------
Bags      80             80
Home      65             40
```

Compare with the true figures (Bags revenue 80 and refunds 40; Home revenue 105 and refunds 20; Stationery revenue 65). Two bugs show up at once. The refunds are too big (Bags 80, Home 40) because each refund row is repeated once for every sales row of the same product. And Stationery and part of Home vanish because the inner join keeps only products that have returns (Home shows 65, the lamps, and loses the mugs). The correct pattern, called **drill across**, aggregates each fact to the shared dimension grain first, then joins the small results.

```sql
WITH sales AS (
  SELECT product_key, SUM(line_amount) AS revenue FROM fact_sales WHERE order_status = 'completed' GROUP BY product_key
), refunds AS (
  SELECT product_key, SUM(refund_amount) AS refunded FROM fact_returns GROUP BY product_key
)
SELECT p.category, SUM(s.revenue) AS revenue, COALESCE(SUM(rf.refunded), 0) AS refunded,
       ROUND(COALESCE(SUM(rf.refunded), 0) * 100.0 / SUM(s.revenue), 1) AS refund_pct
FROM sales s
JOIN dim_product p ON p.product_key = s.product_key
LEFT JOIN refunds rf ON rf.product_key = s.product_key
GROUP BY p.category
ORDER BY p.category;
```

<!-- output -->
```text
category    revenue  refunded  refund_pct
----------  -------  --------  ----------
Bags        80       40        50
Home        105      20        19
Stationery  65       0         0
```

Hand check: Home revenue is lamps (40 + 25 = 65) plus mugs (32 + 8 = 40), 105. Refunds in Home: the lamp return, 20.0. Bags: backpacks 40 + 40 = 80, refund 40, so 50 percent. Stationery has no refund, so the left join and `COALESCE` give 0.

## 2.7 Additive, semi-additive and non-additive measures

- **Additive:** `line_amount` and `quantity` can be summed over any dimension (day, store, product).
- **Semi-additive:** `units_on_hand` in an inventory snapshot. You can sum across stores at one date, but summing across dates is meaningless (stock on January 31 and on February 28 are the same units, counted twice). Across time you use the last value, the average or the min/max.
- **Non-additive:** ratios (return percentage) and distinct counts. Store the numerator and denominator and divide at the end.

```sql
CREATE TABLE fact_inventory_daily (date_key INTEGER, store_key INTEGER, product_key INTEGER, units_on_hand INTEGER,
                                   PRIMARY KEY (date_key, store_key, product_key));
INSERT INTO fact_inventory_daily VALUES
  (20250131, 1, 1, 10), (20250131, 2, 1, 4),
  (20250228, 1, 1, 8),  (20250228, 2, 1, 3);

-- right: total across stores for each date
SELECT date_key, SUM(units_on_hand) AS total_units FROM fact_inventory_daily WHERE product_key = 1 GROUP BY date_key ORDER BY date_key;

-- wrong: summing across dates counts the same stock twice
SELECT SUM(units_on_hand) AS wrong_total FROM fact_inventory_daily WHERE product_key = 1;

-- right: the latest snapshot per store, then sum
SELECT SUM(units_on_hand) AS latest_units
FROM fact_inventory_daily
WHERE product_key = 1 AND date_key = (SELECT MAX(date_key) FROM fact_inventory_daily);
```

<!-- output -->
```text
date_key  total_units
--------  -----------
20250131  14
20250228  11

wrong_total
-----------
25

latest_units
------------
11
```

Non-additive example: distinct customers. The monthly counts do not add up to the yearly count if a customer buys in two months.

```sql
SELECT d.year_month, COUNT(DISTINCT f.customer_key) AS customers
FROM fact_sales f JOIN dim_date d ON d.date_key = f.date_key
WHERE f.order_status = 'completed'
GROUP BY d.year_month;

SELECT COUNT(DISTINCT customer_key) AS customers_overall FROM fact_sales WHERE order_status = 'completed';
```

<!-- output -->
```text
year_month  customers
----------  ---------
2025-01     2
2025-02     3

customers_overall
-----------------
4
```

January has Ana (1) and Bruno (2) = 2 customers; February has Ana, Carla and Dani = 3; the two months sum to 5, but there are only 4 distinct customers overall because Ana bought in both. Never sum a distinct count.

## 2.8 Warnings at this level

**Warning 1: mixed grains in one fact table.** Putting order-level shipping cost on every order line, then summing, counts the shipping once per line.

```sql
CREATE TABLE bad_fact (order_id INTEGER, line_no INTEGER, line_amount REAL, shipping_cost REAL);
INSERT INTO bad_fact VALUES (1, 1, 40.0, 4.0), (1, 2, 15.0, 4.0), (2, 1, 40.0, 5.0);
SELECT SUM(shipping_cost) AS wrong_shipping FROM bad_fact;
```

<!-- output -->
```text
wrong_shipping
--------------
13
```

The true shipping total is 4 + 5 = 9, but the query says 13 because order 1's 4.0 is repeated on both lines. Fix: put order-level measures in an order-grain fact table, or allocate them across lines and document the allocation.

**Warning 2: joining two fact tables directly.** Shown in 2.6. Fix: aggregate each fact to the common dimension grain, then join (drill across).

**Warning 3: inner joining to a dimension during load.** A fact whose dimension row is missing disappears silently and the totals fall. Fix: left join with an "unknown" member and monitor the share of facts pointing at it.

```sql
INSERT INTO order_lines VALUES (3, 2, 99, 1, 7.0);   -- a product that is not in the dimension yet

SELECT COUNT(*) AS inner_join_rows FROM order_lines l JOIN dim_product dp ON dp.product_id = l.product_id;
SELECT COUNT(*) AS left_join_rows FROM order_lines l LEFT JOIN dim_product dp ON dp.product_id = l.product_id;
```

<!-- output -->
```text
inner_join_rows
---------------
9

left_join_rows
--------------
10
```

The inner join silently loses the new line (9 vs 10 rows); the left join keeps it so it can be mapped to the `-1` member and counted.

**Warning 4: surrogate-key meaning.** Never encode meaning into a surrogate key or expose it to business users as an identifier. Natural keys stay in the dimension for people and for joining to other systems.

## Level 2 self-check

- Can you state the grain of each fact table in one sentence?
- Can you say why a surrogate key is used, and where the natural key goes?
- Can you list which of revenue, units on hand and distinct customers are additive?
- Can you write a "revenue by month and country" query on the star and hand-check one row?
- Can you explain drill-across and when two facts cannot be joined directly?

---

# Level 3: Senior / Lead

Goal: handle change over time (slowly changing dimensions), late data, re-runs, scale (partitioning), agreements between teams (contracts), and present the whole design in ten minutes.

## 3.1 Slowly changing dimensions: type 1 vs type 2

Dimension attributes change: a product gets a new price or moves to another category, a customer moves city. What should reports say about past events?

- **Type 1 (overwrite):** replace the old value. Simple, history lost. Right for corrections (fixing a typo) and for attributes where only the current value matters.
- **Type 2 (add a row):** close the old row and insert a new one, each with `valid_from`, `valid_to` (exclusive end, with a far-future date for the current row) and `is_current`. Each version has its own surrogate key. History is kept; facts can point at the version valid when they happened.
- **Type 3 (add a column):** keep only "previous value" next to "current value". Rarely used; mention it exists.

Worked example: the desk lamp cost 20.00 until the end of 2025-02-04 and 25.00 from 2025-02-05. First, the type 1 approach on a copy of the dimension.

```sql
CREATE TABLE dim_product_t1 (product_id INTEGER PRIMARY KEY, product_name TEXT, list_price REAL);
INSERT INTO dim_product_t1 SELECT product_id, product_name, list_price FROM dim_product WHERE product_id IS NOT NULL;

UPDATE dim_product_t1 SET list_price = 25.0 WHERE product_id = 1;   -- type 1: overwrite

SELECT product_id, product_name, list_price FROM dim_product_t1 WHERE product_id = 1;
```

<!-- output -->
```text
product_id  product_name  list_price
----------  ------------  ----------
1           Desk Lamp     25
```

After the overwrite, the lamp always shows 25.0. January sales of lamps were made at 20.0. A report that multiplies quantity by the dimension's price now says the January lamp revenue was 2 x 25 = 50, but the real amount was 40.

Now type 2. A new table keeps both versions, with a surrogate key per version.

```sql
CREATE TABLE dim_product_h (
  product_key INTEGER PRIMARY KEY, product_id INTEGER, product_name TEXT, category TEXT, list_price REAL,
  valid_from TEXT, valid_to TEXT, is_current INTEGER
);

INSERT INTO dim_product_h (product_id, product_name, category, list_price, valid_from, valid_to, is_current)
SELECT product_id, product_name, category, list_price, '2025-01-01', '9999-12-31', 1 FROM dim_product WHERE product_id IS NOT NULL;

-- the price change arrives: close the current lamp row, insert the new version (two statements, one transaction in practice)
UPDATE dim_product_h SET valid_to = '2025-02-05', is_current = 0 WHERE product_id = 1 AND is_current = 1;
INSERT INTO dim_product_h (product_id, product_name, category, list_price, valid_from, valid_to, is_current)
VALUES (1, 'Desk Lamp', 'Home', 25.0, '2025-02-05', '9999-12-31', 1);

SELECT product_key, product_id, list_price, valid_from, valid_to, is_current FROM dim_product_h WHERE product_id = 1 ORDER BY product_key;
```

<!-- output -->
```text
product_key  product_id  list_price  valid_from  valid_to    is_current
-----------  ----------  ----------  ----------  ----------  ----------
1            1           20          2025-01-01  2025-02-05  0
5            1           25          2025-02-05  9999-12-31  1
```

The intervals are half open: `valid_from <= date < valid_to`. The first version covers 2025-01-01 up to but not including 2025-02-05; the second begins on 2025-02-05. Half-open intervals mean there is no gap and no overlap at the boundary day, and no ambiguity about which row owns February 5.

## 3.2 The point-in-time join

When loading facts, look up the dimension version **valid on the event date**. That is a range join, not an equality join.

```sql
CREATE TABLE fact_sales_h AS
SELECT CAST(strftime('%Y%m%d', o.ordered_at) AS INTEGER) AS date_key, o.store_id, l.order_id, l.line_no, o.status AS order_status,
       dp.product_key, l.qty AS quantity, l.qty * l.unit_price AS line_amount
FROM order_lines l
JOIN orders o ON o.order_id = l.order_id
JOIN dim_product_h dp ON dp.product_id = l.product_id AND o.ordered_at >= dp.valid_from AND o.ordered_at < dp.valid_to
WHERE l.product_id <> 99;

SELECT f.order_id, f.line_no, o.ordered_at, dp.product_key, dp.list_price, f.quantity, f.line_amount,
       f.quantity * dp.list_price AS price_x_qty
FROM fact_sales_h f
JOIN orders o ON o.order_id = f.order_id
JOIN dim_product_h dp ON dp.product_key = f.product_key
WHERE dp.product_id = 1
ORDER BY f.order_id;
```

<!-- output -->
```text
order_id  line_no  ordered_at  product_key  list_price  quantity  line_amount  price_x_qty
--------  -------  ----------  -----------  ----------  --------  -----------  -----------
1         1        2025-01-05  1            20          2         40           40
4         1        2025-02-10  5            25          1         25           25
6         1        2025-02-20  5            25          1         25           25
```

Each lamp sale joins to exactly one version: orders 1 (January) points to the 20.0 version, and orders 4 and 6 (February) to the 25.0 version. For each, `price_x_qty` equals the real `line_amount`, which is the test that history was preserved. Always verify that every fact matched exactly one version.

```sql
SELECT (SELECT COUNT(*) FROM order_lines WHERE product_id <> 99) AS source_lines,
       (SELECT COUNT(*) FROM fact_sales_h) AS fact_rows,
       (SELECT COUNT(*) FROM (SELECT order_id, line_no FROM fact_sales_h GROUP BY order_id, line_no HAVING COUNT(*) > 1)) AS duplicated_lines;
```

<!-- output -->
```text
source_lines  fact_rows  duplicated_lines
------------  ---------  ----------------
9             9          0
```

If `fact_rows` were smaller, a fact fell in a gap between versions (or had no product); if larger, versions overlap. Both are data-quality bugs that the half-open convention prevents.

## 3.3 Warning: type 2 joins that fan out

Joining facts to a type 2 dimension on the natural key alone (without the date range) matches every version and multiplies rows.

```sql
SELECT COUNT(*) AS lamp_lines_wrong, SUM(l.qty * l.unit_price) AS lamp_amount_wrong
FROM order_lines l JOIN dim_product_h dp ON dp.product_id = l.product_id
WHERE l.product_id = 1;

SELECT COUNT(*) AS lamp_lines, SUM(l.qty * l.unit_price) AS lamp_amount
FROM order_lines l WHERE l.product_id = 1;
```

<!-- output -->
```text
lamp_lines_wrong  lamp_amount_wrong
----------------  -----------------
6                 180

lamp_lines  lamp_amount
----------  -----------
3           90
```

The wrong query returns double the lines and double the amount, because each lamp line matches both versions. Fix: include the validity range in the join or use the surrogate key stored in the fact. The same fan-out appears when someone joins a fact (with a surrogate key) back to the dimension on `product_id` to "get the current name".

Which type to use is a question to ask the business: "When we report on last January, should the lamp be in the category it had then or the category it has now?" Both answers are legitimate; type 2 allows either (filter on `is_current` for "as of today"), type 1 only allows "now".

## 3.4 Star vs snowflake

A **snowflake** normalizes dimensions: `dim_product` holds a `category_key` that points to `dim_category`, which points to `dim_department`. Benefits: less repeated text, a single place to edit a category name. Costs: more joins in every query, more confusing for analysts, and columnar warehouses compress repeated text well, so the storage saving is small. The common advice: **default to a star**; snowflake only when a sub-dimension is shared by several dimensions or is huge and changes independently.

```sql
CREATE TABLE dim_category (category_key INTEGER PRIMARY KEY, category TEXT, department TEXT);
INSERT INTO dim_category VALUES (1, 'Home', 'Living'), (2, 'Stationery', 'Office'), (3, 'Bags', 'Travel');

-- the star query needs one join; the snowflake version needs two to reach the department
SELECT c.department, SUM(f.line_amount) AS revenue
FROM fact_sales f
JOIN dim_product p ON p.product_key = f.product_key
JOIN dim_category c ON c.category = p.category
WHERE f.order_status = 'completed'
GROUP BY c.department
ORDER BY c.department;
```

<!-- output -->
```text
department  revenue
----------  -------
Living      105
Office      65
Travel      80
```

## 3.5 Late-arriving data

Two kinds, with different fixes.

**Late-arriving fact:** an event dated in the past arrives after the period was reported. A line from 2025-01-25 turns up on 1 March. Since the fact table is keyed on the grain and the date key comes from the event, the row lands in January and the January totals change, which is correct but must be communicated (restatement). With a type 2 dimension, the point-in-time join picks the version valid in January, not today's version.

**Late-arriving dimension (early-arriving fact):** a sale arrives before the product exists in the dimension. Load it against the `-1` Unknown member (or create an "inferred" row with only the natural key), and repair when the real row arrives.

```sql
-- the line for the unknown product 99 loaded earlier points to the Unknown member
CREATE TABLE fact_sales_late (order_id INTEGER, line_no INTEGER, product_id INTEGER, product_key INTEGER, line_amount REAL, PRIMARY KEY (order_id, line_no));
INSERT INTO fact_sales_late
SELECT l.order_id, l.line_no, l.product_id, COALESCE(dp.product_key, -1), l.qty * l.unit_price
FROM order_lines l LEFT JOIN dim_product dp ON dp.product_id = l.product_id;

SELECT product_key, COUNT(*) AS lines, SUM(line_amount) AS amount FROM fact_sales_late GROUP BY product_key ORDER BY product_key;

-- product 99 finally arrives in the dimension
INSERT INTO dim_product (product_id, product_name, category, list_price) VALUES (99, 'Gift Card', 'Services', 7.0);

-- repair: re-point only facts that still use the Unknown member
UPDATE fact_sales_late
SET product_key = (SELECT dp.product_key FROM dim_product dp WHERE dp.product_id = fact_sales_late.product_id)
WHERE product_key = -1 AND product_id IN (SELECT product_id FROM dim_product);

SELECT product_key, COUNT(*) AS lines FROM fact_sales_late WHERE product_id = 99 GROUP BY product_key;
```

<!-- output -->
```text
product_key  lines  amount
-----------  -----  ------
-1           1      7
1            3      90
2            2      65
3            2      80
4            2      40

product_key  lines
-----------  -----
5            1
```

The repair is idempotent: running it again changes nothing because no row has `-1` anymore. Monitor "share of facts on the Unknown member" per load; a jump means an upstream problem.

## 3.6 Idempotent loads

A job will be retried, run twice by accident, or re-run for a date range after a bug fix. The load must give the same result each time. Three common patterns:

1. **Upsert on the grain key:** `INSERT ... ON CONFLICT DO UPDATE` (or `INSERT OR REPLACE`).
2. **Delete-then-insert a partition:** remove the partition for the date being loaded, insert it again, inside one transaction.
3. **`MERGE`** (in warehouses that support it) to handle insert, update and sometimes delete in one statement.

**Warning: the retry that doubles the numbers.** First, what goes wrong without idempotency:

```sql
CREATE TABLE load_demo (order_id INTEGER, line_no INTEGER, line_amount REAL);
INSERT INTO load_demo SELECT order_id, line_no, qty * unit_price FROM order_lines WHERE order_id = 1;
INSERT INTO load_demo SELECT order_id, line_no, qty * unit_price FROM order_lines WHERE order_id = 1;   -- the retry

SELECT COUNT(*) AS rows_after_retry, SUM(line_amount) AS amount FROM load_demo;
```

<!-- output -->
```text
rows_after_retry  amount
----------------  ------
4                 110
```

The retry doubles the rows (4 instead of 2): the amount is 110.0 instead of the true 55.0. Now the same load with a key on the grain.

```sql
CREATE TABLE load_demo_ok (order_id INTEGER, line_no INTEGER, line_amount REAL, PRIMARY KEY (order_id, line_no));

INSERT INTO load_demo_ok SELECT order_id, line_no, qty * unit_price FROM order_lines WHERE order_id = 1
ON CONFLICT (order_id, line_no) DO UPDATE SET line_amount = excluded.line_amount;
INSERT INTO load_demo_ok SELECT order_id, line_no, qty * unit_price FROM order_lines WHERE order_id = 1
ON CONFLICT (order_id, line_no) DO UPDATE SET line_amount = excluded.line_amount;

SELECT COUNT(*) AS rows_after_retry, SUM(line_amount) AS amount FROM load_demo_ok;

-- INSERT OR REPLACE does the same here (it deletes the conflicting row and inserts the new one)
INSERT OR REPLACE INTO load_demo_ok SELECT order_id, line_no, qty * unit_price FROM order_lines WHERE order_id = 1;
SELECT COUNT(*) AS rows_after_replace, SUM(line_amount) AS amount FROM load_demo_ok;
```

<!-- output -->
```text
rows_after_retry  amount
----------------  ------
2                 55

rows_after_replace  amount
------------------  ------
2                   55
```

The second version keeps 2 rows and 55.0 however many times you run it. Note a subtlety: `INSERT OR REPLACE` deletes and re-inserts, which would also wipe columns you did not supply (and fire delete triggers), whereas `ON CONFLICT DO UPDATE` changes only the columns you name. For updated source values (a corrected amount), both overwrite the old one.

The partition version is often safer for big daily loads, because it also removes rows that no longer exist in the source:

```sql
-- delete-then-insert for one date; wrap in a transaction in a real job
DELETE FROM load_demo_ok WHERE order_id = 1;
INSERT INTO load_demo_ok SELECT order_id, line_no, qty * unit_price FROM order_lines WHERE order_id = 1;
SELECT COUNT(*) AS rows_after_reload FROM load_demo_ok;
```

<!-- output -->
```text
rows_after_reload
-----------------
2
```

The warehouse dialects offer `MERGE`. It is not available in SQLite, so the next block is shown but not executed. Syntax differs by product (Postgres 15+, SQL Server, Snowflake, BigQuery all differ in details), so check the one you use.

```sql
-- skip
-- MERGE sketch (not executed here; dialect differences apply)
MERGE INTO fact_sales AS t
USING staging_sales AS s
  ON t.order_id = s.order_id AND t.line_no = s.line_no
WHEN MATCHED THEN UPDATE SET quantity = s.quantity, line_amount = s.line_amount
WHEN NOT MATCHED THEN INSERT (order_id, line_no, quantity, line_amount) VALUES (s.order_id, s.line_no, s.quantity, s.line_amount);
```

How to prove idempotency in a test: run the load, record row count and a checksum such as `SUM(line_amount)`, run it again, assert both are unchanged.

## 3.7 Partitioning and scale

At warehouse scale, tables hold billions of rows. Partitioning by date means:

- queries that filter on date read only the matching partitions (partition pruning);
- loads and repairs are scoped: reload one day without touching the rest;
- old partitions can be archived or dropped by age (retention, GDPR deletion windows).

Partition on the column most queries filter by (usually the event date), and avoid columns with huge cardinality. Clustering or sorting inside partitions by a second column (store, customer) speeds up the next most common filter. The DDL is dialect specific, so these two snippets are shown but not executed.

```sql
-- skip
-- Postgres declarative partitioning (sketch)
CREATE TABLE fact_sales_pg (order_id bigint, line_no int, sale_date date NOT NULL, store_key int, line_amount numeric)
PARTITION BY RANGE (sale_date);
CREATE TABLE fact_sales_2025_01 PARTITION OF fact_sales_pg FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');
```

```sql
-- skip
-- BigQuery partition and cluster (sketch)
CREATE TABLE sales.fact_sales (order_id INT64, line_no INT64, sale_date DATE, store_key INT64, line_amount NUMERIC)
PARTITION BY sale_date
CLUSTER BY store_key;
```

To make the benefit concrete, here is a computed estimate (with assumed volumes, not measurements): three years of sales with 2,000,000 lines per day, and a dashboard query that needs the last 7 days.

```python
import pandas as pd

lines_per_day = 2_000_000
days_in_table = 3 * 365
query_days = 7

scanned_unpartitioned = lines_per_day * days_in_table          # without pruning the engine reads everything
scanned_partitioned = lines_per_day * query_days                # with date partitions it reads the 7 matching ones
summary = pd.DataFrame({
    "layout": ["unpartitioned", "partitioned by date"],
    "rows_scanned": [scanned_unpartitioned, scanned_partitioned],
})
summary["share_of_table"] = (summary["rows_scanned"] / scanned_unpartitioned).round(4)
print(summary)
print("reduction factor:", round(scanned_unpartitioned / scanned_partitioned, 1))
```

<!-- output -->
```text
                layout  rows_scanned  share_of_table
0        unpartitioned    2190000000          1.0000
1  partitioned by date      14000000          0.0064
reduction factor: 156.4
```

The factor is simply `days_in_table / query_days`. If the query does not filter on the partition column, or wraps it in a function, pruning may not happen: the benefit disappears silently.

## 3.8 Data contracts

A **data contract** is a written, checkable agreement between the team that produces a dataset and the teams that consume it. It covers: schema (names, types, nullability), meaning (the definition of "completed order"), keys and grain, freshness (arrives by 06:00), volume ranges, allowed values, ownership, and the process for breaking changes (notice period, versioning). Its purpose is to move failures from "the dashboard is wrong on Monday" to "the load was rejected on Sunday night".

```python
import pandas as pd

contract = {
    "name": "orders_feed",
    "grain_key": ["order_id", "line_no"],
    "columns": {
        "order_id": {"dtype": "int64", "nullable": False},
        "line_no": {"dtype": "int64", "nullable": False},
        "status": {"dtype": "str", "nullable": False, "allowed": ["completed", "cancelled"]},
        "line_amount": {"dtype": "float64", "nullable": False, "min": 0.0},
    },
    "min_rows": 1,
}

def check_contract(df, contract):
    problems = []
    for col, spec in contract["columns"].items():
        if col not in df.columns:
            problems.append(f"missing column {col}")
            continue
        if str(df[col].dtype) != spec["dtype"]:
            problems.append(f"{col}: dtype {df[col].dtype}, expected {spec['dtype']}")
        if not spec["nullable"] and df[col].isna().any():
            problems.append(f"{col}: {int(df[col].isna().sum())} nulls")
        if "allowed" in spec and (~df[col].isin(spec["allowed"])).any():
            bad = sorted(set(df.loc[~df[col].isin(spec["allowed"]), col].astype(str)))
            problems.append(f"{col}: values outside allowed set {bad}")
        if "min" in spec and (df[col] < spec["min"]).any():
            problems.append(f"{col}: values below {spec['min']}")
    if df.duplicated(contract["grain_key"]).any():
        problems.append(f"duplicate grain keys {contract['grain_key']}")
    if len(df) < contract["min_rows"]:
        problems.append("too few rows")
    return problems

good = pd.DataFrame({"order_id": [1, 1, 2], "line_no": [1, 2, 1], "status": ["completed", "completed", "cancelled"],
                     "line_amount": [40.0, 15.0, 40.0]})
bad = pd.DataFrame({"order_id": [1, 1, 2], "line_no": [1, 1, 1], "status": ["completed", "done", "cancelled"],
                    "line_amount": [40.0, -15.0, None]})
print("good:", check_contract(good, contract))
for p in check_contract(bad, contract):
    print("bad :", p)
```

<!-- output -->
```text
good: []
bad : status: values outside allowed set ['done']
bad : line_amount: 1 nulls
bad : line_amount: values below 0.0
bad : duplicate grain keys ['order_id', 'line_no']
```

In practice the contract lives in version control, is enforced in the pipeline (reject or quarantine the batch), and has an owner who is paged. Tools exist for this, but the idea is what matters.

## 3.9 Warning: a type 2 dimension without a tested boundary

If one version ends on `2025-02-05` and the next starts on `2025-02-06`, a sale on February 5 matches neither. If both use `<=`, it matches both. The cure is the half-open convention plus a test that every fact matches exactly one version.

```sql
-- demonstration of a gap: closed-interval version with an off-by-one in valid_to
CREATE TABLE dim_gap (product_id INTEGER, price REAL, valid_from TEXT, valid_to TEXT);
INSERT INTO dim_gap VALUES (1, 20.0, '2025-01-01', '2025-02-04'), (1, 25.0, '2025-02-06', '9999-12-31');   -- Feb 5 is missing
CREATE TABLE sale_day (sale_id INTEGER, product_id INTEGER, sold_on TEXT);
INSERT INTO sale_day VALUES (1, 1, '2025-02-04'), (2, 1, '2025-02-05'), (3, 1, '2025-02-06');

SELECT s.sale_id, s.sold_on, COUNT(g.price) AS matched_versions
FROM sale_day s LEFT JOIN dim_gap g
  ON g.product_id = s.product_id AND s.sold_on >= g.valid_from AND s.sold_on <= g.valid_to
GROUP BY s.sale_id, s.sold_on
ORDER BY s.sale_id;
```

<!-- output -->
```text
sale_id  sold_on     matched_versions
-------  ----------  ----------------
1        2025-02-04  1
2        2025-02-05  0
3        2025-02-06  1
```

Sale 2 on February 5 matches zero versions: an inner join would drop it, and a revenue report would be short with no error. Such a "matches exactly one" assertion should be a standing test in the pipeline.

## 3.10 Putting the design in front of a Product Owner

Avoid "slowly changing dimension type 2". Say: "We keep a record of what each product looked like on each day, so a report about last January uses last January's price and category. If a price is corrected later, we can still show what customers saw at the time. The cost is a few more rows and a rule we test every night."

## 3.11 A 10-minute answer script: "design a data warehouse for X"

Use the same frame for any X (a bank, ride-hailing, a streaming service). Times are a guide.

1. **Minute 0-1: clarify.** Who uses it and for which decisions? What are the top 5 questions (revenue by store/month, return rate, stock)? Which source systems? Freshness (daily or near real time)? Volumes? Privacy limits?
2. **Minute 1-2: sources and architecture.** OLTP sources (orders, products, customers) land in a raw/staging layer unchanged, then are modeled in the warehouse layer, then exposed as marts/semantic layer for dashboards.
3. **Minute 2-4: grain and facts.** "Sales fact: one row per order line. Returns fact: one row per returned line. Inventory snapshot: one row per product per store per day." Name measures and whether each is additive.
4. **Minute 4-6: dimensions.** Date, store, product, customer; surrogate keys plus natural keys; degenerate order id; an Unknown member. Draw the star in text.
5. **Minute 6-7: change over time.** Which attributes need history? Product price and category, customer region: type 2 with `valid_from` / `valid_to`; corrections are type 1. Point-in-time joins at load.
6. **Minute 7-8: loads.** Incremental by event date, idempotent (upsert on the grain key or partition replace), late-arriving facts and dimensions handled, row-count and total reconciliation to the source.
7. **Minute 8-9: quality and contracts.** Contract per source feed, tests (uniqueness of the grain key, referential integrity, share of Unknown keys, freshness), alerting and ownership.
8. **Minute 9-10: performance, access, and risks.** Partition by date, cluster by store, aggregates for dashboards, role-based access and PII masking (customer names), retention. Close with the trade-offs you made and what you would ask next.

To show a sample in a few lines, here is the metric query from that design which an interviewer will most likely ask you to write on the spot.

```sql
-- "revenue and units by month and category, completed orders only, net of returns" - drill across, then join
WITH s AS (
  SELECT d.year_month, p.category, SUM(f.line_amount) AS revenue, SUM(f.quantity) AS units
  FROM fact_sales f
  JOIN dim_date d ON d.date_key = f.date_key
  JOIN dim_product p ON p.product_key = f.product_key
  WHERE f.order_status = 'completed' GROUP BY d.year_month, p.category
), r AS (
  SELECT d.year_month, p.category, SUM(fr.refund_amount) AS refunds
  FROM fact_returns fr
  JOIN dim_date d ON d.date_key = fr.date_key
  JOIN dim_product p ON p.product_key = fr.product_key
  GROUP BY d.year_month, p.category
)
SELECT s.year_month, s.category, s.revenue, s.units, COALESCE(r.refunds, 0) AS refunds, s.revenue - COALESCE(r.refunds, 0) AS net_revenue
FROM s LEFT JOIN r ON r.year_month = s.year_month AND r.category = s.category
ORDER BY s.year_month, s.category;
```

<!-- output -->
```text
year_month  category    revenue  units  refunds  net_revenue
----------  ----------  -------  -----  -------  -----------
2025-01     Bags        40       1      0        40
2025-01     Home        40       2      20       20
2025-01     Stationery  15       3      0        15
2025-02     Bags        40       1      40       0
2025-02     Home        65       6      0        65
2025-02     Stationery  50       10     0        50
```

Hand check: January Home revenue is order 1's lamps, 40; its refund (the lamp returned on January 12) is 20; net 20. Bags has 40 of revenue in each month (order 2 in January, order 4 in February), and the 40 refund is dated February 15, so February Bags nets to 0.

## 3.12 Questions to ask before you design

- What decisions will this support, and what are the five questions to answer first?
- What is one row of each fact table (the grain), and what is the finest detail we must keep?
- Which attributes change, and does the business want history or the current value?
- How late can data arrive, and do we restate closed periods?
- What happens when the same load runs twice? What is the re-run procedure?
- Who owns each source, and what is the contract for breaking changes?
- Which columns are personal data, who may see them, and how long do we keep them?

## Level 3 self-check

- Can you explain type 1 vs type 2 with the lamp example and say which one a report on last January needs?
- Can you state the half-open interval convention and write the point-in-time join?
- Can you list two ways to make a load idempotent and say how to test it?
- Can you describe how a late-arriving fact and a late-arriving dimension row are handled?
- Can you run the 10-minute script from memory for a domain other than a retailer?

---

# Say it out loud (60-90 seconds)

"I start with the questions the warehouse must answer and then declare the grain. For a retailer, the sales fact has one row per order line, returns have one row per returned line, and inventory is a daily snapshot per product and store. Around them are dimensions for date, store, product and customer, with surrogate keys, the natural key kept as an attribute, and an Unknown member so no fact is dropped. Revenue and units are additive; stock on hand is semi-additive, so across time I take the latest value or an average; distinct customers and ratios are non-additive, so I compute them from the base data. Product price and category change, so the product dimension is type 2 with half-open valid-from and valid-to dates, and facts are loaded with a point-in-time join and checked to match exactly one version. Loads are incremental and idempotent: an upsert on the grain key or a replace of the date partition, with row counts and totals reconciled to the source, and late-arriving data handled by restating the right partition and repairing Unknown keys. Sources have data contracts, the fact table is partitioned by date, and I would explain the cost of history to the Product Owner in plain terms."

---

# Practice ladder

All exercises use their own tables, and the SQL ones run on the same in-memory connection as the rest of the file.

## Easy 1: label the OLTP and OLAP workloads

For each statement, say OLTP or OLAP: (a) update one customer's address; (b) revenue per store per month for the last three years; (c) insert a new order and its lines; (d) average basket size by weekday. Then verify with a small SQL contrast.

<details>
<summary>Solution</summary>

(a) OLTP, (b) OLAP, (c) OLTP, (d) OLAP. OLTP statements touch a few rows by key; OLAP statements scan and aggregate many rows.

```sql
CREATE TABLE e1_orders (order_id INTEGER PRIMARY KEY, store_id INTEGER, amount REAL, ordered_at TEXT);
INSERT INTO e1_orders VALUES (1, 1, 10.0, '2025-01-01'), (2, 1, 20.0, '2025-01-02'), (3, 2, 5.0, '2025-02-01');

-- OLTP-style: one row by key
SELECT * FROM e1_orders WHERE order_id = 2;

-- OLAP-style: scan and aggregate
SELECT strftime('%Y-%m', ordered_at) AS month, store_id, SUM(amount) AS revenue
FROM e1_orders GROUP BY month, store_id ORDER BY month, store_id;
```

<!-- output -->
```text
order_id  store_id  amount  ordered_at
--------  --------  ------  ----------
2         1         20      2025-01-02

month    store_id  revenue
-------  --------  -------
2025-01  1         30
2025-02  2         5
```

Hand check: store 1 in 2025-01 is 10 + 20 = 30.

</details>

## Easy 2: state the grain

For a fact table `fact_ride` in a ride-hailing warehouse with columns (date_key, driver_key, rider_key, ride_id, fare, distance_km), state the grain and name the degenerate dimension. Then prove with a query that `ride_id` is unique, so the grain is one row per ride.

<details>
<summary>Solution</summary>

The grain is one row per completed ride. `ride_id` is the degenerate dimension (an identifier kept in the fact without its own dimension table).

```sql
CREATE TABLE fact_ride (date_key INTEGER, driver_key INTEGER, rider_key INTEGER, ride_id INTEGER, fare REAL, distance_km REAL);
INSERT INTO fact_ride VALUES (20250101, 1, 1, 100, 12.5, 4.0), (20250101, 2, 2, 101, 8.0, 2.5), (20250102, 1, 3, 102, 20.0, 9.0);

SELECT COUNT(*) AS rows_total, COUNT(DISTINCT ride_id) AS distinct_rides FROM fact_ride;
```

<!-- output -->
```text
rows_total  distinct_rides
----------  --------------
3           3
```

Hand check: 3 rows and 3 distinct ride ids, so the key matches the grain. If the two numbers differ, the grain is not what you declared.

</details>

## Medium 1: additive or not

In a table `m1_balance (account_key, month_end, balance)` with two accounts and two month-ends, show that summing `balance` across months is wrong, and compute the correct "total balance at the latest month end".

<details>
<summary>Solution</summary>

```sql
CREATE TABLE m1_balance (account_key INTEGER, month_end TEXT, balance REAL);
INSERT INTO m1_balance VALUES (1, '2025-01-31', 100.0), (2, '2025-01-31', 50.0), (1, '2025-02-28', 120.0), (2, '2025-02-28', 40.0);

SELECT SUM(balance) AS wrong_sum_over_time FROM m1_balance;
SELECT SUM(balance) AS latest_total FROM m1_balance WHERE month_end = (SELECT MAX(month_end) FROM m1_balance);
SELECT month_end, SUM(balance) AS total_by_month FROM m1_balance GROUP BY month_end ORDER BY month_end;
```

<!-- output -->
```text
wrong_sum_over_time
-------------------
310

latest_total
------------
160

month_end   total_by_month
----------  --------------
2025-01-31  150
2025-02-28  160
```

Hand check: the wrong sum is 310, which counts the same money twice. The latest total is 120 + 40 = 160, and January is 150. Balance is semi-additive: add across accounts at one date, never across dates.

</details>

## Medium 2: build a date dimension and find an empty day

Create a 10-day date dimension and a small sales table, then list the days with no sales. This is the reason to have a date dimension.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE m2_date (full_date TEXT PRIMARY KEY);
WITH RECURSIVE d(x) AS (SELECT '2025-03-01' UNION ALL SELECT date(x, '+1 day') FROM d WHERE x < '2025-03-10')
INSERT INTO m2_date SELECT x FROM d;

CREATE TABLE m2_sales (sale_id INTEGER, sold_on TEXT, amount REAL);
INSERT INTO m2_sales VALUES (1, '2025-03-01', 5.0), (2, '2025-03-03', 7.0), (3, '2025-03-03', 3.0), (4, '2025-03-08', 9.0);

SELECT d.full_date, COALESCE(SUM(s.amount), 0) AS revenue
FROM m2_date d LEFT JOIN m2_sales s ON s.sold_on = d.full_date
GROUP BY d.full_date
HAVING COALESCE(SUM(s.amount), 0) = 0
ORDER BY d.full_date;
```

<!-- output -->
```text
full_date   revenue
----------  -------
2025-03-02  0
2025-03-04  0
2025-03-05  0
2025-03-06  0
2025-03-07  0
2025-03-09  0
2025-03-10  0
```

Hand check: sales exist on March 1, 3 and 8, so seven of ten days are empty. A query that groups only the sales table would never show those days.

</details>

## Senior 1: type 2 update with a proof

Implement a customer dimension with type 2 history for `city`. Insert one customer in Madrid, then apply a change to Barcelona on 2025-03-01. Prove: exactly one current row; intervals do not overlap or leave a gap; a sale on 2025-02-28 maps to the Madrid version and one on 2025-03-01 to Barcelona.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE s1_dim_customer (customer_key INTEGER PRIMARY KEY, customer_id INTEGER, city TEXT, valid_from TEXT, valid_to TEXT, is_current INTEGER);
INSERT INTO s1_dim_customer (customer_id, city, valid_from, valid_to, is_current) VALUES (7, 'Madrid', '2025-01-01', '9999-12-31', 1);

UPDATE s1_dim_customer SET valid_to = '2025-03-01', is_current = 0 WHERE customer_id = 7 AND is_current = 1;
INSERT INTO s1_dim_customer (customer_id, city, valid_from, valid_to, is_current) VALUES (7, 'Barcelona', '2025-03-01', '9999-12-31', 1);

SELECT customer_key, city, valid_from, valid_to, is_current FROM s1_dim_customer ORDER BY customer_key;

-- proof 1: exactly one current row
SELECT COUNT(*) AS current_rows FROM s1_dim_customer WHERE customer_id = 7 AND is_current = 1;

-- proof 2: no gap or overlap (each valid_to equals the next valid_from)
SELECT a.valid_to = b.valid_from AS contiguous
FROM s1_dim_customer a JOIN s1_dim_customer b ON b.customer_id = a.customer_id AND b.customer_key = a.customer_key + 1;

-- proof 3: point-in-time lookups
CREATE TABLE s1_sales (sale_id INTEGER, customer_id INTEGER, sold_on TEXT);
INSERT INTO s1_sales VALUES (1, 7, '2025-02-28'), (2, 7, '2025-03-01');
SELECT s.sale_id, s.sold_on, d.city
FROM s1_sales s JOIN s1_dim_customer d ON d.customer_id = s.customer_id AND s.sold_on >= d.valid_from AND s.sold_on < d.valid_to
ORDER BY s.sale_id;
```

<!-- output -->
```text
customer_key  city       valid_from  valid_to    is_current
------------  ---------  ----------  ----------  ----------
1             Madrid     2025-01-01  2025-03-01  0
2             Barcelona  2025-03-01  9999-12-31  1

current_rows
------------
1

contiguous
----------
1

sale_id  sold_on     city
-------  ----------  ---------
1        2025-02-28  Madrid
2        2025-03-01  Barcelona
```

Hand check: sale 1 (February 28) must say Madrid, sale 2 (March 1, the first day of the new interval) must say Barcelona, and there is exactly one current row.

</details>

## Senior 2: an idempotent partition reload that survives a retry and a correction

A daily job loads rows for one date into `s2_fact`. Implement a reload that (a) replaces the date's rows, (b) removes a row that disappeared from the source, and (c) can be run twice with the same result. Show the totals after each step.

<details>
<summary>Solution</summary>

```sql
CREATE TABLE s2_fact (sale_date TEXT, sale_id INTEGER, amount REAL, PRIMARY KEY (sale_date, sale_id));
CREATE TABLE s2_source (sale_date TEXT, sale_id INTEGER, amount REAL);

-- day 1 source: three rows
INSERT INTO s2_source VALUES ('2025-03-01', 1, 10.0), ('2025-03-01', 2, 20.0), ('2025-03-01', 3, 30.0), ('2025-03-02', 4, 99.0);

-- load for 2025-03-01
DELETE FROM s2_fact WHERE sale_date = '2025-03-01';
INSERT INTO s2_fact SELECT * FROM s2_source WHERE sale_date = '2025-03-01';
SELECT COUNT(*) AS n, SUM(amount) AS total FROM s2_fact WHERE sale_date = '2025-03-01';

-- the source is corrected: row 2 changes to 25.0, row 3 is removed
UPDATE s2_source SET amount = 25.0 WHERE sale_id = 2;
DELETE FROM s2_source WHERE sale_id = 3;

-- reload (run it twice on purpose)
DELETE FROM s2_fact WHERE sale_date = '2025-03-01';
INSERT INTO s2_fact SELECT * FROM s2_source WHERE sale_date = '2025-03-01';
DELETE FROM s2_fact WHERE sale_date = '2025-03-01';
INSERT INTO s2_fact SELECT * FROM s2_source WHERE sale_date = '2025-03-01';
SELECT COUNT(*) AS n, SUM(amount) AS total FROM s2_fact WHERE sale_date = '2025-03-01';
SELECT COUNT(*) AS other_dates_rows FROM s2_fact WHERE sale_date <> '2025-03-01';
```

<!-- output -->
```text
n  total
-  -----
3  60

n  total
-  -----
2  35

other_dates_rows
----------------
0
```

Hand check: the first load gives 3 rows and 60.0; after the correction and two reloads there are 2 rows and 35.0 (10 + 25), the removed row is gone, and no row from another date was touched (0). A pure upsert would have left the removed row in place, which is why partition replace is preferred when the source can delete.

</details>

## Explain it to an interviewer

Out loud, in under two minutes: "Design a data warehouse for a retailer." Use the words grain, fact, dimension, surrogate key, type 2, idempotent and partition, and end by saying which metric you would reconcile to the source first.

---

# Cheat sheet

- OLTP runs the app (normalized, small writes). OLAP answers questions (denormalized, big scans). Do not analyse on OLTP.
- Declare the grain first, in one sentence per fact table. Finest practical grain wins; you can aggregate up, not down.
- Star: fact (keys + measures) surrounded by dimensions (descriptions). Default to a star; snowflake only for a good reason.
- Surrogate keys (integers, warehouse-owned) in facts; natural keys kept as attributes. Add an Unknown (-1) member; left join, never inner join, when loading facts.
- Date dimension: one row per day with year, month, weekday, weekend/holiday flags; key `YYYYMMDD`.
- Additive: sum anywhere. Semi-additive (balances, stock): sum across entities, not time. Non-additive (ratios, distinct counts): store the parts, divide or recount at the end.
- Several facts: aggregate each to the shared dimension grain, then join (drill across). Never join two facts directly.
- Test the load: fact rows equal source rows at the grain; every fact matches exactly one dimension version; Unknown share is small.
- SCD: type 1 overwrite (corrections), type 2 new row with `valid_from <= date < valid_to` (history), type 3 previous-value column (rare).
- Point-in-time join: `event_date >= valid_from AND event_date < valid_to`; joining on the natural key alone fans out.
- Late-arriving fact: lands in its own date and restates the period. Early-arriving fact: load on Unknown, repair later.
- Idempotent loads: unique key on the grain with upsert (`ON CONFLICT DO UPDATE`), or delete-and-insert the partition; `MERGE` where supported. Test by running twice.
- Partition by event date, cluster by the next most common filter; make sure filters can prune.
- Data contract: schema, meaning, grain key, freshness, volume, allowed values, owner, change process; enforce it in the pipeline.
- Ten-minute script: clarify, sources, grain and facts, dimensions, change over time, loads, quality and contracts, performance and access.
