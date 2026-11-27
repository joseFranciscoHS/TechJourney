# Lesson: ML system design for card-payment fraud (and how to reuse the frame)

This lesson is self-contained. Every number shown was produced by running the code in the lesson with NumPy, pandas and the standard library. All data are **simulated** with fixed seeds, and all costs, volumes and latencies are **illustrative assumptions** chosen to teach the method; they are not facts about any company.

**Who it is for:** you, preparing for an "ML system design" interview round, where you are asked to design a model-based system end to end (for example "design a fraud detection system for card payments") and talk for 30 to 45 minutes. It starts at the vocabulary and ends with the traps that separate a senior answer from a textbook one, then reuses the same frame for churn, recommendations, credit scoring and a text classifier.

**Example world:** a card-payments app. A customer taps to pay at a merchant; within about a hundred milliseconds the system must decide whether to approve the payment. A small share of payments are fraudulent (stolen card details, account takeover). Wrongly blocking a good customer is costly; missing fraud is costly in a different way. A short credit-default contrast near the end shows how the same frame bends.

## Why this gets asked

System-design questions test whether you can turn a vague business problem into a **working, maintainable, measurable system**, not whether you know a clever model. Fraud is a favourite because it forces nearly every real-world difficulty at once: rare positives, labels that arrive weeks late, an adversary who changes behaviour, strict latency, human reviewers with limited capacity, and customers who hate false declines.

A strong answer:

1. Clarifies the goal and constraints before drawing anything.
2. Defines the **label** precisely and says when it becomes known.
3. Picks metrics that fit rare events and a cost-based decision rule.
4. Proposes a simple baseline first (rules plus a tree-based model), with features that can be computed within the latency budget.
5. Describes serving, fallback, and **action tiers** (not just "fraud / not fraud").
6. Names the failure modes: delayed labels, selection bias, feedback loops, drift, queue overload.
7. Says how it would roll out safely and monitor.
8. Asks good questions and states assumptions out loud.

## Glossary

- **Label:** the answer the model learns to predict (here: "this payment was fraud"). Defining it is a business decision.
- **Feature:** an input to the model, computed from data available **at decision time**.
- **Model:** a function from features to a score. **Score:** a number, often a probability estimate, higher meaning riskier.
- **Threshold:** the cut-off on the score that triggers an action.
- **Precision:** of the payments flagged, the share that are truly fraud. **Recall (true positive rate):** of the true fraud, the share we flagged. **False positive rate:** of the good payments, the share we flagged.
- **Base rate (prevalence):** the share of positives in the population (for example 0.4 percent).
- **Class imbalance:** one class is far rarer than the other.
- **Chargeback:** a card network process where the cardholder disputes a payment and the money is taken back from the merchant or payment provider, often weeks later. A common source of fraud labels.
- **Label delay (delayed feedback):** the gap between the event and the moment its true label is known.
- **Latency budget:** the maximum time the decision may take. Often quoted at a high percentile such as p99 (99 percent of requests are faster).
- **Velocity feature:** a count or sum over a recent window, for example "payments from this card in the last 10 minutes".
- **Step-up (authentication):** asking for extra proof (a code, biometric) before approving.
- **Selection bias:** the labelled data are not representative of the traffic because past decisions determined which cases get labels.
- **Feedback loop:** the model's decisions change the data it will later learn from.
- **Drift:** the input distribution (data drift), the target relationship (concept drift) or the adversary's behaviour changes over time.
- **PSI (population stability index):** a number measuring how much a distribution moved between a baseline and a new sample.
- **Shadow mode:** a new model scores live traffic but its decisions are not used. **Champion/challenger:** the current model (champion) serves; a candidate (challenger) is compared against it, possibly on a slice of traffic.
- **Calibration:** whether a score of 0.2 really means about 20 percent of such cases are positive.
- **Reason code:** a short human-readable explanation of why a score is high.
- **Decline / false decline:** refusing a payment; a false decline refuses a legitimate one.

---

# Level 1: Foundations

## 1.1 The vocabulary in one picture

Think of the system as a pipeline:

```text
payment request -> features -> model score -> threshold / rules -> action
                                                                  allow / step-up / review / block
                              ...later...  label arrives (chargeback, confirmed fraud) -> retrain, evaluate
```

Everything in an interview answer hangs on that picture: what goes in, what comes out, how it is judged, and what happens later.

## 1.2 A confusion matrix, by hand

Suppose 10,000 payments, of which 40 are fraud (base rate 0.4 percent). A model flags 60 payments, 30 of which are truly fraud. Compute everything.

```python
import numpy as np
import pandas as pd

n, frauds = 10_000, 40
flagged, true_pos = 60, 30
false_pos = flagged - true_pos
false_neg = frauds - true_pos
true_neg = n - frauds - false_pos

precision = true_pos / flagged
recall = true_pos / frauds
fpr = false_pos / (n - frauds)
accuracy = (true_pos + true_neg) / n

print(pd.DataFrame({"pred_fraud": [true_pos, false_pos], "pred_ok": [false_neg, true_neg]},
                   index=["actual_fraud", "actual_ok"]))
print("precision", precision, "recall", recall)
print("false positive rate", round(fpr, 5), "accuracy", accuracy)
print("accuracy of 'never flag':", (n - frauds) / n)
```

<!-- output -->
```text
              pred_fraud  pred_ok
actual_fraud          30       10
actual_ok             30     9930
precision 0.5 recall 0.75
false positive rate 0.00301 accuracy 0.996
accuracy of 'never flag': 0.996
```

Precision is 30 of 60 (0.5), recall is 30 of 40 (0.75) and accuracy is 99.6 percent, which is **exactly** what "never flag anything" scores. **Accuracy is useless on rare events.** Use precision, recall, and the cost of each error.

Note the 30 false positives out of 9,960 good payments is a false positive rate of 0.3 percent. That sounds tiny, but it is as many wrongly flagged customers as correctly flagged fraudsters. That is the base-rate effect: when positives are rare, even a small false positive rate produces many false alarms.

## 1.3 The six-step frame

Use the same six steps for every ML system-design prompt. Memorise them.

1. **Clarify:** goal, users, decision, constraints (latency, volume, cost of errors, regulation), what exists today.
2. **Data and labels:** what data are available at decision time, how the label is defined, when it arrives.
3. **Features:** what signals, computed how, and with what latency.
4. **Model:** a baseline first, then why a more complex model; how it is trained.
5. **Evaluation:** offline metrics, time-based splits, cost-based thresholds, online experiments.
6. **Production and monitoring:** serving, fallback, rollout, drift, feedback loops, retraining, humans in the loop.

For fraud, clarify at least: Is the decision real time (before approving) or after the fact? What is the volume per second? What is the latency budget? What does a missed fraud cost versus a false decline? Is there a human review team and how big? Is there an existing rules engine? Which regions and regulations apply? What do we do with a flagged payment (block, step-up, review)?

### Notes

- Say the six steps at the start: "I will clarify, define the labels, talk features, propose a baseline model, evaluation, then production and monitoring." The interviewer then knows you have a map.
- Write assumptions down as you go.

### Level 1 self-check

- Can you compute precision, recall and false positive rate from four counts?
- Can you explain why 99.6 percent accuracy can mean a useless model?
- Can you name the six steps without looking?
- Can you list five clarifying questions for fraud?

---

# Level 2: Working practitioner

## 2.1 Labels: what counts as fraud, and when do we know?

The label is not a fact lying in a table; it is a **definition**. Common sources:

| Source | What it is | Delay | Bias |
|---|---|---|---|
| Chargeback / dispute | cardholder disputes the payment and the network confirms | weeks (often 30 to 120 days) | misses fraud the customer never notices; includes "friendly fraud" (a customer disputing a real purchase) |
| Customer report | customer says "this was not me" in the app | hours to days | misses unnoticed fraud; users sometimes mislabel |
| Manual review outcome | analyst decides | minutes to days | only exists for reviewed cases; depends on analyst quality |
| Rule hit / confirmed by investigation | a rule or investigation confirms a ring | variable | circular if the model is later trained on rule outputs |

Different definitions give different positive rates and different models. The first thing to say in an interview is which definition you choose, and why: "I would use confirmed fraud from chargebacks and customer-confirmed reports, and treat analyst-confirmed cases as a faster, noisier supplement."

### Delayed feedback: why the recent window looks safer than it is

If a fraud label arrives on average three or four weeks after the payment, then at any moment the most recent payments have **not had time to be labelled**. The observed fraud rate for last week is artificially low. Below is a simulation: 300,000 payments over 90 days, a true fraud rate of 0.4 percent, and a delay from payment to chargeback drawn from a gamma distribution (mean 24 days plus one day).

```python
rng = np.random.default_rng(0)
N = 300_000
AS_OF = 90                                      # we are looking at the data at the end of day 89
txn_day = rng.integers(0, 90, N)
is_fraud = rng.random(N) < 0.004
delay = 1 + rng.gamma(3.0, 8.0, N)              # days from payment to label (chargeback)
observed_fraud = is_fraud & (txn_day + delay <= AS_OF)

sim = pd.DataFrame({"week_ago": (89 - txn_day) // 7, "fraud": is_fraud, "labelled": observed_fraud})
by_week = sim.groupby("week_ago").agg(txns=("fraud", "size"), true_rate=("fraud", "mean"),
                                      observed_rate=("labelled", "mean"))
fraud_delays = delay[is_fraud]
by_week["maturity"] = [np.mean(fraud_delays <= 7 * w + 3.5) for w in by_week.index]
by_week["true_rate_pct"] = (by_week.true_rate * 100).round(3)
by_week["observed_pct"] = (by_week.observed_rate * 100).round(3)
by_week["adjusted_pct"] = (by_week.observed_rate / by_week.maturity * 100).round(3)
print(by_week[["txns", "true_rate_pct", "observed_pct", "maturity", "adjusted_pct"]].round(3).head(10))
```

<!-- output -->
```text
           txns  true_rate_pct  observed_pct  maturity  adjusted_pct
week_ago                                                            
0         23133          0.342         0.004     0.006         0.674
1         23295          0.485         0.069     0.112         0.612
2         23378          0.359         0.141     0.342         0.413
3         23501          0.328         0.179     0.563         0.317
4         23376          0.376         0.261     0.728         0.359
5         23332          0.360         0.321     0.840         0.383
6         23241          0.447         0.396     0.911         0.434
7         23681          0.439         0.418     0.953         0.439
8         23394          0.445         0.432     0.974         0.443
9         23313          0.472         0.468     0.986         0.474
```

Read the table: `week_ago = 0` is the most recent week. The true rate is about 0.4 percent in every week (it wobbles between roughly 0.33 and 0.49 by chance, because each week holds only about a hundred frauds). The **observed** rate in the latest week is 0.004 percent, almost nothing, and it only gets close to the truth for payments six or seven weeks old. Dividing by an estimated **maturity** (the share of eventual fraud already labelled at that age) gives a corrected rate that is reasonable from about week 2 onward, but for the newest week the maturity is 0.006, so the correction divides by almost zero and is very noisy (0.674 against a true 0.342). In real life the maturity curve is estimated from older cohorts and is itself uncertain.

Consequences you should state:

- Never evaluate or train on the most recent weeks as if their labels were complete. Use a **label cut-off**: only payments old enough that most labels have arrived, plus a rule for the rest.
- Dashboards of "fraud rate last 7 days" will always look better than reality; use maturity-adjusted figures or leading indicators (customer reports, review confirmations, decline complaints).
- Retraining cadence is limited by label delay: a model trained today learns about fraud patterns that are already weeks old.

## 2.2 Class imbalance, metrics, and not resampling the test set

With 0.4 percent positives you have three levers:

1. **Class weights:** make each fraud example count more in the loss. With weights inversely proportional to class frequency: weight of class c = total / (2 x count of class c).
2. **Resampling the training set:** undersample the majority class, or oversample the minority. Cheap and often fine for training.
3. **Choose the right metric and threshold:** precision, recall, precision-recall AUC, and the cost of errors; ROC AUC can look excellent while precision is poor because the false positive rate denominator is huge.

```python
y_count = {"ok": 9_960, "fraud": 40}
total = sum(y_count.values())
weights = {c: total / (2 * k) for c, k in y_count.items()}
print(weights)
```

<!-- output -->
```text
{'ok': 0.5020080321285141, 'fraud': 125.0}
```

Weights give the rare class a weight of 125 and the common class about 0.5. After weighting, the model sees a balanced-looking problem, **but its probabilities are no longer calibrated** (see Warning 7).

**Never resample the test set.** The test set must keep the real base rate, or precision is meaningless. A demonstration with simulated scores: legitimate payments score about N(0, 1) and fraud about N(2.5, 1).

```python
rng = np.random.default_rng(1)
n_ok, n_fr = 199_000, 1_000                        # base rate 0.5 percent
s_ok = rng.normal(0.0, 1.0, n_ok)
s_fr = rng.normal(2.5, 1.0, n_fr)
thr = 2.0

def prec_rec(s_ok, s_fr, thr):
    tp, fp = (s_fr >= thr).sum(), (s_ok >= thr).sum()
    return tp / (tp + fp), tp / len(s_fr), tp, fp

p, r, tp, fp = prec_rec(s_ok, s_fr, thr)
print("natural test set   : precision", round(p, 3), "recall", round(r, 3), "(tp", tp, "fp", fp, ")")

idx = rng.choice(n_ok, size=n_fr, replace=False)   # undersample the good payments to 50/50
p2, r2, tp2, fp2 = prec_rec(s_ok[idx], s_fr, thr)
print("balanced test set  : precision", round(p2, 3), "recall", round(r2, 3), "(tp", tp2, "fp", fp2, ")")
```

<!-- output -->
```text
natural test set   : precision 0.131 recall 0.686 (tp 686 fp 4535 )
balanced test set  : precision 0.973 recall 0.686 (tp 686 fp 19 )
```

Recall is almost the same, because it is computed only within the fraud class. Precision is wildly different, because it mixes both classes. A balanced test set makes the model look far better than it will in production. If you do resample for training, evaluate on untouched data; if you need to report production precision from a rebalanced sample, correct for the sampling ratio.

## 2.3 Features: velocity, baseline deviation, device and geography, merchant history

Features must be computable at decision time, from data that exists before the payment is approved. Four families dominate fraud work.

**Velocity:** counts and sums over recent windows, per card, device, account, merchant, IP address. Fraudsters often test stolen cards with many small payments in minutes.

**Baseline deviation:** how unusual is this amount or behaviour for this customer? Compare with the customer's own history (median, median absolute deviation, usual hours, usual countries). Only use history **before** the current event.

**Device and geography:** a new device, a device shared by many accounts, a country mismatch between billing and IP address, an impossible travel speed between two payments.

**Merchant history:** the fraud rate of a merchant or merchant category, smoothed because many merchants have few observations.

```python
# events: (minute since midnight, card, amount, merchant)
events = [
    (0,   "c1", 20.0,  "m1"), (300, "c1", 25.0, "m2"), (305, "c1", 1.0,  "m9"),
    (306, "c1", 1.0,   "m9"), (307, "c1", 1.0,  "m9"), (308, "c1", 480.0, "m9"),
    (10,  "c2", 12.0,  "m1"), (900, "c2", 15.0, "m1"),
]
events.sort()

from collections import defaultdict, deque

def add_velocity(events, window=10):
    recent = defaultdict(deque)              # card -> times of payments inside the window
    hist = defaultdict(list)                 # card -> past amounts only
    out = []
    for t, card, amount, merchant in events:
        q = recent[card]
        while q and q[0] <= t - window:      # drop payments older than the window
            q.popleft()
        past = hist[card]
        if len(past) >= 2:
            med = float(np.median(past))
            mad = float(np.median(np.abs(np.array(past) - med))) or 1.0
            z = (amount - med) / (1.4826 * mad)
        else:
            z = None                         # not enough history: say so, do not invent
        out.append({"t": t, "card": card, "amount": amount,
                    "n_last_10min": len(q), "amount_z": None if z is None else round(z, 1)})
        q.append(t)                          # update state AFTER computing the features
        past.append(amount)
    return pd.DataFrame(out)

print(add_velocity(events))
```

<!-- output -->
```text
     t card  amount  n_last_10min  amount_z
0    0   c1    20.0             0       NaN
1   10   c2    12.0             0       NaN
2  300   c1    25.0             0       NaN
3  305   c1     1.0             1      -5.8
4  306   c1     1.0             2      -2.6
5  307   c1     1.0             3      -0.7
6  308   c1   480.0             4     323.1
7  900   c2    15.0             0       NaN
```

The last payment on `c1` (480.0 at minute 308) shows four payments in the previous 10 minutes (the 25.0 at minute 300 and three 1.0 payments) and an amount far above the card's usual spending: both signals fire. The earlier tiny payments on the same merchant look like "card testing". Note the order inside the loop: **compute features from the past, then update the state**. Updating first is leakage of the current event into its own features.

Merchant history with smoothing, using only data before the cut-off:

```python
def smoothed_rate(frauds, n, prior_rate, strength=20):
    """Shrink a small-sample rate toward the global rate. strength = pseudo-observations."""
    return (frauds + strength * prior_rate) / (n + strength)

global_rate = 0.004
for name, frauds, n in [("new merchant", 0, 0), ("tiny, 1 fraud", 1, 3), ("large, clean", 2, 50_000),
                        ("large, risky", 400, 50_000)]:
    raw = frauds / n if n else float("nan")
    print(f"{name:14s} raw={raw:.4f}  smoothed={smoothed_rate(frauds, n, global_rate):.4f}")
```

<!-- output -->
```text
new merchant   raw=nan  smoothed=0.0040
tiny, 1 fraud  raw=0.3333  smoothed=0.0470
large, clean   raw=0.0000  smoothed=0.0000
large, risky   raw=0.0080  smoothed=0.0080
```

The tiny merchant with one fraud in three payments has a raw rate of 33 percent; smoothing shrinks it to 4.7 percent, still elevated but far less extreme. A brand-new merchant gets exactly the global rate (0.4 percent) instead of an undefined value. The large merchants barely move. Without smoothing, a model would treat one case as strong evidence. (The strength of 20 pseudo-observations is a tuning choice.) The `NaN` entries in `amount_z` above are deliberate: a customer with fewer than two past payments has no baseline, and the feature says so instead of inventing a number.

## 2.4 A tree-based baseline, and why

A gradient-boosted tree model (or a random forest) is the standard baseline for tabular fraud data because it:

- handles mixed features, missing values, skewed distributions and non-linear interactions with little preprocessing;
- needs no feature scaling;
- is fast at inference (a few hundred small trees evaluated in a millisecond or two);
- gives feature importances and, with extra tooling, per-prediction explanations.

Say it in one sentence: "I would start with gradient-boosted trees on engineered features, compared against a simple rules baseline and a logistic regression, and only move to anything heavier (sequence models, graph features) if there is evidence the baseline leaves signal on the table."

To see what a tree does, here is its core step, a single split chosen by Gini impurity, on a toy feature (ratio of amount to the customer's usual amount):

```python
ratio = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0])
fraud_label = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1])

def gini(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 2 * p * (1 - p)

best = None
for cut in (ratio[:-1] + ratio[1:]) / 2:               # candidate cut points between sorted values
    left, right = fraud_label[ratio <= cut], fraud_label[ratio > cut]
    weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(ratio)
    if best is None or weighted < best[0]:
        best = (weighted, cut)
print("parent gini", round(gini(fraud_label), 3))
print("best cut", best[1], "child gini", round(best[0], 3))
```

<!-- output -->
```text
parent gini 0.444
best cut 2.75 child gini 0.133
```

A tree repeats this search over every feature and recursively on each side; boosting adds many small trees, each fixing the previous errors. Optional library code (not executed in this lesson's environment):

```python
# skip
# optional, not executed in this lesson's environment (scikit-learn).
from sklearn.ensemble import HistGradientBoostingClassifier
model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.1)
model.fit(X_train, y_train)            # X_train: features, y_train: matured labels only
scores = model.predict_proba(X_valid)[:, 1]
```

## 2.5 Serving: latency budget, fallback, and action tiers

A payment decision has to be fast. The budget is shared by every step. Here are **illustrative** component latencies (milliseconds) for a request path; the numbers are assumptions, but the arithmetic is what interviewers want to see.

```python
steps = pd.DataFrame([
    # name, p50 ms, p99 ms, runs in parallel group (None = sequential)
    ("gateway + auth + parse",   6, 18, None),
    ("feature store: card",      3,  9, "fetch"),
    ("feature store: device",    3, 10, "fetch"),
    ("feature store: merchant",  2,  7, "fetch"),
    ("model inference (trees)",  4, 12, None),
    ("rules engine",             1,  3, None),
    ("decision logging (async)", 0,  0, "async"),
], columns=["step", "p50_ms", "p99_ms", "group"])

def path_latency(df, col):
    seq = df[df.group.isna()][col].sum()                 # sequential steps add up
    par = df[df.group == "fetch"][col].max()             # parallel fetches cost the slowest one
    return seq + par

budget = 100
print(steps.drop(columns="group"))
print("sequential-fetch p99 :", steps[steps.group != "async"].p99_ms.sum())
print("parallel-fetch p99   :", path_latency(steps, "p99_ms"))
print("parallel-fetch p50   :", path_latency(steps, "p50_ms"))
print("headroom vs budget   :", budget - path_latency(steps, "p99_ms"), "ms")
```

<!-- output -->
```text
                       step  p50_ms  p99_ms
0    gateway + auth + parse       6      18
1       feature store: card       3       9
2     feature store: device       3      10
3   feature store: merchant       2       7
4   model inference (trees)       4      12
5              rules engine       1       3
6  decision logging (async)       0       0
sequential-fetch p99 : 59
parallel-fetch p99   : 43
parallel-fetch p50   : 14
headroom vs budget   : 57 ms
```

Fetching the three feature sets in parallel instead of one after another saves the difference between the sum and the maximum (59 ms against 43 ms at p99 here, a saving of 16 ms). Adding p99 values across steps is a **conservative upper bound** (the slowest case for every step rarely coincides), and it still fits in the budget with room for network jitter. Interviewers like to hear: "I would budget on p99, parallelise independent calls, log asynchronously, and keep the model small enough to run in a few milliseconds."

**Fallback.** What if the feature store times out? Never fail open silently or fail closed blindly. State a policy: use a reduced model that needs only features from the request itself, or apply conservative rules by amount and merchant risk, and record that the fallback path was used.

**Action tiers.** A binary "fraud / not fraud" decision wastes options. A typical ladder, from least to most friction:

| Tier | When | Customer impact |
|---|---|---|
| Allow | low score | none |
| Step-up | medium score, customer can prove identity | one extra step (code, biometric) |
| Review | high score, ambiguous, high value | payment held, analyst decides |
| Block | very high score or a hard rule | decline, notify customer |

```python
def decide(score, features_ok=True, amount=0.0):
    if not features_ok:                               # fallback path: rules only
        return "review" if amount >= 500 else ("step-up" if amount >= 100 else "allow")
    if score >= 0.90:
        return "block"
    if score >= 0.60:
        return "review"
    if score >= 0.20:
        return "step-up"
    return "allow"

for sc, ok, amt in [(0.05, True, 30), (0.35, True, 30), (0.70, True, 900), (0.95, True, 20),
                    (None, False, 30), (None, False, 250), (None, False, 800)]:
    print(f"score={sc!s:5} features_ok={ok!s:5} amount={amt:>4} -> {decide(sc, ok, amt)}")
```

<!-- output -->
```text
score=0.05  features_ok=True  amount=  30 -> allow
score=0.35  features_ok=True  amount=  30 -> step-up
score=0.7   features_ok=True  amount= 900 -> review
score=0.95  features_ok=True  amount=  20 -> block
score=None  features_ok=False amount=  30 -> allow
score=None  features_ok=False amount= 250 -> step-up
score=None  features_ok=False amount= 800 -> review
```

The thresholds are placeholders; Level 3 shows how to pick them from costs and review capacity.

## Warnings (Level 2)

### Warning 1: skipping the label definition

Two reasonable definitions of "fraud" disagree on how many positives there are.

```python
tx = pd.DataFrame({
    "tx": range(1, 11),
    "chargeback": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    "customer_reported": [1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    "analyst_confirmed": [0, 1, 0, 0, 1, 0, 1, 1, 0, 0],
})
print("chargeback only    :", tx.chargeback.sum())
print("any of the three   :", tx[["chargeback", "customer_reported", "analyst_confirmed"]].max(axis=1).sum())
print("all three agree    :", int((tx[["chargeback", "customer_reported", "analyst_confirmed"]].sum(axis=1) == 3).sum()))
```

<!-- output -->
```text
chargeback only    : 2
any of the three   : 5
all three agree    : 0
```

Same ten payments, anywhere from 0 to 5 "frauds" depending on the definition (2 by chargeback only, 5 if any signal counts, 0 if all three must agree). If you do not choose, the model silently learns whatever the data happened to hold. Fix: pick the definition from the business goal (what are we trying to prevent: loss, customer harm, or both?), state the delay, and keep the other signals as secondary labels or monitoring.

### Warning 2: random splits on time-ordered data

Fraud changes with time: a merchant compromised in July is not the one compromised in June. A random split leaks the future into training.

```python
def rank_avg(a):
    uniq, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inv]

def auc(y, s):
    r = rank_avg(s)
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

rng = np.random.default_rng(2)
days = np.repeat(np.arange(60), 500)                      # 500 payments per day for 60 days
merchant = rng.integers(0, 200, days.size)
hot = (merchant == days // 10 + 100)                      # one compromised merchant per 10-day period
fraud = (rng.random(days.size) < np.where(hot, 0.5, 0.002)).astype(int)

def merchant_rate_model(train_m, train_y, test_m, prior=0.004, k=5):
    n = np.bincount(train_m, minlength=200)
    f = np.bincount(train_m, weights=train_y, minlength=200)
    rate = (f + k * prior) / (n + k)
    return rate[test_m]

perm = rng.permutation(days.size)
tr, te = perm[: int(0.7 * days.size)], perm[int(0.7 * days.size):]
auc_random = auc(fraud[te], merchant_rate_model(merchant[tr], fraud[tr], merchant[te]))

tr_t, te_t = np.where(days < 42)[0], np.where(days >= 42)[0]
auc_time = auc(fraud[te_t], merchant_rate_model(merchant[tr_t], fraud[tr_t], merchant[te_t]))
print("AUC with a random split :", round(auc_random, 3))
print("AUC with a time split   :", round(auc_time, 3))
```

<!-- output -->
```text
AUC with a random split : 0.769
AUC with a time split   : 0.451
```

The random split lets the model see the compromised merchants' fraud from the same period it is tested on, so it looks like a useful model (AUC 0.77). The time split tests what production will face: merchants that were not yet compromised during training. The honest number is 0.45, no better than chance (0.5 means no skill). Fix: always split by time (train on the past, validate on the next block, test on the block after), and use a gap between train and test equal to the label delay.

### Warning 3: training only on approved transactions

Blocked payments never get a chargeback, and declined payments have no outcome. If the training set contains only approved payments, the riskiest region of the feature space is missing.

```python
rng = np.random.default_rng(3)
x = rng.normal(0, 1, 100_000)
p_true = 1 / (1 + np.exp(-(-6 + 1.6 * x)))
y = rng.random(x.size) < p_true
approved = x <= 2.0                                   # the old system blocked x > 2

print("all payments       : n =", x.size, " frauds =", int(y.sum()), " rate =", round(y.mean() * 100, 3), "%")
print("approved only      : n =", int(approved.sum()), " frauds =", int(y[approved].sum()),
      " rate =", round(y[approved].mean() * 100, 3), "%")
print("share of frauds in blocked region:", round(y[~approved].sum() / y.sum(), 3))
```

<!-- output -->
```text
all payments       : n = 100000  frauds = 801  rate = 0.801 %
approved only      : n = 97753  frauds = 544  rate = 0.557 %
share of frauds in blocked region: 0.321
```

Training on approved-only data both understates the fraud rate and hides the very patterns the old system already blocks, so a new model can look as if those patterns are harmless. Fix: keep a labelled **exploration** group (Level 3), use blocked cases that analysts reviewed, and report which region the training data cover.

### Warning 4: judging a fraud model by accuracy or ROC AUC alone

Already shown in 1.2 and 2.2: with rare positives, accuracy rewards doing nothing, and ROC AUC can stay high while precision at a usable threshold is poor. Fix: report precision and recall at the operating threshold, precision-recall AUC, and expected cost.

### Level 2 self-check

- Can you say, with an example, why the last two weeks of labels are incomplete?
- Can you explain why the test set must keep the natural base rate?
- Can you name the four feature families, and give one leakage trap for velocity features?
- Can you compute a p99 path latency with parallel and sequential steps?
- Can you list the four action tiers and what triggers each?

---

# Level 3: Senior / Lead

## 3.1 Selection bias and the feedback loop

The system's decisions decide which payments ever get labels. Allowed payments get a chargeback if they were fraud; blocked payments get no outcome at all. Retraining on "labelled data" therefore trains on traffic the **old policy** allowed. Worse, if the new model is trained on that, the old policy's blind spots are baked in: a loop.

Simulate it: the true fraud probability rises with a risk signal `x`; the old system blocks `x > 2`. We bucket `x` and compare the true fraud rate with what the labelled data reveal.

```python
rng = np.random.default_rng(4)
N = 400_000
x = rng.normal(0, 1, N)
p_true = 1 / (1 + np.exp(-(-6 + 1.6 * x)))
fraud = rng.random(N) < p_true
blocked = x > 2.0

# a small random share of would-be-blocked payments is allowed through on purpose (exploration)
EXPLORE = 0.02
explored = blocked & (rng.random(N) < EXPLORE)
labelled = ~blocked | explored

bins = [-np.inf, -1, 0, 1, 2, 3, np.inf]
cell = pd.cut(x, bins)
frame = pd.DataFrame({"bin": cell, "fraud": fraud, "labelled": labelled, "explored": explored, "blocked": blocked})

rows = []
for b, g in frame.groupby("bin", observed=True):
    lab_ok = g[~g.blocked]
    exp = g[g.explored]
    rows.append({
        "x_bin": str(b), "n": len(g), "true_rate_%": round(g.fraud.mean() * 100, 2),
        "approved_labelled": len(lab_ok),
        "approved_rate_%": round(lab_ok.fraud.mean() * 100, 2) if len(lab_ok) else None,
        "explored_n": len(exp),
        "explored_rate_%": round(exp.fraud.mean() * 100, 2) if len(exp) else None,
    })
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
       x_bin      n  true_rate_%  approved_labelled  approved_rate_%  explored_n  explored_rate_%
(-inf, -1.0]  63577         0.03              63577             0.03           0              NaN
 (-1.0, 0.0] 136360         0.12             136360             0.12           0              NaN
  (0.0, 1.0] 136778         0.56             136778             0.56           0              NaN
  (1.0, 2.0]  54191         2.48              54191             2.48           0              NaN
  (2.0, 3.0]   8562         9.68                  0              NaN         200            12.00
  (3.0, inf]    532        32.89                  0              NaN          11            27.27
```

In the bins above `x = 2` there is **no approved labelled data at all**. A tree trained on approved-only data would put every payment with `x > 2` in the same leaf as the highest bin it has seen (here `(1, 2]`), and predict that bin's rate. Compare that guess with the truth:

```python
rate_1_2 = frame[(frame.bin.astype(str) == "(1.0, 2.0]") & (~frame.blocked)].fraud.mean()
true_2_3 = frame[frame.bin.astype(str) == "(2.0, 3.0]"].fraud.mean()
true_3p = frame[frame.bin.astype(str) == "(3.0, inf]"].fraud.mean()
print("model trained on approved data would predict for x > 2 :", round(rate_1_2 * 100, 2), "%")
print("true rate in (2, 3]                                       :", round(true_2_3 * 100, 2), "%")
print("true rate above 3                                         :", round(true_3p * 100, 2), "%")
```

<!-- output -->
```text
model trained on approved data would predict for x > 2 : 2.48 %
true rate in (2, 3]                                       : 9.68 %
true rate above 3                                         : 32.89 %
```

The exploration group (2 percent of would-be-blocked payments, allowed at random and labelled) gives an unbiased view of the blocked region. Because we know the probability of being explored (0.02), we can reweight each explored case by 1/0.02 = 50 (**inverse propensity weighting**) to estimate totals for the whole blocked region:

```python
exp_frauds = int(frame[frame.explored].fraud.sum())
est_frauds_blocked = exp_frauds / EXPLORE
true_frauds_blocked = int(frame[frame.blocked].fraud.sum())
se_est = np.sqrt(true_frauds_blocked * EXPLORE * (1 - EXPLORE)) / EXPLORE
print("fraud among explored cases           :", exp_frauds)
print("IPW estimate of fraud in blocked set :", round(est_frauds_blocked))
print("true fraud in blocked set            :", true_frauds_blocked)
print("approx standard error of the estimate:", round(se_est), "-> error in SEs:",
      round((est_frauds_blocked - true_frauds_blocked) / se_est, 2))
print("cost of the exploration: payments let through =", int(frame.explored.sum()),
      "of which fraud =", exp_frauds)
```

<!-- output -->
```text
fraud among explored cases           : 27
IPW estimate of fraud in blocked set : 1350
true fraud in blocked set            : 1004
approx standard error of the estimate: 222 -> error in SEs: 1.56
cost of the exploration: payments let through = 211 of which fraud = 27
```

The estimate is unbiased on average but noisy, because it rests on a few dozen fraud cases: this single draw overshoots (1,350 against 1,004), which is within about 1.6 standard errors. Exercise Senior 2 below checks the unbiasedness by repeating the draw. The price is real: those fraud payments went through. Say that out loud. Exploration needs a budget, a cap on amount, and sign-off from risk and compliance, and it is typically restricted to low-value transactions.

Nuance: if selection depends only on features the model sees, a correctly specified model can still learn the slope from approved data, but tree models cannot extrapolate into regions without data, and the selection often depends on information the model never sees (analyst judgement, rules, device signals). Then the labelled sample is biased in ways no re-fitting fixes. Other mitigations: analyst-labelled samples of blocked cases, **reject inference** methods (more important in credit, below), and conservative rules for regions with no data.

## 3.2 Delayed feedback and training windows

With a 30 to 120 day chargeback delay, you must decide how to train:

- **Label cut-off:** train only on payments older than the label delay quantile you accept (for example, payments at least 45 days old where about 90 percent of eventual labels exist), accept that 10 percent of fraud in the training set is mislabelled as legitimate, and note this noise shrinks scores a little.
- **Faster proxy labels:** customer reports within 48 hours are an early, partial signal. Train on a mixture with a flag for label source, or train a fast model on early labels and a slow one on matured labels.
- **Training window:** a window that is too long learns stale patterns; too short has too few frauds. Choose by backtest: train on the past N weeks, test on the next block, and compare N.
- **Label-aware evaluation:** report each evaluation cohort with its maturity, never mix cohorts of different maturity in one figure.

In our simulation (a gamma-shaped delay with a mean of about 25 days) we can compute how long to wait for a target maturity:

```python
for target in (0.5, 0.8, 0.9, 0.95):
    print(f"{int(target*100)}% of fraud labelled after {np.quantile(fraud_delays, target):.0f} days")
```

<!-- output -->
```text
50% of fraud labelled after 22 days
80% of fraud labelled after 36 days
90% of fraud labelled after 44 days
95% of fraud labelled after 52 days
```

That gives the "wait this long before trusting a cohort" table. In real data, estimate it from your own history and refresh it, since both fraud mix and dispute processes change.

## 3.3 Adversarial drift and PSI

Fraudsters adapt: when a rule blocks payments above 500, they split into five of 99. The input distribution shifts and the concept (what fraud looks like) drifts. Detecting it early is a core monitoring job.

**Population stability index (PSI)** compares a baseline distribution (for example training-time) with a recent one. Cut the baseline into bins (usually deciles of the baseline), compute the share of each sample in each bin, then sum `(actual - expected) x ln(actual / expected)` over bins.

```python
def psi(expected, actual, n_bins=10, eps=1e-6):
    edges = np.quantile(expected, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf                 # catch values outside the baseline range
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)  # avoid log(0) and division by zero
    return float(np.sum((a - e) * np.log(a / e)))

rng = np.random.default_rng(5)
baseline = rng.beta(1.2, 40, 50_000)                    # scores at training time: mostly small
same = rng.beta(1.2, 40, 50_000)
slight = rng.beta(1.3, 40, 50_000)
shifted = rng.beta(2.0, 40, 50_000)
for name, sample in [("same distribution", same), ("slight shift", slight), ("large shift", shifted)]:
    print(f"{name:18s} PSI = {psi(baseline, sample):.4f}")
```

<!-- output -->
```text
same distribution  PSI = 0.0004
slight shift       PSI = 0.0096
large shift        PSI = 0.5208
```

A common rule of thumb (a convention, not a law) reads PSI below 0.1 as stable, 0.1 to 0.25 as a moderate shift worth a look, and above 0.25 as a major shift. Check it on the score and on key input features. PSI says the inputs moved, not that performance dropped: some shifts are harmless (a holiday) and some performance drops show no PSI at all.

## 3.4 Monitoring while labels mature

You cannot wait 60 days to learn the model broke. Monitor in layers, fastest first:

| Layer | Examples | Speed | What it catches |
|---|---|---|---|
| System | latency p50/p99, error rate, fallback rate, feature null rate | seconds | outages, broken feature pipelines |
| Inputs | PSI per feature, missing share, new categories | hours | upstream changes, schema changes, adversarial shifts |
| Scores | score distribution, alert rate by tier, approve rate | hours | model or data change, threshold mismatch |
| Proxies | review confirm rate, customer reports within 48h, step-up failure rate, false-decline complaints | days | early performance change |
| Outcomes | matured precision/recall, chargebacks by cohort | weeks | the truth, late |

Alert rate is the cheapest early warning: if the share of payments above the review threshold doubles overnight, either fraud changed or something broke. Add an alert on a **fallback rate** too; a silent feature-store problem makes the model score a degraded input.

## 3.5 Rules plus model, shadow mode, champion/challenger

Rules and the model are not rivals. Rules encode regulatory requirements, known fraud rings, hard limits and last-minute responses to a new attack in hours; the model generalises. A typical layout: hard rules first (sanctions, blocklists), then the model score, then policy rules that combine the score with context (amount, customer tenure). Keep rule ownership, versioning and expiry dates, otherwise rules pile up forever.

**Shadow mode:** the new model scores every request, outputs are logged, nothing is acted on. You compare scores, alert rates and disagreement with the champion before taking risk. **Champion/challenger:** a share of traffic (chosen at random by a stable hash of the customer or card) is decided by the challenger. Because fraud is rare, you need volume: the uncertainty on a recall estimate is roughly `sqrt(r(1 - r)/F)` for F frauds.

```python
r = 0.60
for F in (50, 200, 1_000, 5_000):
    se = np.sqrt(r * (1 - r) / F)
    print(f"{F:>5} labelled frauds -> recall {r:.2f} +/- {1.96*se:.3f} (95% interval half-width)")
```

<!-- output -->
```text
   50 labelled frauds -> recall 0.60 +/- 0.136 (95% interval half-width)
  200 labelled frauds -> recall 0.60 +/- 0.068 (95% interval half-width)
 1000 labelled frauds -> recall 0.60 +/- 0.030 (95% interval half-width)
 5000 labelled frauds -> recall 0.60 +/- 0.014 (95% interval half-width)
```

With 50 matured frauds the interval is about plus or minus 14 points, which is useless for choosing between two models that differ by 3 or 4 points. This is why fraud rollouts are slow, why shadow mode runs for weeks, and why you also compare on **disagreements** and on paired data (both models scored the same payments).

A staged rollout: offline backtest on time splits, shadow, small canary share on low-value traffic with a rollback switch, ramp up with guardrails (approval rate, false-decline complaints, review queue length), full rollout.

## 3.6 Cost-based thresholds

Choose thresholds from costs, not from habit. Assumptions for the simulation (illustrative): 0.4 percent fraud; a missed fraud costs the payment amount plus a 15 fee; a false decline costs 6 plus 2 percent of the amount (annoyance, support, lost margin); a review costs 2.5 and catches 90 percent of fraud; a reviewed good payment costs 0.5 extra in delay. Scores: good payments N(0,1), fraud N(2.4,1), amounts lognormal and independent of the label.

```python
rng = np.random.default_rng(6)
N = 200_000
fr = rng.random(N) < 0.004
amt = rng.lognormal(3.6, 0.9, N)
sc = rng.normal(0, 1, N) + 2.4 * fr

MISS = lambda a: a + 15.0               # cost of letting a fraud through
FALSE_DECLINE = lambda a: 6.0 + 0.02 * a
REVIEW, REVIEW_FRICTION, CATCH = 2.5, 0.5, 0.90

print("mean amount", round(amt.mean(), 1), "| frauds", int(fr.sum()))
print("cost of doing nothing :", round(MISS(amt[fr]).sum()))

def cost_block_only(t):
    block = sc >= t
    return FALSE_DECLINE(amt[block & ~fr]).sum() + MISS(amt[~block & fr]).sum()

grid = np.round(np.arange(1.0, 4.01, 0.25), 2)
table = pd.DataFrame({"threshold": grid,
                      "cost": [round(cost_block_only(t)) for t in grid],
                      "flag_rate_%": [round((sc >= t).mean() * 100, 2) for t in grid],
                      "recall": [round(((sc >= t) & fr).sum() / fr.sum(), 3) for t in grid]})
print(table.to_string(index=False))
best_block = table.loc[table.cost.idxmin()]
print("best single block threshold:", best_block.threshold, "cost", best_block.cost)
```

<!-- output -->
```text
mean amount 55.0 | frauds 836
cost of doing nothing : 60324
 threshold   cost  flag_rate_%  recall
      1.00 230788        16.10   0.907
      1.25 158313        10.76   0.860
      1.50 109315         6.95   0.780
      1.75  74998         4.23   0.717
      2.00  55985         2.48   0.629
      2.25  46277         1.41   0.541
      2.50  43000         0.76   0.447
      2.75  43726         0.43   0.360
      3.00  47048         0.24   0.270
      3.25  50081         0.13   0.196
      3.50  53224         0.07   0.136
      3.75  56155         0.04   0.084
      4.00  57619         0.02   0.049
best single block threshold: 2.5 cost 43000.0
```

The cost curve is U-shaped: a very low threshold flags too many good customers; a very high one misses fraud. The minimum is the operating point. Now the three-tier policy (allow / review / block) searched over two thresholds:

```python
def cost_tiers(t1, t2):
    rev = (sc >= t1) & (sc < t2)
    blk = sc >= t2
    allow = sc < t1
    c = REVIEW * rev.sum()
    c += REVIEW_FRICTION * (rev & ~fr).sum()
    c += (1 - CATCH) * MISS(amt[rev & fr]).sum()                 # fraud the reviewer misses
    c += FALSE_DECLINE(amt[blk & ~fr]).sum()
    c += MISS(amt[allow & fr]).sum()
    return c

t_grid = np.round(np.arange(0.5, 4.01, 0.25), 2)
best = min(((cost_tiers(a, b), a, b) for a in t_grid for b in t_grid if b > a))
print("best tiers: review from", best[1], "block from", best[2], "cost", round(best[0]))
print("saving vs best block-only:", round(best_block.cost - best[0]))
rev_rate = ((sc >= best[1]) & (sc < best[2])).mean()
print("review rate:", round(rev_rate * 100, 2), "% of payments")
```

<!-- output -->
```text
best tiers: review from 2.25 block from 3.25 cost 39696
saving vs best block-only: 3304
review rate: 1.28 % of payments
```

The review tier is cheap relative to a false decline, so the optimum sends a middle band to humans and blocks only the very high scores. Now the theoretical rule. If the score is a **calibrated probability** p of fraud, then acting costs less than allowing exactly when `p x C_miss > (1 - p) x C_fp`, i.e. when `p > C_fp / (C_fp + C_miss)`. The threshold depends on the payment amount:

```python
for a in (10, 50, 100, 500, 2000):
    c_miss, c_fp = MISS(a), FALSE_DECLINE(a)
    print(f"amount {a:>5}: miss cost {c_miss:7.1f}, false decline cost {c_fp:6.1f}, block if p > {c_fp/(c_fp+c_miss):.3f}")
```

<!-- output -->
```text
amount    10: miss cost    25.0, false decline cost    6.2, block if p > 0.199
amount    50: miss cost    65.0, false decline cost    7.0, block if p > 0.097
amount   100: miss cost   115.0, false decline cost    8.0, block if p > 0.065
amount   500: miss cost   515.0, false decline cost   16.0, block if p > 0.030
amount  2000: miss cost  2015.0, false decline cost   46.0, block if p > 0.022
```

A 2,000 payment should be blocked at a far lower fraud probability than a 10 payment. Check the rule against the simulation using the exact posterior (we know the generating distributions: log-odds of fraud given score s are `log(pi/(1-pi)) + 2.4 s - 2.4^2/2`):

```python
pi = 0.004
logit = np.log(pi / (1 - pi)) + 2.4 * sc - 2.4 ** 2 / 2
p_hat = 1 / (1 + np.exp(-logit))
block_by_p = p_hat * MISS(amt) > (1 - p_hat) * FALSE_DECLINE(amt)
cost_amount_aware = FALSE_DECLINE(amt[block_by_p & ~fr]).sum() + MISS(amt[~block_by_p & fr]).sum()
print("amount-aware cost :", round(cost_amount_aware), "| best single threshold:", round(best_block.cost))
```

<!-- output -->
```text
amount-aware cost : 42006 | best single threshold: 43000
```

An amount-aware rule on calibrated probabilities does at least as well as the best single score threshold on this sample. Two cautions: it needs calibrated probabilities, and the cost numbers come from finance and risk, not from the data scientist; in the interview, say "I would get these from the business and show the sensitivity."

## 3.7 Review-queue capacity

Human reviewers are a finite resource, and the queue is a hard constraint on the threshold. Illustrative numbers: 500,000 payments a day, 40 analysts working 8 hours, 4 minutes per case.

```python
daily = 500_000
capacity = 40 * 8 * 60 / 4
print("cases per day the team can clear:", capacity, "-> max review rate", round(capacity / daily * 100, 3), "%")

print("review rate at the cost-optimal thresholds:", round(rev_rate * 100, 3), "%  ->",
      round(rev_rate * daily), "cases/day")

# choose the lowest review threshold t1 whose review rate fits the capacity, keeping block threshold fixed
t2 = best[2]
fits = [t for t in np.round(np.arange(0.5, t2, 0.05), 2)
        if ((sc >= t) & (sc < t2)).mean() * daily <= capacity]
t1_fit = min(fits)
print("lowest t1 that fits capacity:", t1_fit, "cost", round(cost_tiers(t1_fit, t2)),
      "vs unconstrained", round(best[0]))

# what happens when we are over capacity: backlog grows each day
inflow = round(rev_rate * daily)
backlog = 0
for day in range(1, 6):
    backlog = max(0, backlog + inflow - capacity)
    print(f"day {day}: backlog {int(backlog)} cases, wait about {backlog / capacity:.1f} days")
```

<!-- output -->
```text
cases per day the team can clear: 4800.0 -> max review rate 0.96 %
review rate at the cost-optimal thresholds: 1.282 %  -> 6408 cases/day
lowest t1 that fits capacity: 2.4 cost 39892 vs unconstrained 39696
day 1: backlog 1608 cases, wait about 0.3 days
day 2: backlog 3216 cases, wait about 0.7 days
day 3: backlog 4824 cases, wait about 1.0 days
day 4: backlog 6432 cases, wait about 1.3 days
day 5: backlog 8040 cases, wait about 1.7 days
```

If the unconstrained optimum exceeds capacity, there are only three honest options: raise the threshold (accept more missed fraud), add analysts or automation, or add a cheaper tier (step-up authentication resolves many cases without a human). A queue with inflow above capacity does not stabilise; delay grows without bound, and delayed review means held payments and angry customers. State it as a constraint in the design, not an afterthought.

## 3.8 Explainability and customer impact

Who needs explanations, and why?

- **Analysts** need reason codes to decide quickly ("amount 12x usual, new device, 4 payments in 10 minutes").
- **Customers** are owed a clear, non-revealing message ("we could not verify this payment; confirm in the app"). Never reveal rule details that help attackers.
- **Regulators and auditors** need documented logic, versioning, and evidence that decisions are not discriminatory. Fully automated decisions with significant effects on individuals have particular rules in some regimes (for example under the GDPR); I would confirm with legal and compliance rather than assert details.
- **You**, for debugging.

A simple way to produce reason codes with a linear model is the contribution `coefficient x (value - population mean)`; for tree ensembles, SHAP-style attributions are standard (use a library; they are an approximation to a game-theoretic definition). The simple version:

```python
coef = {"amount_z": 0.9, "n_last_10min": 0.7, "new_device": 1.4, "country_mismatch": 1.1, "merchant_risk": 0.5}
mean = {"amount_z": 0.0, "n_last_10min": 0.3, "new_device": 0.05, "country_mismatch": 0.02, "merchant_risk": 0.4}
payment = {"amount_z": 6.0, "n_last_10min": 3, "new_device": 1, "country_mismatch": 0, "merchant_risk": 0.2}

contrib = {k: coef[k] * (payment[k] - mean[k]) for k in coef}
for k, v in sorted(contrib.items(), key=lambda kv: -abs(kv[1])):
    print(f"{k:18s} {v:+.2f}")
```

<!-- output -->
```text
amount_z           +5.40
n_last_10min       +1.89
new_device         +1.33
merchant_risk      -0.10
country_mismatch   -0.02
```

The top two contributions (a large amount versus the customer's usual, and a burst of recent payments) become the reason codes shown to the analyst. Customer impact also means measuring **false declines** (a good customer blocked often churns), appeals, and fairness across segments (for example, error rates by country or customer tenure), not only fraud loss.

## 3.9 Credit-default contrast

The frame is the same; the numbers change.

| Aspect | Card fraud | Credit default |
|---|---|---|
| Decision | approve/block each payment, milliseconds | approve/price a loan, seconds to days |
| Label | fraud confirmed within weeks | missed payments over a horizon, for example 90 days late within 12 months |
| Label delay | weeks | months to a year |
| Selection bias | blocked payments unlabelled | **rejected applicants never get a loan, so never default**; reject inference attempts to correct this |
| Adversary | active and adaptive | mostly passive; some application fraud |
| Key metrics | precision/recall at a cost, queue load | ranking power (AUC/Gini), calibration of probabilities (needed for pricing and provisioning), stability |
| Regulation | moderate | heavy: explainability, adverse-action reasons, fairness |
| Model | boosted trees | logistic regression/scorecards or trees with constraints, often chosen for explainability |

The big lesson: with a 12-month label horizon you can never train on very recent data, so **calibration and stability** matter more than squeezing out a point of AUC.

## 3.10 What to say and what to ask

Questions to ask in the first two minutes:

1. Is the decision before approval (real time) or after the fact? What is the latency budget and the volume?
2. What counts as fraud, how is it labelled today, and how late do labels arrive?
3. What do errors cost, and who owns those numbers? What is the false-decline tolerance?
4. What exists: rules, a model, a review team? How large is the team?
5. What actions are available (step-up, hold, block)?
6. What is the regulatory context and what must be explainable?

Where to push back politely: "I would not optimise accuracy" and "I would not train only on approved payments." Say aloud what you would not do and why: it shows judgement.

## Warnings (Level 3)

### Warning 5: reading the newest cohort as the safest

Using the simulation from 2.1, the "improvement" in the last weeks is an artefact of unlabelled fraud.

```python
recent_obs = by_week.loc[0, "observed_rate"]
older_obs = by_week.loc[9, "observed_rate"]
print("observed rate, latest week :", round(recent_obs * 100, 3), "%")
print("observed rate, 10 weeks ago:", round(older_obs * 100, 3), "%")
print("true rates (same by construction):", round(by_week.loc[0, "true_rate"] * 100, 3), "%", round(by_week.loc[9, "true_rate"] * 100, 3), "%")
```

<!-- output -->
```text
observed rate, latest week : 0.004 %
observed rate, 10 weeks ago: 0.468 %
true rates (same by construction): 0.342 % 0.472 %
```

A dashboard would show the fraud rate collapsing by about two orders of magnitude (0.004 against 0.468 percent) when nothing changed. A team could even "celebrate" a model launch that coincided with the lag. Fix: compare cohorts of equal age, or use maturity-adjusted rates and proxy signals, and annotate every chart with the label cut-off.

### Warning 6: PSI that breaks on empty bins or uses the wrong bins

```python
def psi_naive(expected, actual, edges):
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    return float(np.sum((a - e) * np.log(a / e)))

rng = np.random.default_rng(55)
much_higher = rng.beta(8.0, 40, 50_000)                  # almost no score is in the baseline's lowest bins
base_edges = np.quantile(baseline, np.linspace(0, 1, 11))
base_edges[0], base_edges[-1] = -np.inf, np.inf
a_counts = np.histogram(much_higher, base_edges)[0]
print("counts per baseline bin:", a_counts.tolist())

with np.errstate(divide="ignore", invalid="ignore"):
    print("PSI, baseline bins, no clipping:", psi_naive(baseline, much_higher, base_edges))
print("PSI, baseline bins, clipped    :", round(psi(baseline, much_higher), 4))

# a second mistake: bins cut from the NEW sample change the answer for the same data
new_edges = np.quantile(shifted, np.linspace(0, 1, 11))
new_edges[0], new_edges[-1] = -np.inf, np.inf
print("PSI of baseline vs shifted, baseline bins:", round(psi_naive(baseline, shifted, base_edges), 4))
print("PSI of baseline vs shifted, new-data bins:", round(psi_naive(baseline, shifted, new_edges), 4))
```

<!-- output -->
```text
counts per baseline bin: [0, 0, 0, 0, 1, 1, 7, 62, 358, 49571]
PSI, baseline bins, no clipping: inf
PSI, baseline bins, clipped    : 9.6877
PSI of baseline vs shifted, baseline bins: 0.5208
PSI of baseline vs shifted, new-data bins: 0.4744
```

When a bin of the baseline is empty in the new sample, the term `(a - e) x ln(a / e)` becomes `ln(0)` and the result is infinite (or undefined), so the number is useless for an alert (the clipped version stays finite, at 9.69, which flags an enormous shift in this extreme example). Bins cut from the new sample also make the answer depend on which sample defined them (0.47 against 0.52 for the same pair of samples), so a threshold such as 0.25 no longer refers to a fixed reference. Fix: define bins on the baseline, give the outer bins infinite edges, clip proportions with a small epsilon, and store the baseline bin edges with the model.

### Warning 7: probabilities after class weighting are not calibrated

If you train with class weights of 125 on fraud, scores are inflated. The model effectively sees fraud as 125 times as common.

```python
true_prior = 0.004
w = 125
odds_true = true_prior / (1 - true_prior)
odds_weighted = odds_true * w                    # prior odds seen by a model trained with weight w on positives
p_weighted = odds_weighted / (1 + odds_weighted)
print("true base rate         :", true_prior)
print("effective base rate    :", round(p_weighted, 3))

# recover a calibrated probability from a weighted-model probability q
q = 0.60
odds_q = q / (1 - q)
p_calibrated = (odds_q / w) / (1 + odds_q / w)
print("weighted-model score 0.60 ->", round(p_calibrated, 4), "calibrated")
```

<!-- output -->
```text
true base rate         : 0.004
effective base rate    : 0.334
weighted-model score 0.60 -> 0.0119 calibrated
```

A threshold from the cost formula in 3.6 applied to these inflated scores would block far too much. Fix: recalibrate on an unweighted validation set (Platt scaling or isotonic regression) or divide the odds by the weight, as shown, and check a reliability table (predicted vs observed rate per score bucket).

### Warning 8: choosing the threshold without the queue

```python
daily = 500_000
for review_rate in (0.005, 0.0096, 0.02):
    cases = review_rate * daily
    left = max(0, cases - 4800)
    print(f"review rate {review_rate*100:.2f}% -> {cases:,.0f} cases/day, cases beyond capacity: {left:,.0f}/day")
```

<!-- output -->
```text
review rate 0.50% -> 2,500 cases/day, cases beyond capacity: 0/day
review rate 0.96% -> 4,800 cases/day, cases beyond capacity: 0/day
review rate 2.00% -> 10,000 cases/day, cases beyond capacity: 5,200/day
```

Only the 2 percent row is over capacity. A threshold that is optimal on paper but sends 10,000 cases a day to a team that can clear 4,800 leaves 5,200 uncleared every day and produces an ever-growing backlog (see 3.7). Fix: make capacity a constraint in the optimisation, and add a cheaper automated tier.

### Level 3 self-check

- Can you explain selection bias and exploration, including its cost?
- Can you compute PSI and say what it does and does not tell you?
- Can you derive the cost-based threshold `C_fp / (C_fp + C_miss)` and say why it depends on the amount?
- Can you give three monitoring layers that work before labels mature?
- Can you say how shadow mode differs from a champion/challenger split and why fraud tests take weeks?

---

# Adapting the six-step frame to other ML system design prompts

This is the "other prompts" extension. The frame stays the same; only the **answers to the questions** change. Before designing, ask: what is the decision, what is the label, when does it arrive, and who acts on the output?

| Step | Churn prediction | Recommendations | Credit scoring | Text classifier (ticket routing) |
|---|---|---|---|---|
| Clarify | what action follows (retention offer)? who gets contacted? cost of an offer? | surface (home, email), goal (engagement, revenue), cold start? | approve/price; regulation; cost of default vs lost interest | which categories, who acts, languages, volume, latency |
| Label | no activity in the next 30 days (needs a precise definition) | click, purchase, watch time (implicit feedback) | 90 days past due within 12 months | human-assigned category; agreement between annotators |
| Label delay | 30+ days by definition | seconds to days | months to a year | immediate, but expensive to produce |
| Features | usage trends, recency, support contacts, tenure | user history, item content, co-occurrence, context | bureau data, income, repayment history | text (tokens, embeddings), metadata |
| Model | boosted trees on a snapshot table | candidate generation + ranking, popularity baseline | logistic scorecard or constrained trees | TF-IDF + logistic regression baseline, then fine-tuned encoder |
| Evaluation | PR-AUC, lift at top k, uplift if acting changes outcomes | recall@k, NDCG offline; A/B on engagement | Gini, calibration, stability | macro F1, per-class recall, confusion matrix |
| Key trap | leakage from post-snapshot activity; acting on the model changes the label | feedback loop: you only observe what you showed (selection bias again) | reject inference, fairness, explainability | label noise, class imbalance, new categories, near-duplicates across splits |
| Monitoring | prediction drift, retention offer cost-benefit | position bias, diversity, long-term effects | population stability, vintages | category mix drift, low-confidence share |

## Worked outline 1: churn prediction

**Clarify:** "Churn" for a payments app: a customer with no card payment in the next 30 days? Action: send a retention offer costing about 5 per customer, which only pays off if the customer would otherwise leave. Scale: 2 million customers scored weekly (batch).

**Label and snapshot table.** Pick a snapshot date; features come from before it; the label from the 30 days after it. A tiny runnable illustration with leakage prevented:

```python
events = pd.DataFrame({
    "customer": ["a", "a", "a", "b", "b", "c", "d"],
    "date": pd.to_datetime(["2025-01-05", "2025-01-20", "2025-02-20",
                            "2025-01-10", "2025-01-12", "2025-02-01", "2025-01-30"]),
})
snapshot = pd.Timestamp("2025-02-01")
horizon = pd.Timedelta(days=30)

past = events[events.date < snapshot]                                # features: strictly before
future = events[(events.date >= snapshot) & (events.date < snapshot + horizon)]

features = past.groupby("customer").agg(n_payments=("date", "size"), last_seen=("date", "max"))
features["days_since_last"] = (snapshot - features.last_seen).dt.days
features["churned_next_30d"] = ~features.index.isin(future.customer)   # no activity in the horizon

print(features[["n_payments", "days_since_last", "churned_next_30d"]])
```

<!-- output -->
```text
          n_payments  days_since_last  churned_next_30d
customer                                               
a                  2               12             False
b                  2               20              True
d                  1                2              True
```

Customers `a`, `b` and `d` had activity before the snapshot; `a` paid again on 20 February so is not churned; `b` and `d` did not, so they are. Customer `c` has no history before the snapshot, so has no row (a decision to state: new customers are a separate cold-start segment). Key points: one row per customer per snapshot, with the label horizon after it.

**Model and evaluation.** Boosted trees on recency, frequency, trend features; split by snapshot date (train on earlier snapshots, test on later ones). Metrics: precision at the top k customers the budget allows, lift over random, and **uplift** (the effect of the offer) if possible, since the offer helps only the persuadable. Clarify that predicting who will churn is not the same as predicting who will respond.

**Production:** weekly batch scoring, offers capped by budget, a holdout group that gets no offer to measure true effect (also a feedback-loop guard), and monitoring of the churn rate by cohort.

## Worked outline 2: a support-ticket text classifier

**Clarify:** route incoming tickets to 12 queues (card, fraud, account, and so on); 50,000 tickets a day; 30 percent of tickets are in other languages; a wrong route costs a handoff; a few queues (fraud, safety) must have very high recall.

**Data and labels:** historic tickets labelled by the queue that finally resolved them (noisy: tickets are re-routed), plus a small, carefully annotated gold set with two annotators and an agreement score. Remove near-duplicates across train and test (copy-pasted templates leak). Mask personal data before storage and training.

**Model:** baseline TF-IDF plus logistic regression (fast, cheap, strong); then a fine-tuned multilingual encoder if the gain is worth the cost; an LLM only for the long tail or for explaining, given cost and latency. Calibrated confidence with an **abstain** path: below a confidence threshold, send to a human triage queue.

**Evaluation:** macro F1 and per-class recall (accuracy hides rare queues), confusion matrix, time-based split, a held-out set per language; cost-weighted thresholds per queue (fraud queue gets a lower threshold).

**Production:** latency in tens of milliseconds, batching, a fallback to the generic queue, drift on the category mix and on the abstain rate, regular relabelling of a sample, and a feedback path (agents correct the route; corrections become labels, with the same selection-bias caution: you mainly see corrections for tickets the model got wrong or that agents check).

---

# The 10-minute spoken walkthrough

Use this script to practise aloud. The segments are written to be spoken. The code below holds the script as data so its length can be checked, and the start time of each segment is computed from the cumulative word count at a calm 140 words a minute (the script below is about 1,300 words, a little over 9 minutes, which leaves a minute for pauses).

```python
script = {
    "clarify": """
Let me start by clarifying, then I will walk through six steps: clarify, data and labels, features, model, evaluation, and production with monitoring.
First the problem. We want to decide, for each card payment, whether to allow it, ask for extra verification, send it to a human, or block it. I will assume the decision is real time, before approval, with a latency budget of around a hundred milliseconds at p99, and a volume of a few hundred payments per second at peak. I would like to confirm that. I would also ask what a missed fraud costs compared with a false decline, whether there is a review team and how large it is, and what exists today, for example a rules engine. If I do not get answers I will state my assumptions as I go. I would also ask which regions and card types are in scope, because fraud patterns and regulation differ, and whether this is a new system or an improvement on an existing one, since that changes how much historic data I can trust.
""",
    "labels": """
Step two, data and labels. The label is a definition, so I would choose it deliberately. My default is confirmed fraud, meaning chargebacks plus customer reports that were verified. Chargebacks are the most reliable but can arrive thirty to a hundred and twenty days after the payment. So the most recent weeks of data are incompletely labelled, and the fraud rate for last week will always look lower than it is. I would use a label cut-off, train only on payments old enough that most labels have arrived, and track faster proxy signals such as customer reports within forty-eight hours and analyst confirmations. Fraud is rare, maybe a few tenths of a percent, so I will not use accuracy. I will look at precision, recall and cost. I would write the definition down so analysts, finance and the model all use the same one, and I would note how each source is biased: chargebacks miss fraud nobody noticed, and analyst labels only exist for cases that were reviewed.
""",
    "features": """
Step three, features, which must all be available at decision time. Four families. Velocity: counts and sums per card, device and account over short windows, to catch card testing. Baseline deviation: how unusual this amount, hour or merchant is compared with the customer's own history, computed only from the past. Device and geography: a new device, a device shared across many accounts, a country mismatch, impossible travel. Merchant history: the smoothed fraud rate of the merchant and its category, shrunk toward the global rate so small merchants do not look extreme. The main trap is leakage: features must be built from events strictly before the payment, and the state must be updated after the features are computed. Each feature gets an owner, a freshness requirement and a computation path, streaming for the velocity counters or batch for slow-changing history, and I would test that the online value equals the offline value, to avoid training-serving skew.
""",
    "model": """
Step four, the model. I start with a baseline: a rules engine for hard limits and known bad patterns, plus a gradient-boosted tree model on these features. Trees handle mixed types, missing values and interactions, they are fast at inference, and they give feature importance. I would handle imbalance with class weights or downsampling of good payments in training, but I would keep the validation and test sets at the natural base rate and recalibrate the scores afterwards, because weighting inflates probabilities. I would only try heavier models, such as sequence or graph models, if the baseline leaves measurable value on the table. I would compare against two simple baselines, rules alone and logistic regression, so we know what the extra complexity buys, and I would keep the model small enough for the latency budget.
""",
    "serving": """
Serving. The request path has a budget. Gateway and parsing, feature fetches in parallel from an online store, model inference in a few milliseconds, then rules. If I add the p99 of each step, with the fetches in parallel, I should stay comfortably under the budget, and I would log asynchronously. If the feature store times out, I do not fail open or closed blindly: I fall back to a smaller model or conservative rules by amount and merchant risk, and I record that the fallback was used, with an alert on the fallback rate. The output is not a yes or no. It is four tiers: allow, step-up authentication, manual review, and block, with thresholds chosen from costs. I would version the model and the thresholds together, so any decision can be reproduced later for an audit or a dispute.
""",
    "evaluation": """
Step five, evaluation. Offline I split by time: train on the past, validate on the next block, test on the one after, with a gap equal to the label delay. A random split would leak the future, because fraud patterns change. I report precision and recall at the operating point, precision-recall AUC, and expected cost. For thresholds, if scores are calibrated, act when the fraud probability exceeds the false decline cost divided by the sum of the false decline cost and the missed fraud cost, which means a lower threshold for larger amounts. I also constrain the review rate by queue capacity, for example how many cases the analysts can clear in a day, because a backlog is its own failure. Before launch I would look at results by slice, such as country, merchant type and customer tenure, because an average can hide a group that gets declined far more often.
""",
    "selection bias": """
The deepest issue is selection bias and the feedback loop. Blocked payments never get a chargeback, so a model trained only on labelled data learns from what the old policy allowed, and has no data for the riskiest region. Fraudsters also adapt, so the distribution moves. I would keep a small, capped exploration group where would-be-blocked low-value payments are allowed at random and labelled, and reweight them by the inverse of the sampling probability. That has a real cost, so it needs sign-off from risk. I would also use analyst-labelled samples of blocked cases. Without something like this, each retrained model becomes more confident about a world it only sees through its own earlier decisions.
""",
    "monitoring": """
Step six, rollout and monitoring. Rollout: a backtest, then shadow mode where the new model scores live traffic without acting, then a small canary on low-value traffic with a rollback switch, comparing against the champion on alert rate, disagreements, and matured labels. Because fraud is rare, the comparison needs weeks. Monitoring in layers: latency and errors in seconds, input drift with population stability index in hours, score distribution and alert rate in hours, proxies such as review confirm rate in days, and matured precision and recall in weeks. Reason codes help analysts, and customer messages should be clear without revealing rules. I would also track false declines and fairness across segments. I would agree the rollback criteria before launch, for example if the approval rate drops by more than an agreed amount or the review queue exceeds capacity, so nobody has to improvise under pressure.
""",
    "close": """
To summarise: a clear label with a known delay, a time-based evaluation on natural base rates, a tree baseline on leak-free features, a latency budget with a fallback, four action tiers with cost-based thresholds that respect review capacity, and monitoring and exploration to deal with drift and selection bias. Two things I would want to confirm with you: the costs of a missed fraud and a false decline, and how large the review team is. Those two numbers decide the thresholds. I am happy to go deeper on any part, for example the feature store, the exploration policy, or the rollout plan.
""",
}

total_words = 0
for name, text in script.items():
    w = len(text.split())
    start = total_words / 140                       # minutes elapsed when this segment starts
    print(f"start {int(start)}:{int(start % 1 * 60):02d}  {name:15s} {w:4d} words  ~{w/140:.1f} min at 140 wpm")
    total_words += w
print("total", total_words, "words ->", round(total_words / 140, 1), "minutes at 140 wpm,",
      round(total_words / 160, 1), "at 160 wpm")
```

<!-- output -->
```text
start 0:00  clarify          179 words  ~1.3 min at 140 wpm
start 1:16  labels           168 words  ~1.2 min at 140 wpm
start 2:28  features         155 words  ~1.1 min at 140 wpm
start 3:35  model            135 words  ~1.0 min at 140 wpm
start 4:32  serving          141 words  ~1.0 min at 140 wpm
start 5:33  evaluation       151 words  ~1.1 min at 140 wpm
start 6:38  selection bias   115 words  ~0.8 min at 140 wpm
start 7:27  monitoring       145 words  ~1.0 min at 140 wpm
start 8:29  close            102 words  ~0.7 min at 140 wpm
total 1291 words -> 9.2 minutes at 140 wpm, 8.1 at 160 wpm
```

Read the script aloud once with a timer. If you run over, cut sentences in the middle sections, not the opening or the summary. The timing table above shows each segment's length. Interviewers usually interrupt with questions, which is fine: a script is a spine, not a monologue.

---

# Say it out loud (60-90 seconds)

"Before I design anything: is the decision real time, before approval, and what is the latency budget and the cost of a missed fraud against a false decline? I will use six steps. First, the label: confirmed fraud, mostly from chargebacks, which arrive weeks late, so recent data is incompletely labelled and I use a label cut-off. Features are velocity counts, deviation from the customer's own baseline, device and geography, and smoothed merchant history, all computed from data before the payment. The model is a rules layer plus gradient-boosted trees, evaluated with time-based splits on the natural base rate with precision, recall and expected cost, never accuracy. Serving fits a latency budget with parallel feature fetches and a fallback to rules. The output has four tiers: allow, step-up, review, block, with thresholds from costs and constrained by review capacity. The big risks are selection bias, since blocked payments have no labels, which I address with a small capped exploration group, and drift, which I monitor with PSI, alert rate and proxy signals, rolling out through shadow mode and a canary."

---

# Practice ladder

Each exercise defines its own data, so solutions run independently.

## Easy 1: precision, recall and the base-rate effect

A model has recall 0.8 and false positive rate 0.01. Compute precision for base rates of 0.5 percent and 5 percent, and explain the difference.

<details><summary>Solution</summary>

```python
ex1_recall, ex1_fpr = 0.8, 0.01
for base in (0.005, 0.05):
    tp = ex1_recall * base
    fp = ex1_fpr * (1 - base)
    prec = tp / (tp + fp)
    print(f"base rate {base:.3f} -> precision {prec:.3f}")

# verification with counts: 1,000,000 payments
n = 1_000_000
for base in (0.005, 0.05):
    pos = n * base
    tp, fp = ex1_recall * pos, ex1_fpr * (n - pos)
    assert abs(tp / (tp + fp) - (ex1_recall * base) / (ex1_recall * base + ex1_fpr * (1 - base))) < 1e-12
assert round(0.8 * 0.005 / (0.8 * 0.005 + 0.01 * 0.995), 3) == 0.287
```

<!-- output -->
```text
base rate 0.005 -> precision 0.287
base rate 0.050 -> precision 0.808
```

With the same model, precision depends on the base rate: false positives come from the huge good class, so a rarer positive class means more false alarms per true catch.

</details>

## Easy 2: label cut-off

Given `ex2_delay_days` (days from payment to label for 12 past frauds), find the number of days after which at least 80 percent of eventual fraud is labelled, and the share labelled after 30 days.

<details><summary>Solution</summary>

```python
ex2_delay_days = np.array([2, 5, 9, 14, 18, 21, 25, 28, 33, 41, 60, 95])
cutoff = int(np.quantile(ex2_delay_days, 0.8, method="higher"))   # an observed delay, rounded up
share_30 = float(np.mean(ex2_delay_days <= 30))
print("80% labelled after", cutoff, "days; share labelled within 30 days:", round(share_30, 3))

# verification by direct count
assert np.mean(ex2_delay_days <= cutoff) >= 0.8
assert share_30 == 8 / 12
assert np.mean(ex2_delay_days <= cutoff - 1) < 0.8 or cutoff == ex2_delay_days.min()
```

<!-- output -->
```text
80% labelled after 41 days; share labelled within 30 days: 0.667
```

</details>

## Medium 1: velocity feature with a boundary test

Write `ex3_count_recent(times, t, window)` returning how many earlier events fall in `(t - window, t)`. Decide whether an event exactly `window` minutes earlier counts, and test the boundary.

<details><summary>Solution</summary>

```python
def ex3_count_recent(times, t, window):
    """Count events strictly before t and strictly inside the window: t - window < s < t."""
    return sum(1 for s in times if t - window < s < t)

ex3_times = [0, 5, 10, 12, 20]
assert ex3_count_recent(ex3_times, 20, 10) == 1     # 12 counts; 10 is exactly 10 minutes earlier: excluded
assert ex3_count_recent(ex3_times, 20, 11) == 2     # 10 is now inside the window
assert ex3_count_recent(ex3_times, 0, 10) == 0      # no earlier events
assert ex3_count_recent([], 5, 10) == 0
assert ex3_count_recent([20, 20], 20, 10) == 0      # simultaneous events do not count themselves
print(ex3_count_recent(ex3_times, 20, 10), "events in the last 10 minutes")
```

<!-- output -->
```text
1 events in the last 10 minutes
```

State the boundary rule aloud ("strictly inside the window; the event itself is excluded") because `<` versus `<=` changes counts.

</details>

## Medium 2: PSI on supplied bins

`ex4_expected` are the baseline proportions for 4 score bins and `ex4_actual` the new proportions. Compute PSI, and show that it is 0 for identical distributions and symmetric in swapping the roles.

<details><summary>Solution</summary>

```python
ex4_expected = np.array([0.25, 0.25, 0.25, 0.25])
ex4_actual = np.array([0.10, 0.20, 0.30, 0.40])

def ex4_psi(e, a):
    return float(np.sum((a - e) * np.log(a / e)))

val = ex4_psi(ex4_expected, ex4_actual)
print(round(val, 4))

# verification
assert ex4_psi(ex4_expected, ex4_expected) == 0.0
assert abs(ex4_psi(ex4_expected, ex4_actual) - ex4_psi(ex4_actual, ex4_expected)) < 1e-12   # PSI is symmetric
by_hand = (0.10 - 0.25) * np.log(0.10 / 0.25) + (0.20 - 0.25) * np.log(0.20 / 0.25) \
        + (0.30 - 0.25) * np.log(0.30 / 0.25) + (0.40 - 0.25) * np.log(0.40 / 0.25)
assert abs(by_hand - val) < 1e-12
```

<!-- output -->
```text
0.2282
```

</details>

## Senior 1: capacity-constrained threshold

Scores `ex5_scores` for 100,000 payments (with labels `ex5_fraud`) are given by a simulation. Analysts can review at most 300 cases out of these 100,000 payments (same ratio as daily capacity). Choose the review threshold that reviews at most 300 cases, report recall of fraud captured, and compare with a threshold that would review 1,000.

<details><summary>Solution</summary>

```python
rng5 = np.random.default_rng(50)
ex5_fraud = rng5.random(100_000) < 0.004
ex5_scores = rng5.normal(0, 1, 100_000) + 2.0 * ex5_fraud

def ex5_threshold_for_budget(scores, budget):
    return np.sort(scores)[::-1][budget - 1]            # score of the budget-th highest case

for budget in (300, 1_000):
    thr = ex5_threshold_for_budget(ex5_scores, budget)
    flagged = ex5_scores >= thr
    recall = (flagged & ex5_fraud).sum() / ex5_fraud.sum()
    precision = (flagged & ex5_fraud).sum() / flagged.sum()
    print(f"budget {budget}: threshold {thr:.2f}, flagged {flagged.sum()}, recall {recall:.3f}, precision {precision:.3f}")

# verification
thr300 = ex5_threshold_for_budget(ex5_scores, 300)
assert (ex5_scores >= thr300).sum() == 300
assert (ex5_scores >= ex5_threshold_for_budget(ex5_scores, 1_000)).sum() == 1_000
```

<!-- output -->
```text
budget 300: threshold 2.85, flagged 300, recall 0.176, precision 0.260
budget 1000: threshold 2.39, flagged 1000, recall 0.357, precision 0.158
```

The budget version is a top-k rule: the threshold is whatever score gives exactly the capacity. Recall rises with the budget, and precision falls, which is the trade the queue size sets.

</details>

## Senior 2: exploration and inverse-propensity estimate

A policy blocks every payment with `x > 1.5`. Simulate fraud, allow a 5 percent random exploration of blocked payments, and estimate the total number of frauds among blocked payments with inverse-propensity weights. Compare with the truth and report the standard error approximately.

<details><summary>Solution</summary>

```python
rng6 = np.random.default_rng(60)
n6 = 300_000
x6 = rng6.normal(0, 1, n6)
fraud6 = rng6.random(n6) < 1 / (1 + np.exp(-(-5.5 + 1.5 * x6)))
blocked6 = x6 > 1.5
EXPLORE6 = 0.05
explored6 = blocked6 & (rng6.random(n6) < EXPLORE6)

k = int(fraud6[explored6].sum())                       # frauds seen among explored cases
est = k / EXPLORE6
true = int(fraud6[blocked6].sum())
# the count of explored frauds is roughly Binomial(true, EXPLORE6): variance about true * p * (1 - p)
se = np.sqrt(true * EXPLORE6 * (1 - EXPLORE6)) / EXPLORE6
print("blocked payments:", int(blocked6.sum()), "explored:", int(explored6.sum()))
print("explored frauds:", k, "| estimate:", round(est), "| true:", true, "| approx SE:", round(se))

# verification: estimate within 3 standard errors of the truth, and unbiased on average
assert abs(est - true) < 3 * se
ests = []
for seed in range(200):
    r = np.random.default_rng(1000 + seed)
    ests.append((r.random(n6) < EXPLORE6)[blocked6 & fraud6].sum() / EXPLORE6)
assert abs(np.mean(ests) - true) < 0.05 * true
```

<!-- output -->
```text
blocked payments: 19725 explored: 992
explored frauds: 83 | estimate: 1660 | true: 1583 | approx SE: 173
```

The check repeats the exploration draw 200 times with the true fraud labels fixed, and the average estimate is within 5 percent of the truth: inverse-propensity weighting is unbiased, but a single draw is noisy when the explored sample holds only a few frauds.

</details>

## Explain it to an interviewer

"Design a churn prediction system for a payments app, using the same frame you would use for fraud, and say what is different." Give a 2-minute answer.

<details><summary>Model answer</summary>

"First I would clarify the action. If the action is a retention offer that costs money, then predicting who will leave is not enough; I want to know who the offer will change, so I would plan an uplift view or at least a holdout group with no offer. Label: no card payment in the next 30 days after a snapshot date, with features strictly before the snapshot, one row per customer per snapshot. The label delay is the horizon itself, so the newest snapshots cannot be trained on yet. Features are recency, frequency, spending trend, support contacts and tenure. Baseline: gradient-boosted trees. Evaluation: split by snapshot date, precision at the number of customers the budget allows, and lift over random; calibration matters if we compare expected value with the cost of the offer. Production is weekly batch, not millisecond-level, so there is no latency budget issue, but there is a feedback loop: if we only observe outcomes for customers we targeted, the next model learns from our own actions, which the holdout fixes. Compared with fraud, there is no adversary, labels are slower but certain, and the cost is the offer rather than a loss, so the main risks are leakage from post-snapshot activity and optimising for who churns instead of who can be saved."

</details>

---

# Cheat sheet

- **Six steps:** clarify, data and labels, features, model, evaluation, production and monitoring. Say them first.
- **Clarify:** real-time or not, latency budget, volume, cost of miss vs false decline, review team size, what exists, available actions, regulation.
- **Labels:** a definition with a delay. Chargeback (reliable, late), customer report (fast, partial), analyst (fast, only reviewed cases). Use a cut-off and proxies. Recent cohorts look safer than they are.
- **Imbalance:** do not use accuracy; use precision, recall, PR-AUC, cost. Weights/resampling for training only; **never resample the test set**; recalibrate after weighting.
- **Features:** velocity, baseline deviation, device/geo, smoothed merchant history. Compute from the past, then update state. Time-based splits.
- **Model:** rules + gradient-boosted trees baseline; complexity only with evidence.
- **Serving:** budget on p99, parallelise fetches, async logging, fallback policy plus alert on fallback rate. Tiers: allow, step-up, review, block.
- **Thresholds:** act when `p > C_fp / (C_fp + C_miss)` for calibrated p; depends on amount. Constrain by review capacity: inflow above capacity means an unbounded backlog.
- **Selection bias:** blocked payments are unlabelled; exploration group with inverse-propensity weights; analyst-labelled samples.
- **Drift:** PSI on baseline bins (<0.1 stable, 0.1-0.25 look, >0.25 major, as a rule of thumb); monitor alert rate, fallback rate, proxies; adversaries adapt.
- **Rollout:** backtest, shadow, canary, ramp with guardrails; fraud comparisons need many labelled frauds (SE of recall about `sqrt(r(1-r)/F)`).
- **Explain:** reason codes for analysts, clear non-revealing messages for customers, documentation for auditors; track false declines and fairness.
- **Other prompts:** same frame; change the decision, label and delay, trap, metric. Churn: snapshot + horizon + uplift. Text classifier: TF-IDF baseline, abstain path, macro F1, near-duplicates.
