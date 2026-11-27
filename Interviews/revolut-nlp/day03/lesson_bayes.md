# Lesson: Bayes' theorem, base rates and what a "positive" really means

This lesson is self-contained. You do not need any other file to follow it. Every number in it was computed either with exact fractions or with a seeded simulation, and every printed output was produced by running the code with Python and NumPy.

**Who it is for:** you, preparing for a data-science interview where someone says "a test is positive, how likely is it that the person is really sick?" or "your fraud model flags a transaction, how sure are you?". It starts with counting people in a table and ends with prior shift, thresholds chosen from costs, and the sentence you say to a business head.

**Example world:** three stories that share one idea. A medical screening test (Level 1), an email spam filter (Level 1 and 2), and a security alert on user sessions (Level 2 and 3). The numbers are made up for teaching; none of them is a real-world statistic.

## Why this gets asked

Probability questions in interviews are almost never about heavy math. They test one habit: **do you ask how common the thing is before you trust a test?** The classic trap is to hear "the test is 75% accurate" and answer "so a positive means 75% sick". It does not. The right answer depends on how rare the condition is.

A strong answer sounds like: "I'll imagine a thousand people. Forty have the condition. The test finds 30 of them. Of the 960 healthy people it wrongly flags 96. So there are 126 positives and only 30 are real: about 24%. The answer is low because the condition is rare, so false alarms from the large healthy group outnumber the true catches from the small sick group."

It matters for the job as well: fraud, abuse and security models work on very rare events. Their precision is naturally low, and you must be able to explain why without sounding like the model is broken.

## Glossary (read once, refer back)

- **Event:** something that can be true or false: "the person is sick", "the email is spam", "the test is positive".
- **P(A):** the probability that A is true, between 0 and 1.
- **P(A | B):** the probability of A **given** B is true. Read "A given B". It restricts attention to cases where B is true.
- **Base rate / prevalence / prior:** how common the thing is before you look at any test. "4 in 100 people are sick" is a base rate.
- **Posterior:** the probability after you saw evidence (a positive test).
- **Positive / negative:** what the test or model says. Not the same as the truth.
- **Confusion matrix:** a 2 by 2 table counting people by truth (sick or healthy) and by test result (positive or negative).
- **TP (true positive):** sick and flagged. **FN (false negative):** sick and missed. **FP (false positive):** healthy and flagged. **TN (true negative):** healthy and not flagged.
- **Sensitivity / recall / TPR:** among sick people, the share flagged: TP / (TP + FN).
- **Specificity / TNR:** among healthy people, the share not flagged: TN / (TN + FP).
- **FPR (false positive rate):** among healthy people, the share flagged: FP / (FP + TN) = 1 - specificity.
- **FNR (false negative rate):** among sick people, the share missed = 1 - sensitivity.
- **PPV / precision:** among flagged people, the share who are really sick: TP / (TP + FP). This is P(sick | positive).
- **NPV:** among not-flagged people, the share who are really healthy: TN / (TN + FN).
- **Natural frequencies:** stating probabilities as counts of people ("30 out of 1,000") instead of fractions. Much easier to reason about.
- **Odds:** p / (1 - p). A probability of 0.2 is odds of 1 to 4 (0.25).
- **Likelihood ratio (LR):** how much more likely a result is in sick people than in healthy people. LR+ = TPR / FPR for a positive result. LR- = FNR / TNR for a negative result.
- **Conditional independence:** two tests give independent results **once you know the truth**. A strong assumption (Level 3).
- **Prior shift:** the base rate in production differs from the base rate in the data the model was trained on.

---

# Level 1: Foundations

Goal: tell P(positive | sick) from P(sick | positive), build the 1,000-person table, read a confusion matrix, and derive Bayes' formula from the table.

## 1.1 Two different questions

Someone gets a screening test. Two questions sound alike and are not the same:

- **Q1:** If a person is sick, how often is the test positive? That is P(positive | sick). It is a property of the **test**, found by testing people known to be sick.
- **Q2:** If the test is positive, how likely is the person to be sick? That is P(sick | positive). It is what the **patient** wants to know, and it depends on the test **and** on how common the sickness is.

Compare "most professional footballers are fit" with "most fit people are professional footballers". Same words, opposite statements. Mixing them up is called the base-rate fallacy when the base rate is what gets ignored.

## 1.2 The test and its population

Made-up numbers:

- 4% of the people screened have the condition (prevalence 0.04).
- If someone has it, the test is positive 75% of the time (sensitivity 0.75).
- If someone does not have it, the test is negative 90% of the time (specificity 0.90). So 10% of healthy people are flagged anyway (FPR 0.10).

We will count people instead of multiplying fractions. Imagine exactly 1,000 people.

```python
from fractions import Fraction as F
import numpy as np
import pandas as pd

prev, sens, spec = F(4, 100), F(3, 4), F(9, 10)
N = 1000

sick = N * prev
healthy = N - sick
tp = sick * sens
fn = sick - tp
fp = healthy * (1 - spec)
tn = healthy - fp
print("sick", sick, "healthy", healthy)
print("TP", tp, "FN", fn, "FP", fp, "TN", tn)
assert all(x.denominator == 1 for x in (sick, healthy, tp, fn, fp, tn)), "pick N so all counts are whole people"
```

<!-- output -->
```text
sick 40 healthy 960
TP 30 FN 10 FP 96 TN 864
```

Every count is a whole number of people, which is why 1,000 was a good choice. (With other inputs you may need 10,000 or 100,000 to avoid fractions of people.) Put them in a confusion matrix:

```python
cm = pd.DataFrame(
    {"test positive": [int(tp), int(fp)], "test negative": [int(fn), int(tn)]},
    index=["truly sick", "truly healthy"],
)
cm["row total"] = cm.sum(axis=1)
cm.loc["column total"] = cm.sum()
print(cm)
```

<!-- output -->
```text
               test positive  test negative  row total
truly sick                30             10         40
truly healthy             96            864        960
column total             126            874       1000
```

Read it:

- Row "truly sick": 40 people. 30 flagged (TP), 10 missed (FN).
- Row "truly healthy": 960 people. 96 flagged (FP), 864 not flagged (TN).
- Column "test positive": 126 people. Only 30 of them are really sick.

## 1.3 Answer Q2 by looking at one column

Among the people with a positive result, what share is truly sick?

```python
ppv = tp / (tp + fp)
print("P(sick | positive) =", ppv, "=", float(ppv))
print("P(positive | sick) =", sens)
```

<!-- output -->
```text
P(sick | positive) = 5/21 = 0.23809523809523808
P(positive | sick) = 3/4
```

So about 24 in 100 positives are real, even though the test catches 75% of sick people. The big healthy group (960) produces more false alarms (96) than the small sick group produces true catches (30).

Notice the structure: Q1 uses the **row** of sick people (30 out of 40). Q2 uses the **column** of positives (30 out of 126). Different denominators, different answers.

## 1.4 The formula, read off the table

Write the column answer in terms of the inputs:

\[
P(\text{sick} \mid +) = \frac{TP}{TP + FP}
= \frac{N \cdot P(\text{sick}) \cdot P(+ \mid \text{sick})}{N \cdot P(\text{sick}) \cdot P(+ \mid \text{sick}) + N \cdot P(\text{healthy}) \cdot P(+ \mid \text{healthy})}
\]

Cancel N and you have **Bayes' theorem**:

\[
P(\text{sick} \mid +) = \frac{P(+ \mid \text{sick}) \, P(\text{sick})}{P(+ \mid \text{sick}) \, P(\text{sick}) + P(+ \mid \text{healthy}) \, P(\text{healthy})}
\]

The bottom is just "the share of all people who are positive". Check it with exact fractions:

```python
num = sens * prev
den = sens * prev + (1 - spec) * (1 - prev)
print(num, "/", den, "=", num / den)
assert num / den == ppv
```

<!-- output -->
```text
3/100 / 63/500 = 5/21
```

You do not need to memorize the formula for an interview. You need to be able to rebuild it: "imagine a population, count the positives, count how many of them are real".

## 1.5 Check it with a simulation

A claim in probability is easy to verify by simulation. Create 400,000 simulated people with a fixed seed, apply the test, and measure.

```python
def simulate(prev, sens, spec, n, seed):
    rng = np.random.default_rng(seed)
    is_sick = rng.random(n) < prev
    u = rng.random(n)
    positive = np.where(is_sick, u < sens, u >= spec)   # sick: positive with prob sens; healthy: positive with prob 1-spec
    return is_sick, positive

is_sick, positive = simulate(0.04, 0.75, 0.90, 400_000, seed=0)
print("share positive:", positive.mean().round(4))
print("P(sick | positive), simulated:", is_sick[positive].mean().round(4))
print("P(positive | sick), simulated:", positive[is_sick].mean().round(4))
```

<!-- output -->
```text
share positive: 0.1262
P(sick | positive), simulated: 0.2337
P(positive | sick), simulated: 0.7477
```

The simulated P(sick | positive) is close to 0.238 and the simulated P(positive | sick) is close to 0.75. Small differences are sampling noise: with 400,000 people only about 16,000 are sick.

## 1.6 A second story: the spam filter

Now an easy case, to see that the same formula can give a high answer. Made-up numbers: 30% of incoming emails are spam, the filter catches 96% of spam, and wrongly flags 2% of legitimate emails.

```python
spam_rate, catch, false_flag = F(30, 100), F(96, 100), F(2, 100)
n_mail = 1000
spam = n_mail * spam_rate
ham = n_mail - spam
caught = spam * catch
missed = spam - caught
wrong = ham * false_flag
fine = ham - wrong
print("spam", spam, "ham", ham)
print("caught", caught, "missed", missed, "wrongly flagged", wrong, "delivered ham", fine)
print("P(spam | flagged) =", caught / (caught + wrong), "=", float(caught / (caught + wrong)))
print("P(ham | not flagged) =", fine / (fine + missed), "=", float(fine / (fine + missed)))
```

<!-- output -->
```text
spam 300 ham 700
caught 288 missed 12 wrongly flagged 14 delivered ham 686
P(spam | flagged) = 144/151 = 0.9536423841059603
P(ham | not flagged) = 343/349 = 0.9828080229226361
```

Here a flagged email is spam about 95% of the time. The filter is not much more accurate than the screening test; the difference is that spam is common (30%), so true catches outnumber false alarms. **Same machinery, different base rate, very different meaning of "flagged".**

## 1.7 Warning: the answer to Q1 is not the answer to Q2

```python
# The typical wrong answer: "the test catches 75% of sick people, so a positive is 75% sick."
wrong_answer = float(sens)
right_answer = float(ppv)
print(wrong_answer, right_answer)
```

<!-- output -->
```text
0.75 0.23809523809523808
```

The wrong answer is about three times too high. It answers a different question (P(positive | sick)). Fix: always build the table and divide by the **column** of positives.

## Level 1 self-check

- Can you say in words the difference between P(positive | sick) and P(sick | positive)?
- Can you build a 1,000-person table from prevalence, sensitivity and specificity?
- Can you point to the cell counts that give the answer to "if positive, how likely sick?"
- Can you explain why a spam filter and a screening test with similar accuracy give very different positive predictive values?

---

# Level 2: Working practitioner

Goal: use the standard names (TPR, FPR, PPV, NPV), apply the law of total probability for the denominator, see how PPV moves with prevalence, use the odds form with likelihood ratios, combine two tests, and avoid the three classic mistakes.

## 2.1 The standard rates from a confusion matrix

Four counts, and every standard metric is a ratio of two of them. With the table from Level 1 (TP 30, FN 10, FP 96, TN 864):

```python
TP, FN, FP, TN = 30, 10, 96, 864
rates = {
    "sensitivity (TPR, recall)": TP / (TP + FN),
    "specificity (TNR)": TN / (TN + FP),
    "FPR": FP / (FP + TN),
    "FNR": FN / (FN + TP),
    "PPV (precision)": TP / (TP + FP),
    "NPV": TN / (TN + FN),
    "accuracy": (TP + TN) / (TP + TN + FP + FN),
}
for name, value in rates.items():
    print(f"{name:28s} {value:.4f}")
```

<!-- output -->
```text
sensitivity (TPR, recall)    0.7500
specificity (TNR)            0.9000
FPR                          0.1000
FNR                          0.2500
PPV (precision)              0.2381
NPV                          0.9886
accuracy                     0.8940
```

A way to remember which is which:

- TPR, TNR, FPR, FNR are computed **within the true class** (a row of the matrix). They describe the test and do not depend on prevalence.
- PPV and NPV are computed **within the test result** (a column). They depend on prevalence.

Accuracy here is 0.894, which sounds good and hides that the PPV is 0.238. More on that in Warning 3.

## 2.2 Total probability: the denominator

The bottom of Bayes' formula is P(positive). How do you get it? A person is either sick or healthy, and those two cases cover everyone. So:

\[
P(+) = P(+ \mid \text{sick}) P(\text{sick}) + P(+ \mid \text{healthy}) P(\text{healthy})
\]

This is the **law of total probability**: split into cases that do not overlap and cover everything, then add up the contributions. Here: 0.75 x 0.04 + 0.10 x 0.96 = 0.03 + 0.096 = 0.126, which matches the 126 positives per 1,000.

```python
p_pos = 0.75 * 0.04 + 0.10 * 0.96
print("P(+) =", round(p_pos, 4), " -> positives per 1,000:", round(p_pos * 1000, 1))
print("P(sick | +) =", round(0.75 * 0.04 / p_pos, 4))
```

<!-- output -->
```text
P(+) = 0.126  -> positives per 1,000: 126.0
P(sick | +) = 0.2381
```

## 2.3 A third story: the security alert

A company watches user sessions for account takeover. Made-up numbers: 1 in 400 sessions is malicious (0.25%). The detector flags 70% of malicious sessions and wrongly flags 3% of normal sessions.

```python
prev_s, tpr_s, fpr_s = F(1, 400), F(7, 10), F(3, 100)
sessions = 400_000
mal = sessions * prev_s
normal = sessions - mal
tp_s = mal * tpr_s
fp_s = normal * fpr_s
print("malicious:", mal, " normal:", normal)
print("true alerts:", tp_s, " false alerts:", fp_s)
print("precision (PPV):", float(tp_s / (tp_s + fp_s)))
print("false alerts per true alert:", float(fp_s / tp_s))
```

<!-- output -->
```text
malicious: 1000  normal: 399000
true alerts: 700  false alerts: 11970
precision (PPV): 0.055248618784530384
false alerts per true alert: 17.1
```

Out of 400,000 sessions the detector raises about 12,700 alerts, and only 700 are real: a precision of 5.5%. Each real alert comes with about 17 false ones. With a 3% false alarm rate, a quiet-sounding 97% specificity, and a rare event, precision is low. That is arithmetic, not a model failure.

## 2.4 Sweep: the same test at different prevalences

Hold the test fixed (sensitivity 0.75, FPR 0.10 from Level 1) and change only how common the condition is. This is the most useful table to have in your head.

```python
def ppv(prev, sens, fpr):
    return prev * sens / (prev * sens + (1 - prev) * fpr)

def npv(prev, sens, fpr):
    tn = (1 - prev) * (1 - fpr)
    fn = prev * (1 - sens)
    return tn / (tn + fn)

prevs = [0.002, 0.005, 0.02, 0.04, 0.10, 0.20, 0.50]
sweep = pd.DataFrame(
    {
        "prevalence": prevs,
        "PPV": [ppv(p, 0.75, 0.10) for p in prevs],
        "NPV": [npv(p, 0.75, 0.10) for p in prevs],
        "TP per 10k": [10_000 * p * 0.75 for p in prevs],
        "FP per 10k": [10_000 * (1 - p) * 0.10 for p in prevs],
    }
)
sweep["FP per TP"] = sweep["FP per 10k"] / sweep["TP per 10k"]
print(sweep.round(4).to_string(index=False))
```

<!-- output -->
```text
 prevalence    PPV    NPV  TP per 10k  FP per 10k  FP per TP
      0.002 0.0148 0.9994        15.0       998.0    66.5333
      0.005 0.0363 0.9986        37.5       995.0    26.5333
      0.020 0.1327 0.9944       150.0       980.0     6.5333
      0.040 0.2381 0.9886       300.0       960.0     3.2000
      0.100 0.4545 0.9701       750.0       900.0     1.2000
      0.200 0.6522 0.9351      1500.0       800.0     0.5333
      0.500 0.8824 0.7826      3750.0       500.0     0.1333
```

Read it top to bottom:

- At 0.2% prevalence a positive is real only about 1.5% of the time, and there are around 66 false alarms per true catch. The test is practically useless as a standalone verdict.
- At 4% it is the 24% from Level 1.
- At 50% prevalence (half the people are sick) PPV is about 88%. The test never changed.
- The NPV goes the other way: for rare conditions a negative is nearly always right.

Where does PPV cross 50%? Set true catches equal to false alarms: prevalence x sensitivity = (1 - prevalence) x FPR. Solving gives prevalence = FPR / (sensitivity + FPR).

```python
cross = 0.10 / (0.75 + 0.10)
print("PPV = 50% at prevalence", round(cross, 4), "->", round(ppv(cross, 0.75, 0.10), 4))
```

<!-- output -->
```text
PPV = 50% at prevalence 0.1176 -> 0.5
```

So for this test, the positive result is more likely real than not only when more than about 11.8% of the screened people are sick.

## 2.5 Odds form and likelihood ratios

There is a form of Bayes that is easier to chain and easier to do in your head.

\[
\underbrace{\frac{P(\text{sick} \mid +)}{P(\text{healthy} \mid +)}}_{\text{posterior odds}} = \underbrace{\frac{P(\text{sick})}{P(\text{healthy})}}_{\text{prior odds}} \times \underbrace{\frac{P(+ \mid \text{sick})}{P(+ \mid \text{healthy})}}_{\text{likelihood ratio}}
\]

In words: **posterior odds = prior odds x likelihood ratio.** The likelihood ratio LR+ = TPR / FPR measures how much a positive result should move your belief. It is a property of the test only.

For the screening test: prior odds = 0.04 / 0.96 = 1 to 24. LR+ = 0.75 / 0.10 = 7.5.

```python
prior_p = F(4, 100)
prior_odds = prior_p / (1 - prior_p)
lr_pos = F(3, 4) / F(1, 10)
lr_neg = (1 - F(3, 4)) / F(9, 10)
post_odds = prior_odds * lr_pos
post_p = post_odds / (1 + post_odds)
print("prior odds", prior_odds, " LR+", lr_pos, " LR-", lr_neg)
print("posterior odds", post_odds, " posterior prob", post_p, "=", float(post_p))
assert post_p == F(30, 126)
```

<!-- output -->
```text
prior odds 1/24  LR+ 15/2  LR- 5/18
posterior odds 5/16  posterior prob 5/21 = 0.23809523809523808
```

Posterior odds of 5 to 16 are the same 30 sick to 96 healthy among the positives, since 30:96 reduces to 5:16. The final probability matches the table.

Helpful anchors: an LR+ of about 10 or more is a strong positive result, an LR+ near 1 is useless, and an LR- below about 0.1 is a strong negative. Here the test is moderate: 7.5 for a positive and 0.28 for a negative. The prior odds of 1 to 24 are the thing that dominates.

## 2.6 Two independent tests in a row

The posterior after one test becomes the prior for the next. In odds form: multiply by each test's LR. Suppose the same test is repeated and **the two results are independent given the truth** (an assumption we will question in Level 3).

```python
odds_after_one = post_odds
odds_two_pos = odds_after_one * lr_pos
odds_pos_neg = odds_after_one * lr_neg
to_p = lambda o: o / (1 + o)
print("after + :", float(to_p(odds_after_one)))
print("after + +:", to_p(odds_two_pos), "=", float(to_p(odds_two_pos)))
print("after + -:", to_p(odds_pos_neg), "=", float(to_p(odds_pos_neg)))
```

<!-- output -->
```text
after + : 0.23809523809523808
after + +: 75/107 = 0.7009345794392523
after + -: 25/313 = 0.07987220447284345
```

Two positives raise the probability from 24% to about 70%. A positive followed by a negative drops it to about 8%. Check the claim for two positives with a simulation that makes two independent test draws for each person:

```python
rng = np.random.default_rng(1)
n = 1_000_000
truth = rng.random(n) < 0.04
t1 = np.where(truth, rng.random(n) < 0.75, rng.random(n) < 0.10)
t2 = np.where(truth, rng.random(n) < 0.75, rng.random(n) < 0.10)
both_pos = t1 & t2
pos_neg = t1 & ~t2
print("P(sick | ++) simulated:", truth[both_pos].mean().round(4), " exact:", round(float(to_p(odds_two_pos)), 4))
print("P(sick | +-) simulated:", truth[pos_neg].mean().round(4), " exact:", round(float(to_p(odds_pos_neg)), 4))
```

<!-- output -->
```text
P(sick | ++) simulated: 0.7029  exact: 0.7009
P(sick | +-) simulated: 0.0798  exact: 0.0799
```

The simulation agrees with the odds arithmetic to within about 0.002 (0.7029 against 0.7009, and 0.0798 against 0.0799). The difference is sampling noise.

### Notes at this level

- TPR/FPR/TNR/FNR are properties of the test (they describe each true class). PPV/NPV are properties of the test **in a population**.
- When you need the answer fast: prior odds x LR, then convert odds to a probability with o / (1 + o).
- Always state the denominator you mean: "of all flagged", "of all sick", "of all people".
- For rare events, express precision as "false alarms per true alert". It communicates better than a percentage.

### Warnings at this level

**Warning 1: the base-rate fallacy, with the typical wrong answer worked out.** Question: prevalence 4%, sensitivity 75%, FPR 10%, someone tests positive, how likely are they sick? The common wrong answers are:

```python
answers = {
    "sensitivity (75%)": 0.75,
    "1 - FPR (90%)": 0.90,
    "sens x (1 - FPR) (67.5%)": 0.75 * 0.90,
    "right: sens*prev / P(+)": ppv(0.04, 0.75, 0.10),
}
for k, v in answers.items():
    print(f"{k:28s} {v:.3f}")
```

<!-- output -->
```text
sensitivity (75%)            0.750
1 - FPR (90%)                0.900
sens x (1 - FPR) (67.5%)     0.675
right: sens*prev / P(+)      0.238
```

All three wrong answers ignore the prevalence entirely. They only combine numbers from the test's own card. Fix: before answering, ask "how common is it?" and build the table.

**Warning 2: mixing up recall and precision.**

```python
recall = TP / (TP + FN)
precision = TP / (TP + FP)
print("recall (of the sick, how many flagged):", round(recall, 3))
print("precision (of the flagged, how many sick):", round(precision, 3))
```

<!-- output -->
```text
recall (of the sick, how many flagged): 0.75
precision (of the flagged, how many sick): 0.238
```

Recall is 0.75 and precision is 0.238. A model can have excellent recall and terrible precision at the same time, and the reverse. Say which one you are reporting, and its denominator. A memory aid: **recall = of the real ones, how many did I find; precision = of what I flagged, how many were real.**

**Warning 3: accuracy on rare events.**

```python
n_s = 100_000
bad = 250                                   # 0.25% malicious
flag_nobody_accuracy = (n_s - bad) / n_s
print("accuracy of a detector that never alerts:", flag_nobody_accuracy)
real_detector_acc = (700 + (400_000 - 1000 - 11_970)) / 400_000   # the Section 2.3 detector: TP 700, FP 11,970
print("accuracy of the Section 2.3 detector:", round(real_detector_acc, 4))
```

<!-- output -->
```text
accuracy of a detector that never alerts: 0.9975
accuracy of the Section 2.3 detector: 0.9693
```

A detector that never raises an alert is 99.75% accurate, and the real detector from 2.3 has a *lower* accuracy (96.9%) while being the useful one. On rare events accuracy mostly measures the size of the majority class. Use precision, recall and false alarms per true alert.

## Level 2 self-check

- Can you say, for each of TPR, FPR, PPV and NPV, whether it depends on prevalence?
- Can you use total probability to compute P(positive) from the inputs?
- Can you explain, using the sweep table, why one test is useful in one population and useless in another?
- Can you convert a prior probability to odds, multiply by an LR and convert back?
- Can you name three wrong answers to the screening question and why they are wrong?

---

# Level 3: Senior / Lead

Goal: know when the sequential-update shortcut is wrong, correct a model for prior shift, choose a decision threshold from costs, understand why low precision in fraud is normal, and say the result in one sentence to a non-technical audience.

## 3.1 The conditional-independence assumption (and when it fails)

In 2.6 we multiplied likelihood ratios. That is only valid if, given the truth, the two tests are independent. In real systems tests share causes of error: the same blood-sugar confounder fools two similar tests; two fraud rules look at the same device fingerprint; two spam filters were trained on the same corpus. Then the second positive adds less information than the multiplication claims.

Build a simple example where the dependence is explicit. Among healthy people, 10% have a benign condition Z that makes **both** tests likely to flag them (50% each, independently given Z). For healthy people without Z the false positive probability is lower, set so that the overall FPR of each test is still exactly 10%. Sick people respond to each test independently with sensitivity 0.75.

```python
pZ = F(1, 10)                 # share of healthy people with the benign condition
fp_Z = F(1, 2)                # FPR for healthy people with Z
fp_noZ = (F(1, 10) - pZ * fp_Z) / (1 - pZ)   # chosen so overall FPR is 0.10
prev = F(4, 100)
sens = F(3, 4)
print("FPR for healthy without Z:", fp_noZ, "=", float(fp_noZ))
print("overall FPR per test:", pZ * fp_Z + (1 - pZ) * fp_noZ)

# probability that a healthy person is flagged by BOTH tests
both_fp_true = pZ * fp_Z**2 + (1 - pZ) * fp_noZ**2
both_fp_naive = F(1, 10) ** 2
both_tp = sens**2

ppv_true = prev * both_tp / (prev * both_tp + (1 - prev) * both_fp_true)
ppv_naive = prev * both_tp / (prev * both_tp + (1 - prev) * both_fp_naive)
print("P(healthy flagged twice): true", float(both_fp_true), " naive (independent)", float(both_fp_naive))
print("P(sick | ++): naive", float(ppv_naive), " true", float(ppv_true))
```

<!-- output -->
```text
FPR for healthy without Z: 1/18 = 0.05555555555555555
overall FPR per test: 1/10
P(healthy flagged twice): true 0.027777777777777776  naive (independent) 0.01
P(sick | ++): naive 0.7009345794392523  true 0.4576271186440678
```

The naive multiplication says 70%; with the shared cause, the truth is about 46%. The two tests are both individually "10% FPR" and the same sensitivity, so the single-test numbers cannot reveal the problem. Confirm by simulation:

```python
rng = np.random.default_rng(3)
n = 2_000_000
truth = rng.random(n) < float(prev)
z = rng.random(n) < float(pZ)
p_fp = np.where(z, float(fp_Z), float(fp_noZ))
t1 = np.where(truth, rng.random(n) < float(sens), rng.random(n) < p_fp)
t2 = np.where(truth, rng.random(n) < float(sens), rng.random(n) < p_fp)
print("simulated P(sick | ++):", truth[t1 & t2].mean().round(4), " exact:", round(float(ppv_true), 4))
print("simulated FPR per test:", t1[~truth].mean().round(4))
```

<!-- output -->
```text
simulated P(sick | ++): 0.4564  exact: 0.4576
simulated FPR per test: 0.0998
```

How to handle it in practice: (1) say the assumption aloud; (2) measure it, for example by checking whether the second test's false positives are concentrated among the first test's false positives; (3) if tests are correlated, estimate P(both positive | healthy) **directly** from labeled data instead of multiplying single-test rates; (4) prefer a second test that uses a different mechanism.

## 3.2 Prior shift: a model trained on a rebalanced set

For rare events, teams often train on a rebalanced dataset (all malicious sessions plus a sample of normal ones, or class weights) so the model sees enough positives. The model then learns a prior of about 50% malicious, and its output probabilities refer to **that** world, not to production, where malicious sessions are 0.25%.

The fix is a Bayes update in odds form. Production odds = model odds x (production prior odds / training prior odds).

\[
\text{odds}_{\text{prod}} = \text{odds}_{\text{model}} \times \frac{\pi / (1 - \pi)}{\pi_{\text{train}} / (1 - \pi_{\text{train}})}
\]

Let us see it work. A toy "risk score" x is Normal(2, 1) for malicious sessions and Normal(0, 1) for normal ones. A model trained on a balanced set gives, by Bayes, the probability `p_bal = sigmoid(2x - 2)` (log likelihood ratio of two unit-variance normals 2 apart is 2x - 2).

```python
import math

pi = 0.0025                      # production prevalence
rng = np.random.default_rng(5)
n = 2_000_000
is_mal = rng.random(n) < pi
x = np.where(is_mal, rng.normal(2.0, 1.0, n), rng.normal(0.0, 1.0, n))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

p_bal = sigmoid(2 * x - 2)                         # what the model trained on 50/50 reports
odds_bal = p_bal / (1 - p_bal)
prior_ratio = (pi / (1 - pi)) / (0.5 / 0.5)        # production odds / training odds
odds_prod = odds_bal * prior_ratio
p_prod = odds_prod / (1 + odds_prod)

print("malicious sessions:", int(is_mal.sum()), "of", n)
print("mean reported prob, balanced-trained:", p_bal.mean().round(4))
print("mean corrected prob:", p_prod.mean().round(5), " actual malicious share:", is_mal.mean().round(5))
```

<!-- output -->
```text
malicious sessions: 5067 of 2000000
mean reported prob, balanced-trained: 0.2263
mean corrected prob: 0.0025  actual malicious share: 0.00253
```

The raw model claims that about a quarter of sessions are malicious; the corrected probabilities average to roughly the real 0.25%. Now check calibration: bin the sessions by the reported probability and compare predicted and actual rates in each bin.

```python
edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]
bins = pd.cut(p_bal, edges, include_lowest=True)
calib = pd.DataFrame({"bin": bins, "bal": p_bal, "corr": p_prod, "mal": is_mal})
table = calib.groupby("bin", observed=True).agg(
    n=("mal", "size"),
    mean_reported=("bal", "mean"),
    mean_corrected=("corr", "mean"),
    actual_rate=("mal", "mean"),
)
print(table.round(4).to_string())
```

<!-- output -->
```text
                    n  mean_reported  mean_corrected  actual_rate
bin                                                              
(-0.001, 0.1]  918977         0.0366          0.0001       0.0001
(0.1, 0.3]     513032         0.1833          0.0006       0.0006
(0.3, 0.5]     246764         0.3915          0.0016       0.0016
(0.5, 0.7]     163145         0.5945          0.0038       0.0040
(0.7, 0.9]     119850         0.7949          0.0107       0.0106
(0.9, 0.99]     36808         0.9402          0.0495       0.0519
(0.99, 1.0]      1424         0.9940          0.3306       0.3104
```

In every bin the reported probability from the balanced model is far above the actual rate: sessions the model scores between 0.5 and 0.7 (mean reported 0.59) are malicious only about 0.4% of the time. The corrected probability is close to the actual rate in every bin (the last bin has only 1,424 sessions, so its 0.33 against 0.31 is noisy). The ranking of sessions (and therefore AUC) did not change; only the **meaning** of the number changed.

Consequences to say out loud:

- Ranking metrics (ROC-AUC) are unchanged by the correction. Probability-dependent things are not: thresholds, expected-loss calculations, and anything shown to a human as a "probability".
- The correction assumes only the prior changed. If the **features** differ between the two worlds (for example, you sampled easy negatives), a prior correction is not enough.
- If you use class weights, the effect is similar to rebalancing. Check calibration on a held-out set that has the real prevalence.

## 3.3 Choosing a threshold from the costs

A probability is not a decision. The decision is "flag or do not flag", and the right cut-off depends on what each mistake costs. Let `c_fp` be the cost of a false alarm (an analyst spends minutes on a normal session) and `c_fn` the cost of a miss (an account takeover loss). Flag a session when its expected cost of staying silent exceeds the expected cost of flagging:

\[
p \cdot c_{fn} > (1 - p) \cdot c_{fp} \quad \Longleftrightarrow \quad p > \frac{c_{fp}}{c_{fp} + c_{fn}}
\]

with p the **calibrated** probability. Suppose a false alarm costs 6 units (minutes of analyst time) and a miss costs 300 units.

```python
c_fp, c_fn = 6.0, 300.0
t_star = c_fp / (c_fp + c_fn)
print("theory: flag when calibrated p >", round(t_star, 4))

def evaluate(score, thr):
    flag = score >= thr
    tp = int((flag & is_mal).sum())
    fp = int((flag & ~is_mal).sum())
    fn = int((~flag & is_mal).sum())
    cost = c_fp * fp + c_fn * fn
    return {"threshold": thr, "flagged": int(flag.sum()), "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn), "cost": cost}

rows = [evaluate(p_prod, t) for t in [0.5, 0.2, 0.05, t_star, 0.005, 0.001]]
res = pd.DataFrame(rows)
res["flagged per 100k"] = (res["flagged"] / n * 100_000).round(0)
print(res.round(4).to_string(index=False))
```

<!-- output -->
```text
theory: flag when calibrated p > 0.0196
 threshold  flagged  precision  recall      cost  flagged per 100k
    0.5000      175     0.5829  0.0201 1489938.0               9.0
    0.2000     1405     0.3117  0.0864 1394502.0              70.0
    0.0500    13010     0.1150  0.2952 1140384.0             650.0
    0.0196    44013     0.0559  0.4859 1030806.0            2201.0
    0.0050   181445     0.0207  0.7407 1460352.0            9072.0
    0.0010   591694     0.0080  0.9290 3629922.0           29585.0
```

Read it:

- Using the default cut-off 0.5 on the calibrated probability flags only about 9 sessions per 100,000, catches 2% of the attacks and costs about 1.49 million units, against about 1.03 million at the theoretical threshold. The reason is that a miss costs 50 times a false alarm. (The loosest threshold, 0.001, is the most expensive row because it floods the analysts.)
- At the theoretical threshold the cost is at or near the minimum of this grid. Lower thresholds flag many more sessions for small extra recall; higher ones miss more attacks than they save in analyst time.
- At the cost-optimal threshold, **precision is low** (5.6%) and recall is only 49% for this toy score. That is a consequence of the costs: when a miss is expensive, the best policy accepts many false alarms.

Check that the theory's threshold is near the empirical optimum using a finer grid:

```python
grid = np.concatenate([np.linspace(0.002, 0.05, 25), np.linspace(0.06, 0.6, 10)])
costs = [(float(t), evaluate(p_prod, t)["cost"]) for t in grid]
best_t, best_cost = min(costs, key=lambda tc: tc[1])
print("empirical best threshold on the grid:", round(best_t, 4), " theory:", round(t_star, 4))
print("cost at best:", best_cost, " cost at theory:", evaluate(p_prod, t_star)["cost"])
```

<!-- output -->
```text
empirical best threshold on the grid: 0.02  theory: 0.0196
cost at best: 1028766.0  cost at theory: 1030806.0
```

The cost curve is flat near its minimum, so the grid's best threshold and the theoretical one give almost the same cost. Do not over-tune the threshold on a single simulation or a single labeled set.

## 3.4 Why fraud precision is naturally low, and how the review queue absorbs it

Put the pieces together. Rare event (low prior odds), a model with a decent likelihood ratio, and a cost ratio that favors flagging. The posterior odds of a flagged item are modest, so most flagged items are false alarms. In fraud, abuse and security that is the expected shape, not a defect.

What you do about it is **operational**, not statistical:

- A **review queue** takes the flagged items. Capacity sets the practical threshold: if analysts can review 800 cases a day, flag the top 800 by score, not "everything above 0.02".
- **Tiered actions:** high scores block automatically, middle scores go to review, low scores go through but add friction (step-up verification).
- **Report workload, not just percentages:** "about 22,000 alerts per million sessions, roughly 1 in 18 real".

A rough workload for the scenario above:

```python
opt = evaluate(p_prod, t_star)
daily_sessions = 1_000_000
alerts = opt["flagged"] / n * daily_sessions
real = alerts * opt["precision"]
print(f"per {daily_sessions:,} sessions at threshold {t_star:.4f}:")
print(f"  alerts: {alerts:,.0f}   real: {real:,.0f}   false alarms per real alert: {(alerts - real) / real:.1f}   recall: {opt['recall']:.2f}")
```

<!-- output -->
```text
per 1,000,000 sessions at threshold 0.0196:
  alerts: 22,006   real: 1,231   false alarms per real alert: 16.9   recall: 0.49
```

## 3.5 The one-sentence explanation

For the original screening question, the sentence is:

> "Most positives are false alarms, because the condition is rare: among 1,000 people only 40 are sick and the test finds 30 of them, but it also wrongly flags 96 of the 960 healthy people, so only 30 of the 126 positives, about one in four, are real."

The one-liner of the principle: **"A positive result is the test's evidence multiplied by how common the thing was to begin with."** For a Product Owner:

- Instead of: "precision is 5.5%." Say: "For every real attack the system flags, analysts see about 17 normal sessions. That is expected, since real attacks are rare, and we have sized the review team for it."
- Instead of: "the model's probability is miscalibrated due to prior shift." Say: "The score was trained on a half-and-half dataset, so it overstates the risk by a large factor. We have rescaled it to real traffic, so '2%' now means about 2 in 100."

## 3.6 "What would change your number?"

A common follow-up. The answer is a short list of inputs, and which way each pushes. Compute the sensitivity of the PPV to each, using the Level 2 screening test as a base:

```python
base = dict(prev=0.04, sens=0.75, fpr=0.10)
def show(label, **ch):
    p = {**base, **ch}
    print(f"{label:38s} PPV = {ppv(p['prev'], p['sens'], p['fpr']):.3f}")

show("base case")
show("prevalence doubles (0.08)", prev=0.08)
show("prevalence halves (0.02)", prev=0.02)
show("sensitivity 0.90 instead of 0.75", sens=0.90)
show("FPR 0.05 instead of 0.10", fpr=0.05)
show("FPR 0.02 instead of 0.10", fpr=0.02)
```

<!-- output -->
```text
base case                              PPV = 0.238
prevalence doubles (0.08)              PPV = 0.395
prevalence halves (0.02)               PPV = 0.133
sensitivity 0.90 instead of 0.75       PPV = 0.273
FPR 0.05 instead of 0.10               PPV = 0.385
FPR 0.02 instead of 0.10               PPV = 0.610
```

The story it tells: PPV reacts strongly to prevalence and to the FPR (cutting the FPR from 0.10 to 0.02 takes PPV from 0.24 to 0.61), and only mildly to sensitivity (0.75 to 0.90 moves it from 0.24 to 0.27). So when you want to improve precision at a fixed prevalence, the lever is lowering false positives, not catching more.

Your answer in an interview: "Four things would change it: the true prevalence in the population we actually score (it may differ from where the test was validated), the test's error rates in that population, whether results from different tests are independent, and how the people being tested were selected. For example, if only high-risk people get tested, the prevalence among them is higher and the same positive result means more."

### Warnings at this level

**Warning 1: multiplying likelihood ratios for correlated tests.** Shown in 3.1: the naive answer was 70%, the true one 46%. Fix: state the assumption, estimate the joint false-positive rate directly.

**Warning 2: reporting precision on a rebalanced evaluation set.**

```python
# Evaluate on a balanced test set (all malicious + an equal number of normal sessions), then on real traffic.
rng = np.random.default_rng(11)
m = 20_000
mal_x = rng.normal(2.0, 1.0, m)
normal_x = rng.normal(0.0, 1.0, m)
thr_x = 1.5
bal_prec = (mal_x >= thr_x).sum() / ((mal_x >= thr_x).sum() + (normal_x >= thr_x).sum())

real_flag = x >= thr_x
real_prec = (real_flag & is_mal).sum() / real_flag.sum()
print("precision on balanced eval set:", round(bal_prec, 3))
print("precision on real traffic     :", round(real_prec, 3))
```

<!-- output -->
```text
precision on balanced eval set: 0.914
precision on real traffic     : 0.026
```

The same detector looks about 35 times more precise on the balanced set than on production traffic. The rebalanced evaluation changed the base rate. Fix: report recall and FPR from the balanced set (they do not depend on prevalence) and **recompute PPV for the real prevalence** with the formula.

**Warning 3: the default 0.5 threshold.** Shown in 3.3: with calibrated probabilities and a 50x cost ratio, 0.5 misses most attacks. Fix: derive the threshold from the costs or the review capacity.

**Warning 4: using a test's validation numbers in a different population.** A sensitivity and FPR measured in a hospital clinic do not carry to the general population when the people differ (age, symptoms). The error rates themselves can change, and the prevalence certainly does. Fix: re-measure on a sample from the target population, or at least say that the numbers are conditional on the population they were measured in.

## Level 3 self-check

- Can you say what conditional independence means here and give a realistic way it fails?
- Can you write the prior-shift correction in odds form and say what it leaves unchanged (the ranking)?
- Can you derive the threshold p > c_fp / (c_fp + c_fn) in two lines?
- Can you explain why a low-precision operating point is rational for fraud, and how the review queue is sized?
- Can you answer "what would change your number?" with four items and their direction?

---

# Say it out loud (60-90 seconds)

"The test result and the truth are different things, so I first ask how common the condition is. Then I imagine a thousand cases. Say 40 are sick; the test catches 75% of them, which is 30. Of the 960 healthy ones it flags 10%, which is 96. So there are 126 positives and only 30 are real, about 24%. The same test gives 88% in a population where half are sick, and about 1.5% when it is 1 in 500. If I want to chain evidence, I use odds: posterior odds are prior odds times the likelihood ratio, here 7.5 for a positive. A second independent positive multiplies by 7.5 again, but only if the two tests do not share a cause of error, so I would check that. In production, if the model was trained on a rebalanced set I rescale its odds by the ratio of production to training prior odds, and I pick the threshold from the costs of a false alarm and a miss. In fraud, low precision is expected because the base rate is tiny; the review queue absorbs it. And the one-sentence version: most positives are false alarms when the thing is rare, because the many healthy cases produce more false alerts than the few sick cases produce true ones."

---

# Practice ladder

## Easy 1: build the table and the PPV

Prevalence 3%, sensitivity 80%, specificity 95%, population 10,000. Build the confusion matrix and the PPV. Check against a simulation.

<details>
<summary>Solution</summary>

```python
from fractions import Fraction as F
import numpy as np

prev1, sens1, spec1 = F(3, 100), F(4, 5), F(19, 20)
n1 = 10_000
sick1 = n1 * prev1
healthy1 = n1 - sick1
tp1 = sick1 * sens1
fn1 = sick1 - tp1
fp1 = healthy1 * (1 - spec1)
tn1 = healthy1 - fp1
print(int(sick1), int(tp1), int(fn1), int(healthy1), int(fp1), int(tn1))
ppv1 = tp1 / (tp1 + fp1)
print("PPV", ppv1, float(ppv1))
assert (tp1, fn1, fp1, tn1) == (240, 60, 485, 9215)
assert ppv1 == F(240, 725)

rng1 = np.random.default_rng(0)
s1 = rng1.random(1_000_000) < 0.03
u1 = rng1.random(1_000_000)
pos1 = np.where(s1, u1 < 0.80, u1 >= 0.95)
print("simulated PPV", s1[pos1].mean().round(3))
assert abs(s1[pos1].mean() - float(ppv1)) < 0.01
```

<!-- output -->
```text
300 240 60 9700 485 9215
PPV 48/145 0.3310344827586207
simulated PPV 0.33
```

</details>

## Easy 2: NPV, recall and precision for the same test

Using the same numbers as Easy 1 (240, 60, 485, 9215), compute NPV, recall, precision and accuracy. Say in one line which of them is misleading and why.

<details>
<summary>Solution</summary>

```python
tp2, fn2, fp2, tn2 = 240, 60, 485, 9215
recall2 = tp2 / (tp2 + fn2)
precision2 = tp2 / (tp2 + fp2)
npv2 = tn2 / (tn2 + fn2)
acc2 = (tp2 + tn2) / (tp2 + fn2 + fp2 + tn2)
print(f"recall {recall2:.3f} precision {precision2:.3f} NPV {npv2:.4f} accuracy {acc2:.4f}")
assert round(recall2, 3) == 0.8
assert round(precision2, 3) == 0.331
assert round(acc2, 4) == 0.9455
# accuracy (94.6%) is misleading: a test that flags nobody would have accuracy 97%.
assert (tp2 + fn2 + fp2 + tn2 - (tp2 + fn2)) / (tp2 + fn2 + fp2 + tn2) == 0.97
```

<!-- output -->
```text
recall 0.800 precision 0.331 NPV 0.9935 accuracy 0.9455
```

</details>

## Medium 1: the PPV sweep and the 50% crossing

For sensitivity 0.80 and FPR 0.05, tabulate PPV for prevalences 0.5%, 2%, 5%, 20%. Find the prevalence at which PPV is exactly 50% and verify it.

<details>
<summary>Solution</summary>

```python
import pandas as pd

def ppv_m1(prev, sens, fpr):
    return prev * sens / (prev * sens + (1 - prev) * fpr)

prevs_m1 = [0.005, 0.02, 0.05, 0.20]
tab = pd.DataFrame({"prevalence": prevs_m1, "PPV": [ppv_m1(p, 0.80, 0.05) for p in prevs_m1]})
print(tab.round(4).to_string(index=False))

cross_m1 = 0.05 / (0.80 + 0.05)
print("PPV = 0.5 at prevalence", round(cross_m1, 4))
assert abs(ppv_m1(cross_m1, 0.80, 0.05) - 0.5) < 1e-12
assert tab["PPV"].is_monotonic_increasing
```

<!-- output -->
```text
 prevalence    PPV
      0.005 0.0744
      0.020 0.2462
      0.050 0.4571
      0.200 0.8000
PPV = 0.5 at prevalence 0.0588
```

</details>

## Medium 2: odds form and a sequence of tests

A rare event has prior probability 1 in 50. A test has TPR 0.60 and FPR 0.06. Compute LR+ and LR-, the posterior after one positive, after two positives, and after a positive then a negative. Verify one of them by exact table counting.

<details>
<summary>Solution</summary>

```python
from fractions import Fraction as F

prior = F(1, 50)
tpr, fpr = F(3, 5), F(6, 100)
lr_p = tpr / fpr
lr_n = (1 - tpr) / (1 - fpr)
o0 = prior / (1 - prior)
to_prob = lambda o: o / (1 + o)
p1 = to_prob(o0 * lr_p)
p2 = to_prob(o0 * lr_p * lr_p)
p_pn = to_prob(o0 * lr_p * lr_n)
print("LR+", lr_p, "LR-", lr_n)
print("after +:", float(p1), " after ++:", float(p2), " after +-:", float(p_pn))

# exact check of the one-positive case by counting 10,000 people
sick = 10_000 * prior
tp = sick * tpr
fp = (10_000 - sick) * fpr
assert p1 == tp / (tp + fp)
assert lr_p == 10
```

<!-- output -->
```text
LR+ 10 LR- 20/47
after +: 0.1694915254237288  after ++: 0.6711409395973155  after +-: 0.07990411506192568
```

</details>

## Senior 1: two correlated tests

Two tests each have sensitivity 0.8 and FPR 0.05. Among healthy people, 20% are "confusable": both tests flag them with probability 0.2 each, independently given the confusable status. The other healthy people are flagged with whatever probability makes the overall FPR 0.05. Prevalence is 2%. Compute P(sick | both positive) exactly, compare with the naive independent calculation, and verify with a simulation.

<details>
<summary>Solution</summary>

```python
from fractions import Fraction as F
import numpy as np

pc = F(1, 5)
f_conf = F(1, 5)
f_other = (F(1, 20) - pc * f_conf) / (1 - pc)
print("FPR for non-confusable healthy:", f_other, float(f_other))
assert pc * f_conf + (1 - pc) * f_other == F(1, 20)

prev_s1 = F(2, 100)
sens_s1 = F(4, 5)
joint_fp = pc * f_conf**2 + (1 - pc) * f_other**2
naive_fp = F(1, 20) ** 2
tp_both = sens_s1**2
ppv_true = prev_s1 * tp_both / (prev_s1 * tp_both + (1 - prev_s1) * joint_fp)
ppv_naive = prev_s1 * tp_both / (prev_s1 * tp_both + (1 - prev_s1) * naive_fp)
print("naive", float(ppv_naive), "true", float(ppv_true))
assert ppv_true < ppv_naive

rng = np.random.default_rng(2)
n = 3_000_000
truth = rng.random(n) < 0.02
conf = rng.random(n) < 0.2
p_fp = np.where(conf, 0.2, float(f_other))
a = np.where(truth, rng.random(n) < 0.8, rng.random(n) < p_fp)
b = np.where(truth, rng.random(n) < 0.8, rng.random(n) < p_fp)
sim = truth[a & b].mean()
print("simulated", sim.round(4))
assert abs(sim - float(ppv_true)) < 0.01
```

<!-- output -->
```text
FPR for non-confusable healthy: 1/80 0.0125
naive 0.839344262295082 true 0.6164960866947622
simulated 0.6178
```

</details>

## Senior 2: prior shift and a cost threshold

A classifier trained on a 25% positive set reports p = 0.60 for some item. In production the positive rate is 1%. (a) What is the corrected probability? (b) If a false alarm costs 2 and a miss costs 150, should this item be flagged? (c) Verify (a) by simulation with a one-dimensional model.

<details>
<summary>Solution</summary>

```python
from fractions import Fraction as F
import numpy as np

p_model = F(3, 5)
pi_train, pi_prod = F(1, 4), F(1, 100)
odds_model = p_model / (1 - p_model)
ratio = (pi_prod / (1 - pi_prod)) / (pi_train / (1 - pi_train))
odds_prod = odds_model * ratio
p_prod = odds_prod / (1 + odds_prod)
print("corrected probability:", p_prod, float(p_prod))

c_fp, c_fn = 2, 150
thr = F(c_fp, c_fp + c_fn)
print("threshold", thr, float(thr), "-> flag:", p_prod > thr)
assert p_prod > thr

# (c) simulate: x ~ N(1,1) for positives, N(0,1) for negatives, trained prior 25%.
# model reports sigmoid(x - 0.5 + log(odds_train)); production prior 1%.
rng = np.random.default_rng(4)
n = 4_000_000
y = rng.random(n) < 0.01
x = np.where(y, rng.normal(1, 1, n), rng.normal(0, 1, n))
logit_model = (x - 0.5) + np.log(1 / 3)          # LR of N(1,1) vs N(0,1) is x - 0.5; training prior odds 1:3
p_hat = 1 / (1 + np.exp(-logit_model))
near = (p_hat > 0.58) & (p_hat < 0.62)
print("items with model p near 0.60:", int(near.sum()), " actual positive rate:", y[near].mean().round(4), " formula:", round(float(p_prod), 4))
assert abs(y[near].mean() - float(p_prod)) < 0.01
```

<!-- output -->
```text
corrected probability: 1/23 0.043478260869565216
threshold 1/76 0.013157894736842105 -> flag: True
items with model p near 0.60: 37204  actual positive rate: 0.0422  formula: 0.0435
```

</details>

## Explain it to an interviewer

Out loud, in under a minute: "Your fraud model flags a transaction with 95% recall and 2% false positive rate. A colleague says 'so 98% of flagged transactions are fraud'. What is wrong, and how would you give the right number to the business?" Use the words base rate, natural frequencies, and false alarms per real case.

---

# Cheat sheet

- Q1 (P(positive | sick)) is a property of the test. Q2 (P(sick | positive)) needs the base rate.
- Build a table of 1,000 (or 10,000, or 100,000) people: sick = prev x N, TP = sick x TPR, FP = healthy x FPR. PPV = TP / (TP + FP).
- TPR/TNR/FPR/FNR are row-based (within the truth). PPV/NPV are column-based (within the result).
- Total probability: P(+) = P(+|sick) P(sick) + P(+|healthy) P(healthy).
- Odds form: posterior odds = prior odds x LR. LR+ = TPR / FPR. LR- = FNR / TNR. Odds to probability: o / (1 + o).
- PPV = 50% when prevalence = FPR / (TPR + FPR).
- Sequential tests: multiply LRs only if the tests are conditionally independent given the truth. Otherwise measure the joint false-positive rate.
- Prior shift: odds_prod = odds_model x (prod prior odds / train prior odds). AUC is unchanged; probabilities and thresholds are not.
- Threshold: flag when calibrated p > c_fp / (c_fp + c_fn). Or size by review capacity.
- Rare events: low precision is expected. Report false alarms per real case and workload.
- Never report accuracy on rare events. Never evaluate precision on a rebalanced set without recomputing for the real base rate.
- One sentence: most positives are false alarms when the thing is rare, since a large healthy group produces more false alerts than the small sick group produces true ones.
