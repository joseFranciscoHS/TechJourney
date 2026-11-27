# Lesson: machine-learning fundamentals - bias/variance, regularization, metrics for rare events, leakage and honest evaluation

This lesson is self-contained. You do not need any other file to follow it. Everything is implemented in plain NumPy (and a little pandas), so every number you see was produced by code in this lesson, using fixed random seeds. There is no scikit-learn here on purpose: writing the pieces by hand is the best way to understand them and it is what an interviewer wants when they ask "what does that actually do?".

**Who it is for:** you, preparing for the statistics / ML round of a data-science interview. It starts from "what is overfitting" and ends with the answers a senior person gives about thresholds, calibration, leakage, tuning and monitoring.

**Example world:** first a **loan-default** model (will this borrower fail to repay?), then a **rare-event alert** model (is this card payment fraud?, about 1 in 100 or fewer are).

## Why this gets asked

Machine-learning theory questions are rarely about formulas. They test whether you can reason about **why a model number can be wrong**: an accuracy that looks great on a rare event, a test score that is secretly contaminated, a regularization strength chosen on the wrong data, a feature that is only known after the label. A strong answer:

1. States the failure in plain words ("high variance: it memorized the training set").
2. Names the diagnostic ("train error is tiny, validation error is large, and the gap shrinks with more data").
3. Gives the fix and its cost ("more data, simpler model, regularization; we trade some bias").
4. Says how to verify it ("a time-based split, and a baseline that shows what chance looks like").

## Glossary (read once, refer back)

- **Model:** a function that turns features into a prediction (a probability of default, a price).
- **Training set / validation set / test set:** data used to fit the model / to choose settings (hyperparameters) / to give one final honest score. The test set is touched once.
- **Overfitting:** the model fits noise in the training data. Training error is small, new-data error is large.
- **Underfitting:** the model is too simple to capture the pattern. Both training and new-data errors are large.
- **Bias:** error from wrong assumptions (a straight line cannot follow a curve). High bias = underfit.
- **Variance:** how much the fitted model changes when the training sample changes. High variance = overfit.
- **Irreducible noise:** randomness in the outcome that no model can explain.
- **Regularization:** a penalty that discourages large weights so the model stays simple.
- **L2 (ridge):** penalty on the sum of squared weights. Shrinks weights smoothly toward zero.
- **L1 (lasso):** penalty on the sum of absolute weights. Pushes some weights to exactly zero (sparsity).
- **Hyperparameter:** a setting you choose rather than learn (penalty strength, tree depth).
- **Confusion matrix:** counts of true positives (TP), false positives (FP), false negatives (FN), true negatives (TN).
- **Precision:** of the cases we flagged, the fraction that were truly positive: TP / (TP + FP).
- **Recall (sensitivity, TPR):** of the truly positive cases, the fraction we caught: TP / (TP + FN).
- **F1 / F-beta:** a single number combining precision and recall. F-beta weights recall `beta` times as much as precision.
- **ROC-AUC:** probability that a random positive gets a higher score than a random negative. Chance = 0.5.
- **PR-AUC / average precision (AP):** area under the precision-recall curve. Chance level equals the **prevalence** (the fraction of positives).
- **Prevalence / base rate:** the fraction of cases that are positive.
- **Threshold:** the score above which we flag a case. A ranking metric (AUC) does not depend on it; precision and recall do.
- **Calibration:** whether a predicted 0.2 really means 20 percent of such cases are positive.
- **Leakage:** using information in training that will not be available when the model is used in real life.
- **Cross-validation (CV):** splitting data into k parts, training on k-1 and scoring on the held-out one, k times.
- **Stratified:** splitting so each part has the same class proportions.
- **Bagging / boosting:** two ways to combine many simple models: average independent ones / add them one at a time to fix remaining errors.

---

# Level 1: Foundations

Goal: understand train vs test error, overfitting and underfitting, bias and variance with real numbers, and the confusion matrix.

## 1.1 Train error versus test error

A model is fitted to training data, but we care about **new** data. The gap between the two errors is the story. We make toy data where the truth is a smooth curve, `sin(2*pi*x)`, plus noise, and fit polynomials of increasing degree. A degree-1 polynomial is a straight line (too simple), degree 3 is gently curved, degree 9 can wiggle through almost any 20 points.

```python
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial

def truth(x):
    return np.sin(2 * np.pi * x)

def make_xy(rng, n, noise=0.3, fixed_x=False):
    x = np.linspace(0, 1, n) if fixed_x else rng.uniform(0, 1, n)
    return x, truth(x) + rng.normal(0, noise, n)

rng = np.random.default_rng(0)
x_tr, y_tr = make_xy(rng, 20)
x_te, y_te = make_xy(rng, 2000)

def mse(a, b):
    return float(np.mean((a - b) ** 2))

rows = []
for degree in [1, 3, 9]:
    p = Polynomial.fit(x_tr, y_tr, degree)
    rows.append({"degree": degree, "train_mse": mse(p(x_tr), y_tr), "test_mse": mse(p(x_te), y_te)})
print(pd.DataFrame(rows).round(3))
print("noise variance (the best any model can do):", round(0.3 ** 2, 3))
```

<!-- output -->
```text
   degree  train_mse  test_mse
0       1      0.332     0.317
1       3      0.036     0.130
2       9      0.020     0.144
noise variance (the best any model can do): 0.09
```

Read it. The noise standard deviation is 0.3, so the best possible test MSE is about 0.09 (the noise variance). The line (degree 1) has a high error on both sets: it **underfits**. Degree 9 has the lowest training error (0.020) but a higher test error (0.144) than degree 3 (0.130): it **overfits**, it has started to chase the noise in 20 points. The gap between train and test is the signal: 0.020 versus 0.144 for degree 9, against 0.036 versus 0.130 for degree 3. Degree 3 is the sensible middle. (With a different random draw of 20 points the degree-9 fit can be far worse; the next section measures that properly.)

Rules of thumb:

- Train error low, test error high: overfitting (variance).
- Both high: underfitting (bias).
- Train error will almost always be lower than test error. A model is judged on test error.

## 1.2 Bias and variance, with numbers

The previous run used one random training set. Bias and variance are about what happens **across many** training sets. Draw 300 different training sets of 20 points (same 20 x positions, fresh noise each time, so we isolate the effect of noise), fit each degree, and look at predictions on a fixed grid:

- **Bias squared:** how far the *average* prediction (across training sets) is from the truth.
- **Variance:** how much predictions *scatter* around their own average.

```python
grid = np.linspace(0.02, 0.98, 50)
f_grid = truth(grid)
preds = {1: [], 3: [], 9: []}
rng = np.random.default_rng(1)
for _ in range(300):
    x, y = make_xy(rng, 20, fixed_x=True)    # same 20 x positions, fresh noise each time
    for d in preds:
        preds[d].append(Polynomial.fit(x, y, d)(grid))

rows = []
for d, plist in preds.items():
    P = np.array(plist)
    bias2 = float(np.mean((P.mean(axis=0) - f_grid) ** 2))
    var = float(np.mean(P.var(axis=0)))
    rows.append({"degree": d, "bias^2": bias2, "variance": var, "bias^2+var+noise": bias2 + var + 0.09})
print(pd.DataFrame(rows).round(3))
```

<!-- output -->
```text
   degree  bias^2  variance  bias^2+var+noise
0       1   0.194     0.008             0.293
1       3   0.005     0.015             0.109
2       9   0.000     0.041             0.131
```

Read it. The straight line has large bias squared (0.194) and small variance (0.008): it is always wrong in the same way. Degree 9 has essentially zero bias but a variance (0.041) about five times larger than the line's, and nearly three times degree 3's (0.015): on average it is right, but any single fit wobbles. Degree 3 balances both and has the smallest total (0.109). The last column is the expected test error (it matches the measured test MSEs above to within a couple of hundredths): **error = bias^2 + variance + irreducible noise**. That decomposition is the whole idea.

In plain words: *bias is being consistently wrong; variance is being inconsistently right.* More flexible models trade bias for variance. More data reduces variance; it does not fix bias.

## 1.3 The confusion matrix

For a yes/no model with a threshold, every case falls into one of four boxes. Ten loan decisions, where 1 means "defaulted":

```python
y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 1])
y_pred = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])

tp = int(((y_true == 1) & (y_pred == 1)).sum())
fp = int(((y_true == 0) & (y_pred == 1)).sum())
fn = int(((y_true == 1) & (y_pred == 0)).sum())
tn = int(((y_true == 0) & (y_pred == 0)).sum())
print("TP", tp, "FP", fp, "FN", fn, "TN", tn)
print("accuracy", (tp + tn) / len(y_true))
print("precision", tp / (tp + fp))
print("recall", tp / (tp + fn))
```

<!-- output -->
```text
TP 2 FP 1 FN 2 TN 5
accuracy 0.7
precision 0.6666666666666666
recall 0.5
```

Hand check. There are 4 real defaulters. We caught 2 of them (TP = 2) and missed 2 (FN = 2). We flagged 3 people in total, so 1 was a false alarm (FP = 1). The other 5 non-defaulters were correctly cleared (TN = 5). Precision = 2/3 (when we say "default", we are right two thirds of the time). Recall = 2/4 (we caught half of the defaulters). Accuracy = 7/10 (7 correct decisions).

Which error is worse depends on money. Rejecting a good borrower (FP) loses a margin; approving a defaulter (FN) loses principal. That is why one accuracy number is not enough.

## Level 1 self-check

- Can you say what high training error and high test error together mean? And low train, high test?
- Can you explain bias and variance without equations, and name which one more data reduces?
- Can you compute precision, recall and accuracy from four counts?
- Can you explain why the test set must not be used to pick the model?

---

# Level 2: Working practitioner

Goal: regularization (L1 vs L2), metrics for rare events, threshold versus ranking, the three kinds of leakage, plus the ML theory breadth that comes up in interviews: cross-validation, linear versus tree models, bagging versus boosting, categorical encoding and missing values.

## 2.1 Tools we need (all NumPy)

We will fit a logistic regression ourselves. It models `P(default) = sigmoid(w . x + b)` and minimises the average log loss. For L2 we add `l2/2 * sum(w^2)`. For L1 we add `l1 * sum(|w|)` and use a **proximal** step: after each gradient step, shrink each weight toward zero by a fixed amount and set it to exactly zero if it would cross zero (a "soft threshold"). The intercept is never penalised.

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def fit_logreg(X, y, l1=0.0, l2=0.0, iters=3000, sample_weight=None):
    n, p = X.shape
    sw = np.ones(n) if sample_weight is None else sample_weight
    sw = sw / sw.mean()
    lam = np.linalg.eigvalsh((X * sw[:, None]).T @ X / n).max()
    lr = 1.0 / (0.25 * lam + l2 + 1e-9)
    w, b = np.zeros(p), 0.0
    for _ in range(iters):
        r = (sigmoid(X @ w + b) - y) * sw
        w = w - lr * (X.T @ r / n + l2 * w)
        w = np.sign(w) * np.maximum(np.abs(w) - lr * l1, 0.0)
        b = b - lr * r.mean()
    return w, b

def roc_auc(y, s):
    ranks = pd.Series(s).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def average_precision(y, s):
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    precision_at_k = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float(precision_at_k[ys == 1].mean())

def prf(y, pred, beta=1.0):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0
    return p, r, f

# quick correctness checks on tiny inputs
assert abs(roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) - 0.75) < 1e-12
assert abs(average_precision(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])) - (1 + 2 / 3) / 2) < 1e-12
print("helpers ok")
```

<!-- output -->
```text
helpers ok
```

Check by hand. In the AUC test, the positives are 0.35 and 0.8; the negatives 0.1 and 0.4. Of the 4 positive-negative pairs, three have the positive higher (0.35 > 0.1, 0.8 > 0.1, 0.8 > 0.4) and one does not (0.35 < 0.4): AUC = 3/4. For average precision the positives are ranked 1st and 3rd: precision at those ranks is 1/1 and 2/3, average 5/6.

## 2.2 A loan dataset

We simulate 3000 borrowers with 10 standardized features. Only the first three matter (think income stress, debt ratio, late payments); the other seven are pure noise, the sort of columns that get added to a table "just in case".

```python
rng = np.random.default_rng(0)
n = 3000
X = rng.normal(size=(n, 10))
names = ["income_stress", "debt_ratio", "late_pay"] + [f"noise{i}" for i in range(1, 8)]
logit = -2.2 + 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.6 * X[:, 2]
y = (rng.random(n) < sigmoid(logit)).astype(int)
print("default rate:", round(y.mean(), 3))

train, test = np.arange(n) < 2000, np.arange(n) >= 2000
mu, sd = X[train].mean(axis=0), X[train].std(axis=0)
Z = (X - mu) / sd          # scaler fitted on TRAIN rows only

rows = []
for label, l1, l2 in [("no penalty", 0, 0), ("L2 = 0.1", 0, 0.1), ("L2 = 0.5", 0, 0.5), ("L1 = 0.02", 0.02, 0), ("L1 = 0.05", 0.05, 0), ("L1 = 0.10", 0.10, 0)]:
    w, b = fit_logreg(Z[train], y[train], l1=l1, l2=l2)
    rows.append(
        {"model": label, "w_first3": np.round(w[:3], 2).tolist(), "max|w_noise|": round(float(np.abs(w[3:]).max()), 3),
         "exact_zeros": int((w == 0).sum()), "test_auc": round(roc_auc(y[test], Z[test] @ w + b), 3)}
    )
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
default rate: 0.176
     model            w_first3  max|w_noise|  exact_zeros  test_auc
no penalty [1.18, -0.98, 0.67]         0.066            0     0.825
  L2 = 0.1 [0.54, -0.45, 0.29]         0.042            0     0.825
  L2 = 0.5   [0.2, -0.16, 0.1]         0.019            0     0.826
 L1 = 0.02 [0.87, -0.69, 0.41]         0.000            7     0.828
 L1 = 0.05  [0.56, -0.4, 0.14]         0.000            7     0.822
 L1 = 0.10   [0.2, -0.04, 0.0]         0.000            8     0.760
```

## 2.3 L1 versus L2 in one picture

Read the table.

- **No penalty:** the three real weights are recovered, and the seven noise weights are small but non-zero.
- **L2 (ridge):** every weight is **shrunk** toward zero, the larger ones and the noise ones, but none becomes exactly zero. A stronger L2 shrinks the real weights too, with little change in test AUC (the ranking is mostly preserved).
- **L1 (lasso):** the noise weights are set to **exactly zero**, so the model does its own feature selection ("sparsity"). If L1 is too strong (0.10) it also deletes real signal and test AUC falls.

Why does the shape of the penalty cause this? The L2 penalty `w^2` has a gradient that fades as `w` gets small, so as a weight approaches zero the push gets weaker and it never quite arrives. The L1 penalty `|w|` has a constant push (the same size however small the weight is), so it can finish the job and land exactly on zero. Two other ways to say the same thing:

- **Bayesian view:** L2 is the same as assuming each weight has a Gaussian prior around zero (most weights small, none exactly zero). L1 is the same as a Laplace prior (a sharp peak at zero with heavier tails: many weights exactly zero, a few large).
- **Constraint view:** L2 restricts weights to a ball, L1 to a diamond with corners on the axes; the best solution tends to sit at a corner, where some weights are zero.

**Elastic net** mixes both: L1 for sparsity, L2 for stability when features are correlated (L1 alone tends to pick one of two correlated features at random).

**Strength (alpha or C).** The penalty strength is a hyperparameter. In scikit-learn terms, `alpha` (ridge/lasso) is the strength, and `C` in logistic regression is its **inverse**: small `C` = strong penalty. Choose it on validation data or by cross-validation, never on the test set.

## 2.4 Why you must scale features before a penalty

A penalty treats all weights alike. But a weight's size depends on the units of its feature: income in euros has a tiny weight, income in thousands of euros a large one. Penalising raw weights then punishes features for their *unit*, not for their *importance*. Ridge regression has a closed form, so we can see this without iterating.

```python
rng = np.random.default_rng(3)
m = 500
a = rng.normal(size=m)                       # feature a, scale 1
b = rng.normal(size=m)                       # feature b, scale 1 (the "true" unit)
yy = 1.0 * a + 1.0 * b + rng.normal(0, 1, m)

def ridge(Xm, yv, lam):
    Xc = Xm - Xm.mean(axis=0)
    yc = yv - yv.mean()
    return np.linalg.solve(Xc.T @ Xc + m * lam * np.eye(Xc.shape[1]), Xc.T @ yc)

lam = 2.0
w_same_units = ridge(np.c_[a, b], yy, lam)
b_big = b * 1000                              # the same information, measured 1000x finer
w_big = ridge(np.c_[a, b_big], yy, lam)
print("same units    : weights on (a, b)         ", np.round(w_same_units, 3))
print("b in tiny unit: weights on (a, b_big*1000)", np.round(w_big, 5), "-> effect of b per 1 original unit:", round(w_big[1] * 1000, 3))
w_scaled = ridge(np.c_[a / a.std(), b_big / b_big.std()], yy, lam)
print("after standardising both:", np.round(w_scaled, 3))
```

<!-- output -->
```text
same units    : weights on (a, b)          [0.33  0.309]
b in tiny unit: weights on (a, b_big*1000) [0.348   0.00091] -> effect of b per 1 original unit: 0.915
after standardising both: [0.329 0.308]
```

The true effect of both features is 1.0, and with features in the same units ridge shrinks `a` and `b` equally (to about 0.33 and 0.31). When `b` is expressed in a unit 1000 times smaller, the same real effect needs a 1000 times smaller weight (about 0.001), which the penalty hardly notices: `b`'s effect per original unit stays near 0.92 while `a` is still shrunk to about 0.35. The model's behaviour changed because of a unit change. Standardising (subtract mean, divide by standard deviation, **fitted on training data only**) removes the issue. Tree models do not need scaling; penalised linear models, k-NN, SVMs and neural networks do.

## 2.5 Metrics for a rare event

Now the rare-event alert model: 50,000 payments, about 0.6 percent fraud. We build a score where fraud tends to score higher but with heavy overlap, as in real life.

```python
rng = np.random.default_rng(7)
N = 50_000
is_fraud = (rng.random(N) < 0.006).astype(int)
score = np.where(is_fraud == 1, rng.normal(1.6, 1.0, N), rng.normal(0.0, 1.0, N))
print("fraud cases:", int(is_fraud.sum()), "of", N, "| prevalence:", round(is_fraud.mean(), 4))

# a useless model that always says 'not fraud'
never = np.zeros(N, dtype=int)
print("always-no accuracy:", round((never == is_fraud).mean(), 4), "| recall:", prf(is_fraud, never)[1])

print("ROC-AUC:", round(roc_auc(is_fraud, score), 3))
print("PR-AUC (average precision):", round(average_precision(is_fraud, score), 3))

# chance level of both metrics: random scores
rand_score = rng.random(N)
print("random scores, ROC-AUC:", round(roc_auc(is_fraud, rand_score), 3), "| PR-AUC:", round(average_precision(is_fraud, rand_score), 4))
```

<!-- output -->
```text
fraud cases: 295 of 50000 | prevalence: 0.0059
always-no accuracy: 0.9941 | recall: 0.0
ROC-AUC: 0.878
PR-AUC (average precision): 0.089
random scores, ROC-AUC: 0.471 | PR-AUC: 0.0056
```

Read it. A model that never flags anything has accuracy of about 99.4 percent and recall 0: it is perfect by the wrong metric. Our real score has a ROC-AUC that looks good, but the PR-AUC is far lower. Both metrics for **random** scores give the chance baseline: ROC-AUC near 0.5, but PR-AUC near the prevalence (about 0.006), not 0.5.

Why is the PR-AUC baseline equal to the prevalence? Precision at any cut-off for a random ranking is the fraction of positives in the whole population, which is the prevalence. So a PR-AUC of 0.15 on a 0.6 percent problem is 25 times better than chance, while on a 30 percent problem 0.15 would be worse than chance. Always quote PR-AUC next to the prevalence.

Why do the two metrics disagree? ROC-AUC compares positives to negatives in terms of *rates* (TPR and FPR). When negatives are 99.4 percent of the data, even a tiny false positive rate is a lot of false alarms in absolute terms, and ROC does not show it. Precision counts those false alarms directly. For rare events, PR-AUC (or precision at a fixed recall, or recall at a fixed review budget) is the metric to look at.

## 2.6 Threshold metrics versus ranking metrics

AUC and PR-AUC grade the **ranking** of scores. Precision, recall and F1 grade a **decision** at one threshold. A model can have a great ranking and a bad threshold. Sweep the threshold:

```python
rows = []
for thr in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    pred = (score >= thr).astype(int)
    p, r, f1 = prf(is_fraud, pred)
    _, _, f2 = prf(is_fraud, pred, beta=2)
    rows.append({"threshold": thr, "flagged": int(pred.sum()), "precision": round(p, 3), "recall": round(r, 3), "F1": round(f1, 3), "F2": round(f2, 3)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
 threshold  flagged  precision  recall    F1    F2
       0.5    15600      0.017   0.888 0.033 0.078
       1.0     8161      0.026   0.719 0.050 0.113
       1.5     3537      0.044   0.529 0.081 0.165
       2.0     1263      0.080   0.342 0.130 0.207
       2.5      363      0.146   0.180 0.161 0.172
       3.0       95      0.232   0.075 0.113 0.086
```

Raising the threshold flags fewer cases, so precision goes up and recall goes down; that is the trade-off. **F1** is the harmonic mean of precision and recall: it is low if either is low. **F-beta** with beta = 2 weights recall more (use it when a miss costs more than a false alarm); beta = 0.5 weights precision more. The best F1 and the best F2 occur at different thresholds, which is the point: the threshold comes from the **cost**, not from the metric (see Level 3).

## 2.7 Leakage: three kinds

**Leakage** means the model sees, during training or evaluation, information it will not have in real use. Three types:

1. **Target leakage:** a feature that is a consequence of the label, or recorded after it (for example "days past due" when predicting default at application time, or `hours_until_chargeback` for fraud).
2. **Train/test contamination:** information from the test rows flows into training: fitting a scaler or imputer on all rows, target-encoding using the test labels, duplicates across the split, tuning on the test set.
3. **Temporal leakage:** training on the future to predict the past, usually through a random split of time-ordered data.

We will show the last two in warnings below and the first in Level 3.

### Warning 1: accuracy of 99.4 percent on a rare event

Shown in 2.5: `never` has accuracy 0.994 and recall 0. **Why wrong:** accuracy counts the dominant class. **Fix:** report recall, precision, PR-AUC and prevalence; compare to a baseline.

### Warning 2: fitting the scaler (or target encoding) on all the data

Suppose a feature trends upward over time (account age, a price index). Fitting the scaler on all rows lets the test rows influence the mean and standard deviation used on the training rows.

```python
t = np.arange(1000)
feature = t / 100.0 + np.random.default_rng(2).normal(0, 0.5, 1000)   # trends from 0 to 10
tr_idx, te_idx = t < 700, t >= 700
print("mean on train only:", round(feature[tr_idx].mean(), 2), "| mean on all rows:", round(feature.mean(), 2))
print("test row 999 standardised, train stats:", round((feature[999] - feature[tr_idx].mean()) / feature[tr_idx].std(), 2))
print("test row 999 standardised, all stats  :", round((feature[999] - feature.mean()) / feature.std(), 2))
```

<!-- output -->
```text
mean on train only: 3.47 | mean on all rows: 4.98
test row 999 standardised, train stats: 3.02
test row 999 standardised, all stats  : 1.62
```

With train-only statistics, the last test row sits about three standard deviations above the training mean (3.02); that is how the model will really see the future. With all-row statistics, it looks tame (1.62), because the "future" shaped the scaler. A scaler leak is usually small, but it is a symptom of a bigger habit. The same mistake is far more damaging with **target encoding**:

```python
rng = np.random.default_rng(4)
nn = 1500
merchant = rng.integers(0, 400, nn)                 # 400 merchants, ~4 rows each, NO real signal
label = (rng.random(nn) < 0.2).astype(int)
df_te = pd.DataFrame({"merchant": merchant, "y": label})
tr_mask = np.arange(nn) < 1000

# wrong: merchant mean of y computed over every row of the training set, then used to score those same rows
enc_all = df_te[tr_mask].groupby("merchant")["y"].mean()
leaky_train = df_te[tr_mask]["merchant"].map(enc_all).to_numpy()
leaky_test = df_te[~tr_mask]["merchant"].map(enc_all).fillna(label[tr_mask].mean()).to_numpy()
print("leaky encoding  train AUC:", round(roc_auc(label[tr_mask], leaky_train), 3), "| test AUC:", round(roc_auc(label[~tr_mask], leaky_test), 3))

# fix: out-of-fold encoding (each row is encoded using only the other folds)
folds = np.arange(1000) % 5
oof = np.zeros(1000)
trdf = df_te[tr_mask].reset_index(drop=True)
for k in range(5):
    m = trdf[folds != k].groupby("merchant")["y"].mean()
    oof[folds == k] = trdf.loc[folds == k, "merchant"].map(m).fillna(trdf["y"].mean()).to_numpy()
print("out-of-fold     train AUC:", round(roc_auc(trdf["y"].to_numpy(), oof), 3))
```

<!-- output -->
```text
leaky encoding  train AUC: 0.887 | test AUC: 0.517
out-of-fold     train AUC: 0.518
```

There is no signal at all (the labels are random), yet the naive encoding gets a high AUC on the training rows (each merchant has about 2 to 3 training rows, and the encoding contains the row's own label) and about chance on the test set. The out-of-fold encoding reports the honest ~0.5. **Fix:** anything that learns from labels (scalers, imputers, encoders, selectors) must be fitted inside the training fold only. A `Pipeline` object does that for you in scikit-learn.

### Warning 3: random split on time-dependent data

Fraud patterns drift. Here the importance of two features swaps over time: `x1` matters early, `x2` later. A random split lets the model train on late rows and be tested on late rows. A temporal split trains on the past and tests on the future, as in production.

```python
rng = np.random.default_rng(5)
T = 6000
tt = np.arange(T) / T
x1, x2 = rng.normal(size=T), rng.normal(size=T)
a_t = 1.8 * (1 - tt)                           # weight of x1 fades from 1.8 to 0
b_t = 1.8 * tt                                 # weight of x2 grows from 0 to 1.8
yt = (rng.random(T) < sigmoid(-1.5 + a_t * x1 + b_t * x2)).astype(int)
XT = np.c_[x1, x2]

def eval_split(tr_idx, te_idx):
    w_, b_ = fit_logreg(XT[tr_idx], yt[tr_idx])
    return round(roc_auc(yt[te_idx], XT[te_idx] @ w_ + b_), 3)

perm = np.random.default_rng(9).permutation(T)
rand_tr, rand_te = perm[:4000], perm[4000:]
time_tr, time_te = np.arange(4000), np.arange(4000, T)
print("random split   test AUC:", eval_split(rand_tr, rand_te))
print("temporal split test AUC:", eval_split(time_tr, time_te))
late_only = np.arange(4000, T)
w_, b_ = fit_logreg(XT[late_only[:1000]], yt[late_only[:1000]])
print("oracle trained on late data, tested on later data:", round(roc_auc(yt[late_only[1000:]], XT[late_only[1000:]] @ w_ + b_), 3))
```

<!-- output -->
```text
random split   test AUC: 0.782
temporal split test AUC: 0.683
oracle trained on late data, tested on later data: 0.816
```

The random split gives a test AUC of 0.782 and the temporal split only 0.683, because the random test rows come from the same periods as the training rows; the temporal test shows what you will actually get once the world has moved. The "oracle" line (a model trained on recent rows and tested on later rows, 0.816) shows that a model refreshed on the recent period does better again, which is the argument for retraining and for monitoring. **Rule:** if the data has a time order and the model will predict the future, split by time.

## 2.8 Cross-validation, including stratified

A single train/validation split is noisy, especially with little data. **k-fold cross-validation** splits the data into k folds; each fold is the validation set once, and the k scores are averaged. It uses all rows for both roles and gives you an estimate of the spread, not just the mean. With rare positives you want **stratified** folds so each has about the same share of positives:

```python
def kfold_indices(n_rows, k, rng):
    idx = rng.permutation(n_rows)
    return np.array_split(idx, k)

def stratified_kfold_indices(labels, k, rng):
    folds = [[] for _ in range(k)]
    for cls in np.unique(labels):
        idx = rng.permutation(np.where(labels == cls)[0])
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    return [np.array(f) for f in folds]

rng = np.random.default_rng(11)
lab = np.zeros(200, dtype=int)
lab[:6] = 1                                    # 6 positives out of 200 (3 percent)
plain = kfold_indices(200, 5, np.random.default_rng(11))
strat = stratified_kfold_indices(lab, 5, np.random.default_rng(11))
print("positives per fold, plain     :", [int(lab[f].sum()) for f in plain])
print("positives per fold, stratified:", [int(lab[f].sum()) for f in strat])
```

<!-- output -->
```text
positives per fold, plain     : [0, 1, 1, 2, 2]
positives per fold, stratified: [2, 1, 1, 1, 1]
```

Plain k-fold is a lottery with rare positives; a fold with no positives has an undefined recall or AUC. Stratification keeps each fold representative. Related choices: use **grouped** folds when several rows belong to the same person (below), and **time-series** folds (always train on the past, validate on the next block) for temporal data. Cross-validation is for choosing between models and settings; the final model is then refit on all training data and scored once on the untouched test set.

## 2.9 Linear versus tree models

A **linear model** (logistic regression) adds up weighted features: it is stable, fast, interpretable, and works with little data, but it can only draw a straight boundary unless you add interaction or polynomial features. A **decision tree** repeatedly splits the data on one feature at a time ("income < 40k?") so it captures non-linear relations and interactions on its own, needs no scaling, and handles mixed feature types, but a single deep tree is high variance. Below is a small regression tree in NumPy (greedy: pick the split that reduces the squared error most, recurse), used on 0/1 labels so each leaf outputs a probability.

```python
def fit_tree(X, y, depth, min_leaf=5):
    n_rows = len(y)
    if depth == 0 or n_rows < 2 * min_leaf or y.min() == y.max():
        return ("leaf", float(y.mean()))
    best = None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, ys = X[order, j], y[order]
        cs, cs2 = np.cumsum(ys), np.cumsum(ys**2)
        k = np.arange(min_leaf, n_rows - min_leaf + 1)
        sl, sl2 = cs[k - 1], cs2[k - 1]
        sr, sr2 = cs[-1] - sl, cs2[-1] - sl2
        sse = (sl2 - sl**2 / k) + (sr2 - sr**2 / (n_rows - k))
        ok = xs[k - 1] < xs[k]
        if not ok.any():
            continue
        sse = np.where(ok, sse, np.inf)
        i = int(np.argmin(sse))
        if best is None or sse[i] < best[0]:
            best = (sse[i], j, (xs[k[i] - 1] + xs[k[i]]) / 2)
    if best is None:
        return ("leaf", float(y.mean()))
    _, j, thr = best
    m = X[:, j] <= thr
    return ("split", j, thr, fit_tree(X[m], y[m], depth - 1, min_leaf), fit_tree(X[~m], y[~m], depth - 1, min_leaf))

def predict_tree(tree, X):
    if tree[0] == "leaf":
        return np.full(len(X), tree[1])
    _, j, thr, left, right = tree
    m = X[:, j] <= thr
    out = np.empty(len(X))
    out[m] = predict_tree(left, X[m])
    out[~m] = predict_tree(right, X[~m])
    return out

# 1) an interaction a straight line cannot express: label is 1 when x1 and x2 have the same sign
rng = np.random.default_rng(1)
Xx = rng.uniform(-1, 1, (1000, 2))
yx = ((Xx[:, 0] * Xx[:, 1]) > 0).astype(int)
w, b = fit_logreg(Xx[:600], yx[:600])
tree = fit_tree(Xx[:600], yx[:600].astype(float), 3, 10)
print("same-sign puzzle  logistic AUC:", round(roc_auc(yx[600:], Xx[600:] @ w + b), 3), "| tree AUC:", round(roc_auc(yx[600:], predict_tree(tree, Xx[600:])), 3))

# 2) a truly linear problem with little data: the simpler model should win
rng = np.random.default_rng(2)
Xl = rng.normal(size=(400, 5))
yl = (rng.random(400) < sigmoid(Xl @ np.array([1.5, -1.0, 0.5, 0, 0]))).astype(int)
w, b = fit_logreg(Xl[:60], yl[:60])
tree = fit_tree(Xl[:60], yl[:60].astype(float), 8, 1)
print("linear truth, 60 train rows  logistic AUC:", round(roc_auc(yl[60:], Xl[60:] @ w + b), 3), "| deep tree AUC:", round(roc_auc(yl[60:], predict_tree(tree, Xl[60:])), 3))
```

<!-- output -->
```text
same-sign puzzle  logistic AUC: 0.497 | tree AUC: 0.952
linear truth, 60 train rows  logistic AUC: 0.809 | deep tree AUC: 0.679
```

The first problem has no linear boundary at all: logistic regression is at chance (0.5) while a depth-3 tree finds the pattern. In the second, the truth really is linear and data is scarce: logistic regression wins, since the tree spends its flexibility fitting noise. There is no universally best model; the right choice depends on structure and amount of data.

## 2.10 Bagging versus boosting, in plain words

One deep tree has high variance. Two ways to fix that with many trees:

- **Bagging** (bootstrap aggregating; random forests are bagging plus random feature subsets): train many deep trees **independently** on bootstrap resamples (random rows with replacement) and **average** them. Each tree overfits differently, the errors partly cancel, so variance falls. Bias stays about the same. Good default, hard to break, easy to parallelise.
- **Boosting** (gradient boosting, XGBoost, LightGBM): train many **shallow** trees **one after another**. Each new tree is fitted to the mistakes (residuals) of the ensemble so far, and its output is added with a small learning rate. It mostly reduces bias, can reach higher accuracy, but needs more tuning and can overfit if you run too many rounds.

Short version: *bagging averages independent models to cut variance; boosting adds dependent models to cut bias.*

```python
rng = np.random.default_rng(21)
nb = 3000
Xb = rng.normal(size=(nb, 6))
logit_b = -1 + 2 * np.sin(2 * Xb[:, 0]) + Xb[:, 1] * Xb[:, 2] + 0.8 * Xb[:, 3]
yb = (rng.random(nb) < sigmoid(logit_b)).astype(int)
trb = np.arange(nb) < 1000
Xtr_b, ytr_b, Xte_b, yte_b = Xb[trb], yb[trb].astype(float), Xb[~trb], yb[~trb]

w, b = fit_logreg(Xtr_b, ytr_b)
print("logistic            test AUC:", round(roc_auc(yte_b, Xte_b @ w + b), 3))

deep = fit_tree(Xtr_b, ytr_b, 12, 1)
print("one deep tree       train AUC:", round(roc_auc(ytr_b, predict_tree(deep, Xtr_b)), 3), "| test AUC:", round(roc_auc(yte_b, predict_tree(deep, Xte_b)), 3))

bag_preds = []
for _ in range(30):
    idx = rng.integers(0, len(ytr_b), len(ytr_b))
    bag_preds.append(predict_tree(fit_tree(Xtr_b[idx], ytr_b[idx], 12, 1), Xte_b))
print("bagging 30 deep trees test AUC:", round(roc_auc(yte_b, np.mean(bag_preds, axis=0)), 3))

F_tr = np.full(len(ytr_b), ytr_b.mean())
F_te = np.full(len(yte_b), ytr_b.mean())
for rnd in range(1, 151):
    stump = fit_tree(Xtr_b, ytr_b - F_tr, 2, 20)
    F_tr += 0.1 * predict_tree(stump, Xtr_b)
    F_te += 0.1 * predict_tree(stump, Xte_b)
    if rnd in (1, 10, 50, 150):
        print(f"boosting {rnd:>3} rounds   train AUC: {roc_auc(ytr_b, F_tr):.3f} | test AUC: {roc_auc(yte_b, F_te):.3f}")
```

<!-- output -->
```text
logistic            test AUC: 0.693
one deep tree       train AUC: 0.995 | test AUC: 0.688
bagging 30 deep trees test AUC: 0.804
boosting   1 rounds   train AUC: 0.743 | test AUC: 0.712
boosting  10 rounds   train AUC: 0.825 | test AUC: 0.798
boosting  50 rounds   train AUC: 0.862 | test AUC: 0.816
boosting 150 rounds   train AUC: 0.920 | test AUC: 0.838
```

The deep single tree memorises the training set (train AUC near 1) and generalises poorly. Averaging 30 of them raises the test AUC a lot with no change to the base learner: that is variance reduction. Boosting climbs round by round as each shallow tree repairs what is left; on this data train AUC keeps rising faster than test AUC, a sign that eventually more rounds would overfit (stop by watching validation). The logistic model cannot represent the sine and the product interaction, so it is behind.

## 2.11 Categorical encoding

Models need numbers. Options:

- **One-hot:** one 0/1 column per category. Safe default for low cardinality (country). Cost: many columns for high cardinality.
- **Ordinal / label codes:** 0, 1, 2... Only right if the order means something ("low < medium < high"). For unordered categories it invents a fake order that a linear model will use; tree models can cope.
- **Target (mean) encoding:** replace the category by the mean of the label inside it. Powerful for high cardinality (merchant id), but it **leaks** unless computed out-of-fold (Warning 2), and needs smoothing for rare categories.
- **Frequency encoding, hashing, embeddings:** other options for very high cardinality.
- Always decide in advance what happens to an **unseen category** at serving time (an `OTHER` bucket).

```python
cities = pd.Series(["Madrid", "Lisbon", "Madrid", "Porto", "Lisbon", "Madrid"])
print(pd.get_dummies(cities).astype(int))
print(cities.map({"Lisbon": 0, "Madrid": 1, "Porto": 2}).tolist(), "<- fake order: is Porto 'twice' Madrid?")
```

<!-- output -->
```text
   Lisbon  Madrid  Porto
0       0       1      0
1       1       0      0
2       0       1      0
3       0       0      1
4       1       0      0
5       0       1      0
[1, 0, 1, 2, 0, 1] <- fake order: is Porto 'twice' Madrid?
```

## 2.12 Missing values

First ask **why** the value is missing: completely at random, related to other observed columns, or related to the missing value itself (people with high debt skip the debt question). The last case means *missingness carries signal*. Common handling:

- Drop rows: only if few and random; otherwise you bias the sample.
- Impute with median (numeric) or a new `"missing"` category (categorical). Fit the median on **training rows only**.
- Add a **missing indicator** column, so the model can use the fact that the value was missing.
- Gradient-boosted trees can often handle NaN natively; linear models cannot.

```python
rng = np.random.default_rng(6)
nm = 4000
income = rng.normal(0, 1, nm)
risk = sigmoid(-1 + 1.0 * income)
default = (rng.random(nm) < risk).astype(int)
# people with a high default risk are more likely to leave 'income' blank
blank = rng.random(nm) < 0.5 * default + 0.05
inc_obs = np.where(blank, np.nan, income)

trm = np.arange(nm) < 2500
med = np.nanmedian(inc_obs[trm])                      # median from TRAIN rows only
inc_filled = np.where(np.isnan(inc_obs), med, inc_obs)
A = np.c_[inc_filled]
B = np.c_[inc_filled, blank.astype(float)]
for label, M in [("median-impute only", A), ("median-impute + missing flag", B)]:
    w, b = fit_logreg(M[trm], default[trm])
    print(f"{label:<30} test AUC: {roc_auc(default[~trm], M[~trm] @ w + b):.3f}")
print("default rate when blank:", round(default[blank].mean(), 3), "| when present:", round(default[~blank].mean(), 3))
```

<!-- output -->
```text
median-impute only             test AUC: 0.628
median-impute + missing flag   test AUC: 0.852
default rate when blank: 0.855 | when present: 0.174
```

The missing flag lifts the test AUC from 0.628 to 0.852, because "left it blank" is itself informative here. Imputation alone throws that information away.

## Level 2 self-check

- Can you explain why L1 gives exact zeros and L2 does not, in words and with the Gaussian/Laplace prior view?
- Can you explain why features must be scaled before a penalty, and where the scaler must be fitted?
- Can you say why the PR-AUC baseline equals the prevalence and why ROC-AUC can look fine on rare events?
- Can you name the three kinds of leakage and give one example each?
- Can you explain stratified CV, bagging versus boosting, and when you would choose a linear model over a tree?
- Can you justify an encoding for a low- and a high-cardinality category, and a missing-value policy?

---

# Level 3: Senior / Lead

Goal: evaluate honestly (time-based and grouped splits, no test-set reuse), diagnose with learning curves, calibrate, choose a threshold from costs, catch leakage in a real-looking feature, handle delayed labels and monitor beyond accuracy.

## 3.1 Time-based and grouped splits

**Time-based split:** train on dates before a cut-off, validate on the following period, test on the one after. Often followed by a **gap** (embargo) if labels take time to arrive.

**Grouped split:** when several rows belong to one entity (customer, device), all of an entity's rows must be on the same side. Otherwise the model recognises the entity, not the pattern.

```python
rng = np.random.default_rng(13)
n_cust, per = 600, 4
cust = np.repeat(np.arange(n_cust), per)
fingerprint = rng.normal(size=(n_cust, 5))[cust]           # constant per customer (e.g. device traits)
propensity = rng.normal(0, 2.5, n_cust)[cust]             # a hidden customer-level effect
yg = (rng.random(len(cust)) < sigmoid(-0.5 + propensity)).astype(int)
Xg = fingerprint + rng.normal(0, 0.01, fingerprint.shape)  # tiny row-level jitter

def auc_for(train_idx, test_idx):
    t = fit_tree(Xg[train_idx], yg[train_idx].astype(float), 12, 1)
    return round(roc_auc(yg[test_idx], predict_tree(t, Xg[test_idx])), 3)

perm = np.random.default_rng(1).permutation(len(cust))
cut = int(0.75 * len(cust))
print("random row split   AUC:", auc_for(perm[:cut], perm[cut:]))

cust_perm = np.random.default_rng(1).permutation(n_cust)
train_customers = set(cust_perm[: int(0.75 * n_cust)].tolist())
is_train = np.array([c in train_customers for c in cust])
print("grouped split      AUC:", auc_for(np.where(is_train)[0], np.where(~is_train)[0]))
```

<!-- output -->
```text
random row split   AUC: 0.699
grouped split      AUC: 0.507
```

Each customer has four rows and a hidden propensity that no feature explains, but the features are constant per customer, so a tree can memorise "this fingerprint means this customer, who defaults often". A random row split puts the same customers in train and test and looks decent (0.70). The grouped split asks the real question (a *new* customer) and falls to chance (0.51). Use `GroupKFold`-style splits whenever rows are not independent.

## 3.2 Learning curves: diagnosing bias versus variance

A **learning curve** plots training and validation error against the number of training rows. It tells you what to do next.

```python
def curve(degree, sizes, reps=40):
    out = []
    for n_tr in sizes:
        tr_err, va_err = [], []
        for r in range(reps):
            g = np.random.default_rng(1000 + r)
            x, y = make_xy(g, n_tr, fixed_x=True)
            xv, yv = make_xy(g, 500)
            p = Polynomial.fit(x, y, degree)
            tr_err.append(mse(p(x), y))
            va_err.append(mse(p(xv), yv))
        out.append({"degree": degree, "n_train": n_tr, "train_mse": np.mean(tr_err), "val_mse": np.mean(va_err)})
    return out

lc = pd.DataFrame(curve(1, [15, 30, 100, 400]) + curve(9, [15, 30, 100, 400]))
lc["gap"] = lc["val_mse"] - lc["train_mse"]
print(lc.round(3).to_string(index=False))
```

<!-- output -->
```text
 degree  n_train  train_mse  val_mse    gap
      1       15      0.352    0.305 -0.047
      1       30      0.320    0.293 -0.027
      1      100      0.288    0.288  0.000
      1      400      0.288    0.284 -0.003
      9       15      0.035    0.157  0.121
      9       30      0.061    0.117  0.055
      9      100      0.078    0.100  0.022
      9      400      0.089    0.092  0.003
```

How to read it:

- **High bias (degree 1):** training and validation error are both high (about 0.29) and converge to the same plateau; the gap is close to zero (slightly negative at small n only because the fixed training grid happens to be easy). Compare with the noise floor of 0.09. More data does not help; you need a richer model or better features.
- **High variance (degree 9):** a big gap between training (0.035) and validation (0.157) at n = 15, shrinking as n grows (0.003 at n = 400), and ending close to the noise floor. More data, regularization or a simpler model helps.
- In the real world, plot it with 4 to 6 training sizes before you spend a week on tuning.

## 3.3 Calibration and when it matters

A model is **calibrated** if, among cases scored 0.2, about 20 percent are positive. Ranking metrics (AUC) do not care about calibration; decisions that use the probability do: expected-loss calculations, pricing, comparing models, and choosing a threshold from costs. Training tricks for rare events (oversampling positives, class weights) improve recall but **inflate** predicted probabilities.

```python
rng = np.random.default_rng(17)
n_c = 20_000
Xc = rng.normal(size=(n_c, 4))
true_p = sigmoid(-4.0 + 1.0 * Xc[:, 0] + 0.8 * Xc[:, 1] - 0.6 * Xc[:, 2])
yc = (rng.random(n_c) < true_p).astype(int)
tr_c, cal_c, te_c = np.arange(n_c) < 10_000, (np.arange(n_c) >= 10_000) & (np.arange(n_c) < 14_000), np.arange(n_c) >= 14_000
print("prevalence:", round(yc.mean(), 4))

weights = np.where(yc[tr_c] == 1, 20.0, 1.0)          # 'class weight' of 20 on positives
w, b = fit_logreg(Xc[tr_c], yc[tr_c], sample_weight=weights, iters=2000)
raw = lambda M: M @ w + b
p_te = sigmoid(raw(Xc[te_c]))

def reliability(y, p, bins=(0, 0.05, 0.1, 0.2, 0.4, 1.0)):
    cut_ = pd.cut(p, bins=list(bins), include_lowest=True)
    t = pd.DataFrame({"bin": cut_, "p": p, "y": y}).groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    return t.round(3)

print(reliability(yc[te_c], p_te))
brier = lambda y, p: float(np.mean((p - y) ** 2))
print("Brier (lower is better), class-weighted model:", round(brier(yc[te_c], p_te), 5), "| ROC-AUC:", round(roc_auc(yc[te_c], p_te), 3))

# Platt scaling: fit a 1-D logistic regression of the label on the model's score, using a separate calibration set
s_cal = raw(Xc[cal_c])
mu_s, sd_s = s_cal.mean(), s_cal.std()
a, c0 = fit_logreg(((s_cal - mu_s) / sd_s)[:, None], yc[cal_c], iters=2000)
p_cal = sigmoid(((raw(Xc[te_c]) - mu_s) / sd_s) * a[0] + c0)
print(reliability(yc[te_c], p_cal))
print("Brier after Platt scaling:", round(brier(yc[te_c], p_cal), 5), "| ROC-AUC:", round(roc_auc(yc[te_c], p_cal), 3))
```

<!-- output -->
```text
prevalence: 0.0424
                   n  mean_pred  observed
bin                                      
(-0.001, 0.05]   368      0.031     0.005
(0.05, 0.1]      576      0.075     0.003
(0.1, 0.2]      1120      0.148     0.006
(0.2, 0.4]      1749      0.293     0.019
(0.4, 1.0]      2187      0.608     0.087
Brier (lower is better), class-weighted model: 0.16286 | ROC-AUC: 0.811
                   n  mean_pred  observed
bin                                      
(-0.001, 0.05]  4579      0.016     0.017
(0.05, 0.1]      833      0.070     0.064
(0.1, 0.2]       402      0.138     0.124
(0.2, 0.4]       153      0.273     0.261
(0.4, 1.0]        33      0.504     0.394
Brier after Platt scaling: 0.0341 | ROC-AUC: 0.811
```

The class-weighted model predicts much higher probabilities than the truth (look at `mean_pred` against `observed` in each bin: in the top bin it says 0.61 and the observed rate is 0.087), its Brier score is 0.163, but its **ranking** (AUC) is the same as after calibration, because Platt scaling is a monotone transformation of the score. After Platt scaling the Brier score falls to 0.034 and the bins line up (the top bin has only 33 rows, so its 0.50 vs 0.39 is noise-sized). Calibrating on a separate set fixes the probabilities and leaves the ranking intact. If you only need the top-k by score, calibration may not matter; if you multiply probability by money, it matters a lot.

## 3.4 Choosing a threshold from costs and review capacity

The threshold is a business decision. Suppose a missed fraud costs 150 (average loss), a false alarm costs 4 (analyst time and customer friction), and a team can review at most 120 alerts per 50,000 payments. Use the earlier `score` and `is_fraud`:

```python
cost_fn, cost_fp, capacity = 150.0, 4.0, 120
rows = []
for thr in np.arange(0.5, 3.6, 0.25):
    pred = score >= thr
    fn_ = int(((is_fraud == 1) & ~pred).sum())
    fp_ = int(((is_fraud == 0) & pred).sum())
    rows.append({"threshold": round(float(thr), 2), "flagged": int(pred.sum()), "FN": fn_, "FP": fp_, "total_cost": fn_ * cost_fn + fp_ * cost_fp})
cost_tbl = pd.DataFrame(rows)
best = cost_tbl.loc[cost_tbl["total_cost"].idxmin()]
print(cost_tbl.to_string(index=False))
print("cheapest threshold:", best["threshold"], "-> flagged", int(best["flagged"]), "alerts")

# capacity-constrained policy: flag only the top `capacity` scores
top = np.argsort(-score)[:capacity]
pred_cap = np.zeros(N, dtype=bool)
pred_cap[top] = True
tp_cap = int((pred_cap & (is_fraud == 1)).sum())
print("capacity policy: flag", capacity, "-> caught", tp_cap, "of", int(is_fraud.sum()), "frauds; precision", round(tp_cap / capacity, 3))
```

<!-- output -->
```text
 threshold  flagged  FN    FP  total_cost
      0.50    15600  33 15338     66302.0
      0.75    11550  58 11313     53952.0
      1.00     8161  83  7949     44246.0
      1.25     5472 107  5284     37186.0
      1.50     3537 139  3381     34374.0
      1.75     2198 164  2067     32868.0
      2.00     1263 194  1162     33748.0
      2.25      684 218   607     35128.0
      2.50      363 242   310     37540.0
      2.75      187 262   154     39916.0
      3.00       95 273    73     41242.0
      3.25       56 279    40     42010.0
      3.50       24 286    15     42960.0
cheapest threshold: 1.75 -> flagged 2198 alerts
capacity policy: flag 120 -> caught 29 of 295 frauds; precision 0.242
```

With a 150:4 cost ratio the cheapest threshold is 1.75, because a miss is expensive; but it flags 2198 alerts, about 18 times what the team can review. The capacity-constrained policy flags only the top 120 scores, catches 29 of the 295 frauds (recall about 10 percent) at 24 percent precision. The honest framing for a Product Owner: "At 120 reviews a day we catch X percent of fraud at Y percent precision; to catch more we need Z more reviewers or a cheaper automatic action for medium-risk cases." Expected-cost curves also show how fragile the optimum is: if the cost ratio changes, so does the best threshold. A rule of thumb for calibrated probabilities: flag when `p > cost_fp / (cost_fp + cost_fn)` (here 4 / 154, about 0.026), which is why calibration matters for this use.

## 3.5 Tuning without leaking the test set

Every time you look at a score and make a choice, you spend some of that dataset's honesty. If you try many settings and report the best one's score on the same data, the number is optimistic: it is the maximum of noisy estimates. Demonstration with models that have **no skill at all**:

```python
rng = np.random.default_rng(23)
n_val, n_test, n_models = 200, 5000, 300
y_val = (rng.random(n_val) < 0.3).astype(int)
y_tst = (rng.random(n_test) < 0.3).astype(int)
val_scores = rng.random((n_models, n_val))        # 300 'models' = pure noise
tst_scores = rng.random((n_models, n_test))

val_aucs = np.array([roc_auc(y_val, s) for s in val_scores])
best_i = int(val_aucs.argmax())
print("mean validation AUC of the 300 models:", round(val_aucs.mean(), 3))
print("best validation AUC (the one we would pick):", round(val_aucs.max(), 3))
print("that model on fresh test data:", round(roc_auc(y_tst, tst_scores[best_i]), 3))
```

<!-- output -->
```text
mean validation AUC of the 300 models: 0.498
best validation AUC (the one we would pick): 0.632
that model on fresh test data: 0.519
```

The winner looks clearly better than chance on validation (0.632) and is close to chance on fresh data (0.519), while the average model scores 0.498. This is **selection bias** (the winner's curse). The cure is procedure, not cleverness:

1. Split train / validation / test (or use CV within the training portion for tuning).
2. Tune hyperparameters using the validation folds only.
3. Refit the chosen configuration on the whole training portion.
4. Score on the test set **once**, and report that number even if it is disappointing.
5. If the test set was used for a decision, it is now a validation set; get a new one. For small data use **nested cross-validation**: an outer loop for the honest score, an inner loop for tuning.

### Warning 4: reusing the test set to compare "just a few" models

Shown above: with 300 candidates the best validation score is inflated. With 5 candidates it is inflated less, but still, and nobody counts how many quiet tweaks they tried. **Fix:** keep a locked test set (or time-forward holdout), write down the number of configurations tried, prefer simple tuning grids, and report validation and test separately.

## 3.6 Feature-importance caveats

Importances (coefficients, tree split gains, permutation importance) are easy to over-read.

- **Correlated features share credit.** If `x1` and `x1_copy` carry the same information, a penalised model splits the weight between them and each looks half as important.
- **Permutation importance** (shuffle one column, see how much the score drops) understates a feature that has a near-duplicate, because the copy compensates.
- Importance is not causation; it says what the model used, not what would happen if you changed the feature.
- Tree-based "gain" importances favour high-cardinality and continuous features.

```python
rng = np.random.default_rng(29)
ni = 4000
f1 = rng.normal(size=ni)
f1_copy = f1 + rng.normal(0, 0.05, ni)              # nearly a duplicate
f2 = rng.normal(size=ni)
yi = (rng.random(ni) < sigmoid(1.5 * f1 + 0.7 * f2)).astype(int)
Xi = np.c_[f1, f1_copy, f2]
tri = np.arange(ni) < 2500
w_i, b_i = fit_logreg(Xi[tri], yi[tri], l2=0.05)
print("ridge weights (f1, f1_copy, f2):", np.round(w_i, 2))

base = roc_auc(yi[~tri], Xi[~tri] @ w_i + b_i)
shuffle = np.random.default_rng(0)
imp = {}
for j, nm_ in enumerate(["f1", "f1_copy", "f2"]):
    drops = []
    for _ in range(20):
        M = Xi[~tri].copy()
        M[:, j] = shuffle.permutation(M[:, j])
        drops.append(base - roc_auc(yi[~tri], M @ w_i + b_i))
    imp[nm_] = round(float(np.mean(drops)), 3)
print("baseline AUC:", round(base, 3), "| permutation importance (AUC drop):", imp)

M = Xi[~tri].copy()
M[:, [0, 1]] = shuffle.permutation(M[:, [0, 1]])
print("shuffling f1 and its copy TOGETHER, AUC drop:", round(base - roc_auc(yi[~tri], M @ w_i + b_i), 3))
```

<!-- output -->
```text
ridge weights (f1, f1_copy, f2): [0.58 0.58 0.52]
baseline AUC: 0.833 | permutation importance (AUC drop): {'f1': 0.08, 'f1_copy': 0.082, 'f2': 0.066}
shuffling f1 and its copy TOGETHER, AUC drop: 0.272
```

The true driver `f1` (true weight 1.5, twice `f2`'s 0.7) is split across two columns with weights of 0.58 each, so each copy looks no more important than `f2` (0.52). Shuffling either copy alone costs about 0.08 AUC, but shuffling both together costs 0.272: the importance of the idea "f1" is far larger than either column suggests. If you present "top features" to stakeholders, group correlated features first and say that importance describes the model, not the world.

## 3.7 Worked leakage catch: `hours_until_chargeback`

You are given a table to train a fraud model with a column `hours_until_chargeback`. A chargeback is how a fraud case is confirmed: the cardholder disputes the payment, sometimes days later. The column is empty for payments that never had a chargeback.

```python
rng = np.random.default_rng(31)
nf = 20_000
amount = np.exp(rng.normal(3.5, 1.0, nf))
night = rng.integers(0, 2, nf)
new_device = rng.integers(0, 2, nf)
p_fraud = sigmoid(-5.0 + 0.5 * np.log(amount) + 0.8 * night + 1.0 * new_device)
fraud = (rng.random(nf) < p_fraud).astype(int)
hours_until_cb = np.where(fraud == 1, rng.exponential(72.0, nf), np.nan)    # only exists after fraud is confirmed
print("prevalence:", round(fraud.mean(), 4), "| non-null hours_until_chargeback:", int((~np.isnan(hours_until_cb)).sum()))

def design(with_leak):
    cols = [np.log(amount), night, new_device]
    if with_leak:
        cols.append(np.where(np.isnan(hours_until_cb), -1.0, hours_until_cb))
        cols.append(np.isnan(hours_until_cb).astype(float))
    M = np.c_[tuple(cols)]
    return (M - M[:12000].mean(axis=0)) / M[:12000].std(axis=0)

tr_f = np.arange(nf) < 12_000
for label, flag in [("with hours_until_chargeback", True), ("without it", False)]:
    M = design(flag)
    w, b = fit_logreg(M[tr_f], fraud[tr_f], iters=2000)
    s = M[~tr_f] @ w + b
    print(f"{label:<28} test ROC-AUC: {roc_auc(fraud[~tr_f], s):.3f} | PR-AUC: {average_precision(fraud[~tr_f], s):.3f}")
print("weights with the leak [log_amount, night, new_device, hours, is_null]:", np.round(fit_logreg(design(True)[tr_f], fraud[tr_f], iters=2000)[0], 2))

# a cheap automated screen: single-feature AUC for every column; anything near 1.0 deserves suspicion
screen = {
    "log_amount": roc_auc(fraud, np.log(amount)),
    "night": roc_auc(fraud, night.astype(float)),
    "hours_is_null": roc_auc(fraud, np.isnan(hours_until_cb).astype(float) * -1),
}
print({k: round(v, 3) for k, v in screen.items()})
```

<!-- output -->
```text
prevalence: 0.1065 | non-null hours_until_chargeback: 2130
with hours_until_chargeback  test ROC-AUC: 1.000 | PR-AUC: 1.000
without it                   test ROC-AUC: 0.722 | PR-AUC: 0.235
weights with the leak [log_amount, night, new_device, hours, is_null]: [ 0.1   0.08  0.1   2.2  -4.6 ]
{'log_amount': 0.638, 'night': 0.601, 'hours_is_null': 1.0}
```

With the column the model looks perfect (ROC-AUC 1.000, PR-AUC 1.000): it just learns "has a chargeback delay, therefore fraud" (the weights 2.2 and -4.6 dwarf the honest ones near 0.1). Without it, the model has an honest ROC-AUC of 0.722 and PR-AUC of 0.235 against a prevalence of 0.107. That is the tell: a result that is too good, a feature with a near-perfect single-column AUC, and a feature whose name says it happens *after* the event. Rule: for every feature ask **"at the moment I score this payment, is this value already known?"** Fix: drop it, or recompute features as of the decision time (see the as-of discussion in the pandas lesson of the same day). Keep the label's data (chargebacks) separate from features.

### Warning 5: probabilities from an uncalibrated model used as probabilities

Shown in 3.3: a class-weighted model's output is a score, not a probability. If you multiply it by a loss amount, you overestimate expected loss by a large factor. **Fix:** calibrate on a held-out set and check a reliability table.

### Warning 6: trusting the "top feature" of a correlated set

Shown in 3.6: the importance of a concept is split across duplicates, so rankings can mislead. **Fix:** cluster correlated features, use grouped permutation importance, or drop duplicates.

## 3.8 Delayed labels and monitoring beyond accuracy

In fraud and credit, the label arrives late: a chargeback can take weeks, a default months. Two consequences:

1. **Recent data has immature labels.** If you compute the fraud rate on last week's payments today, it will look lower than it is because many frauds have not been reported yet. Training on that data teaches the model that recent patterns are safe.
2. **Monitoring must work without labels** for weeks: watch input and score distributions and alert volumes; add label-based metrics when they mature.

```python
rng = np.random.default_rng(37)
weeks, per_week = 12, 20_000
true_rate = 0.02
wk = np.repeat(np.arange(weeks), per_week)
is_f = rng.random(weeks * per_week) < true_rate
delay_days = rng.exponential(12.0, weeks * per_week)                 # days until the chargeback is filed
tx_day = wk * 7 + rng.integers(0, 7, weeks * per_week)
today = weeks * 7                                                     # we look at the data on day 84
reported = is_f & (tx_day + delay_days <= today)
tbl = pd.DataFrame({"week": wk, "true_rate": is_f, "observed_rate": reported}).groupby("week").mean().round(4)
print(tbl.tail(6).T)

mature_before = today - 45
ok_weeks = tbl.index[(tbl.index * 7 + 6) <= mature_before]
print("weeks safe to use for training labels (all payments at least 45 days old):", list(ok_weeks))
```

<!-- output -->
```text
week               6       7       8       9       10      11
true_rate      0.0204  0.0196  0.0198  0.0214  0.0188  0.0205
observed_rate  0.0196  0.0189  0.0174  0.0163  0.0104  0.0054
weeks safe to use for training labels (all payments at least 45 days old): [0, 1, 2, 3, 4]
```

The `true_rate` is the same every week (about 2 percent), but the `observed_rate` falls to 0.0054 for the most recent week (week 11), simply because the chargebacks have not arrived. The fix is a **label maturity window**: only train and evaluate on payments old enough that most labels have arrived, and for evaluation of the newest data use proxies (analyst decisions, early indicators).

**Monitoring beyond accuracy.** Besides accuracy-type metrics once labels mature, track: input drift per feature, score drift, the alert rate (flags per day), precision of reviewed alerts, calibration, latency and the data pipeline itself (null rates). A common drift measure is the **population stability index (PSI)** between a reference sample and a current sample, using bins from the reference:

```python
def psi(reference, current, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))

rng = np.random.default_rng(41)
ref = rng.normal(0, 1, 20_000)
print("PSI same distribution :", round(psi(ref, rng.normal(0, 1, 20_000)), 4))
print("PSI mean shifted +0.3 :", round(psi(ref, rng.normal(0.3, 1, 20_000)), 4))
print("PSI mean shifted +1.0 :", round(psi(ref, rng.normal(1.0, 1, 20_000)), 4))
```

<!-- output -->
```text
PSI same distribution : 0.0006
PSI mean shifted +0.3 : 0.0865
PSI mean shifted +1.0 : 0.9026
```

A commonly quoted rule of thumb is that PSI under about 0.1 is stable, 0.1 to 0.25 is a moderate shift and above 0.25 a major one; it is a heuristic, not a law, so treat it as a trigger for investigation, not an automatic verdict.

## 3.9 When to prefer a simple model

Prefer the simpler model when it is within noise of the complex one, because simple models are cheaper to run, easier to explain to regulators and reviewers, less likely to overfit, easier to monitor and to debug. Move to a complex model when the gain is real (by a time-based holdout), the data is large, and the interactions matter. A good habit: always start with a baseline (a constant, the prior rate, a one-feature rule, then regularised logistic regression) and report the gain of each step over the previous one.

```python
rows = []
for n_train in [60, 200, 1000]:
    g = np.random.default_rng(100 + n_train)
    X_all = g.normal(size=(n_train + 2000, 6))
    z = -0.5 + X_all[:, 0] - 0.8 * X_all[:, 1] + 0.5 * X_all[:, 2]
    y_all = (g.random(len(z)) < sigmoid(z)).astype(int)
    trn, tst = slice(0, n_train), slice(n_train, None)
    w, b = fit_logreg(X_all[trn], y_all[trn], l2=0.01)
    t = fit_tree(X_all[trn], y_all[trn].astype(float), 6, 3)
    rows.append({"n_train": n_train, "logistic_AUC": round(roc_auc(y_all[tst], X_all[tst] @ w + b), 3),
                 "tree_AUC": round(roc_auc(y_all[tst], predict_tree(t, X_all[tst])), 3)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
 n_train  logistic_AUC  tree_AUC
      60         0.777     0.637
     200         0.786     0.649
    1000         0.789     0.697
```

When the true relationship is simple, the linear model is better at every training size here (0.777 vs 0.637 at n = 60, still 0.789 vs 0.697 at n = 1000), and the extra flexibility of the tree buys nothing.

## 3.10 Questions to ask before modelling

- What decision will the score drive, and what do a false positive and a false negative cost?
- What is the prevalence, and how long do labels take to arrive?
- At prediction time, which of these columns are known? (Leakage check on every feature.)
- Is the data time-ordered, or grouped by customer/device? (Split design.)
- What is the baseline to beat, and what is the capacity of the review team?
- How will we monitor it when labels are late?

## Level 3 self-check

- Can you design a split for a payments model (time order, repeated customers, label delay) and defend it?
- Can you read a learning curve and say whether to collect data, simplify, or add features?
- Can you explain what calibration is, when it matters, and how to fix it?
- Can you pick a threshold from costs and from review capacity, and say which one you would present?
- Can you explain why the best of many validation scores is biased, and the procedure that avoids it?
- Can you find a target-leakage feature by name, by single-feature AUC and by "too good" results?

---

# Say it out loud (60-90 seconds)

Four spoken answers, each about 60 seconds. Practise them until they sound like you.

**1. Bias and variance.** "Error on new data splits into bias squared, variance, and irreducible noise. Bias is being consistently wrong, because the model is too simple: a straight line through a curve. Variance is how much the fitted model changes when the training sample changes, which happens when the model is too flexible: a degree-nine polynomial through twenty points. The diagnostic is the gap: high bias means train and validation error are both high; high variance means train error is low and validation error is much higher. For bias I use a richer model or better features; for variance I use more data, regularization, bagging, or a simpler model. A learning curve tells me which situation I am in before I spend time tuning."

**2. L1 versus L2.** "Both add a penalty on the weights to keep the model simple. L2 penalises squared weights, so it shrinks everything smoothly but rarely to exactly zero, and it handles correlated features by sharing weight among them. L1 penalises absolute values, which has a constant push toward zero, so it produces sparse models with exact zeros, which is feature selection built in, but with correlated features it picks one arbitrarily. In Bayesian terms L2 is a Gaussian prior and L1 is a Laplace prior. Elastic net mixes the two. Features must be standardised first, using statistics from the training data only, and the strength is a hyperparameter I choose with cross-validation, never on the test set."

**3. Metric for rare fraud.** "Accuracy is useless at one fraud in a hundred, because predicting never-fraud scores ninety-nine percent. I would report precision and recall at the operating threshold, and PR-AUC with the prevalence next to it, because the PR-AUC of a random model equals the prevalence, so the number is only meaningful against that baseline. ROC-AUC can look excellent because the false-positive rate hides absolute volumes. The threshold comes from costs and review capacity: I would show the team how many alerts a day and how much fraud we catch at each threshold, and I would check calibration if we use the probability in money terms. Finally I would split by time, because fraud drifts, and plan for labels arriving late."

**4. Leakage.** "Leakage is when the model sees information during training that it will not have at prediction time, so offline results are better than reality. I look for three kinds. Target leakage: a feature that is a consequence of the label, such as hours until chargeback. Contamination: fitting scalers, encoders or imputers on all the data, duplicates across the split, tuning on the test set. Temporal leakage: random splits on time-ordered data. My checks: for each feature ask whether it is known at decision time; compute features as of the prediction date; fit every transformation inside the training fold; split by time or by customer; and be suspicious of any result that is too good, for example a single feature with an AUC near one."

---

# Practice ladder

## Easy 1: precision, recall, F1 from a confusion matrix

A fraud model flagged 40 payments. 10 were really fraud. There were 25 frauds in total. Compute precision, recall, F1 and the accuracy if there are 10,000 payments in total.

<details>
<summary>Solution</summary>

```python
tp_e, flagged_e, positives_e, total_e = 10, 40, 25, 10_000
fp_e = flagged_e - tp_e
fn_e = positives_e - tp_e
tn_e = total_e - tp_e - fp_e - fn_e
precision_e = tp_e / (tp_e + fp_e)
recall_e = tp_e / (tp_e + fn_e)
f1_e = 2 * precision_e * recall_e / (precision_e + recall_e)
accuracy_e = (tp_e + tn_e) / total_e
print(dict(tp=tp_e, fp=fp_e, fn=fn_e, tn=tn_e, precision=precision_e, recall=recall_e, f1=round(f1_e, 4), accuracy=accuracy_e))
assert (tp_e, fp_e, fn_e, tn_e) == (10, 30, 15, 9945)
assert precision_e == 0.25 and recall_e == 0.4
assert abs(f1_e - 2 * 0.25 * 0.4 / 0.65) < 1e-12
```

<!-- output -->
```text
{'tp': 10, 'fp': 30, 'fn': 15, 'tn': 9945, 'precision': 0.25, 'recall': 0.4, 'f1': 0.3077, 'accuracy': 0.9955}
```

Accuracy is 0.9955 even though the model misses 60 percent of fraud, which is why accuracy is not the headline.

</details>

## Easy 2: spot the regime from the numbers

A model has training error 0.02 and validation error 0.35. Another has training error 0.40 and validation error 0.42. Classify each as high bias or high variance and give one action each. Then verify the idea with polynomial degrees 1 and 9 on fresh data.

<details>
<summary>Solution</summary>

```python
def regime(train_err, val_err, gap_ratio=3.0, high=0.2):
    if val_err > gap_ratio * max(train_err, 1e-9) and val_err > high:
        return "high variance (overfit): more data, regularize, simplify"
    if train_err > high and val_err > high:
        return "high bias (underfit): richer model, better features"
    return "ok"

print(regime(0.02, 0.35))
print(regime(0.40, 0.42))

g_e2 = np.random.default_rng(55)
x_a, y_a = make_xy(g_e2, 20)
x_b, y_b = make_xy(g_e2, 2000)
for d in (1, 9):
    p_e2 = Polynomial.fit(x_a, y_a, d)
    print(d, "train", round(mse(p_e2(x_a), y_a), 3), "val", round(mse(p_e2(x_b), y_b), 3))
assert regime(0.02, 0.35).startswith("high variance")
assert regime(0.40, 0.42).startswith("high bias")
```

<!-- output -->
```text
high variance (overfit): more data, regularize, simplify
high bias (underfit): richer model, better features
1 train 0.393 val 0.343
9 train 0.031 val 0.203
```

</details>

## Medium 1: PR-AUC baseline equals prevalence

Show with random scores at three prevalences (1, 5 and 30 percent) that the average precision of a random model is about the prevalence, and that ROC-AUC is about 0.5 in all three.

<details>
<summary>Solution</summary>

```python
rows_m1 = []
for prev in (0.01, 0.05, 0.30):
    g_m1 = np.random.default_rng(int(prev * 1000))
    y_m1 = (g_m1.random(200_000) < prev).astype(int)
    s_m1 = g_m1.random(200_000)
    ap_m1 = average_precision(y_m1, s_m1)
    auc_m1 = roc_auc(y_m1, s_m1)
    rows_m1.append({"prevalence": round(y_m1.mean(), 4), "random_PR_AUC": round(ap_m1, 4), "random_ROC_AUC": round(auc_m1, 3)})
    assert abs(ap_m1 - y_m1.mean()) < 0.01 and abs(auc_m1 - 0.5) < 0.01
print(pd.DataFrame(rows_m1).to_string(index=False))
```

<!-- output -->
```text
 prevalence  random_PR_AUC  random_ROC_AUC
     0.0099         0.0098           0.503
     0.0500         0.0491           0.493
     0.3006         0.2996           0.499
```

</details>

## Medium 2: stratified folds on a rare label

Write a function that returns k stratified folds, then prove that every fold has at least one positive when there are 10 positives in 300 rows and k = 5, and that every row appears in exactly one fold.

<details>
<summary>Solution</summary>

```python
def strat_folds(labels_m2, k, seed):
    g = np.random.default_rng(seed)
    out = [[] for _ in range(k)]
    for cls in np.unique(labels_m2):
        idx = g.permutation(np.where(labels_m2 == cls)[0])
        for i, chunk in enumerate(np.array_split(idx, k)):
            out[i].extend(chunk.tolist())
    return [np.array(sorted(f)) for f in out]

labels_m2 = np.zeros(300, dtype=int)
labels_m2[np.random.default_rng(0).choice(300, 10, replace=False)] = 1
folds_m2 = strat_folds(labels_m2, 5, 1)
counts_m2 = [int(labels_m2[f].sum()) for f in folds_m2]
print("positives per fold:", counts_m2, "| fold sizes:", [len(f) for f in folds_m2])
assert all(c >= 1 for c in counts_m2)
all_idx = np.concatenate(folds_m2)
assert len(all_idx) == 300 and len(set(all_idx.tolist())) == 300
```

<!-- output -->
```text
positives per fold: [2, 2, 2, 2, 2] | fold sizes: [60, 60, 60, 60, 60]
```

</details>

## Senior 1: catch a leaky feature with a screen

Build a table with 5 honest features and one leaky one (a noisy copy of the label). Write a function that returns the single-feature ROC-AUC (as max(auc, 1 - auc)) for each column and flags anything above 0.95. Show the model score with and without the flagged column.

<details>
<summary>Solution</summary>

```python
g_s1 = np.random.default_rng(77)
n_s1 = 6000
Xh = g_s1.normal(size=(n_s1, 5))
y_s1 = (g_s1.random(n_s1) < sigmoid(-1 + 0.8 * Xh[:, 0] + 0.5 * Xh[:, 1])).astype(int)
leak_col = y_s1 + g_s1.normal(0, 0.05, n_s1)                  # recorded after the outcome
names_s1 = ["f0", "f1", "f2", "f3", "f4", "after_outcome"]
M_s1 = np.c_[Xh, leak_col]

def screen_columns(M, y, names, limit=0.95):
    report = {}
    for j, nm_ in enumerate(names):
        a_ = roc_auc(y, M[:, j])
        report[nm_] = round(max(a_, 1 - a_), 3)
    flagged = [k_ for k_, v_ in report.items() if v_ > limit]
    return report, flagged

report_s1, flagged_s1 = screen_columns(M_s1, y_s1, names_s1)
print(report_s1)
print("flagged:", flagged_s1)
assert flagged_s1 == ["after_outcome"]

tr_s1 = np.arange(n_s1) < 4000
Zs1 = (M_s1 - M_s1[tr_s1].mean(axis=0)) / M_s1[tr_s1].std(axis=0)
keep = [i for i, nm_ in enumerate(names_s1) if nm_ not in flagged_s1]
for label, cols in [("all columns", list(range(6))), ("flagged column removed", keep)]:
    w_, b_ = fit_logreg(Zs1[tr_s1][:, cols], y_s1[tr_s1], iters=1500)
    print(label, round(roc_auc(y_s1[~tr_s1], Zs1[~tr_s1][:, cols] @ w_ + b_), 3))
```

<!-- output -->
```text
{'f0': 0.683, 'f1': 0.603, 'f2': 0.507, 'f3': 0.504, 'f4': 0.507, 'after_outcome': 1.0}
flagged: ['after_outcome']
all columns 1.0
flagged column removed 0.712
```

</details>

## Senior 2: a leak-free tuning procedure

You have a regularization strength to choose from {0, 0.01, 0.1, 1}. Write the full procedure: split into train and test, choose the strength by 5-fold stratified cross-validation inside train, refit on all of train, score on test once. Compare the CV estimate of the chosen setting with the test score.

<details>
<summary>Solution</summary>

```python
g_s2 = np.random.default_rng(88)
n_s2 = 3000
X_s2 = g_s2.normal(size=(n_s2, 8))
y_s2 = (g_s2.random(n_s2) < sigmoid(-1.5 + 1.0 * X_s2[:, 0] - 0.7 * X_s2[:, 1] + 0.4 * X_s2[:, 2])).astype(int)
tr_s2, te_s2 = np.arange(n_s2) < 2000, np.arange(n_s2) >= 2000
Xtr_s2, ytr_s2 = X_s2[tr_s2], y_s2[tr_s2]
Xte_s2, yte_s2 = X_s2[te_s2], y_s2[te_s2]

folds_s2 = strat_folds(ytr_s2, 5, 3)
cv_results = {}
for l2_s2 in (0.0, 0.01, 0.1, 1.0):
    fold_scores = []
    for k_ in range(5):
        va_idx = folds_s2[k_]
        tr_idx = np.concatenate([folds_s2[j] for j in range(5) if j != k_])
        m_, s_ = Xtr_s2[tr_idx].mean(axis=0), Xtr_s2[tr_idx].std(axis=0)     # scaler fitted inside the fold
        w_, b_ = fit_logreg((Xtr_s2[tr_idx] - m_) / s_, ytr_s2[tr_idx], l2=l2_s2, iters=1500)
        fold_scores.append(roc_auc(ytr_s2[va_idx], ((Xtr_s2[va_idx] - m_) / s_) @ w_ + b_))
    cv_results[l2_s2] = round(float(np.mean(fold_scores)), 4)
print("CV AUC by strength:", cv_results)
best_l2 = max(cv_results, key=cv_results.get)

m_all, s_all = Xtr_s2.mean(axis=0), Xtr_s2.std(axis=0)
w_f, b_f = fit_logreg((Xtr_s2 - m_all) / s_all, ytr_s2, l2=best_l2, iters=1500)
test_auc = roc_auc(yte_s2, ((Xte_s2 - m_all) / s_all) @ w_f + b_f)
print("The four CV scores are within 0.001 of each other: when the choice does not matter, pick the simplest/most regularised. Here we just take the max.")
print("chosen l2:", best_l2, "| CV estimate:", cv_results[best_l2], "| one-shot test AUC:", round(test_auc, 4))
assert abs(test_auc - cv_results[best_l2]) < 0.05
```

<!-- output -->
```text
CV AUC by strength: {0.0: 0.7907, 0.01: 0.7906, 0.1: 0.7903, 1.0: 0.7901}
The four CV scores are within 0.001 of each other: when the choice does not matter, pick the simplest/most regularised. Here we just take the max.
chosen l2: 0.0 | CV estimate: 0.7907 | one-shot test AUC: 0.7805
```

</details>

## Explain it to an interviewer

Prompt: "Our fraud model has 99.9 percent accuracy and ROC-AUC 0.97 on a random split. Is it good?" A strong answer: no conclusion yet. Ask for the prevalence (accuracy is dominated by the negative class, and a random model's PR-AUC equals the prevalence). Ask how the split was made (time-ordered data needs a time split; repeated customers need grouped splits). Ask whether any feature is known only after the label. Ask for PR-AUC, recall at the review capacity, and calibration. Then propose the evaluation you would trust: a time-forward holdout with matured labels, a locked test set, and a baseline.

---

# Cheat sheet

- Error = bias^2 + variance + noise. Underfit: train and val both high (add capacity). Overfit: train low, val high (more data, regularize, simplify).
- Learning curve: plateau high = bias; big shrinking gap = variance.
- L2: shrinks, rarely exactly zero, Gaussian prior. L1: exact zeros, Laplace prior, arbitrary among correlated features. Elastic net = both. Scale first (fit scaler on train only). `C` is the inverse of strength.
- Precision = TP/(TP+FP). Recall = TP/(TP+FN). F-beta: beta > 1 favours recall.
- Rare events: not accuracy. PR-AUC baseline = prevalence. ROC-AUC baseline = 0.5. Quote the prevalence.
- Ranking metrics are threshold-free; thresholds come from costs and capacity. Rule for calibrated p: flag when p > cost_fp / (cost_fp + cost_fn).
- Calibration: reliability table, Brier score, Platt or isotonic fit on a separate set. Ranking is unchanged by monotone calibration.
- Leakage: target (feature known after label), contamination (fit anything on all data, tune on test), temporal (random split of time data). Test: "is it known at decision time?".
- Splits: time-based for drift, grouped when rows share an entity, stratified for rare labels. CV for choosing, test set once.
- Bagging: average deep trees (cuts variance). Boosting: add shallow trees sequentially (cuts bias, tune rounds).
- Linear: stable, little data, needs scaling. Trees: interactions, no scaling, high variance alone.
- Encoding: one-hot (low cardinality), ordinal only if ordered, target encoding only out-of-fold, always an `OTHER` bucket.
- Missing: ask why; impute with train medians; add a missing flag.
- Tuning: the best of many noisy scores is biased. Nested CV for small data. Count configurations tried.
- Importance: correlated features share credit; permutation importance understates duplicates; importance is not causation.
- Delayed labels: use a maturity window. Monitor PSI, score drift and alert rate until labels arrive.
- Prefer the simplest model that is within noise of the best.

## Optional: the same ideas in scikit-learn (verified with scikit-learn 1.9.1 in a scratch environment; not executed in this lesson's environment)

```python
# skip
# Optional: scikit-learn equivalents. Ran without warnings on synthetic data with scikit-learn 1.9.1.
# Older versions use penalty="l1", solver="liblinear" instead of l1_ratio=1.0, solver="saga".
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score

model = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="saga", C=0.5))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, scoring="average_precision")
```
