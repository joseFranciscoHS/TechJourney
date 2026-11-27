# Lesson: core statistics - distributions, the central limit theorem, confidence intervals, bootstrap, rank tests and multiple testing

This lesson is self-contained. You do not need any other file to follow it. Everything is simulated or computed with NumPy and the Python standard library (there is no SciPy in the repository environment), and every number shown was produced by running the code with fixed seeds. Where a textbook would look a value up in a table (such as a t critical value), we compute it ourselves.

**Who it is for:** you, preparing for the statistics part of a data-science interview, including the timed online test with several multiple-choice statistics questions. It starts from "what is a distribution" and ends with how a senior person chooses between a t-test, a bootstrap and a rank test, and how they avoid fooling themselves when running many tests.

**Example world:** a payments and banking app. We look at **transaction amounts**, **session durations** (time spent in the app) and **click counts** (taps on a screen in a session).

## Why this gets asked

Statistics questions test whether you can reason about uncertainty without a calculator. A strong answer:

1. Names the distribution that fits the data and its shape ("durations are right-skewed, so the mean is above the median").
2. States the assumption behind a method and when it fails ("the normal approximation to the binomial needs np and n(1-p) both at least about 10").
3. Separates the standard deviation (spread of the data) from the standard error (uncertainty of an estimate).
4. Knows the cost of error types ("a type I error is a false alarm, a type II error is a missed effect").
5. Checks a claim with a quick simulation instead of trusting memory.

## Glossary (read once, refer back)

- **Population / sample:** the whole group we care about / the rows we actually observed.
- **Mean / median / mode:** the average / the middle value after sorting / the most common value.
- **Variance / standard deviation (SD):** average squared distance from the mean / its square root. The **sample** version divides by `n - 1`.
- **Distribution:** a description of how likely different values are.
- **Normal (Gaussian) distribution:** the bell curve, defined by a mean and an SD.
- **Binomial(n, p):** the number of successes in `n` independent yes/no trials, each with probability `p`.
- **Poisson(lambda):** the number of events in a fixed window when events occur independently at an average rate `lambda`. Its mean and variance are both `lambda`.
- **Skewness:** asymmetry. Right-skewed means a long tail towards large values.
- **Central limit theorem (CLT):** averages of many independent draws are approximately normal, whatever the original shape (given finite variance).
- **Standard error (SE):** the SD of an estimate across repeated samples. For a mean: `SD / sqrt(n)`.
- **Confidence interval (CI):** a range computed so that, across repeated samples, a stated fraction (95 percent) of such intervals contain the true value.
- **z and t:** standardised statistics. z uses the known SD and the normal curve; t uses the estimated SD and the slightly wider t curve (heavier tails, more so for small samples).
- **Degrees of freedom (df):** roughly `n - 1` for one sample; controls the shape of the t curve.
- **Null hypothesis (H0):** the "no effect" claim. **p-value:** the probability, if H0 were true, of a result at least as extreme as the one observed.
- **Type I error (alpha):** rejecting H0 when it is true (false alarm). **Type II error (beta):** failing to reject H0 when an effect exists (miss). **Power:** `1 - beta`.
- **Bootstrap:** resampling your own data with replacement to approximate the sampling distribution of any statistic.
- **Rank test (non-parametric):** a test using the order of values rather than their size. **Mann-Whitney U** compares two groups this way.
- **Outlier / winsorizing:** an extreme value / capping values at chosen percentiles.
- **Multiple testing:** running many tests inflates false positives. **Bonferroni** and **Benjamini-Hochberg (BH)** are corrections.
- **FWER / FDR:** the probability of at least one false positive / the expected share of false positives among the discoveries.

---

# Level 1: Foundations

Goal: summaries of a sample, the shapes of the normal, binomial, Poisson and right-skewed distributions, and the central limit theorem seen in a simulation.

## 1.1 Mean, median, variance by hand

Seven card payments (in euros), including one large purchase:

```python
import math
import numpy as np
import pandas as pd

amounts = np.array([12.0, 15.0, 9.0, 11.0, 14.0, 10.0, 130.0])
n = len(amounts)
mean = amounts.mean()
median = np.median(amounts)
dev = amounts - mean
var_pop = (dev**2).sum() / n
var_sample = (dev**2).sum() / (n - 1)
print("n:", n, "| mean:", round(mean, 2), "| median:", median)
print("population variance:", round(var_pop, 1), "| sample variance (n-1):", round(var_sample, 1))
print("sample SD:", round(math.sqrt(var_sample), 2), "| NumPy ddof=1 agrees:", bool(np.isclose(amounts.std(ddof=1), math.sqrt(var_sample))))
print("without the 130: mean", round(amounts[:-1].mean(), 2), "| median", np.median(amounts[:-1]))
```

<!-- output -->
```text
n: 7 | mean: 28.71 | median: 12.0
population variance: 1713.6 | sample variance (n-1): 1999.2
sample SD: 44.71 | NumPy ddof=1 agrees: True
without the 130: mean 11.83 | median 11.5
```

Hand check. The sum is `12+15+9+11+14+10+130 = 201`, so the mean is `201/7 = 28.71`. Sorted, the values are 9, 10, 11, 12, 14, 15, 130 and the middle (fourth) is 12. One large payment drags the mean from about 11.8 to 28.7 but moves the median only from 11.5 to 12: the **median is robust, the mean is not**. Divide by `n - 1` for a sample variance (we estimated the mean from the same data, so the deviations are slightly too small on average); NumPy's default `ddof=0` divides by `n`, which is a classic trap.

## 1.2 The shapes to recognise

**Normal.** Symmetric bell. About 68 percent of values lie within one SD of the mean, 95 percent within two (1.96 to be exact), 99.7 percent within three.

```python
rng = np.random.default_rng(0)
z = rng.normal(0, 1, 200_000)
for k in (1, 2, 3):
    print(f"within {k} SD: {np.mean(np.abs(z) < k):.4f}")
print("exactly 1.96 SD:", round(float(np.mean(np.abs(z) < 1.96)), 4))
```

<!-- output -->
```text
within 1 SD: 0.6820
within 2 SD: 0.9545
within 3 SD: 0.9971
exactly 1.96 SD: 0.9498
```

**Binomial(n, p).** Count of successes. Mean `np`, variance `np(1-p)`. Shape: symmetric when `p = 0.5`, right-skewed when `p` is small (most trials fail, a long tail of larger counts), left-skewed when `p` is large. Skewness is `(1 - 2p) / sqrt(np(1-p))`.

```python
def binom_pmf(k, n_, p):
    return math.comb(n_, k) * p**k * (1 - p) ** (n_ - k)

rows = []
for p in (0.1, 0.5, 0.9):
    pm = [binom_pmf(k, 10, p) for k in range(11)]
    mean_ = sum(k * q for k, q in enumerate(pm))
    sk = (1 - 2 * p) / math.sqrt(10 * p * (1 - p))
    mode = int(np.argmax(pm))
    rows.append({"p": p, "mean": round(mean_, 2), "mode": mode, "P(X=0)": round(pm[0], 3), "P(X=10)": round(pm[10], 3), "skewness": round(sk, 2)})
print(pd.DataFrame(rows).to_string(index=False))
print("Binomial(10, 0.3) pmf:", [round(binom_pmf(k, 10, 0.3), 3) for k in range(11)])
```

<!-- output -->
```text
  p  mean  mode  P(X=0)  P(X=10)  skewness
0.1   1.0     1   0.349    0.000      0.84
0.5   5.0     5   0.001    0.001      0.00
0.9   9.0     9   0.000    0.349     -0.84
Binomial(10, 0.3) pmf: [0.028, 0.121, 0.233, 0.267, 0.2, 0.103, 0.037, 0.009, 0.001, 0.0, 0.0]
```

With `p = 0.1` the pile of probability sits at 0 and 1 with a tail to the right (positive skewness); with `p = 0.9` it is the mirror image. Only `p = 0.5` is symmetric. A common exam question is "which histogram is Binomial(10, 0.1)?": the one that is tallest at 0 or 1 and has a tail to the right.

**Poisson(lambda).** Counts of rare, independent events in a window (taps per session, fraud alerts per hour). Mean = variance = `lambda`. For small `lambda` it is right-skewed; for large `lambda` it looks normal.

```python
def poisson_pmf(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)

print("Poisson(3) pmf:", [round(poisson_pmf(k, 3), 3) for k in range(10)])
sim = rng.poisson(3, 200_000)
print("simulated mean and variance:", round(sim.mean(), 3), round(sim.var(), 3))
print("Poisson approximates Binomial(1000, 0.003): ", round(poisson_pmf(2, 3), 4), "vs", round(binom_pmf(2, 1000, 0.003), 4))
```

<!-- output -->
```text
Poisson(3) pmf: [0.05, 0.149, 0.224, 0.224, 0.168, 0.101, 0.05, 0.022, 0.008, 0.003]
simulated mean and variance: 3.003 2.999
Poisson approximates Binomial(1000, 0.003):  0.224 vs 0.2242
```

**Right-skewed durations.** Time spent in an app, waiting times and amounts are bounded below by 0 and have a long right tail (a few people stay for hours). A lognormal (the logarithm is normal) is a common model. The mean exceeds the median, and often most people are *below* the mean.

```python
dur = rng.lognormal(mean=math.log(4.0), sigma=0.9, size=100_000)   # minutes per session
print("mean:", round(dur.mean(), 2), "| median:", round(float(np.median(dur)), 2), "| share of sessions below the mean:", round(float(np.mean(dur < dur.mean())), 3))
print("theory: median = 4.0, mean = 4 * exp(0.9^2 / 2) =", round(4 * math.exp(0.9**2 / 2), 2))
print("percentiles 50/90/99:", np.round(np.percentile(dur, [50, 90, 99]), 1))
```

<!-- output -->
```text
mean: 6.01 | median: 4.01 | share of sessions below the mean: 0.675
theory: median = 4.0, mean = 4 * exp(0.9^2 / 2) = 6.0
percentiles 50/90/99: [ 4.  12.7 32.7]
```

The median is 4 minutes by construction; the mean is about 6; two thirds of sessions are shorter than the mean. This is the answer to the interview question "what does the distribution of time spent look like, and which summary do you report?": right-skewed, report the median and percentiles, and take care with means.

## 1.3 The central limit theorem in a simulation

The CLT says the **average** of many independent draws is close to normal, even if single draws are far from normal. We start with a very skewed distribution (exponential, like waiting times) and look at the shape of the sample mean as the sample size `n` grows.

```python
def skew(x):
    x = np.asarray(x, dtype=float)
    return float(((x - x.mean()) ** 3).mean() / x.std() ** 3)

rng = np.random.default_rng(1)
rows = []
for n_ in (1, 2, 5, 30, 200):
    means = rng.exponential(scale=1.0, size=(20_000, n_)).mean(axis=1)
    rows.append({"n": n_, "mean_of_means": round(means.mean(), 3), "sd_of_means": round(means.std(), 3), "theory_sd_1/sqrt(n)": round(1 / math.sqrt(n_), 3), "skewness": round(skew(means), 2)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
  n  mean_of_means  sd_of_means  theory_sd_1/sqrt(n)  skewness
  1          0.997        0.996                1.000      1.96
  2          0.996        0.700                0.707      1.43
  5          0.994        0.446                0.447      0.88
 30          0.998        0.182                0.183      0.38
200          1.001        0.071                0.071      0.16
```

Read it. The exponential(1) has mean 1, SD 1 and skewness 2 (the `n = 1` row). As `n` grows: the mean of the sample means stays at 1 (the sample mean is unbiased), the SD of the sample means shrinks like `1/sqrt(n)` (matching the theory column), and the skewness falls towards 0, which is the bell shape. Two lessons: (1) averages are more normal than the data; (2) quadrupling the sample size only halves the spread of the mean. How large must `n` be? It depends on the skew: 30 is a rule of thumb for mild skew, but for strongly skewed or heavy-tailed data much more is needed (Level 2).

## Level 1 self-check

- Can you compute mean, median and sample variance from seven numbers, and say why `n - 1`?
- Can you state which of the mean and median is robust, and why?
- Can you say the shape of Binomial(10, 0.1), Binomial(10, 0.5), Poisson(3) and a session-duration distribution?
- Can you say what the CLT claims, and show with a simulation that the SD of a mean is `SD / sqrt(n)`?

---

# Level 2: Working practitioner

Goal: standard errors and confidence intervals, t versus z, type I and II errors and power, when the normal approximation to the binomial works and when it fails, and right-skewed data (mean versus median, log transform, outliers).

## 2.1 Tools: a normal and a t distribution, built by hand

We need the normal CDF (via `math.erf`) and the t distribution (density from the gamma function, CDF by numerical integration, quantiles by bisection). These are short and let us see exactly what a "critical value" is.

```python
def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def norm_ppf(p, lo=-12.0, hi=12.0):
    for _ in range(100):
        mid = (lo + hi) / 2
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def t_pdf(x, df):
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    return c * (1 + np.asarray(x) ** 2 / df) ** (-(df + 1) / 2)

def t_cdf(x, df):
    grid = np.linspace(0, abs(x), 2001)
    half = float(np.trapezoid(t_pdf(grid, df), grid))
    return 0.5 + half if x >= 0 else 0.5 - half

def t_ppf(p, df, lo=0.0, hi=200.0):
    for _ in range(60):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

print("z critical for 95% two-sided:", round(norm_ppf(0.975), 3))
print({df: round(t_ppf(0.975, df), 3) for df in (2, 5, 9, 29, 100)})
```

<!-- output -->
```text
z critical for 95% two-sided: 1.96
{2: 4.303, 5: 2.571, 9: 2.262, 29: 2.045, 100: 1.984}
```

The familiar numbers appear: 1.960 for the normal, and t critical values that are larger for small samples (4.303 with 2 degrees of freedom, 2.262 with 9, 2.045 with 29) and approach 1.96 as df grows. The larger value is the price of having estimated the SD from few points.

## 2.2 Standard deviation versus standard error

- The **SD** describes how spread out individual values are.
- The **SE** describes how uncertain the *average* is: `SE = SD / sqrt(n)`.

More data does not change the SD (it only estimates it better); it shrinks the SE.

```python
rng = np.random.default_rng(2)
pop = rng.normal(50, 10, 1_000_000)           # population: mean 50, SD 10
for n_ in (25, 100, 400):
    sample = rng.choice(pop, n_, replace=False)
    print(f"n={n_:>3}: sample SD = {sample.std(ddof=1):5.2f} | SE of mean = {sample.std(ddof=1) / math.sqrt(n_):5.2f}")
```

<!-- output -->
```text
n= 25: sample SD = 11.68 | SE of mean =  2.34
n=100: sample SD =  9.22 | SE of mean =  0.92
n=400: sample SD =  9.90 | SE of mean =  0.50
```

The sample SD stays near 10 (11.7, 9.2, 9.9; it is itself an estimate) while the SE falls from 2.34 to 0.92 to 0.50. If an interviewer asks "which should I report as the uncertainty of the average basket size?", the answer is the SE (or a CI), not the SD.

## 2.3 Confidence intervals: z versus t

A 95 percent CI for a mean is `mean +- critical * SE`. Use the **t** critical value when the SD is estimated from the sample (nearly always); z is only appropriate when the SD is known or `n` is large (t and z are then almost equal).

```python
sample = np.array([4.1, 5.3, 3.8, 6.0, 4.9, 5.5, 4.4, 5.1])       # 8 session durations in minutes, roughly symmetric
m, s, n_ = sample.mean(), sample.std(ddof=1), len(sample)
se = s / math.sqrt(n_)
z_crit, t_crit = norm_ppf(0.975), t_ppf(0.975, n_ - 1)
print(f"mean {m:.3f}, SD {s:.3f}, SE {se:.3f}")
print(f"z interval: ({m - z_crit * se:.3f}, {m + z_crit * se:.3f}) width {2 * z_crit * se:.3f}")
print(f"t interval: ({m - t_crit * se:.3f}, {m + t_crit * se:.3f}) width {2 * t_crit * se:.3f}  (t critical {t_crit:.3f})")
```

<!-- output -->
```text
mean 4.887, SD 0.743, SE 0.263
z interval: (4.372, 5.403) width 1.030
t interval: (4.266, 5.509) width 1.243  (t critical 2.365)
```

With 8 points the t interval is wider (t critical 2.365 against 1.96). What does "95 percent" mean? Not "there is a 95 percent probability that the true mean is in this particular interval". It means: if we repeated the sampling and the interval construction many times, about 95 percent of the intervals would contain the true mean. We can verify that by simulation, and also check which interval type delivers it at small `n`:

```python
rng = np.random.default_rng(3)
true_mean, true_sd, n_ = 5.0, 1.0, 8
tcrit = t_ppf(0.975, n_ - 1)
hit_t = hit_z = 0
reps = 20_000
for _ in range(reps):
    x = rng.normal(true_mean, true_sd, n_)
    se_ = x.std(ddof=1) / math.sqrt(n_)
    hit_t += abs(x.mean() - true_mean) <= tcrit * se_
    hit_z += abs(x.mean() - true_mean) <= 1.96 * se_
print("coverage of the t interval (nominal 0.95):", round(hit_t / reps, 4))
print("coverage of the z interval at n=8        :", round(hit_z / reps, 4))
```

<!-- output -->
```text
coverage of the t interval (nominal 0.95): 0.951
coverage of the z interval at n=8        : 0.9108
```

The t interval covers about 95 percent; the z interval used with only 8 points covers noticeably less (about 91 percent), so it is too narrow.

### Warning 1: reading a 95% CI as "95% probability for this interval"

The wrong reading changes decisions: people assume that two overlapping intervals mean "no difference" or that a single interval holds the truth with 95 percent probability. The simulation above shows what the 95 really means (the long-run hit rate of the procedure). In any one run the interval either contains the truth or it does not. **Fix:** say "the procedure captures the true value 95 percent of the time", and for the probability of the parameter use a Bayesian credible interval.

## 2.4 Hypothesis tests, type I and type II errors, power

A test sets up H0 ("no difference between control and treatment") and rejects it if the data would be too surprising under H0 (p-value below `alpha`, usually 0.05).

- **Type I error:** reject H0 when it is true. Its rate is `alpha` by construction.
- **Type II error:** keep H0 when a real effect exists. Its rate is `beta`; power = `1 - beta`.

We check both with simulation. The test statistic is the two-sample t statistic (unequal variances, "Welch"); we compare it to the t critical value.

```python
def welch_t(a, b):
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    return t, df

rng = np.random.default_rng(4)
n_each, reps = 50, 4000
crit = t_ppf(0.975, 2 * n_each - 2)           # df is close to 98 for equal variances; fine for this check

def rejection_rate(effect_sd):
    rej = 0
    for _ in range(reps):
        a = rng.normal(0, 1, n_each)
        b = rng.normal(effect_sd, 1, n_each)
        t, _ = welch_t(a, b)
        rej += abs(t) > crit
    return rej / reps

print("A/A test, no effect (type I error rate, nominal 0.05):", round(rejection_rate(0.0), 3))
for d in (0.2, 0.5, 0.8):
    print(f"effect = {d} SD, n = {n_each} per group: power = {rejection_rate(d):.3f}")
```

<!-- output -->
```text
A/A test, no effect (type I error rate, nominal 0.05): 0.05
effect = 0.2 SD, n = 50 per group: power = 0.169
effect = 0.5 SD, n = 50 per group: power = 0.696
effect = 0.8 SD, n = 50 per group: power = 0.977
```

With no true difference about 5 percent of tests reject: that is the false-alarm rate you accepted. With 50 per group, the power for a "small" effect (0.2 SD) is poor (about 17 percent), for a "medium" effect (0.5 SD) it is about 70 percent, and for a "large" effect (0.8 SD) about 98 percent. Power rises with the effect size, with `n`, and with a larger `alpha`; lowering `alpha` lowers power (the trade-off between the two error types).

### Warning 2: "not significant" does not mean "no effect"

```python
rng = np.random.default_rng(5)
n_small = 20
a = rng.normal(0.0, 1, n_small)
b = rng.normal(0.5, 1, n_small)               # a real effect of 0.5 SD exists
t, df = welch_t(b, a)
p = 2 * (1 - t_cdf(abs(t), df))
print(f"observed difference {b.mean() - a.mean():.2f}, t = {t:.2f}, df = {df:.1f}, p = {p:.3f}")
rej = 0
crit_38 = t_ppf(0.975, 38)
for _ in range(4000):
    x, y = rng.normal(0, 1, n_small), rng.normal(0.5, 1, n_small)
    rej += abs(welch_t(y, x)[0]) > crit_38
print("power of this design for a true 0.5 SD effect:", round(rej / 4000, 3))
```

<!-- output -->
```text
observed difference 0.24, t = 0.92, df = 34.5, p = 0.364
power of this design for a true 0.5 SD effect: 0.331
```

A real effect of half a standard deviation exists, yet a test with 20 per group misses it most of the time (power is only about a third). A p-value above 0.05 here says "we cannot tell", not "there is nothing". **Fix:** compute the power or the minimum detectable effect before the test, and report the CI of the difference, which shows what sizes of effect remain plausible.

## 2.5 The normal approximation to the binomial, and when it fails

For large `n`, Binomial(n, p) is approximately Normal with mean `np` and SD `sqrt(np(1-p))`. A standard rule of thumb: both `np` and `n(1-p)` should be at least about 10. With a **continuity correction** (the binomial is discrete, the normal is continuous), `P(X >= k)` is approximated by `1 - Phi((k - 0.5 - np) / sd)`.

```python
def binom_sf(k, n_, p):                      # P(X >= k), exact
    return sum(binom_pmf(j, n_, p) for j in range(k, n_ + 1))

def normal_approx_sf(k, n_, p):
    mu, sd = n_ * p, math.sqrt(n_ * p * (1 - p))
    return 1 - norm_cdf((k - 0.5 - mu) / sd)

rows = []
for n_, p, k in [(100, 0.5, 60), (100, 0.1, 15), (30, 0.1, 6), (200, 0.01, 6), (50, 0.02, 4)]:
    ex, ap = binom_sf(k, n_, p), normal_approx_sf(k, n_, p)
    rows.append({"n": n_, "p": p, "np": n_ * p, "k": k, "exact P(X>=k)": round(ex, 4), "normal approx": round(ap, 4), "np>=10 and n(1-p)>=10": (n_ * p >= 10) and (n_ * (1 - p) >= 10)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
  n    p   np  k  exact P(X>=k)  normal approx  np>=10 and n(1-p)>=10
100 0.50 50.0 60         0.0284         0.0287                   True
100 0.10 10.0 15         0.0726         0.0668                   True
 30 0.10  3.0  6         0.0732         0.0641                  False
200 0.01  2.0  6         0.0160         0.0064                  False
 50 0.02  1.0  4         0.0178         0.0058                  False
```

Where the rule holds (the first two rows) the approximation is close. When `np` is small (rows 3 to 5, with `np` of 3, 2 and 1) the approximation is off by 12 percent in row 3 and by a factor of 2.5 to 3 in rows 4 and 5, because the exact distribution is lopsided and the normal curve is symmetric. In an interview, if the proportion is small (fraud rate, click-through rate) and `n` is moderate, say "I would use the exact binomial or a Wilson/Poisson-based interval, not the normal approximation".

### Warning 3: the normal (Wald) interval for a small proportion

```python
rng = np.random.default_rng(6)
p_true, n_ = 0.02, 50
hits = below_zero = 0
reps = 20_000
for _ in range(reps):
    k = rng.binomial(n_, p_true)
    ph = k / n_
    se_ = math.sqrt(ph * (1 - ph) / n_)
    lo, hi = ph - 1.96 * se_, ph + 1.96 * se_
    hits += lo <= p_true <= hi
    below_zero += lo < 0
print("coverage of the Wald 95% interval at p=0.02, n=50:", round(hits / reps, 3))
print("share of intervals with a negative lower bound   :", round(below_zero / reps, 3))
print("share with zero successes (interval is a single point at 0):", round((1 - p_true) ** n_, 3))
```

<!-- output -->
```text
coverage of the Wald 95% interval at p=0.02, n=50: 0.632
share of intervals with a negative lower bound   : 0.614
share with zero successes (interval is a single point at 0): 0.364
```

The nominal 95 percent interval covers far less than 95 percent here, and when no success is observed it collapses to a zero-width interval at 0, which is clearly nonsense. **Fix:** use a Wilson or exact (Clopper-Pearson) interval, or the "rule of three" (with zero events in `n` trials, an approximate 95 percent upper bound is `3/n`). The Wilson interval is developed in the maximum-likelihood lesson; for now remember the failure.

## 2.6 Right-skewed data: mean versus median, log transform, outliers

Session durations and transaction amounts are right-skewed. Three practical consequences:

1. The mean is pulled by the tail; the median describes a typical user. Report both, plus percentiles.
2. The sampling distribution of the mean converges slowly; with strong skew, even `n = 30` t intervals can undercover.
3. A **log transform** makes a lognormal variable normal; analyses on the log scale compare *ratios* (geometric means) rather than differences.

```python
rng = np.random.default_rng(7)
sigma = 1.2                                              # a strongly skewed lognormal
true_mean = math.exp(sigma**2 / 2)                       # median is 1, mean is exp(sigma^2 / 2)
print("true median 1.0 | true mean", round(true_mean, 3))

def coverage_for_mean(n_, reps=10_000):
    tc = t_ppf(0.975, n_ - 1)
    hit = 0
    for _ in range(reps):
        x = rng.lognormal(0, sigma, n_)
        hit += abs(x.mean() - true_mean) <= tc * x.std(ddof=1) / math.sqrt(n_)
    return hit / reps

print({n_: round(float(coverage_for_mean(n_)), 3) for n_ in (10, 30, 100, 1000)})
```

<!-- output -->
```text
true median 1.0 | true mean 2.054
{10: 0.793, 30: 0.85, 100: 0.891, 1000: 0.939}
```

The t interval for the mean should cover 95 percent; with strongly skewed data it covers only 79 percent at `n = 10`, 85 percent at `n = 30`, 89 percent at `n = 100`, and needs `n` of about a thousand to reach 94 percent. So "n >= 30 means the CLT applies" is a rule of thumb, not a guarantee. Next, a two-group comparison with outliers, on the raw scale and the log scale:

```python
rng = np.random.default_rng(8)
control = rng.lognormal(math.log(4.0), 0.9, 400)
treat = rng.lognormal(math.log(4.0 * 1.10), 0.9, 400)       # a true 10 percent increase in typical duration
treat[:3] = treat[:3] * 40                                  # three extreme sessions (a tab left open overnight)

def welch_p(a, b):
    t, df = welch_t(a, b)
    return t, 2 * (1 - t_cdf(abs(t), df))

t_raw, p_raw = welch_p(treat, control)
t_log, p_log = welch_p(np.log(treat), np.log(control))
print(f"raw minutes:  mean control {control.mean():.2f}, mean treatment {treat.mean():.2f}, t = {t_raw:.2f}, p = {p_raw:.3f}")
print(f"log scale   :  geometric mean ratio = {math.exp(np.log(treat).mean() - np.log(control).mean()):.3f}, t = {t_log:.2f}, p = {p_log:.4f}")
print("medians:", round(float(np.median(control)), 2), round(float(np.median(treat)), 2))
```

<!-- output -->
```text
raw minutes:  mean control 6.10, mean treatment 8.05, t = 1.96, p = 0.051
log scale   :  geometric mean ratio = 1.157, t = 2.18, p = 0.0293
medians: 3.71 4.64
```

The three extreme sessions inflate the treatment's *raw* mean and variance. The raw-scale test lands right on the edge (p = 0.051); the log-scale test, which tames the outliers, is clearly significant (p = 0.029) and reports the effect as a ratio of geometric means (1.157; the true built-in effect is 1.10, the difference is sampling noise). Neither is "wrong"; they answer different questions (difference of means in minutes versus ratio of typical durations). The decision about which to report depends on what the business cares about: total time (mean matters) or typical experience (median/log).

### Warning 4: summarising a skewed metric with the mean alone

```python
rng = np.random.default_rng(9)
sess = rng.lognormal(math.log(4.0), 1.0, 5000)
sess_with_bot = np.append(sess, [60 * 24] * 3)               # three sessions of 24 hours (bots or open tabs)
print("mean before / after 3 outliers  :", round(sess.mean(), 2), "->", round(sess_with_bot.mean(), 2))
print("median before / after 3 outliers:", round(float(np.median(sess)), 3), "->", round(float(np.median(sess_with_bot)), 3))
```

<!-- output -->
```text
mean before / after 3 outliers  : 6.67 -> 7.53
median before / after 3 outliers: 4.079 -> 4.086
```

Three rows out of 5003 shift the mean by 0.86 minutes (about 13 percent) and the median by 0.007 minutes. A dashboard that reports the mean "time on app" will move because of a handful of bots. **Fix:** report the median and key percentiles, define outlier handling in advance (winsorizing, Level 3), and check the data for impossible values.

## Level 2 self-check

- Can you say the difference between SD and SE, and which one shrinks as `n` grows?
- Can you explain what "95 percent" means for a CI, and when to use t rather than z?
- Can you define type I error, type II error and power, and say what changes the power?
- Can you state when the normal approximation to the binomial works, and name a case where it fails?
- Can you explain why the mean is a poor summary for time-on-site and how a log transform helps?

---

# Level 3: Senior / Lead

Goal: the bootstrap, the Mann-Whitney rank-sum test implemented by hand, heavy tails and winsorizing, multiple-testing corrections (Bonferroni and Benjamini-Hochberg), the multiple-choice traps, and quick sanity simulations to verify a formula.

## 3.1 Bootstrap confidence intervals

The bootstrap treats your sample as a stand-in for the population: resample it with replacement (same size), recompute the statistic, repeat thousands of times, and take the spread of the results. The **percentile interval** is the 2.5th to 97.5th percentile of the bootstrap statistics. It works for statistics that have no simple formula (median, 90th percentile, a ratio).

```python
def bootstrap_ci(x, stat, reps=4000, alpha=0.05, seed=0):
    g = np.random.default_rng(seed)
    n_ = len(x)
    idx = g.integers(0, n_, size=(reps, n_))
    stats = np.array([stat(x[row]) for row in idx])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(stats.std())

rng = np.random.default_rng(10)
durations = rng.lognormal(math.log(4.0), 0.9, 60)
m, s, n_ = durations.mean(), durations.std(ddof=1), len(durations)
tc = t_ppf(0.975, n_ - 1)
print(f"mean = {m:.2f}  t interval ({m - tc * s / math.sqrt(n_):.2f}, {m + tc * s / math.sqrt(n_):.2f})")
lo, hi, sd_boot = bootstrap_ci(durations, np.mean)
print(f"mean = {m:.2f}  bootstrap interval ({lo:.2f}, {hi:.2f}), bootstrap SE {sd_boot:.2f} vs formula SE {s / math.sqrt(n_):.2f}")
lo, hi, _ = bootstrap_ci(durations, np.median)
print(f"median = {np.median(durations):.2f}  bootstrap interval ({lo:.2f}, {hi:.2f})")
lo, hi, _ = bootstrap_ci(durations, lambda v: np.percentile(v, 90))
print(f"90th percentile = {np.percentile(durations, 90):.2f}  bootstrap interval ({lo:.2f}, {hi:.2f})")
```

<!-- output -->
```text
mean = 4.21  t interval (3.43, 4.98)
mean = 4.21  bootstrap interval (3.49, 5.01), bootstrap SE 0.39 vs formula SE 0.39
median = 3.32  bootstrap interval (2.73, 4.66)
90th percentile = 8.03  bootstrap interval (6.41, 9.96)
```

For the mean the bootstrap SE agrees with the formula `s / sqrt(n)`, and the interval is slightly asymmetric (longer to the right), which respects the skew where the t interval is symmetric by construction. For the median and the 90th percentile there is no easy formula, but the bootstrap gives intervals for free. When does the bootstrap fail? With very small samples (it cannot invent values it has not seen), for extreme statistics such as the maximum, and when observations are not independent (resampling individual rows of correlated data understates uncertainty; resample whole users or blocks instead).

```python
x = rng.uniform(0, 1, 50)
bmax = np.array([x[rng.integers(0, 50, 50)].max() for _ in range(4000)])
print("sample maximum:", round(x.max(), 4), "| share of bootstrap maxima equal to the sample maximum:", round(float(np.mean(bmax == x.max())), 3), "(theory 1 - (1 - 1/50)^50 = 0.636)")
```

<!-- output -->
```text
sample maximum: 0.8953 | share of bootstrap maxima equal to the sample maximum: 0.634 (theory 1 - (1 - 1/50)^50 = 0.636)
```

The bootstrap distribution of the maximum puts about 64 percent of its mass on a single point, the sample maximum, so it is a poor description of the real sampling distribution (a continuous one). Use the bootstrap for smooth statistics (means, medians, quantiles away from the extremes).

## 3.2 Mann-Whitney: the rank-sum test, implemented by hand

The **Mann-Whitney U test** (or Wilcoxon rank-sum) compares two groups using only the *order* of the values. Idea: pool all values, rank them 1 to N (ties get the average rank), and add up the ranks of group A. If A tends to have larger values its rank-sum is larger than expected under H0. The statistic `U = (rank-sum of A) - n_A (n_A + 1) / 2` counts how many (A, B) pairs have the A value larger (ties count half). `U / (n_A n_B)` is the "probability of superiority": the chance that a random A value beats a random B value (0.5 means no difference).

First, a tiny example you can do by hand: A = [3, 5, 8], B = [4, 6, 7].

```python
a_small = np.array([3.0, 5.0, 8.0])
b_small = np.array([4.0, 6.0, 7.0])
pooled = np.concatenate([a_small, b_small])
ranks = pd.Series(pooled).rank().to_numpy()                    # average ranks for ties
rank_sum_a = ranks[: len(a_small)].sum()
U = rank_sum_a - len(a_small) * (len(a_small) + 1) / 2
pairs_a_wins = sum((x > y) + 0.5 * (x == y) for x in a_small for y in b_small)
print("ranks of A:", ranks[:3], "| rank-sum A:", rank_sum_a, "| U:", U, "| pairs where A beats B:", pairs_a_wins)
print("probability of superiority:", U / (len(a_small) * len(b_small)))
```

<!-- output -->
```text
ranks of A: [1. 3. 6.] | rank-sum A: 10.0 | U: 4.0 | pairs where A beats B: 4.0
probability of superiority: 0.4444444444444444
```

Hand check. Sorted pooled values are 3, 4, 5, 6, 7, 8 with ranks 1 to 6, so A's ranks are 1, 3 and 6 (sum 10). `U = 10 - 3*4/2 = 4`. Counting pairs: 5 beats 4 (1), 8 beats 4, 6 and 7 (3), and 3 beats nothing: 4 pairs. Both ways agree. With 9 pairs in total, the probability of superiority is 4/9.

For the p-value, either use the normal approximation (under H0 the mean of U is `n_A n_B / 2` and its variance `n_A n_B (N + 1) / 12`, ignoring a correction for ties) or a **permutation** test: shuffle the group labels many times and see how often U is as extreme.

```python
def mann_whitney(a, b, perms=5000, seed=0):
    na, nb = len(a), len(b)
    pooled_ = np.concatenate([a, b])
    r = pd.Series(pooled_).rank().to_numpy()
    U_ = r[:na].sum() - na * (na + 1) / 2
    mu_u, sd_u = na * nb / 2, math.sqrt(na * nb * (na + nb + 1) / 12)
    p_normal = 2 * (1 - norm_cdf(abs(U_ - mu_u) / sd_u))
    g = np.random.default_rng(seed)
    extreme = 0
    for _ in range(perms):
        rp = r[g.permutation(na + nb)]
        extreme += abs(rp[:na].sum() - na * (na + 1) / 2 - mu_u) >= abs(U_ - mu_u)
    return {"U": float(U_), "prob_superiority": float(U_ / (na * nb)), "p_normal": float(p_normal), "p_permutation": float((extreme + 1) / (perms + 1))}

rng = np.random.default_rng(11)
a_t = rng.lognormal(math.log(4.0), 0.9, 80)
b_t = rng.lognormal(math.log(4.0 * 1.4), 0.9, 80)                 # a clearly longer typical session
b_t[:2] = 500.0                                                    # two extreme sessions in group B
print("Welch t-test (raw minutes):  t = %.2f, p = %.3f" % (welch_t(b_t, a_t)[0], 2 * (1 - t_cdf(abs(welch_t(b_t, a_t)[0]), welch_t(b_t, a_t)[1]))))
print("Mann-Whitney:", {k: round(v, 4) for k, v in mann_whitney(b_t, a_t).items()})
```

<!-- output -->
```text
Welch t-test (raw minutes):  t = 1.87, p = 0.065
Mann-Whitney: {'U': 3949.0, 'prob_superiority': 0.617, 'p_normal': 0.0106, 'p_permutation': 0.01}
```

The rank test is insensitive to how extreme the outliers are (500 minutes and 50 minutes are both just "the largest values"), so it keeps its power; the t-test on raw minutes is weakened by the inflated variance. The rank test answers a slightly different question ("does one group tend to give larger values?") rather than "do the means differ?". Use it when the data are skewed or ordinal, when outliers are not meaningful, and when `n` is small. Its cost: it is less informative about the size of a difference in original units, and a difference in means can exist without a difference in the ranks (and vice versa).

### Warning 7: Mann-Whitney is not a test of medians (or of means)

```python
rng = np.random.default_rng(18)
a_w = rng.normal(0, 1, 400)                                  # symmetric, median 0, mean 0
b_w = rng.lognormal(0, 1.0, 400) - 1                         # right-skewed, median exactly 0 in the population, mean about 0.65
res = mann_whitney(b_w, a_w, perms=2000)
print("medians:", round(float(np.median(a_w)), 2), round(float(np.median(b_w)), 2), "| means:", round(float(a_w.mean()), 2), round(float(b_w.mean()), 2))
print("Mann-Whitney:", {k: round(v, 4) for k, v in res.items()})
```

<!-- output -->
```text
medians: -0.05 -0.07 | means: -0.02 0.49
Mann-Whitney: {'U': 89783.0, 'prob_superiority': 0.5611, 'p_normal': 0.0028, 'p_permutation': 0.005}
```

The two groups have almost the same median (-0.05 and -0.07), yet the rank test flags a difference (p = 0.003, probability of superiority 0.56): it tests whether one group tends to produce larger values (probability of superiority away from 0.5), which also depends on the shape. Reading a small p-value as "the medians differ" is wrong. **Fix:** describe it as "tends to be larger" with the probability of superiority, and report medians separately (or bootstrap the difference in medians) if medians are what you mean.

## 3.3 Heavy tails and winsorizing

Some money and time distributions have tails so heavy that a handful of points dominate the mean. **Winsorizing** replaces values beyond chosen percentiles by those percentiles (it caps rather than deletes). It trades a little bias for a lot less variance. We measure the sampling variability of three estimators of the "typical" amount on a heavy-tailed population:

```python
def winsorize(x, lo_pct=1, hi_pct=99):
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    return np.clip(x, lo, hi)

rng = np.random.default_rng(12)
def heavy_sample(n_):
    return rng.lognormal(math.log(20.0), 1.6, n_)                  # transaction amounts with a very heavy right tail

reps, n_ = 4000, 200
est = {"mean": [], "winsorized mean (1/99)": [], "median": []}
for _ in range(reps):
    x = heavy_sample(n_)
    est["mean"].append(x.mean())
    est["winsorized mean (1/99)"].append(winsorize(x).mean())
    est["median"].append(np.median(x))
big_pop = rng.lognormal(math.log(20.0), 1.6, 2_000_000)
truth = {"mean": big_pop.mean(), "winsorized mean (1/99)": winsorize(big_pop).mean(), "median": np.median(big_pop)}
rows = [{"estimator": k, "average estimate": np.mean(v), "SD across samples": np.std(v), "value in a huge population": truth[k]} for k, v in est.items()]
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

<!-- output -->
```text
             estimator  average estimate  SD across samples  value in a huge population
                  mean             71.41              16.73                       72.16
winsorized mean (1/99)             63.66              11.65                       63.64
                median             20.19               2.89                       19.99
```

Read the table. The raw mean is unbiased for the population mean (71.4 on average against 72.2) but has a large sampling SD of 16.7, because a few giant amounts decide each sample's mean. The winsorized mean has a smaller SD (11.7), but it estimates a different quantity (the mean after capping, 63.6), and the median (about 20) is the most stable relative to its size: the SD divided by the estimate is about 0.23 for the mean, 0.18 for the winsorized mean and 0.14 for the median. Comparing raw SDs across estimators with different targets would be misleading, which is why we compare relative spread. So the choice is a *definition* issue as much as a statistical one: if the business metric is "total money", the raw mean (and a bootstrap CI) is what matters; if it is "typical customer value", a robust summary is better. Whatever you choose, set the capping rule before looking at the treatment effect, otherwise you can tune your way to significance.

## 3.4 Multiple testing: Bonferroni and Benjamini-Hochberg

If you run 20 independent tests at `alpha = 0.05` when nothing is going on, the chance of at least one false positive is `1 - 0.95^20`, about 64 percent. Corrections:

- **Bonferroni:** reject if `p <= alpha / m` for `m` tests. Controls the family-wise error rate (the chance of any false positive). Simple but conservative.
- **Benjamini-Hochberg (BH):** sort p-values `p(1) <= ... <= p(m)`; find the largest `k` with `p(k) <= (k / m) * q`; reject the `k` smallest. Controls the false discovery rate (the expected share of false positives among the discoveries) at level `q`. More powerful when you expect many true effects.

```python
def bonferroni(pvals, alpha=0.05):
    return np.asarray(pvals) <= alpha / len(pvals)

def benjamini_hochberg(pvals, q=0.05):
    p = np.asarray(pvals)
    m = len(p)
    order = np.argsort(p)
    passed = p[order] <= (np.arange(1, m + 1) / m) * q
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        k = np.max(np.where(passed)[0])
        reject[order[: k + 1]] = True
    return reject

p_hand = np.array([0.001, 0.009, 0.012, 0.014, 0.045, 0.60])
print("p-values:", p_hand)
print("uncorrected (0.05):", p_hand <= 0.05)
print("Bonferroni (0.05/6 = %.4f):" % (0.05 / 6), bonferroni(p_hand))
print("BH q=0.05:", benjamini_hochberg(p_hand))
print("BH thresholds (k/m*q):", np.round(np.arange(1, 7) / 6 * 0.05, 4))
print("chance of at least one false positive in 20 independent null tests:", round(1 - 0.95**20, 3))
```

<!-- output -->
```text
p-values: [0.001 0.009 0.012 0.014 0.045 0.6  ]
uncorrected (0.05): [ True  True  True  True  True False]
Bonferroni (0.05/6 = 0.0083): [ True False False False False False]
BH q=0.05: [ True  True  True  True False False]
BH thresholds (k/m*q): [0.0083 0.0167 0.025  0.0333 0.0417 0.05  ]
chance of at least one false positive in 20 independent null tests: 0.642
```

By hand, the BH thresholds are 0.0083, 0.0167, 0.025, 0.0333, 0.0417, 0.05. Compare the sorted p-values: 0.001 <= 0.0083 yes, 0.009 <= 0.0167 yes, 0.012 <= 0.025 yes, 0.014 <= 0.0333 yes, 0.045 <= 0.0417 no, 0.60 <= 0.05 no. The largest passing rank is 4, so BH rejects the four smallest. Bonferroni's cutoff is 0.05/6 = 0.0083, so it rejects only the first. Uncorrected testing "finds" five. Now a simulation with a known truth: 1000 hypotheses, 100 of which have a real effect.

```python
rng = np.random.default_rng(13)
m_tests, m_true = 1000, 100
effect = np.zeros(m_tests)
effect[:m_true] = 3.0                                   # real effects have z around 3
zstat = rng.normal(effect, 1.0)
pvals = np.array([math.erfc(abs(v) / math.sqrt(2)) for v in zstat])      # two-sided p-value from z
is_true = np.arange(m_tests) < m_true

rows = []
for name, rej in [("uncorrected 0.05", pvals <= 0.05), ("Bonferroni", bonferroni(pvals)), ("Benjamini-Hochberg", benjamini_hochberg(pvals))]:
    tp = int((rej & is_true).sum())
    fp = int((rej & ~is_true).sum())
    rows.append({"method": name, "discoveries": int(rej.sum()), "true": tp, "false": fp, "false discovery share": round(fp / max(1, int(rej.sum())), 3), "real effects found": round(tp / m_true, 2)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
            method  discoveries  true  false  false discovery share  real effects found
  uncorrected 0.05          144    88     56                  0.389                0.88
        Bonferroni           18    18      0                  0.000                0.18
Benjamini-Hochberg           56    55      1                  0.018                0.55
```

Without correction 56 of the 900 true nulls are flagged (about 45 expected at 5 percent), so 39 percent of the 144 "discoveries" are false. Bonferroni removes every false positive but finds only 18 percent of the real effects. BH finds 55 percent of them with a false discovery share of 1.8 percent, below its 5 percent ceiling. (The real effects here are only about 3 SD, so even a good procedure cannot find them all.) In A/B testing: decide the **primary metric** before the test, treat other metrics as secondary or guardrails, and apply a correction when you look for a winner among many variants or segments.

## 3.5 The multiple-choice traps (HackerRank-style), with worked reasoning

Online assessments give about seven short statistics questions with four options. A reliable technique: restate the question in one sentence, eliminate options that contradict a definition, and, if unsure, run a quick mental or coded check. Here are common traps. Each shows the wrong reasoning and why.

**Trap 1: "A 95% confidence interval of (4.2, 5.8) means there is a 95% chance the true mean is between 4.2 and 5.8."** Wrong as worded. The 95 percent refers to the long-run procedure (see Warning 1). The true mean is a fixed number; the interval is the random object.

**Trap 2: "p = 0.03 means there is a 3% probability that the null hypothesis is true."** Wrong. The p-value is `P(data this extreme | H0)`, not `P(H0 | data)`. How often a "significant" result is a false alarm depends on the base rate of real effects, which we can compute:

```python
alpha, power = 0.05, 0.8
for prior in (0.5, 0.1, 0.01):
    true_pos = prior * power
    false_pos = (1 - prior) * alpha
    print(f"if {prior:>4.0%} of tested ideas are real: P(real | significant) = {true_pos / (true_pos + false_pos):.2f}")
```

<!-- output -->
```text
if  50% of tested ideas are real: P(real | significant) = 0.94
if  10% of tested ideas are real: P(real | significant) = 0.64
if   1% of tested ideas are real: P(real | significant) = 0.14
```

If only 1 percent of tested ideas truly work, then even with 80 percent power most "significant" results (about 86 percent here) are false positives. A p-value of 0.03 says nothing directly about that.

**Trap 3: "Doubling the sample size halves the standard error."** Wrong: `SE = SD / sqrt(n)`, so doubling `n` divides SE by `sqrt(2)`, about 1.41. To halve the SE you need four times the data.

```python
print("SE ratio after doubling n:", round(1 / math.sqrt(2), 3), "| n multiplier to halve SE:", 4)
```

<!-- output -->
```text
SE ratio after doubling n: 0.707 | n multiplier to halve SE: 4
```

**Trap 4: "The standard deviation of the sample mean is the same as the standard deviation of the data."** Wrong; it is smaller by `sqrt(n)` (SE versus SD).

**Trap 5: "Click counts are Poisson, so their variance equals their mean."** Only if events are independent with a constant rate. Real counts are usually **overdispersed**: some users are heavy clickers, so the variance exceeds the mean.

```python
rng = np.random.default_rng(14)
rates = rng.gamma(shape=2.0, scale=1.5, size=100_000)         # each user has their own click rate (mean 3)
clicks = rng.poisson(rates)
pure = rng.poisson(3.0, 100_000)
print("pure Poisson(3): mean %.2f, variance %.2f" % (pure.mean(), pure.var()))
print("mixture of user rates: mean %.2f, variance %.2f  (overdispersed)" % (clicks.mean(), clicks.var()))
```

<!-- output -->
```text
pure Poisson(3): mean 3.00, variance 3.00
mixture of user rates: mean 3.00, variance 7.52  (overdispersed)
```

If a question says "variance much larger than the mean", the answer is not Poisson; consider negative binomial or a mixture.

**Trap 6: "Which statement about Binomial(n=10, p=0.1) is true?"** The distribution is right-skewed with its mode at 1 (and `P(X=0) = 0.9^10 = 0.349`, `P(X=1) = 0.387`), mean 1, variance 0.9. Skewness is `(1 - 2p) / sqrt(np(1-p)) = 0.8 / 0.949 = 0.84 > 0`.

```python
print("P(X=0), P(X=1), P(X=2):", [round(binom_pmf(k, 10, 0.1), 3) for k in range(3)], "| skewness:", round((1 - 0.2) / math.sqrt(10 * 0.1 * 0.9), 3))
```

<!-- output -->
```text
P(X=0), P(X=1), P(X=2): [0.349, 0.387, 0.194] | skewness: 0.843
```

**Trap 7: "Adding an outlier changes the median a lot."** Wrong; it barely moves the median but can move the mean a lot (Warning 4). **Trap 8: "If the sample is large the CLT guarantees the mean is normal, so a t-test is always fine."** The CLT needs finite variance and, in practice, enough `n` for the skew (Section 2.6).

**Trap 9: "A non-significant result shows the two groups are equivalent."** No: absence of evidence (Warning 2). To claim equivalence you need an equivalence test, or a CI that lies entirely inside a pre-agreed margin.

**Trap 10: "Type I error is the more serious error."** Depends on the cost. Missing a fraud ring (type II) can be more expensive than a false alarm (type I). Choose `alpha` and power from the costs.

The pattern: look for words like "always", "guarantees", "proves", "the probability that the hypothesis is true", "the mean must be"; absolute statements are usually the wrong option.

## 3.6 Quick sanity simulations to verify a formula

When you are unsure of a formula, simulate it. Three typical checks:

```python
rng = np.random.default_rng(15)

# 1) Variance of a difference of independent variables: Var(X - Y) = Var(X) + Var(Y)
X = rng.normal(0, 2, 500_000)
Y = rng.normal(0, 3, 500_000)
print("Var(X - Y) =", round((X - Y).var(), 2), "| 4 + 9 = 13")

# 2) Sum of two dice: P(sum = 7) = 6/36
dice = rng.integers(1, 7, (500_000, 2)).sum(axis=1)
print("P(sum of two dice = 7) =", round(float(np.mean(dice == 7)), 4), "| 6/36 =", round(6 / 36, 4))

# 3) Expected maximum of n uniform(0, 1) draws is n / (n + 1)
n_ = 9
mx = rng.uniform(0, 1, (200_000, n_)).max(axis=1)
print("E[max of 9 uniforms] =", round(float(mx.mean()), 3), "| 9/10 = 0.9")

# 4) Mean and variance of a Binomial(40, 0.25): 10 and 7.5
b = rng.binomial(40, 0.25, 500_000)
print("Binomial(40, 0.25): mean %.2f variance %.2f | theory 10 and 7.5" % (b.mean(), b.var()))
```

<!-- output -->
```text
Var(X - Y) = 12.99 | 4 + 9 = 13
P(sum of two dice = 7) = 0.167 | 6/36 = 0.1667
E[max of 9 uniforms] = 0.9 | 9/10 = 0.9
Binomial(40, 0.25): mean 10.00 variance 7.50 | theory 10 and 7.5
```

Each simulated value matches the formula to two decimals. A habit worth building: for any claim, write the one-line simulation and compare. It is also a good way to answer in a live interview: "I would not trust my memory here, let me simulate".

### Warning 5: peeking at p-values and stopping when significant

```python
rng = np.random.default_rng(16)
reps = 2000
stopped_early = 0
for _ in range(reps):
    a = rng.normal(0, 1, 400)                               # no true difference
    b = rng.normal(0, 1, 400)
    for k in range(50, 401, 50):                            # look after every 50 observations
        t, df = welch_t(a[:k], b[:k])
        if abs(t) > 1.96:
            stopped_early += 1
            break
print("share of null experiments declared significant at some look (8 looks):", round(stopped_early / reps, 3), "| intended alpha: 0.05")
```

<!-- output -->
```text
share of null experiments declared significant at some look (8 looks): 0.165 | intended alpha: 0.05
```

Looking eight times and stopping at the first p below 0.05 more than triples the false-positive rate (0.165 against the intended 0.05). This is "multiple testing in time". **Fix:** fix the sample size in advance, or use a sequential method designed for repeated looks.

### Warning 6: treating the bootstrap or a rank test as a cure for dependent data

If the same user contributes many rows, rows are not independent. Resampling or ranking rows still treats them as independent and gives intervals that are too narrow. **Fix:** aggregate to one value per user first (or resample whole users). A quick check: compare the CI width when resampling rows versus users; if the user-level interval is much wider, the row-level one was overconfident.

```python
rng = np.random.default_rng(17)
users, per_user = 100, 20
user_effect = rng.normal(0, 1.0, users)                        # persistent user-level differences
rows = (user_effect[:, None] + rng.normal(0, 1.0, (users, per_user))).ravel()
user_ids = np.repeat(np.arange(users), per_user)
boot_rows = [rows[rng.integers(0, len(rows), len(rows))].mean() for _ in range(2000)]
boot_users = []
for _ in range(2000):
    pick = rng.integers(0, users, users)
    boot_users.append(np.concatenate([rows[user_ids == u] for u in pick]).mean())
print("bootstrap SE resampling rows :", round(float(np.std(boot_rows)), 3))
print("bootstrap SE resampling users:", round(float(np.std(boot_users)), 3))
```

<!-- output -->
```text
bootstrap SE resampling rows : 0.034
bootstrap SE resampling users: 0.11
```

The user-level bootstrap SE (0.110) is about three times the row-level one (0.034): the row-level interval was overconfident by a factor of three.

## 3.7 Choosing a method: a decision guide

| Situation | Reasonable choice |
| --- | --- |
| Mean of roughly symmetric data, moderate n | t interval / Welch t-test |
| Skewed positive data, comparing typical values | log transform, or Mann-Whitney, or bootstrap on the median |
| Statistic with no simple formula (median, percentile, ratio) | bootstrap (resample users, not rows) |
| Small proportion, small n | exact or Wilson interval, Poisson for rare counts |
| Heavy tails | robust summary or pre-declared winsorizing; report both |
| Many hypotheses | Bonferroni (any false positive is costly) or BH (exploratory screening) |
| Repeated looks at data | fixed horizon, or a sequential design |

## 3.8 How to explain it to a Product Owner

"We cannot tell the exact true value from a sample, so we report a range. A 95 percent range means that if we ran this exercise many times, 95 percent of the ranges would contain the truth. Time spent is skewed by a few very long sessions, so we report the typical session (the median) and use a method that is not thrown off by the long ones. When we check many metrics at once some will look significant by luck, so we decide the main metric in advance and adjust for the rest."

## 3.9 Questions to ask before analysing

- What is the unit of analysis (user, session, transaction), and are rows independent?
- Which metric is primary? How many comparisons will be made?
- What is the shape of the metric? Are there bots, test accounts, impossible values?
- What is the smallest effect that matters, and what power do we have to detect it?
- Is the result going to drive a decision, and what are the costs of a false alarm versus a miss?

## Level 3 self-check

- Can you explain a percentile bootstrap, say when it fails, and say what to resample when users have many rows?
- Can you compute a rank-sum U by hand for 3 versus 3 values and say what it measures?
- Can you explain winsorizing as a bias-variance trade-off, and why the cap must be decided in advance?
- Can you apply Bonferroni and BH to a list of p-values by hand and say what each controls?
- Can you spot absolute wording and p-value misreadings in multiple-choice options?
- Can you write a short simulation to verify a formula you are not sure about?

---

# Say it out loud (60-90 seconds)

"First I would look at the shape of the metric. Time on site is right-skewed, so the mean sits above the median and a few very long sessions can move it, so I would report the median and percentiles and bootstrap their confidence intervals, or compare groups on the log scale or with a rank test. Standard error is the standard deviation divided by the square root of n, so quadrupling the data halves the uncertainty of the mean. For intervals I use the t distribution because the standard deviation is estimated, and I remember that 95 percent describes the procedure, not this interval. I define the type I error as a false alarm that I control with alpha and the type II error as a miss, whose complement is power, and I compute the power before the test so a non-significant result is interpretable. For proportions I check that n times p and n times one minus p are both large before trusting the normal approximation, otherwise I use an exact or Wilson interval. If many metrics or variants are tested I fix the primary metric in advance and use Benjamini-Hochberg or Bonferroni for the rest. And when I am not sure of a formula I write a ten-line simulation to check it."

---

# Practice ladder

## Easy 1: summary statistics by hand

For payments `[20, 25, 25, 30, 100]`, compute the mean, median, mode and sample variance and SD, and show which summary is robust to the 100.

<details>
<summary>Solution</summary>

```python
pay = np.array([20.0, 25.0, 25.0, 30.0, 100.0])
mean_e1 = pay.mean()                                # 200 / 5 = 40
median_e1 = float(np.median(pay))                   # 25
mode_e1 = float(pd.Series(pay).mode().iloc[0])      # 25
var_e1 = float(((pay - mean_e1) ** 2).sum() / (len(pay) - 1))
sd_e1 = math.sqrt(var_e1)
print(mean_e1, median_e1, mode_e1, var_e1, round(sd_e1, 2))
# hand check: deviations -20, -15, -15, -10, 60 -> squares 400 + 225 + 225 + 100 + 3600 = 4550; 4550 / 4 = 1137.5
assert mean_e1 == 40.0 and median_e1 == 25.0 and mode_e1 == 25.0
assert var_e1 == 1137.5
bigger = np.append(pay[:-1], 1000.0)                # make the outlier ten times bigger
assert float(np.median(bigger)) == 25.0             # the median does not care how big the outlier is
assert bigger.mean() != pay.mean()                  # the mean does
```

<!-- output -->
```text
40.0 25.0 25.0 1137.5 33.73
```

</details>

## Easy 2: skewness of a binomial

Compute the exact skewness of Binomial(10, p) from its probability mass function for `p = 0.1, 0.5, 0.9` and compare with `(1-2p)/sqrt(np(1-p))`.

<details>
<summary>Solution</summary>

```python
for p_e2 in (0.1, 0.5, 0.9):
    pm = np.array([binom_pmf(k, 10, p_e2) for k in range(11)])
    ks = np.arange(11)
    mu_e2 = (ks * pm).sum()
    var_e2 = (((ks - mu_e2) ** 2) * pm).sum()
    sk_e2 = (((ks - mu_e2) ** 3) * pm).sum() / var_e2**1.5
    formula = (1 - 2 * p_e2) / math.sqrt(10 * p_e2 * (1 - p_e2))
    print(p_e2, round(mu_e2, 3), round(var_e2, 3), round(sk_e2, 4), round(formula, 4))
    assert abs(sk_e2 - formula) < 1e-9
    assert abs(mu_e2 - 10 * p_e2) < 1e-9 and abs(var_e2 - 10 * p_e2 * (1 - p_e2)) < 1e-9
```

<!-- output -->
```text
0.1 1.0 0.9 0.8433 0.8433
0.5 5.0 2.5 0.0 0.0
0.9 9.0 0.9 -0.8433 -0.8433
```

</details>

## Medium 1: coverage of a confidence interval, by simulation

Estimate the actual coverage of the nominal 95 percent t interval for the mean of an exponential(1) variable at `n = 10, 30, 200`. Explain why coverage is below 95 percent for small `n`.

<details>
<summary>Solution</summary>

```python
g_m1 = np.random.default_rng(21)
cov = {}
for n_m1 in (10, 30, 200):
    tc_m1 = t_ppf(0.975, n_m1 - 1)
    xs = g_m1.exponential(1.0, size=(8000, n_m1))
    means = xs.mean(axis=1)
    ses = xs.std(axis=1, ddof=1) / math.sqrt(n_m1)
    cov[n_m1] = float(np.mean(np.abs(means - 1.0) <= tc_m1 * ses))
print({k: round(v, 3) for k, v in cov.items()})
assert cov[10] < cov[200] and cov[200] > 0.93 and cov[10] < 0.94
```

<!-- output -->
```text
{10: 0.904, 30: 0.931, 200: 0.948}
```

The exponential is right-skewed, so for small `n` the sample mean is itself skewed, and the sample SD is correlated with the sample mean; both break the t interval's assumptions. Coverage approaches 95 percent as the CLT takes over.

</details>

## Medium 2: Bonferroni and BH on a given list

Given 10 p-values, apply the uncorrected test, Bonferroni and BH (all at 0.05) by hand-style code, and verify that BH rejects at least as many as Bonferroni.

<details>
<summary>Solution</summary>

```python
p_m2 = np.array([0.0004, 0.003, 0.012, 0.018, 0.024, 0.031, 0.046, 0.12, 0.35, 0.8])
raw = p_m2 <= 0.05
bonf = bonferroni(p_m2)
bh = benjamini_hochberg(p_m2)
print("uncorrected:", int(raw.sum()), "| Bonferroni:", int(bonf.sum()), "| BH:", int(bh.sum()))
thresholds = np.arange(1, 11) / 10 * 0.05
print("BH thresholds:", np.round(thresholds, 3))
assert bonf.sum() <= bh.sum() <= raw.sum()
assert int(bonf.sum()) == 2         # cutoff 0.005: 0.0004 and 0.003
assert int(bh.sum()) == 5           # p(5) = 0.024 <= 0.025; p(6) = 0.031 > 0.03
```

<!-- output -->
```text
uncorrected: 7 | Bonferroni: 2 | BH: 5
BH thresholds: [0.005 0.01  0.015 0.02  0.025 0.03  0.035 0.04  0.045 0.05 ]
```

</details>

## Senior 1: bootstrap versus formula for the mean, and a failure case

Build a bootstrap SE for the mean of 80 lognormal values and compare with `s/sqrt(n)`. Then show that a user-level bootstrap is needed when 50 users have 10 correlated rows each.

<details>
<summary>Solution</summary>

```python
g_s1 = np.random.default_rng(31)
v = g_s1.lognormal(1.0, 0.7, 80)
boot = np.array([v[g_s1.integers(0, 80, 80)].mean() for _ in range(3000)])
formula_se = v.std(ddof=1) / math.sqrt(80)
print("bootstrap SE:", round(float(boot.std()), 4), "| formula SE:", round(float(formula_se), 4))
assert abs(boot.std() - formula_se) / formula_se < 0.1

users_s1, rows_s1 = 50, 10
ue = g_s1.normal(0, 1, users_s1)
data = (ue[:, None] + g_s1.normal(0, 0.5, (users_s1, rows_s1)))
flat = data.ravel()
row_boot = np.array([flat[g_s1.integers(0, flat.size, flat.size)].mean() for _ in range(3000)])
user_boot = np.array([data[g_s1.integers(0, users_s1, users_s1)].mean() for _ in range(3000)])
print("row-level bootstrap SE:", round(float(row_boot.std()), 4), "| user-level bootstrap SE:", round(float(user_boot.std()), 4))
assert user_boot.std() > 1.5 * row_boot.std()
```

<!-- output -->
```text
bootstrap SE: 0.2381 | formula SE: 0.2418
row-level bootstrap SE: 0.0477 | user-level bootstrap SE: 0.1313
```

</details>

## Senior 2: design and audit a multiple-testing procedure

An experiment tracks 40 metrics; 6 have a true effect (z around 3.5). Simulate 500 repeats and compare the average number of false positives and the average number of true effects found under no correction, Bonferroni and BH. Report FWER (any false positive) for each.

<details>
<summary>Solution</summary>

```python
g_s2 = np.random.default_rng(41)
m_s2, true_s2, reps_s2 = 40, 6, 500
stats = {"none": [], "bonferroni": [], "bh": []}
for _ in range(reps_s2):
    eff = np.zeros(m_s2)
    eff[:true_s2] = 3.5
    z_ = g_s2.normal(eff, 1.0)
    p_ = np.array([math.erfc(abs(v_) / math.sqrt(2)) for v_ in z_])
    truth_ = np.arange(m_s2) < true_s2
    for name, rej_ in (("none", p_ <= 0.05), ("bonferroni", bonferroni(p_)), ("bh", benjamini_hochberg(p_))):
        stats[name].append((int((rej_ & ~truth_).sum()), int((rej_ & truth_).sum())))
rows_out = []
for name, vals in stats.items():
    arr = np.array(vals)
    rows_out.append({"method": name, "avg false positives": arr[:, 0].mean(), "avg true found (of 6)": arr[:, 1].mean(), "FWER": float((arr[:, 0] > 0).mean())})
res = pd.DataFrame(rows_out).round(3)
print(res.to_string(index=False))
fw = res.set_index("method")["FWER"]
assert fw["none"] > 0.7 and fw["bonferroni"] < 0.08 and fw["bh"] < fw["none"]
```

<!-- output -->
```text
    method  avg false positives  avg true found (of 6)  FWER
      none                1.696                  5.670 0.842
bonferroni                0.054                  3.544 0.052
        bh                0.258                  4.650 0.214
```

Uncorrected testing almost always produces at least one false positive across 34 true nulls (`1 - 0.95^34` is about 0.83). Bonferroni keeps the family-wise error near 5 percent. BH tolerates some false positives (it controls their expected share, not their existence) in exchange for finding more real effects.

</details>

## Explain it to an interviewer

Prompt: "We want to know whether a redesigned home screen increased time spent in the app. We have 30 days of sessions for 20,000 users in each arm. How do you analyse it?" A strong answer: pick the unit (user, not session, because sessions of one user are correlated), define the metric and outlier handling in advance (median or log time, or total time per user with winsorizing), check randomization (sample ratio and balance), compare arms with a CI for the difference (bootstrap over users, or a t-test on log time per user, or a rank test), report the effect size in business terms with the CI, state power or minimum detectable effect, treat other metrics as secondary with BH or as guardrails, and avoid peeking.

---

# Cheat sheet

- Mean is pulled by outliers; median is robust. Sample variance divides by `n - 1` (NumPy default `ddof=0` does not).
- Normal: 68/95/99.7 within 1/2/3 SD (1.96 for 95). Binomial(n, p): mean `np`, var `np(1-p)`, skew `(1-2p)/sqrt(np(1-p))` (right-skewed for small p). Poisson: mean = var = lambda; real counts are often overdispersed. Durations and amounts: right-skewed (lognormal-like), mean > median.
- CLT: averages tend to normal, `SD of mean = SD / sqrt(n)`; skewed or heavy-tailed data need larger n than the "30" rule.
- SE shrinks with `sqrt(n)`: double the data, SE divides by 1.41; to halve it, quadruple the data.
- CI: `estimate +- critical * SE`. t when the SD is estimated (wider for small n), z when n is large. "95 percent" describes the procedure.
- Type I = false alarm (alpha). Type II = miss (beta). Power = 1 - beta; it rises with n and effect size. Non-significant does not mean no effect.
- Normal approx to binomial: need `np` and `n(1-p)` both about 10 or more, use a continuity correction; for small p use exact/Wilson or the rule of three (3/n).
- Skewed metrics: report median and percentiles; consider log scale (ratios of geometric means); winsorize with a pre-declared rule.
- Bootstrap: resample with replacement, recompute the statistic, percentile interval; fails for extremes and small n; resample users, not rows, when rows are dependent.
- Mann-Whitney: rank the pooled data, `U = rank-sum(A) - nA(nA+1)/2`, `U/(nA nB)` = probability of superiority; robust to outliers; answers "tends to be larger", not "means differ".
- Multiple tests: FWER with 20 null tests is 64 percent. Bonferroni: `p <= alpha/m`. BH: largest `k` with `p(k) <= k q / m`, reject the `k` smallest (controls FDR).
- p-value is `P(data | H0)`, not `P(H0 | data)`. Peeking inflates false positives.
- In multiple choice: restate, eliminate absolute words ("always", "guarantees"), verify with a tiny simulation.
