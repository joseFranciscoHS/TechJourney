# Lesson: A/B testing, from a button test to experiment validity and variance reduction

This lesson is self-contained. You do not need any other file to follow it. Every number shown was produced by running the code in this lesson with Python 3, NumPy and pandas 3.0 (no SciPy). All data is simulated with fixed seeds.

**Who it is for:** you, preparing for a data-science interview where someone says "we changed the signup button, how would you test it?" or "this experiment looks wrong, what do you check?". It starts from "what does randomizing mean" and ends with sequential testing, ratio metrics, interference and CUPED.

**Example world:** a note-taking app called Nimbus. Test 1 is a **signup-button color test**: the control button is blue, the treatment is green, and the question is whether more visitors sign up. Test 2 is a **pricing-page test**: the treatment shows a different layout of plans, and the question is whether revenue per visitor goes up without hurting trust.

## Why this gets asked

A/B testing is where statistics meets product decisions, so interviewers use it to see whether you are careful. They check:

1. You can design the test before touching data: unit, primary metric, sample size, duration, and what you will do with each outcome.
2. You can run the test statistic yourself, by hand, and say what the p-value means.
3. You **check validity first**: the split ratio, balance, logging and a known source of bias are checked before any result is believed.
4. You know the traps: peeking, many metrics, ratio metrics, interference, novelty.
5. You can say what to do when the test is broken or inconclusive, instead of forcing a verdict.

A strong answer sounds like: "Randomize by user, primary metric is signup rate per visitor, I need about 8,000 users per arm to detect one point, I will check the sample ratio before I look at the metric, and I will decide on the interval, not just on whether p is below 0.05."

## Glossary (read once, refer back)

- **Control / treatment (A / B):** the current experience and the changed experience. Users are split between them.
- **Randomization unit:** the thing that is randomly assigned. Usually the user, sometimes the session, the device or the whole city. The unit must be fixed before the test.
- **Exposure:** a user actually saw the thing being tested (not just was assigned to it).
- **Primary metric:** the one metric that decides the test. Chosen before the test starts.
- **Guardrail metric:** a metric that must not get worse (latency, refund rate, complaints), even if the primary goes up.
- **Null hypothesis \(H_0\):** both arms have the same true rate.
- **p-value:** how surprising the data would be if \(H_0\) were true. Not the probability that \(H_0\) is true.
- **\(\alpha\) (significance level):** the false-positive rate you accept, normally 5%.
- **Power:** probability to detect a real effect of a stated size, usually 80%.
- **MDE (minimum detectable effect):** the smallest true effect the test is designed to detect with the planned power.
- **SRM (sample ratio mismatch):** the observed arm sizes do not match the planned split more than chance allows.
- **A/A test:** an experiment where both arms get the same experience. It should find nothing, 95% of the time.
- **Covariate balance:** the arms look alike on characteristics fixed before the test (device, country, tenure).
- **Peeking:** looking at results repeatedly and stopping when they look good.
- **Sequential testing:** methods designed so that repeated looks keep the error rate under control.
- **Interference:** one user's treatment changes another user's outcome (network effects, shared inventory), breaking the assumption that units are independent.
- **Ratio metric:** a metric like revenue per session, where both numerator and denominator are random.
- **Delta method:** an approximation of the variance of a ratio (or other smooth function) of random averages.
- **CUPED:** "controlled experiment using pre-experiment data", a variance reduction method that subtracts the part of the metric explained by pre-experiment behavior.
- **Novelty / primacy effect:** a temporary lift because things are new (novelty), or a temporary dip because users are used to the old way (primacy).

## Data used

All tables are built in the code as we go. We simulate visitors with a user id, device, assignment, and whether they signed up. Real data is never this clean, so Level 2 injects logging problems on purpose.

---

# Level 1: Foundations

Goal: understand why we randomize, pick a primary metric, and run a two-proportion test by hand.

## 1.1 Why randomize

Suppose you show the blue button Monday to Friday and the green button on the weekend, then compare. Weekend visitors might be more motivated. Any difference then mixes the color with the weekday. Randomization fixes this: each user gets an arm by a coin flip that has nothing to do with anything else, so on average the arms are identical in everything except the change. Then a difference in outcomes can be blamed on the change. Let us show the confounding and the fix with numbers where the button has **no effect at all**.

```python
import math
import hashlib
import numpy as np
import pandas as pd
from statistics import NormalDist

N01 = NormalDist()
rng = np.random.default_rng(0)

# 14 days, 2,000 visitors a day. Weekends (days 6,7,13,14) convert better: 7% vs 4%. The button does nothing.
days = np.repeat(np.arange(1, 15), 2000)
is_weekend = np.isin(days, [6, 7, 13, 14])
base_rate = np.where(is_weekend, 0.07, 0.04)
signup = rng.random(days.size) < base_rate
visits = pd.DataFrame({"day": days, "weekend": is_weekend, "signup": signup})

# Bad design: blue on weekdays, green on weekends.
visits["arm_bad"] = np.where(visits["weekend"], "green", "blue")
# Good design: a fair coin per visitor.
visits["arm_rand"] = rng.choice(["blue", "green"], size=len(visits))

print(visits.groupby("arm_bad")["signup"].mean().round(4))
print(visits.groupby("arm_rand")["signup"].mean().round(4))
```

<!-- output -->
```text
arm_bad
blue     0.0379
green    0.0746
Name: signup, dtype: float64
arm_rand
blue     0.0465
green    0.0503
Name: signup, dtype: float64
```

The "weekday vs weekend" design says green wins by about 3.7 points, but the button has no effect, so that is entirely the weekend. The randomized comparison differs by only about 0.4 points, which is inside the noise you expect from 14,000 users per arm. This is the whole reason for the method: randomization makes the **other causes** equal across arms.

## 1.2 Randomizing in code: a stable hash

In production you do not flip a coin each time a user visits, because the same user must see the same arm every time. The standard trick is to hash the user id together with an experiment name (a "salt") and use the hash to decide.

```python
def assign(user_id, salt, n_arms=2):
    digest = hashlib.md5(f"{salt}:{user_id}".encode()).hexdigest()
    return int(digest[:8], 16) % n_arms

print([assign(u, "btn_color_v1") for u in range(1001, 1013)])
print([assign(u, "btn_color_v1") for u in range(1001, 1013)])   # same ids, same answer
print([assign(u, "other_test") for u in range(1001, 1013)])      # new salt reshuffles

arms = pd.Series([assign(u, "btn_color_v1") for u in range(100_000, 110_000)])
print(arms.value_counts().sort_index())
```

<!-- output -->
```text
[0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1]
[0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1]
[1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1]
0    5040
1    4960
Name: count, dtype: int64
```

Three properties matter. It is **deterministic** (the second line equals the first), it is **independent between experiments** (a new salt gives a different split, so experiments do not line up with each other), and it is **close to** 50/50 on large populations, not exactly 50/50. That last point is why we need the SRM check in Level 2.

> Note: use a real cryptographic or well-mixed hash and a salt per experiment. Hashing the id alone would give every experiment the same split.

## 1.3 Unit, primary metric, denominator

Before looking at any data, write down three things.

- **Unit:** the visitor (by user id, or cookie for logged-out people). Say it out loud: "one row is one visitor".
- **Primary metric:** signup rate = signups divided by visitors who were exposed to the button. One number, decided up front.
- **Denominator:** everyone assigned **and** exposed, in both arms. Excluding people after the fact (for example "only people who scrolled") can bias the result if the treatment changes who scrolls.

A tiny dataset to practice on, small enough to check by eye:

```python
tiny = pd.DataFrame(
    {
        "user_id": range(1, 9),
        "arm": ["A", "B", "A", "B", "A", "B", "A", "B"],
        "signed_up": [0, 1, 0, 0, 1, 1, 0, 1],
    }
)
summary = tiny.groupby("arm")["signed_up"].agg(visitors="count", signups="sum", rate="mean")
print(summary)
```

<!-- output -->
```text
     visitors  signups  rate
arm                         
A           4        1  0.25
B           4        3  0.75
```

Hand check: A has users 1, 3, 5, 7 with outcomes 0, 0, 1, 0, so 1 signup out of 4 (0.25). B has users 2, 4, 6, 8 with outcomes 1, 0, 1, 1, so 3 out of 4 (0.75). The difference of 0.5 is not trustworthy, as with 4 users per arm one extra signup changes the rate by 25 points. Next we quantify "how trustworthy".

## 1.4 The two-proportion test by hand

Say control has \(k_A=120\) signups out of \(n_A=2400\) visitors and treatment has \(k_B=156\) out of \(n_B=2400\). The observed rates are \(\hat p_A=0.05\) and \(\hat p_B=0.065\).

Under \(H_0\) both arms share one rate; the best estimate of it pools both arms: \(\hat p=\frac{k_A+k_B}{n_A+n_B}\). The standard error of the difference under \(H_0\) is

\[
\operatorname{SE}_0=\sqrt{\hat p(1-\hat p)\left(\frac{1}{n_A}+\frac{1}{n_B}\right)},\qquad z=\frac{\hat p_B-\hat p_A}{\operatorname{SE}_0}.
\]

The two-sided p-value is \(2(1-\Phi(|z|))\) where \(\Phi\) is the standard normal CDF. Compute it step by step so you can repeat it on a whiteboard:

```python
kA, nA, kB, nB = 120, 2400, 156, 2400
pA, pB = kA / nA, kB / nB
pooled = (kA + kB) / (nA + nB)
se0 = math.sqrt(pooled * (1 - pooled) * (1 / nA + 1 / nB))
z = (pB - pA) / se0
p_value = 2 * (1 - N01.cdf(abs(z)))
print("pA =", pA, " pB =", pB, " diff =", round(pB - pA, 4))
print("pooled =", round(pooled, 5))
print("SE0 =", round(se0, 5))
print("z =", round(z, 3), " p-value =", round(p_value, 4))

# Confidence interval for the difference uses the UNPOOLED standard error.
se_u = math.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)
lo, hi = (pB - pA) - 1.96 * se_u, (pB - pA) + 1.96 * se_u
print("95% CI for the lift (points):", round(lo * 100, 2), "to", round(hi * 100, 2))
```

<!-- output -->
```text
pA = 0.05  pB = 0.065  diff = 0.015
pooled = 0.0575
SE0 = 0.00672
z = 2.232  p-value = 0.0256
95% CI for the lift (points): 0.18 to 2.82
```

The pooled rate is 276/4800 = 0.0575. The z-statistic is about 2.2, the p-value about 0.026: if the buttons were identical, a gap this large would show up in about 2.6% of experiments. The 95% interval for the lift runs from roughly 0.2 to 2.8 points, which tells you far more than the p-value alone: it excludes zero, but the true lift could be small or large.

Why two different standard errors? The test statistic assumes \(H_0\) is true, so it pools. The interval describes the effect we actually estimated, so it keeps the two rates separate.

## 1.5 Warning: the single comparison trap

Sorting through many outcomes and reporting the best one. A quick reproduction: on pure noise, look at 10 metrics and keep the smallest p-value.

```python
rng = np.random.default_rng(1)
best_p = []
for _ in range(2000):
    a = rng.binomial(2000, 0.05, size=10)
    b = rng.binomial(2000, 0.05, size=10)
    pool = (a + b) / 4000
    se = np.sqrt(pool * (1 - pool) * (2 / 2000))
    zz = np.abs((b - a) / 2000 / se)
    best_p.append(2 * (1 - np.vectorize(N01.cdf)(zz)).min())
print("share of null experiments with at least one p < 0.05 among 10 metrics:", round((np.array(best_p) < 0.05).mean(), 3))
```

<!-- output -->
```text
share of null experiments with at least one p < 0.05 among 10 metrics: 0.394
```

Reporting only the winner gives a "significant" result in roughly four out of ten experiments when there is nothing there. Fix: choose the primary metric before the test. The fix is developed in Level 3.

## Level 1 self-check

- Can you say why a weekday-versus-weekend comparison is not an experiment?
- Can you explain what a salted hash guarantees and what it does not?
- Can you compute pooled rate, SE, z and p for two counts without a library?
- Can you say why the test uses a pooled SE but the interval does not?

---

# Level 2: Working practitioner

Goal: size the test, run a full button test from design to decision, and verify the experiment is valid before believing the result.

## 2.1 Sample size and MDE

A test has to be big enough to see the effect you care about. The formula, for two arms of equal size, significance \(\alpha\) (two-sided) and power \(1-\beta\), is

\[
n=\frac{\left(z_{1-\alpha/2}\sqrt{2\bar p(1-\bar p)}+z_{1-\beta}\sqrt{p_1(1-p_1)+p_2(1-p_2)}\right)^{2}}{(p_2-p_1)^{2}},\quad \bar p=\tfrac{p_1+p_2}{2}.
\]

Symbols: \(n\) is the number of users **per arm**; \(p_1\) is the baseline rate; \(p_2=p_1+\delta\) is the rate you want to detect; \(z_{1-\alpha/2}\) is the normal quantile for the significance level (1.96 for 5%); \(z_{1-\beta}\) is the normal quantile for power (0.84 for 80%). A simpler approximation for the **MDE** given \(n\) is

\[
\text{MDE}\approx\left(z_{1-\alpha/2}+z_{1-\beta}\right)\sqrt{\frac{2\,p(1-p)}{n}} .
\]

```python
def n_per_arm(p1, p2, alpha=0.05, power=0.8):
    za, zb = N01.inv_cdf(1 - alpha / 2), N01.inv_cdf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return num / (p2 - p1) ** 2

def mde(p, n, alpha=0.05, power=0.8):
    za, zb = N01.inv_cdf(1 - alpha / 2), N01.inv_cdf(power)
    return (za + zb) * math.sqrt(2 * p * (1 - p) / n)

print("n per arm to detect 5% -> 6%:", math.ceil(n_per_arm(0.05, 0.06)))
rows = []
for n in (1000, 4000, 8200, 16000, 64000):
    m = mde(0.05, n)
    rows.append({"n per arm": n, "MDE (points)": round(m * 100, 2), "relative": f"{m / 0.05:.0%}"})
print(pd.DataFrame(rows))

# Round trip: ask for the n that detects the MDE we just computed.
m = mde(0.05, 8200)
print("round trip n:", round(n_per_arm(0.05, 0.05 + m)))
```

<!-- output -->
```text
n per arm to detect 5% -> 6%: 8158
   n per arm  MDE (points) relative
0       1000          2.73      55%
1       4000          1.37      27%
2       8200          0.95      19%
3      16000          0.68      14%
4      64000          0.34       7%
round trip n: 8936
```

To detect 5% to 6% you need about 8,150 users per arm. The table shows the other direction: with 1,000 users per arm only effects over about 2.7 points (55% relative) are detectable. The MDE shrinks like \(1/\sqrt n\). The round trip (computing the MDE for 8,200 users, then asking for the \(n\) that detects that MDE) lands near 8,900, about 9% higher, because the shortcut uses the baseline variance for both arms while the full formula also accounts for the larger variance of the improved arm. Treat the MDE shortcut as a slightly optimistic back-of-envelope. Duration follows from traffic: if 2,000 eligible visitors arrive a day, 16,300 users take about 8 days, and you round up to **whole weeks** to cover weekday patterns.

## 2.2 A full worked button test

Design first (written down before any data):

- **Hypothesis:** a green button increases signup rate versus blue.
- **Unit:** visitor id. **Randomization:** salted hash, 50/50.
- **Primary metric:** signups divided by exposed visitors. **Guardrail:** none for this simple test.
- **Baseline:** 5%. **MDE:** 1 point (5% to 6%). **Alpha:** 5%, **power:** 80%. **Sample:** about 8,150 per arm.
- **Decision rule:** ship if the 95% interval for the lift is above 0 and the lower end is not trivial; otherwise do not ship.

Now simulate 17,000 visitors over 14 days. Mobile visitors convert at 4%, desktop at 6.75%, 60% are mobile, so the baseline is about 5.1%. In the simulation the treatment multiplies each visitor's signup probability by 1.2, an absolute lift near one point.

```python
rng = np.random.default_rng(10)
N = 17_000
users = pd.DataFrame({"user_id": np.arange(100_000, 100_000 + N)})
users["first_day"] = rng.integers(1, 15, size=N)
users["device"] = rng.choice(["mobile", "desktop"], size=N, p=[0.6, 0.4])
users["arm"] = np.where([assign(u, "btn_color_v1") == 1 for u in users["user_id"]], "treatment", "control")
base = np.where(users["device"] == "mobile", 0.04, 0.0675)
p_signup = base * np.where(users["arm"] == "treatment", 1.2, 1.0)
users["signup"] = rng.random(N) < p_signup

print(users.head())
print(users.groupby("arm").agg(visitors=("signup", "size"), signups=("signup", "sum"), rate=("signup", "mean")))
```

<!-- output -->
```text
   user_id  first_day   device        arm  signup
0   100000         11   mobile  treatment   False
1   100001         14   mobile    control   False
2   100002          4   mobile    control   False
3   100003          3  desktop    control   False
4   100004         12   mobile    control    True
           visitors  signups      rate
arm                                   
control        8502      428  0.050341
treatment      8498      484  0.056955
```

Before looking at the rates, check that the experiment is valid (next section). To keep the thread, here is the test itself, written as a reusable function that returns everything you would report:

```python
def ab_report(df, arm_col="arm", y_col="signup", a="control", b="treatment"):
    ga, gb = df.loc[df[arm_col] == a, y_col], df.loc[df[arm_col] == b, y_col]
    nA, nB, kA, kB = len(ga), len(gb), ga.sum(), gb.sum()
    pA, pB = kA / nA, kB / nB
    pool = (kA + kB) / (nA + nB)
    z = (pB - pA) / math.sqrt(pool * (1 - pool) * (1 / nA + 1 / nB))
    p = 2 * (1 - N01.cdf(abs(z)))
    se_u = math.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)
    return {"nA": int(nA), "nB": int(nB), "rateA": float(pA), "rateB": float(pB), "lift_pts": float((pB - pA) * 100),
            "ci_low_pts": float((pB - pA - 1.96 * se_u) * 100), "ci_high_pts": float((pB - pA + 1.96 * se_u) * 100),
            "z": float(z), "p": float(p)}

res = ab_report(users)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
```

<!-- output -->
```text
{'nA': 8502, 'nB': 8498, 'rateA': 0.0503, 'rateB': 0.057, 'lift_pts': 0.6613, 'ci_low_pts': -0.016, 'ci_high_pts': 1.3387, 'z': 1.9135, 'p': 0.0557}
```

Read the result in the order you would say it to a Product Owner: sample sizes (8,502 and 8,498), the two rates (5.03% and 5.70%), the lift of about 0.66 points, its interval (from about -0.02 to +1.34 points), then the p-value (0.056). The decision rule was fixed in advance: ship if the interval is above zero. It is not, just barely, so the rule says **do not ship on this evidence**. Be careful how you say it: the estimate is positive, the interval comfortably contains the 1-point lift we designed for, and a test with 80% power misses a real 1-point effect about one time in five. The honest message is "promising but not proven". The tempting fix, adding more visitors until p drops under 0.05, is peeking (Level 3). The clean options are to accept the uncertainty, or to run a new pre-registered confirmation test sized from this estimate. (We know in this simulation that the true lift is about 1 point; a real team would not.)

## 2.3 Experiment validity: check before you believe

A p-value is only trustworthy when the experiment ran as designed. Five checks, in order.

### Check 1: sample ratio mismatch (chi-square by hand)

The planned split was 50/50. Observed counts are never exactly equal, but a large gap signals trouble. The chi-square statistic compares observed counts \(O_i\) to expected counts \(E_i\) (planned share times total):

\[
\chi^{2}=\sum_i \frac{(O_i-E_i)^2}{E_i},\qquad \text{degrees of freedom}=\text{arms}-1 .
\]

For one degree of freedom, the p-value has a closed form: \(p=\operatorname{erfc}\!\left(\sqrt{\chi^2/2}\right)\). For two degrees of freedom it is \(p=e^{-\chi^2/2}\). Hand example: a 50/50 test shows 5,180 and 4,820 users. \(E=5{,}000\) each. \(\chi^2=\frac{180^2}{5000}+\frac{180^2}{5000}=6.48+6.48=12.96\).

```python
def srm_check(observed, planned_share):
    total = sum(observed)
    expected = [total * s for s in planned_share]
    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    df = len(observed) - 1
    if df == 1:
        p = math.erfc(math.sqrt(chi2 / 2))
    elif df == 2:
        p = math.exp(-chi2 / 2)
    else:
        raise ValueError("this helper supports 2 or 3 arms only")
    return float(chi2), float(p)

print("hand example 5180 vs 4820:", srm_check([5180, 4820], [0.5, 0.5]))
counts = users["arm"].value_counts()
print(counts.to_dict())
print("our button test:", srm_check([counts["control"], counts["treatment"]], [0.5, 0.5]))
print("three arms 3400/3300/3300 planned equal:", srm_check([3400, 3300, 3300], [1 / 3] * 3))
```

<!-- output -->
```text
hand example 5180 vs 4820: (12.96, 0.000318217180315068)
{'control': 8502, 'treatment': 8498}
our button test: (0.0009411764705882353, 0.9755258582101648)
three arms 3400/3300/3300 planned equal: (2.0, 0.36787944117144233)
```

\(\chi^2=12.96\) gives p of about 0.0003: such an imbalance would arise by chance about 3 in 10,000 times, so it is a real mismatch, not noise. Teams commonly alarm at \(p<0.001\) for SRM since it is run on every experiment. Our button test passes: 8,502 versus 8,498 gives \(\chi^2\approx 0.001\) and a p-value near 0.98. When the SRM fails, **stop**. Do not read the metric. Look for: a redirect that loses users in one arm, bots filtered in only one arm, assignment happening after a step that differs by arm, or a logging bug.

### Check 2: covariate balance

Randomization should make the arms alike on anything fixed before the test, such as device. Compare shares and compute the standardized mean difference (SMD), \(\text{SMD}=\frac{p_1-p_2}{\sqrt{(p_1(1-p_1)+p_2(1-p_2))/2}}\); a common rule of thumb flags values above about 0.1 in absolute value.

```python
bal = users.groupby("arm")["device"].apply(lambda s: (s == "mobile").mean())
p1, p2 = bal["control"], bal["treatment"]
smd = (p1 - p2) / math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
print(bal.round(4).to_dict(), " SMD =", round(smd, 4))
print(users.groupby("arm")["first_day"].mean().round(2).to_dict())
```

<!-- output -->
```text
{'control': 0.6035, 'treatment': 0.6081}  SMD = -0.0095
{'control': 7.47, 'treatment': 7.54}
```

Balance within chance is the expected result. If the SMD is large on a pre-experiment variable, either assignment is broken (look at SRM too) or you are looking at a filtered subset.

### Check 3: an A/A test

An A/A test uses the same pipeline but gives everyone the same experience. If the system is healthy, the false-positive rate must be about 5%. Using the visitors we have, re-randomize them with 200 different salts (the outcomes do not change, so any "effect" is pure assignment noise), then also simulate many independent A/A tests with binomial draws to get a precise rate.

```python
sub = users.head(8000)
sig = 0
pvals = []
for s in range(200):
    arm = np.array([assign(u, f"aa_salt_{s}") for u in sub["user_id"]])
    tmp = pd.DataFrame({"arm": np.where(arm == 1, "treatment", "control"), "signup": sub["signup"].to_numpy()})
    pvals.append(ab_report(tmp)["p"])
pvals = np.array(pvals)
print("re-randomized A/A (200 salts): share p<0.05 =", (pvals < 0.05).mean())

rng = np.random.default_rng(11)
kA, kB = rng.binomial(4000, 0.05, size=20_000), rng.binomial(4000, 0.05, size=20_000)
pool = (kA + kB) / 8000
zz = (kB - kA) / 4000 / np.sqrt(pool * (1 - pool) * 2 / 4000)
print("binomial A/A (20,000 tests): share p<0.05 =", round((np.abs(zz) > 1.96).mean(), 4))
```

<!-- output -->
```text
re-randomized A/A (200 salts): share p<0.05 = 0.06
binomial A/A (20,000 tests): share p<0.05 = 0.0512
```

The 200-salt run is noisy (with 200 repeats the standard error of a 5% rate is about 1.5 points) but should be near 5%. The 20,000-test simulation is tight around 5%. If an A/A in your real system gives 10% false positives, the pipeline (or its variance formula) is wrong, and no A/B result from it can be trusted.

### Check 4: logging checks

Real logs are messy. Typical problems: a user appears in both arms, a signup is logged before the exposure, signups with no exposure at all, duplicated events. A small messy table shows the checks:

```python
events = pd.DataFrame(
    {
        "event_id": [1, 2, 3, 4, 4, 5, 6, 7, 8, 9],
        "user_id": [1, 1, 2, 3, 3, 4, 5, 6, 6, 7],
        "arm": ["control", "treatment", "treatment", "control", "control", "treatment", "control", "control", "control", "treatment"],
        "type": ["exposure", "exposure", "exposure", "exposure", "exposure", "signup", "exposure", "exposure", "signup", "exposure"],
        "ts": pd.to_datetime(["2026-03-02 10:00", "2026-03-02 11:00", "2026-03-02 10:05", "2026-03-02 10:10", "2026-03-02 10:10",
                              "2026-03-02 10:20", "2026-03-02 10:30", "2026-03-02 10:40", "2026-03-02 10:35", "2026-03-02 10:50"]),
    }
)
print("duplicate event ids:", events["event_id"].duplicated().sum())
arms_per_user = events.groupby("user_id")["arm"].nunique()
print("users in more than one arm:", arms_per_user[arms_per_user > 1].index.tolist())
exp_first = events[events["type"] == "exposure"].groupby("user_id")["ts"].min()
sign = events[events["type"] == "signup"].set_index("user_id")["ts"]
print("signups with no exposure:", sorted(set(sign.index) - set(exp_first.index)))
joined = sign.to_frame("signup_ts").join(exp_first.rename("first_exposure_ts"), how="inner")
print("signup before exposure:", joined[joined["signup_ts"] < joined["first_exposure_ts"]].index.tolist())
```

<!-- output -->
```text
duplicate event ids: 1
users in more than one arm: [1]
signups with no exposure: [4]
signup before exposure: [6]
```

Each check finds one planted problem: event 4 is duplicated; user 1 appears in both arms; user 4 signed up with no exposure row; user 6 signed up at 10:35 before the first exposure logged at 10:40. Rules: drop duplicate events by id, exclude users in multiple arms and **count them** (a large count means assignment is leaking), and treat the others as logging bugs to resolve before analyzing.

### Check 5: novelty and primacy

Look at the effect over time, and separately for new versus returning users. A real, durable effect should be roughly stable once the first days pass. A simulated example where the lift fades:

```python
rng = np.random.default_rng(12)
rows = []
for d in range(1, 15):
    lift = 0.012 * math.exp(-(d - 1) / 3)       # novelty: the lift decays
    a = rng.binomial(6000, 0.05)
    b = rng.binomial(6000, 0.05 + lift)
    rows.append({"day": d, "rate_ctrl": a / 6000, "rate_trt": b / 6000})
nov = pd.DataFrame(rows)
nov["lift_pts"] = (nov["rate_trt"] - nov["rate_ctrl"]) * 100
nov["week"] = np.where(nov["day"] <= 7, "week 1", "week 2")
print(nov.groupby("week")[["rate_ctrl", "rate_trt", "lift_pts"]].mean().round(4))
```

<!-- output -->
```text
        rate_ctrl  rate_trt  lift_pts
week                                 
week 1     0.0497    0.0552    0.5476
week 2     0.0490    0.0506    0.1571
```

Week 1 averages a lift of about 0.55 points and week 2 only about 0.16 (the true lift in this simulation is near 0.05 by week 2; the weekly average carries noise of roughly 0.15 points). A test run only for week 1 would overstate the long-run effect, so run at least two weeks when you suspect novelty, and compare the first-week lift to the second. The mirror image, **primacy**, is a dip at first because existing users are used to the old design and recover later.

## 2.4 Warnings

### Warning 1: ignoring the SRM and analyzing anyway

Suppose a bug drops mobile users who see the treatment (the page crashes before logging). The metric looks great:

```python
rng = np.random.default_rng(13)
n_each = 10_000
dev = rng.choice(["mobile", "desktop"], size=2 * n_each, p=[0.6, 0.4])
arm = np.array(["control"] * n_each + ["treatment"] * n_each)
rate = np.where(dev == "mobile", 0.04, 0.0675)        # no true effect
y = rng.random(2 * n_each) < rate
broken = pd.DataFrame({"arm": arm, "device": dev, "signup": y})
lost = (broken["arm"] == "treatment") & (broken["device"] == "mobile") & (rng.random(2 * n_each) < 0.4)
observed = broken[~lost]
print(observed["arm"].value_counts().to_dict())
print("SRM:", srm_check(observed["arm"].value_counts()[["control", "treatment"]].tolist(), [0.5, 0.5]))
print({k: round(v, 4) for k, v in ab_report(observed).items() if k in ("rateA", "rateB", "lift_pts", "p")})
```

<!-- output -->
```text
{'control': 10000, 'treatment': 7532}
SRM: (347.42322610084415, 1.542675109095964e-77)
{'rateA': 0.0467, 'rateB': 0.0566, 'lift_pts': 0.9859, 'p': 0.0033}
```

There is no true effect, yet the treatment "wins" because the dropped users were the low-converting mobile ones. The SRM check is the alarm that would have caught this: the arm sizes differ far beyond chance. Fix: run the SRM check automatically, and investigate the cause before reading the metric.

### Warning 2: testing at the wrong unit

Randomize by user but analyze by session. If treated users have more sessions, rows are not independent (the same user repeats), and the p-value is too small. A reproduction with a user-level effect of zero:

```python
rng = np.random.default_rng(14)
n_users = 4000
u = pd.DataFrame({"user": np.arange(n_users), "arm": rng.choice(["control", "treatment"], n_users)})
u["propensity"] = rng.beta(0.5, 9.5, size=n_users)          # user-level tendency; same in both arms
u["sessions"] = 1 + rng.poisson(4, size=n_users)
sess = u.loc[u.index.repeat(u["sessions"])].reset_index(drop=True)
sess["signup"] = rng.random(len(sess)) < sess["propensity"]
print("session-level:", {k: round(v, 4) for k, v in ab_report(sess).items() if k in ("lift_pts", "p")})
per_user = sess.groupby(["user", "arm"], as_index=False)["signup"].max()
print("user-level   :", {k: round(v, 4) for k, v in ab_report(per_user).items() if k in ("lift_pts", "p")})

# How often does the session-level test cry wolf under H0?
fp = []
for s in range(300):
    arm_s = rng.choice(["control", "treatment"], n_users)
    sess_arm = np.repeat(arm_s, u["sessions"].to_numpy())
    tmp = pd.DataFrame({"arm": sess_arm, "signup": sess["signup"].to_numpy()})
    fp.append(ab_report(tmp)["p"] < 0.05)
print("session-level false-positive rate over 300 re-randomizations:", np.mean(fp))
```

<!-- output -->
```text
session-level: {'lift_pts': 0.057, 'p': 0.8534}
user-level   : {'lift_pts': 0.6439, 'p': 0.6045}
session-level false-positive rate over 300 re-randomizations: 0.11333333333333333
```

The re-randomization at the end is an A/A test on the same data. The session-level analysis rejects about 11% of the time (300 repeats, so give or take 2 points), roughly double the nominal 5%, because sessions of the same user are correlated and the formula assumes independence. Fix: aggregate to the randomization unit (one row per user), or use the delta method (Level 3).

### Warning 3: declaring victory after a week-1 spike

Using `nov` from check 5: the first week average lift looks encouraging, and the second week is weaker. If the test ends the moment week 1 reaches significance, the decision rests on a novelty effect. The fix is the design rule above: fix the duration (whole weeks, at least two when novelty is plausible), and compare week 1 to week 2.

## Level 2 self-check

- Can you compute the sample size per arm for a baseline of 5% and an MDE of 1 point, and say how it changes if the MDE halves?
- Can you do an SRM chi-square test by hand and say what to do when it fails?
- Can you name three logging checks and what each one catches?
- Can you describe an A/A test and what a 10% false-positive rate would mean?
- Can you explain why analyzing sessions when you randomized users inflates false positives?

---

# Level 3: Senior / Lead

Goal: handle repeated looks, many metrics, interference, ratio metrics, guardrails and variance reduction, and know what to do when a test is invalid or inconclusive.

## 3.1 Peeking and sequential testing

If you look at a fixed-sample test several times and stop at the first \(p<0.05\), the false-positive rate climbs well above 5%. Sequential designs fix this by making the bar higher at early looks. To avoid heavy theory, calibrate the boundaries by simulation. With \(K\) equally spaced looks, the z-statistic at look \(k\) under \(H_0\) is \(Z_k=S_k/\sqrt k\) where \(S_k\) is a cumulative sum of independent standard normal increments.

- **Naive:** reject if \(|Z_k|>1.96\) at any look.
- **Pocock:** the same constant bar \(c_P\) at every look; choose \(c_P\) so the overall false-positive rate is 5%.
- **O'Brien-Fleming style:** a high bar early that falls over time, \(c_{OF}\sqrt{K/k}\); choose \(c_{OF}\) so the overall rate is 5%.

```python
rng = np.random.default_rng(20)
K, S = 5, 200_000
incr = rng.standard_normal((S, K))
S_k = incr.cumsum(axis=1)
ks = np.arange(1, K + 1)
Z0 = np.abs(S_k / np.sqrt(ks))

naive_rate = (Z0 > 1.96).any(axis=1).mean()
c_pocock = np.quantile(Z0.max(axis=1), 0.95)
scaled = Z0 * np.sqrt(ks / K)             # divide the bar's shape sqrt(K/k) out
c_obf = np.quantile(scaled.max(axis=1), 0.95)
print("naive 1.96 at every look, false positive rate:", round(naive_rate, 4))
print("Pocock constant bar:", round(c_pocock, 3))
print("O'Brien-Fleming c:", round(c_obf, 3), " bars by look:", np.round(c_obf * np.sqrt(K / ks), 3))
```

<!-- output -->
```text
naive 1.96 at every look, false positive rate: 0.1421
Pocock constant bar: 2.416
O'Brien-Fleming c: 2.038  bars by look: [4.558 3.223 2.632 2.279 2.038]
```

The calibrated constants land near the published values (about 2.41 for Pocock and about 2.04 for O'Brien-Fleming with 5 looks), and the naive plan has a false positive rate near 14%. The price of looking is paid in power and sample size. Check by simulation with a real effect, calibrated so a fixed-sample test has about 80% power (expected final z of 2.8):

```python
mu = 2.8 / math.sqrt(K)                    # drift per look so that E[Z_K] = 2.8
S_alt = (incr + mu).cumsum(axis=1)
Z1 = S_alt / np.sqrt(ks)
bars = {
    "fixed (look only at the end, 1.96)": np.array([np.inf] * (K - 1) + [1.96]),
    "Pocock": np.full(K, c_pocock),
    "O'Brien-Fleming": c_obf * np.sqrt(K / ks),
}
rows = []
for name, bar in bars.items():
    crossed = Z1 > bar
    power = crossed.any(axis=1).mean()
    stop_look = np.where(crossed.any(axis=1), crossed.argmax(axis=1) + 1, K)
    rows.append({"design": name, "power": round(power, 3), "avg looks used": round(stop_look.mean(), 2)})
print(pd.DataFrame(rows))
```

<!-- output -->
```text
                               design  power  avg looks used
0  fixed (look only at the end, 1.96)  0.799            5.00
1                              Pocock  0.706            3.54
2                     O'Brien-Fleming  0.788            4.00
```

Fixed-sample power is 0.80. O'Brien-Fleming keeps almost all of it (0.79) and uses 4.0 of the 5 looks on average, so it saves traffic when the effect is real. Pocock loses a lot of power here (0.71) because its bar is high at the final look (2.42 instead of 2.04), though it stops earlier (3.5 looks on average). O'Brien-Fleming makes early looks nearly impossible to pass and spends little at the end, which is why it is the common default. In practice use a well-tested library or platform rather than rolling your own, but understand the idea: **the allowed error is spent across looks.**

## 3.2 Multiple variants and metrics

With 3 variants against one control, or with many metrics, the chance of at least one false positive grows. Three standard corrections, implemented by hand:

- **Bonferroni:** reject if \(p_i\le\alpha/m\). Simple and conservative.
- **Holm:** sort p-values ascending, compare the \(i\)-th smallest (counting from 1) with \(\alpha/(m-i+1)\), and stop at the first failure. Always at least as powerful as Bonferroni.
- **Benjamini-Hochberg (BH):** controls the false discovery rate. Find the largest \(i\) with \(p_{(i)}\le \frac{i}{m}q\), reject all up to it.

```python
def bonferroni(p, alpha=0.05):
    return [x <= alpha / len(p) for x in p]

def holm(p, alpha=0.05):
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    reject = [False] * m
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject

def benjamini_hochberg(p, q=0.05):
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    cutoff = -1
    for rank, i in enumerate(order, start=1):
        if p[i] <= rank / m * q:
            cutoff = rank
    reject = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= cutoff:
            reject[i] = True
    return reject

metric_p = {"signup_rate": 0.001, "time_to_signup": 0.008, "pages_per_visit": 0.012, "email_opt_in": 0.041, "scroll_depth": 0.20, "bounce": 0.70}
plist = list(metric_p.values())
out = pd.DataFrame({"p": plist, "raw<0.05": [x < 0.05 for x in plist], "Bonferroni": bonferroni(plist),
                    "Holm": holm(plist), "BH q=0.05": benjamini_hochberg(plist)}, index=list(metric_p))
print(out)
```

<!-- output -->
```text
                     p  raw<0.05  Bonferroni   Holm  BH q=0.05
signup_rate      0.001      True        True   True       True
time_to_signup   0.008      True        True   True       True
pages_per_visit  0.012      True       False   True       True
email_opt_in     0.041      True       False  False      False
scroll_depth     0.200     False       False  False      False
bounce           0.700     False       False  False      False
```

Four of the six raw p-values are below 0.05. Bonferroni (bar 0.05/6 = 0.0083) keeps the two smallest. Holm and BH keep three, and none of the methods keeps the 0.041. Which to use: Bonferroni or Holm when a false positive is costly and the number of tests is small; BH when you are screening many exploratory metrics and can tolerate a share of false discoveries. The cleanest approach is still design: **one primary metric**, a short list of secondary metrics, and everything else exploratory.

Check that the correction does its job. Simulate 20,000 experiments with 3 variants vs control under no effect:

```python
rng = np.random.default_rng(21)
reps, m = 20_000, 3
pv = rng.uniform(size=(reps, m))
print("any raw p<0.05:", round((pv.min(axis=1) < 0.05).mean(), 4), " theory:", round(1 - 0.95**m, 4))
print("any Bonferroni :", round((pv.min(axis=1) < 0.05 / m).mean(), 4))
```

<!-- output -->
```text
any raw p<0.05: 0.1426  theory: 0.1426
any Bonferroni : 0.0507
```

## 3.3 Interference between users

A/B tests assume one user's outcome does not depend on other users' arms (no interference). On social products, marketplaces and referrals that fails. Simulate friend groups of 20 where signups get a boost from friends who are treated:

\[
p_i=0.05+0.01\,T_i+0.02\,\bar T_{-i}
\]

where \(T_i\) is 1 if user \(i\) is treated and \(\bar T_{-i}\) is the share of treated friends. The **direct effect** is 0.01. If we ship to everyone, each user also gets the friends effect: the **total effect** of shipping is 0.01 + 0.02 = 0.03.

```python
rng = np.random.default_rng(22)
G, size = 2000, 20

def simulate(design):
    if design == "user":
        T = rng.integers(0, 2, size=(G, size))
    else:  # cluster: whole groups treated or not
        T = np.repeat(rng.integers(0, 2, size=(G, 1)), size, axis=1)
    others = (T.sum(axis=1, keepdims=True) - T) / (size - 1)
    p = 0.05 + 0.01 * T + 0.02 * others
    Y = rng.random((G, size)) < p
    return T, Y

T, Y = simulate("user")
naive = Y[T == 1].mean() - Y[T == 0].mean()
print("user-level randomization estimate:", round(naive, 4), " (true direct 0.01, true total 0.03)")

T, Y = simulate("cluster")
treated_groups = T[:, 0] == 1
gm = Y.mean(axis=1)
est = gm[treated_groups].mean() - gm[~treated_groups].mean()
se = math.sqrt(gm[treated_groups].var(ddof=1) / treated_groups.sum() + gm[~treated_groups].var(ddof=1) / (~treated_groups).sum())
print("cluster randomization estimate    :", round(est, 4), " +/-", round(1.96 * se, 4))
```

<!-- output -->
```text
user-level randomization estimate: 0.0113  (true direct 0.01, true total 0.03)
cluster randomization estimate    : 0.0314  +/- 0.0049
```

User-level randomization reports about 0.01, only the direct effect, because treated and control users have friends treated at the same rate on average. The test is unbiased for something, but not for the quantity the business cares about (what happens when everyone gets the feature). Cluster randomization, where whole friend groups are treated together, recovers roughly 0.03, at the price of fewer independent units and thus wider intervals (note the analysis at the **group** level). Other tools: geo experiments (cities as units), switchback tests for marketplaces (alternate the whole market over time), and ego-network designs. Say it explicitly: "randomize at the level where interference happens".

## 3.4 Ratio metrics and the delta method

Pricing-page test: the metric is **revenue per session**, the sum of revenue divided by the number of sessions. Both numerator and denominator are random, and sessions belong to users. Treating each session as an independent row understates the uncertainty because sessions of the same user are correlated.

If we randomize by user, each user \(i\) gives a pair \((x_i,y_i)\) (sessions and revenue). The ratio is \(R=\bar y/\bar x\). The delta method gives the variance of a ratio of means:

\[
\operatorname{Var}(R)\approx\frac{1}{n\,\bar x^{2}}\left(\sigma_y^{2}-2R\,\sigma_{xy}+R^{2}\sigma_x^{2}\right)
\]

Here \(n\) is the number of users, \(\bar x,\bar y\) are the per-user means, \(\sigma_x^2,\sigma_y^2\) their variances and \(\sigma_{xy}\) the covariance. It is the same as the variance of the residuals \(y_i-Rx_i\) divided by \(n\bar x^2\). Compute it on a simulated pricing test, and compare with a user-level bootstrap and with the naive session-level formula.

```python
rng = np.random.default_rng(23)

def make_arm(n_users, conv_scale, price_scale):
    q = rng.beta(1, 11, size=n_users) * conv_scale          # user-level conversion tendency
    x = 1 + rng.poisson(2, size=n_users)                      # sessions per user
    purchases = rng.binomial(x, np.clip(q, 0, 1))
    amount = np.where(purchases > 0, rng.gamma(np.maximum(purchases, 1) * 4.0, 5.0 * price_scale), 0.0)
    return x, amount

xA, yA = make_arm(3000, 1.0, 1.0)      # control layout
xB, yB = make_arm(3000, 0.95, 1.10)    # treatment: slightly fewer purchases, higher basket

def ratio_stats(x, y):
    n = len(x)
    R = y.sum() / x.sum()
    resid = y - R * x
    var = resid.var(ddof=1) / (n * x.mean() ** 2)
    return R, var

RA, vA = ratio_stats(xA, yA)
RB, vB = ratio_stats(xB, yB)
diff = RB - RA
se_delta = math.sqrt(vA + vB)
print("revenue/session  control:", round(RA, 4), " treatment:", round(RB, 4), " diff:", round(diff, 4))
print("delta-method SE of diff:", round(se_delta, 4), " z =", round(diff / se_delta, 2))

# Bootstrap over USERS.
boot = []
for _ in range(2000):
    ia = rng.integers(0, 3000, 3000)
    ib = rng.integers(0, 3000, 3000)
    boot.append(yB[ib].sum() / xB[ib].sum() - yA[ia].sum() / xA[ia].sum())
print("bootstrap SE of diff (users)  :", round(float(np.std(boot, ddof=1)), 4))

# Naive: pretend each session is an independent row with revenue y_i / x_i.
sess_rev_A = np.repeat(yA / xA, xA)
sess_rev_B = np.repeat(yB / xB, xB)
se_naive = math.sqrt(sess_rev_A.var(ddof=1) / len(sess_rev_A) + sess_rev_B.var(ddof=1) / len(sess_rev_B))
print("naive session-level SE of diff:", round(se_naive, 4))
```

<!-- output -->
```text
revenue/session  control: 1.764  treatment: 1.7848  diff: 0.0208
delta-method SE of diff: 0.1072  z = 0.19
bootstrap SE of diff (users)  : 0.1068
naive session-level SE of diff: 0.0602
```

The delta-method SE and the user-level bootstrap SE agree closely, which is the evidence that the delta formula is right. The naive session-level SE is smaller, because it counts each user's sessions as independent evidence, so its z-score would be too large. In the interview say: "the unit of randomization is the user, so the variance has to be computed at the user level; for a ratio metric I use the delta method or a user-level bootstrap".

## 3.5 Guardrail metrics

The signup lift is not enough if the treatment also raises complaints, slows the page or reduces later retention. Guardrails are metrics you commit not to harm. They are tested with a **non-inferiority** logic: not "is there a difference?" but "can we rule out a harm bigger than the margin?" Example: the complaint rate is 2.0% in control and 2.3% in treatment, 8,000 visitors per arm, and the team accepts at most a 0.5 point increase.

```python
nA_g, nB_g = 8000, 8000
cA, cB = 0.020, 0.023
diff_g = cB - cA
se_g = math.sqrt(cA * (1 - cA) / nA_g + cB * (1 - cB) / nB_g)
upper = diff_g + N01.inv_cdf(0.95) * se_g       # one-sided 95% upper confidence bound
margin = 0.005
print("diff =", round(diff_g * 100, 2), "points; SE =", round(se_g * 100, 3), "points")
print("one-sided 95% upper bound:", round(upper * 100, 2), "points; margin:", margin * 100, "points")
print("guardrail passes (upper bound below margin):", upper < margin)
print("two-sided test of 'no difference' z =", round(diff_g / se_g, 2))
```

<!-- output -->
```text
diff = 0.3 points; SE = 0.229 points
one-sided 95% upper bound: 0.68 points; margin: 0.5 points
guardrail passes (upper bound below margin): False
two-sided test of 'no difference' z = 1.31
```

The complaint rate is up by 0.3 points. A plain "no difference" test would give a z of about 1.3, i.e. not significant, and a careless reader would say "no harm". The non-inferiority view asks whether the upper bound is below the 0.5 point margin; here it is above it (about 0.68 points), so the guardrail **cannot be declared safe** with this sample: the data does not exclude a harm bigger than the team accepts. "Not significant" is not the same as "safe". Guardrails need their own sample size.

## 3.6 Variance reduction with CUPED

Often the metric is noisy mainly because users differ in ways you already knew before the test (a heavy spender stays a heavy spender). CUPED removes that predictable part. Let \(Y\) be the in-experiment metric and \(X\) a pre-experiment covariate (same metric in the previous period). Define

\[
Y^{\text{cuped}}_i=Y_i-\theta\,(X_i-\bar X),\qquad \theta=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}(X)} .
\]

\(\theta\) is the regression slope of \(Y\) on \(X\), estimated on the pooled data from both arms. Because \(X\) is measured before the experiment, it is independent of the arm, so subtracting \(\theta(X-\bar X)\) shifts every user's value without biasing the difference between arms, but it removes variance. The variance falls by the factor \(1-\rho^2\), where \(\rho\) is the correlation between \(X\) and \(Y\). Implement it and check on simulated spend data, where treatment adds 1.5 to average spend.

```python
def cuped_diff(x_c, y_c, x_t, y_t):
    """Vectorized over axis 0 (rows are experiments). Returns (naive_diff, cuped_diff)."""
    x_all = np.concatenate([x_c, x_t], axis=-1)
    y_all = np.concatenate([y_c, y_t], axis=-1)
    xm = x_all.mean(axis=-1, keepdims=True)
    ym = y_all.mean(axis=-1, keepdims=True)
    theta = ((x_all - xm) * (y_all - ym)).mean(axis=-1, keepdims=True) / x_all.var(axis=-1, keepdims=True)
    adj = lambda x, y: y - theta * (x - xm)
    naive = y_t.mean(axis=-1) - y_c.mean(axis=-1)
    cup = adj(x_t, y_t).mean(axis=-1) - adj(x_c, y_c).mean(axis=-1)
    return naive, cup

rng = np.random.default_rng(24)
n = 4000
x = rng.gamma(2.0, 10.0, size=2 * n)                      # pre-period spend
y = 0.7 * x + rng.normal(0, 8.0, size=2 * n)              # in-experiment spend
y[n:] += 1.5                                              # true treatment effect
x_c, x_t, y_c, y_t = x[:n], x[n:], y[:n], y[n:]
print("correlation(X, Y):", round(np.corrcoef(x, y)[0, 1], 3))

nv, cu = cuped_diff(x_c[None], y_c[None], x_t[None], y_t[None])
print("naive diff:", round(float(nv[0]), 3), " CUPED diff:", round(float(cu[0]), 3))

# Many repeated experiments: compare the spread of the two estimators.
reps, n_small = 3000, 500
x = rng.gamma(2.0, 10.0, size=(reps, 2 * n_small))
y = 0.7 * x + rng.normal(0, 8.0, size=(reps, 2 * n_small))
y[:, n_small:] += 1.5
nv, cu = cuped_diff(x[:, :n_small], y[:, :n_small], x[:, n_small:], y[:, n_small:])
rho = np.corrcoef(x.ravel(), y.ravel())[0, 1]
print("mean of naive estimates :", round(nv.mean(), 3), "  mean of CUPED estimates:", round(cu.mean(), 3), " (true 1.5)")
print("sd naive:", round(nv.std(), 3), " sd CUPED:", round(cu.std(), 3))
print("variance ratio CUPED/naive:", round(cu.var() / nv.var(), 3), " vs 1 - rho^2 =", round(1 - rho**2, 3))
sd_n, sd_c = nv.std(), cu.std()
print("power at 5% (approx, normal):", round(1 - N01.cdf(1.96 - 1.5 / sd_n), 3), "naive;", round(1 - N01.cdf(1.96 - 1.5 / sd_c), 3), "CUPED")
```

<!-- output -->
```text
correlation(X, Y): 0.778
naive diff: 1.394  CUPED diff: 1.462
mean of naive estimates : 1.505   mean of CUPED estimates: 1.481  (true 1.5)
sd naive: 0.79  sd CUPED: 0.508
variance ratio CUPED/naive: 0.414  vs 1 - rho^2 = 0.397
power at 5% (approx, normal): 0.476 naive; 0.839 CUPED
```

Both estimators average close to the true value (within about two simulation standard errors), so CUPED is **unbiased**, but the CUPED estimate is much more concentrated. The variance ratio is close to \(1-\rho^2\), as the theory says. Smaller variance means either a shorter test for the same power or more power for the same traffic. Conditions: the covariate must be measured **before** assignment (otherwise it can be affected by the treatment and bias the result), and it only helps if it is correlated with the metric; new users with no history simply get \(X=\bar X\) or a missing-indicator treatment.

## 3.7 When the test is invalid or inconclusive

Do not force a verdict. Triage in this order:

1. **Invalid design or data** (SRM failed, logging bug, users in both arms, A/A fails): the result is not interpretable at all. Fix the cause, discard the data, rerun. Do not "adjust" the p-value.
2. **Not what was planned** (changed the metric after seeing data, stopped early without a sequential method, analyzed the wrong unit): label the analysis exploratory and say it is hypothesis-generating.
3. **Valid but inconclusive** (interval contains zero and is wide): report what the interval rules out. Compute the effect sizes the data is consistent with.
4. **Valid and conclusive**: apply the pre-agreed decision rule, check the guardrails, then ship, iterate or stop.

An inconclusive example: 5,000 users per arm, 5.0% versus 5.3%.

```python
r = ab_report(pd.DataFrame({
    "arm": ["control"] * 5000 + ["treatment"] * 5000,
    "signup": [1] * 250 + [0] * 4750 + [1] * 265 + [0] * 4735,
}).assign(signup=lambda d: d["signup"].astype(bool)))
print({k: round(v, 4) for k, v in r.items() if k in ("rateA", "rateB", "lift_pts", "ci_low_pts", "ci_high_pts", "p")})
print("planned MDE at this n:", round(mde(0.05, 5000) * 100, 2), "points")
```

<!-- output -->
```text
{'rateA': 0.05, 'rateB': 0.053, 'lift_pts': 0.3, 'ci_low_pts': -0.5664, 'ci_high_pts': 1.1664, 'p': 0.4973}
planned MDE at this n: 1.22 points
```

The test is inconclusive. The p-value is far from 0.05 and the interval runs from a loss of about half a point to a gain of over a point. What the data can say: an effect larger than about 1.2 points is unlikely; what it cannot say: that the button does nothing. The honest options are to run longer (the extra needed \(n\) is computed from the same formula), to accept that the effect is smaller than the business cares about and stop, or to choose a bolder change.

## 3.8 Warnings

### Warning 1: a significant pooled result from a peeking test

Reuse the sequential setup. The naive plan that stops at the first \(|Z|>1.96\) had a false-positive rate near 14% with 5 looks, nearly three times the nominal 5%. A "winner" found that way is much more likely to be noise, and it will usually shrink when rerun. Fix: pre-register looks and use alpha spending, or analyze only at the planned end.

### Warning 2: reading a session-level SE for a user-level ratio metric

In 3.4 the naive session-level standard error was smaller than the delta-method one, so a z-statistic computed from it is inflated. Reproduce it with your own data by computing both and comparing: if they differ much, your p-value is too optimistic. Fix: delta method or user-level bootstrap.

### Warning 3: treating "not significant" as "no harm" on a guardrail

3.5 showed it: a z of 1.3 on the complaint rate, yet the upper bound of the harm was above the accepted margin. Fix: define the margin in advance, size the guardrail test for it, and decide on the bound, not on the p-value.

### Warning 4: user-level randomization where users interact

In 3.3 the user-level test reported the direct effect only, about a third of the effect of shipping. A product team that sees "+1 point" would have underestimated the value of a feature whose benefit spreads. In other settings (shared inventory in a marketplace, drivers and riders) the bias goes the other way and the test overstates the effect. Fix: choose the randomization unit by where interference happens.

## Level 3 self-check

- Can you explain why peeking inflates false positives and describe two ways to control it?
- Can you apply Bonferroni, Holm and BH to six p-values and say when each is appropriate?
- Can you describe a case with interference and the design that fixes it?
- Can you state the delta-method variance for a ratio metric and say why session-level SE is wrong?
- Can you explain CUPED, its conditions and the variance reduction \(1-\rho^2\)?
- Can you give the four-way triage for invalid, off-plan, inconclusive and conclusive tests?

---

# Say it out loud (60-90 seconds)

"Before I look at results I fix the design: randomize by user with a salted hash, one primary metric - signup rate per exposed visitor - a guardrail such as complaints, and a sample size from the baseline and the smallest lift worth shipping. For a five percent baseline and a one point lift that is about eight thousand users per arm, which I round to whole weeks.

When the data comes in I check validity first: sample ratio with a chi-square test, covariate balance, logging problems such as users in both arms, and whether an A/A test on the same pipeline gives about five percent false positives. If any of those fail I stop and debug; I do not read the metric.

Then I run the two-proportion test, but I report the lift with its interval, not only the p-value. I do not peek, unless we use a sequential design, and I do not slice into many metrics without a correction. For ratio metrics such as revenue per session I use the delta method at the user level. If the test is inconclusive I say which effects the interval rules out. And I would not ship on significance alone: I would check the guardrails and whether the lift is worth the cost."

---

# Practice ladder

Each solution defines its own data and can run on its own after the shared definitions in the lesson (imports, `assign`, `ab_report`, `srm_check`, `n_per_arm`, `mde`).

## Easy 1: check that a salted hash splits evenly and is stable

Assign 20,000 user ids to two arms with salt `"ex1"`. Check the split is within 1 point of 50/50 and that rerunning gives the same assignment.

<details>
<summary>Solution</summary>

```python
ex1_ids = range(500_000, 520_000)
ex1_a = np.array([assign(u, "ex1") for u in ex1_ids])
ex1_b = np.array([assign(u, "ex1") for u in ex1_ids])
print("share in arm 1:", ex1_a.mean())
assert abs(ex1_a.mean() - 0.5) < 0.01
assert (ex1_a == ex1_b).all()
```

<!-- output -->
```text
share in arm 1: 0.4985
```

</details>

## Easy 2: two-proportion test by hand

Control: 90 signups of 1,800. Treatment: 117 signups of 1,800. Compute the pooled rate, z and two-sided p-value by hand-style code, then confirm with `ab_report`.

<details>
<summary>Solution</summary>

```python
ex2_ka, ex2_na, ex2_kb, ex2_nb = 90, 1800, 117, 1800
ex2_pool = (ex2_ka + ex2_kb) / (ex2_na + ex2_nb)
ex2_se = math.sqrt(ex2_pool * (1 - ex2_pool) * (1 / ex2_na + 1 / ex2_nb))
ex2_z = (ex2_kb / ex2_nb - ex2_ka / ex2_na) / ex2_se
ex2_p = 2 * (1 - N01.cdf(abs(ex2_z)))
print("pooled", round(ex2_pool, 4), "z", round(ex2_z, 3), "p", round(ex2_p, 4))
ex2_df = pd.DataFrame({"arm": ["control"] * ex2_na + ["treatment"] * ex2_nb,
                       "signup": [True] * ex2_ka + [False] * (ex2_na - ex2_ka) + [True] * ex2_kb + [False] * (ex2_nb - ex2_kb)})
ex2_rep = ab_report(ex2_df)
assert abs(ex2_rep["z"] - ex2_z) < 1e-9 and abs(ex2_rep["p"] - ex2_p) < 1e-12
```

<!-- output -->
```text
pooled 0.0575 z 1.933 p 0.0532
```

</details>

## Medium 1: SRM for three arms

A test planned 50/25/25 across control, A and B saw 5,300, 2,450 and 2,250 users. Run the chi-square check and decide whether to trust the experiment. Verify the p-value for df = 2 against the closed form.

<details>
<summary>Solution</summary>

```python
ex3_obs = [5300, 2450, 2250]
ex3_chi2, ex3_p = srm_check(ex3_obs, [0.5, 0.25, 0.25])
print("chi2", round(ex3_chi2, 3), "p", ex3_p)
ex3_total = sum(ex3_obs)
ex3_manual = sum((o - ex3_total * s) ** 2 / (ex3_total * s) for o, s in zip(ex3_obs, [0.5, 0.25, 0.25]))
assert abs(ex3_manual - ex3_chi2) < 1e-9
assert abs(ex3_p - math.exp(-ex3_chi2 / 2)) < 1e-15
print("investigate" if ex3_p < 0.001 else "split looks fine")
```

<!-- output -->
```text
chi2 44.0 p 2.7894680928689246e-10
investigate
```

</details>

## Medium 2: MDE and sample size are two sides of one formula

Your pricing page gets 3,000 eligible visitors a week and the baseline conversion is 8%. How many weeks do you need to detect a 1-point lift with 80% power at 5% significance (two arms, equal split)? Verify by checking that the MDE at the resulting n is close to 1 point.

<details>
<summary>Solution</summary>

```python
ex4_n = math.ceil(n_per_arm(0.08, 0.09))
ex4_weeks = math.ceil(2 * ex4_n / 3000)
print("n per arm", ex4_n, " total", 2 * ex4_n, " weeks", ex4_weeks)
ex4_mde = mde(0.08, ex4_n)
print("MDE at that n (points):", round(ex4_mde * 100, 3))
assert abs(ex4_mde - 0.01) < 0.0007
assert ex4_weeks * 3000 >= 2 * ex4_n
```

<!-- output -->
```text
n per arm 12208  total 24416  weeks 9
MDE at that n (points): 0.973
```

</details>

## Senior 1: implement CUPED and prove it lowers variance

Simulate 6,000 users with a pre-period metric `x` and an in-experiment metric `y = 0.6 * x + noise`. Apply CUPED with theta from the pooled data. Show that the adjusted metric has lower variance by about \(1-\rho^2\), and that the standard error of the estimated difference shrinks accordingly.

<details>
<summary>Solution</summary>

```python
ex5_rng = np.random.default_rng(31)
ex5_n = 3000
ex5_x = ex5_rng.gamma(3.0, 5.0, size=2 * ex5_n)
ex5_y = 0.6 * ex5_x + ex5_rng.normal(0, 4.0, size=2 * ex5_n)
ex5_arm = np.array([0] * ex5_n + [1] * ex5_n)
ex5_y = ex5_y + 0.3 * ex5_arm
ex5_theta = np.cov(ex5_x, ex5_y)[0, 1] / ex5_x.var(ddof=1)
ex5_adj = ex5_y - ex5_theta * (ex5_x - ex5_x.mean())
rho = np.corrcoef(ex5_x, ex5_y)[0, 1]
ratio = ex5_adj.var() / ex5_y.var()
print("theta", round(ex5_theta, 3), "variance ratio", round(ratio, 3), "1-rho^2", round(1 - rho**2, 3))
def diff_and_se(v):
    a, b = v[ex5_arm == 0], v[ex5_arm == 1]
    return b.mean() - a.mean(), math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))

d_raw, se_raw = diff_and_se(ex5_y)
d_adj, se_adj = diff_and_se(ex5_adj)
print("raw   diff", round(d_raw, 3), "SE", round(se_raw, 3))
print("cuped diff", round(d_adj, 3), "SE", round(se_adj, 3), " (true effect 0.3)")
assert abs(ratio - (1 - rho**2)) < 0.05
assert ratio < 0.9
assert se_adj < se_raw
assert abs(se_adj**2 / se_raw**2 - ratio) < 0.05
```

<!-- output -->
```text
theta 0.613 variance ratio 0.351 1-rho^2 0.351
raw   diff 0.231 SE 0.174
cuped diff 0.084 SE 0.103  (true effect 0.3)
```

</details>

## Senior 2: delta-method SE versus a user bootstrap

Simulate 2,000 users with sessions `x` and revenue `y`, compute revenue per session, and compare the delta-method standard error with a 1,500-resample user-level bootstrap. They should agree within about 15%.

<details>
<summary>Solution</summary>

```python
ex6_rng = np.random.default_rng(32)
ex6_n = 2000
ex6_x = 1 + ex6_rng.poisson(2, size=ex6_n)
ex6_buy = ex6_rng.binomial(ex6_x, 0.08)
ex6_y = np.where(ex6_buy > 0, ex6_rng.gamma(np.maximum(ex6_buy, 1) * 4.0, 5.0), 0.0)
ex6_R = ex6_y.sum() / ex6_x.sum()
ex6_var = (ex6_y - ex6_R * ex6_x).var(ddof=1) / (ex6_n * ex6_x.mean() ** 2)
ex6_se = math.sqrt(ex6_var)
ex6_boot = []
for _ in range(1500):
    idx = ex6_rng.integers(0, ex6_n, ex6_n)
    ex6_boot.append(ex6_y[idx].sum() / ex6_x[idx].sum())
ex6_bse = float(np.std(ex6_boot, ddof=1))
print("R", round(ex6_R, 4), "delta SE", round(ex6_se, 4), "bootstrap SE", round(ex6_bse, 4))
assert abs(ex6_se / ex6_bse - 1) < 0.15
```

<!-- output -->
```text
R 1.506 delta SE 0.0785 bootstrap SE 0.0789
```

</details>

## Explain it to an interviewer

In under a minute: "The green button shows +0.8 points on signups with p = 0.03, but the sample ratio check says 51.8% / 48.2% on 40,000 users. What do you do?" Use the words SRM, chi-square, validity and root cause.

---

# Cheat sheet

- Randomize by a stable salted hash of the user id; the unit of randomization is the unit of analysis.
- Write down hypothesis, unit, primary metric, guardrails, sample size, duration and decision rule before the test.
- Two-proportion z-test: pooled SE for the test, unpooled SE for the interval. Report the lift with its interval.
- Sample size per arm grows like \(1/\delta^2\); MDE shrinks like \(1/\sqrt n\). Run whole weeks.
- Validity first: SRM chi-square (\(p<0.001\) alarm), covariate balance (SMD below about 0.1), A/A false positives near 5%, logging checks, novelty by week.
- Peeking inflates false positives (about 14% with 5 looks at 1.96); use alpha spending (Pocock / O'Brien-Fleming style) or a fixed end.
- Many variants or metrics: one primary metric; Bonferroni / Holm for few and costly errors; BH for screening many.
- Interference: randomize where it happens (clusters, geo, switchback). User-level tests then give the direct effect only.
- Ratio metrics: delta method or user bootstrap; never treat sessions as independent when users were randomized.
- Guardrails use non-inferiority bounds; non-significant is not safe.
- CUPED: \(Y-\theta(X-\bar X)\) with pre-experiment \(X\); variance times \(1-\rho^2\); unbiased.
- Invalid -> fix and rerun; off-plan -> exploratory; inconclusive -> report the interval and what it rules out.
