# Lesson: maximum likelihood, binomial data, intervals, A/B mechanics and a Bayes revisit

This lesson is self-contained. You do not need any other file to follow it. Every number shown was produced by running the code in this lesson with Python and NumPy (no SciPy, no scikit-learn).

**Who it is for:** you, preparing for a data-science interview where someone says "derive the maximum likelihood estimate for a coin", or "the new button has a significant lift, would you ship it?". It starts from "what is a coin flip as a random variable" and ends with how a senior person talks about intervals, power, peeking and what "significant" does and does not prove.

**Example world:** three stories that share the same mathematics. First a coin that may be unfair. Then an email campaign where each recipient either clicks or does not. Then a signup button where each visitor either signs up or does not. In all three, each trial has two outcomes and we want to estimate one probability.

## Why this gets asked

Interviewers use the binomial model because it is the smallest model that still contains all of statistics: a parameter, data, a likelihood, an estimator, its uncertainty, a prior, a test, and a decision. They check four things:

1. You can separate the **parameter** (a fixed unknown number) from the **estimate** (a number computed from data that changes if the data changes).
2. You can derive \(\hat p = k/n\) from scratch, including the second-derivative check, and say why the binomial coefficient does not matter.
3. You know the estimate is noisy, and you can give an interval and say when the textbook interval breaks.
4. You understand what a test result does and does not prove, and you can say it in plain words to a Product Owner.

A strong answer sounds like: "The likelihood is the probability of the data I saw, viewed as a function of the unknown rate. I take the log, differentiate, set to zero and get k over n. The second derivative is negative, so it is a maximum. With zero clicks that estimate is zero, which I do not believe, so I would add a weak prior or report an interval. For the A/B test I would check the design first, then the effect size with its interval, not only the p-value."

## Glossary (read once, refer back)

- **Random variable:** a number whose value depends on chance, such as "number of heads in 10 flips".
- **Bernoulli trial:** one experiment with two outcomes, coded 1 (success) and 0 (failure). The probability of 1 is \(p\).
- **Binomial distribution:** the count of successes in \(n\) independent Bernoulli trials that share the same \(p\). Written \(K \sim \text{Binomial}(n, p)\).
- **Parameter:** a fixed but unknown number that describes the process. Here \(p\), the true success rate.
- **Estimator / estimate:** an estimator is a rule that turns data into a guess for the parameter. The estimate is the number it gives on one dataset. We write the estimate as \(\hat p\) ("p hat").
- **Likelihood \(L(p)\):** the probability of the observed data, written as a function of the parameter \(p\) with the data held fixed.
- **Log-likelihood \(\ell(p)\):** \(\log L(p)\). Products become sums, which are easier to differentiate. Because log is increasing, the maximum is at the same \(p\).
- **MLE (maximum likelihood estimate):** the value of \(p\) that makes the observed data most probable.
- **Standard error (SE):** the typical size of the random error of an estimate, i.e. the standard deviation of \(\hat p\) over repeated datasets.
- **Confidence interval (CI):** a range computed from data by a procedure that, over many repeated datasets, would contain the true parameter a stated share of the time (95%).
- **Coverage:** the share of repeated datasets for which the interval really contains the true parameter. A 95% interval should have 95% coverage.
- **Prior / posterior:** in the Bayesian view, a prior is a distribution for \(p\) before seeing data, and the posterior is the distribution after combining prior and data.
- **Beta distribution \(\text{Beta}(a,b)\):** a distribution on \([0,1]\), the natural prior for a probability. \(a\) and \(b\) behave like "imaginary successes and failures".
- **MAP:** maximum a posteriori, the peak of the posterior.
- **Null hypothesis \(H_0\):** the "nothing is happening" claim, e.g. both buttons have the same signup rate.
- **p-value:** if \(H_0\) were true, the probability of seeing a result at least as extreme as this one. It is not the probability that \(H_0\) is true.
- **Significance level \(\alpha\):** the false-positive rate you accept when \(H_0\) is true, usually 0.05.
- **Power:** the probability of detecting a real effect of a given size. \(1-\beta\), where \(\beta\) is the false-negative rate.
- **MDE:** minimum detectable effect, the smallest true lift you want the test to catch.
- **Peeking:** looking at results repeatedly during the test and stopping when they look good.
- **SRM (sample ratio mismatch):** the observed split between arms differs from the planned split by more than chance allows. A sign the experiment is broken.
- **Novelty effect:** a temporary lift because a change is new, which fades.

## Data used

Three small datasets, defined as we go. We start with a coin: 10 flips, 7 heads. Then an email campaign: 2,000 emails, 90 clicks. Then a signup button: two arms with different visitors and signups. They are all of the form "k successes out of n trials".

---

# Level 1: Foundations

Goal: know what Bernoulli and binomial mean, see that "likelihood" is a function of the parameter, and guess the MLE by intuition before any calculus.

## 1.1 Bernoulli and binomial

One flip of a coin that lands heads with probability \(p\) is a Bernoulli trial. Write \(X=1\) for heads and \(X=0\) for tails. Then \(P(X=1)=p\) and \(P(X=0)=1-p\). A compact way to write both at once is \(P(X=x)=p^x(1-p)^{1-x}\) for \(x\in\{0,1\}\).

If you flip \(n\) times and count heads, the count \(K\) follows the binomial distribution:

\[
P(K=k)=\binom{n}{k}\,p^{k}\,(1-p)^{n-k},\qquad k=0,1,\dots,n .
\]

Every symbol: \(n\) is the number of trials; \(k\) is the number of successes we are asking about; \(p\) is the success probability on each trial; \(\binom{n}{k}=\frac{n!}{k!\,(n-k)!}\) counts the different orders in which \(k\) successes can be placed among \(n\) trials; \(p^k(1-p)^{n-k}\) is the probability of any one specific order (independent trials multiply).

Check it on the smallest example you can do in your head: \(n=3\), \(p=0.5\). There are 8 equally likely sequences. One has 0 heads, three have 1, three have 2, one has 3. So the probabilities are 1/8, 3/8, 3/8, 1/8.

```python
import math
import numpy as np
import pandas as pd
from statistics import NormalDist
from fractions import Fraction

def binom_pmf(k, n, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)

pmf3 = [binom_pmf(k, 3, 0.5) for k in range(4)]
print(pmf3)
print("sum:", sum(pmf3))

# Same n, different p: the distribution moves.
table = pd.DataFrame(
    {
        "k": range(6),
        "p=0.5": [binom_pmf(k, 5, 0.5) for k in range(6)],
        "p=0.3": [binom_pmf(k, 5, 0.3) for k in range(6)],
    }
).round(4)
print(table)
print(table[["p=0.5", "p=0.3"]].sum())
```

<!-- output -->
```text
[0.125, 0.375, 0.375, 0.125]
sum: 1.0
   k   p=0.5   p=0.3
0  0  0.0312  0.1681
1  1  0.1562  0.3601
2  2  0.3125  0.3087
3  3  0.3125  0.1323
4  4  0.1562  0.0283
5  5  0.0312  0.0024
p=0.5    0.9998
p=0.3    0.9999
dtype: float64
```

Read it: each column of probabilities sums to 1 (up to rounding). With \(p=0.3\) most of the mass sits at 0, 1 and 2 heads; with \(p=0.5\) it is symmetric around 2.5.

A quick simulation agrees with the formula. We flip a fair coin 10 times, repeat that 100,000 times, and count how often we see exactly 7 heads.

```python
rng = np.random.default_rng(0)
draws = rng.binomial(n=10, p=0.5, size=100_000)
print("simulated P(K=7):", (draws == 7).mean())
print("formula   P(K=7):", binom_pmf(7, 10, 0.5))
```

<!-- output -->
```text
simulated P(K=7): 0.11471
formula   P(K=7): 0.1171875
```

The simulation lands close to the formula but not exactly on it. That gap is simulation noise, and it is the same kind of noise that makes every estimate in this lesson uncertain.

## 1.2 Likelihood: the same formula, read the other way

Here is the idea that confuses most people, so go slowly.

In section 1.1 the parameter \(p\) was **known** and the data \(k\) was the variable. You asked: "if the coin has \(p=0.5\), how likely is each count?" That is a **probability distribution over data**.

Now you have already flipped the coin 10 times and seen 7 heads. The data \(k=7, n=10\) is **fixed**. What you do not know is \(p\). You ask: "for each candidate \(p\), how probable was it to get exactly what I saw?" Same formula, but now \(p\) moves and the data stays still:

\[
L(p)=\binom{10}{7}\,p^{7}(1-p)^{3}.
\]

That is the **likelihood function**. A candidate \(p\) that makes the observed data more probable has higher likelihood, so it is a better explanation of the data.

```python
n, k = 10, 7
candidates = [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
lik = pd.DataFrame({"p": candidates, "L(p)": [binom_pmf(k, n, p) for p in candidates]})
print(lik.round(4))
```

<!-- output -->
```text
     p    L(p)
0  0.1  0.0000
1  0.3  0.0090
2  0.5  0.1172
3  0.6  0.2150
4  0.7  0.2668
5  0.8  0.2013
6  0.9  0.0574
```

Read it: \(p=0.7\) gives the highest value in this list, \(p=0.1\) gives a tiny one (a coin with a 10% heads rate would almost never give 7 heads in 10 flips). The likelihood of the best candidate is only about 0.27, which is fine: a likelihood is not required to be near 1, because even the best story rarely reproduces the data with certainty.

Note that the likelihood is **not** a probability distribution over \(p\). We can show it numerically: add up the likelihood over a fine grid of \(p\) values (a numerical integral) and it does not come to 1.

```python
grid = np.linspace(0, 1, 100_001)
L_grid = np.array([binom_pmf(k, n, p) for p in grid[::100]])  # coarser grid for speed
area = np.trapezoid(L_grid, grid[::100])
print("area under L(p):", round(area, 5), " 1/(n+1) =", round(1 / (n + 1), 5))
print("sum over k of P(K=k | p=0.7):", round(sum(binom_pmf(j, n, 0.7) for j in range(n + 1)), 6))
```

<!-- output -->
```text
area under L(p): 0.09091  1/(n+1) = 0.09091
sum over k of P(K=k | p=0.7): 1.0
```

Summing over the data \(k\) for a fixed \(p\) gives exactly 1. Integrating over \(p\) for fixed data gives about 0.0909, which is \(1/(n+1)\) (a known fact for the binomial). So the same formula is a probability distribution in one direction and not in the other. This is the single most important sentence of the lesson: **likelihood is not the probability of the parameter.**

## 1.3 The intuitive MLE: k over n

Before calculus, use common sense. You saw 7 heads in 10 flips. Which \(p\) would you guess? Most people say 0.7. That guess is the maximum likelihood estimate. We can confirm it with a brute-force search: evaluate \(L(p)\) at many \(p\) values and take the best.

```python
ps = np.linspace(0.001, 0.999, 999)
L_vals = np.array([binom_pmf(k, n, p) for p in ps])
best = ps[L_vals.argmax()]
print("best p on the grid:", best, " k/n:", k / n)

# Email campaign: 2,000 emails, 90 clicks.
n_mail, k_mail = 2000, 90
print("click-through estimate:", k_mail / n_mail)
```

<!-- output -->
```text
best p on the grid: 0.7000000000000001  k/n: 0.7
click-through estimate: 0.045
```

The grid picks 0.7 for the coin, and the same rule gives 0.045 for the email campaign (90 clicks out of 2,000). The estimator is just "successes divided by trials". Section 2.1 proves that this is exactly the maximum, not only a good guess.

> Note: "MLE" sounds heavy. For a rate, it is the proportion you would compute anyway. The value of knowing the idea is that it generalizes: for a Gaussian it gives the sample mean, for logistic regression it gives the training loss (cross-entropy).

## Level 1 self-check

- Can you say, in one sentence each, what is fixed and what varies in a probability distribution over data, and in a likelihood function?
- Can you write the binomial formula and explain what \(\binom{n}{k}\) counts?
- Can you explain why summing over \(k\) gives 1 but integrating over \(p\) does not?
- Can you give the MLE for 7 heads in 10 flips without calculus?

---

# Level 2: Working practitioner

Goal: derive the MLE properly, handle the edge cases, quantify the noise, and avoid the three classic mistakes. Then revisit Bayes' theorem with fresh numbers.

## 2.1 The full derivation

Start from the likelihood of \(k\) successes in \(n\) trials:

\[
L(p)=\binom{n}{k}\,p^{k}(1-p)^{n-k},\qquad 0<p<1 .
\]

**Step 1: take logs.** The log turns the product into a sum and does not move the maximum, because \(\log\) is strictly increasing.

\[
\ell(p)=\log\binom{n}{k}+k\log p+(n-k)\log(1-p).
\]

**Step 2: differentiate with respect to \(p\).** The first term does not contain \(p\), so its derivative is zero. The derivative of \(\log p\) is \(1/p\); the derivative of \(\log(1-p)\) is \(-1/(1-p)\) by the chain rule.

\[
\ell'(p)=\frac{k}{p}-\frac{n-k}{1-p}.
\]

**Step 3: set to zero and solve.** Multiply both sides by \(p(1-p)\), which is positive for \(0<p<1\):

\[
k(1-p)=p(n-k)\;\Rightarrow\; k-kp=pn-pk\;\Rightarrow\; k=pn\;\Rightarrow\;\hat p=\frac{k}{n}.
\]

**Step 4: second-derivative check.** A zero derivative could be a maximum, a minimum or a flat point. Differentiate again:

\[
\ell''(p)=-\frac{k}{p^{2}}-\frac{n-k}{(1-p)^{2}} .
\]

Both terms are negative whenever \(0<k<n\), so \(\ell''(p)<0\) everywhere: the log-likelihood is **concave**, and the stationary point is the unique maximum. At \(p=\hat p=k/n\) it simplifies:

\[
\ell''(\hat p)=-\frac{n^{2}}{k}-\frac{n^{2}}{n-k}=-\frac{n^{3}}{k(n-k)}=-\frac{n}{\hat p(1-\hat p)} .
\]

The quantity \(-\ell''(\hat p)=n/(\hat p(1-\hat p))\) is called the **observed information**. It measures how sharply peaked the log-likelihood is. A sharper peak means the data pins down \(p\) more tightly. Its inverse, \(\hat p(1-\hat p)/n\), is the variance of the estimate (section 2.3).

**Symbols recap.** \(n\): number of trials. \(k\): observed successes. \(p\): candidate rate. \(\hat p\): the maximizing value. \(L\): likelihood. \(\ell\): log-likelihood. \(\ell'\), \(\ell''\): first and second derivative with respect to \(p\). \(\binom nk\): the binomial coefficient.

**Why the binomial coefficient drops out.** \(\binom nk\) depends on \(n\) and \(k\), which are fixed data, but not on \(p\). In the log it becomes an additive constant, and the derivative of a constant is zero. Adding a constant to a function shifts it up or down but does not change where its peak is. There is a second way to see it: if you write the likelihood of the exact sequence of flips (say HHTHTHHTHH) you get \(p^k(1-p)^{n-k}\) with no coefficient at all. The coefficient only appears when you ask about "the count" instead of "the sequence", and the count tells you nothing extra about \(p\).

Now verify everything numerically: the grid maximum, the derivative at \(\hat p\), and the second derivative formula.

```python
def loglik(p, k, n, with_coef=True):
    base = k * math.log(p) + (n - k) * math.log(1 - p)
    return base + (math.log(math.comb(n, k)) if with_coef else 0.0)

k2, n2 = 37, 120          # 37 signups out of 120 visitors
p_hat = k2 / n2
grid2 = np.linspace(0.001, 0.999, 9999)
with_c = np.array([loglik(p, k2, n2, True) for p in grid2])
without_c = np.array([loglik(p, k2, n2, False) for p in grid2])
print("p_hat = k/n          :", round(p_hat, 5))
print("grid argmax with C   :", round(grid2[with_c.argmax()], 5))
print("grid argmax without C:", round(grid2[without_c.argmax()], 5))

h = 1e-4
d1 = (loglik(p_hat + h, k2, n2) - loglik(p_hat - h, k2, n2)) / (2 * h)
d2 = (loglik(p_hat + h, k2, n2) - 2 * loglik(p_hat, k2, n2) + loglik(p_hat - h, k2, n2)) / h**2
print("numeric l'(p_hat)    :", round(d1, 4))
print("numeric l''(p_hat)   :", round(d2, 3))
print("formula -n/(p(1-p))  :", round(-n2 / (p_hat * (1 - p_hat)), 3))
```

<!-- output -->
```text
p_hat = k/n          : 0.30833
grid argmax with C   : 0.30835
grid argmax without C: 0.30835
numeric l'(p_hat)    : 0.0
numeric l''(p_hat)   : -562.683
formula -n/(p(1-p))  : -562.683
```

With and without the coefficient the best grid point is the same, and the first derivative at \(\hat p\) is essentially zero. The second derivative is negative and its numeric value matches the closed form, so the maximum check passes.

## 2.2 Edge cases: k = 0 and k = n

The derivation assumed \(0<k<n\). If no one clicks, \(k=0\) and

\[
L(p)=(1-p)^{n},\qquad \ell(p)=n\log(1-p).
\]

This is strictly decreasing in \(p\): the smaller \(p\), the higher the likelihood. The "derivative equals zero" equation \(-n/(1-p)=0\) has no solution inside \((0,1)\). The maximum sits on the boundary, at \(p=0\), which agrees with the formula \(k/n=0\). The same happens for \(k=n\): \(L(p)=p^{n}\) is increasing and the maximum is at \(p=1\). So the formula still holds, but you cannot reach it by "set derivative to zero in the open interval". Also, \(\log 0\) is undefined, which is why code that evaluates the log-likelihood at exactly \(p=0\) blows up.

```python
n3 = 20
for k3 in (0, n3):
    vals = [(p, binom_pmf(k3, n3, p)) for p in (0.0, 0.05, 0.1, 0.5, 0.9, 1.0)]
    print("k =", k3, [(p, round(v, 5)) for p, v in vals])

with np.errstate(divide="ignore"):
    print("log(0) in numpy:", np.log(0.0))
```

<!-- output -->
```text
k = 0 [(0.0, 1.0), (0.05, 0.35849), (0.1, 0.12158), (0.5, 0.0), (0.9, 0.0), (1.0, 0.0)]
k = 20 [(0.0, 0.0), (0.05, 0.0), (0.1, 0.0), (0.5, 0.0), (0.9, 0.12158), (1.0, 1.0)]
log(0) in numpy: -inf
```

For \(k=0\) the likelihood is largest at \(p=0\) and falls steadily; for \(k=n\) it is the mirror image. This is where the MLE is unhelpful: "0 clicks in 20 emails" does not mean the click rate is exactly 0. How large could it plausibly be? A well-known shortcut, the **rule of three**: with \(k=0\) in \(n\) trials, an approximate 95% upper bound for \(p\) is \(3/n\). Let us check it against the exact calculation (the \(p\) for which seeing zero successes has probability 5%):

```python
exact_upper = 1 - 0.05 ** (1 / n3)
print("exact 95% upper bound:", round(exact_upper, 4), " rule of three:", 3 / n3)
```

<!-- output -->
```text
exact 95% upper bound: 0.1391  rule of three: 0.15
```

The exact bound is about 0.139 and the rule of three gives 0.15. Close enough to quote in an interview.

## 2.3 Variance of the estimate: \(p(1-p)/n\)

The estimate \(\hat p=K/n\) is random because \(K\) is. A binomial count has mean \(np\) and variance \(np(1-p)\). Dividing by \(n\) scales the variance by \(1/n^2\):

\[
\mathbb E[\hat p]=p,\qquad \operatorname{Var}(\hat p)=\frac{np(1-p)}{n^{2}}=\frac{p(1-p)}{n},\qquad \operatorname{SE}(\hat p)=\sqrt{\frac{p(1-p)}{n}} .
\]

"Unbiased" means the average of \(\hat p\) over many datasets equals \(p\). The variance falls like \(1/n\), so the standard error falls like \(1/\sqrt n\): to halve the error you need four times the data. The unknown \(p\) in the formula is replaced by \(\hat p\) in practice. Simulate to confirm.

```python
rng = np.random.default_rng(1)
p_true = 0.3
rows = []
for n_s in (25, 100, 400, 1600):
    p_hats = rng.binomial(n_s, p_true, size=200_000) / n_s
    rows.append(
        {
            "n": n_s,
            "mean of p_hat": p_hats.mean(),
            "var (simulated)": p_hats.var(),
            "var p(1-p)/n": p_true * (1 - p_true) / n_s,
            "SE": math.sqrt(p_true * (1 - p_true) / n_s),
        }
    )
print(pd.DataFrame(rows).round(5))
```

<!-- output -->
```text
      n  mean of p_hat  var (simulated)  var p(1-p)/n       SE
0    25        0.29995          0.00837       0.00840  0.09165
1   100        0.29995          0.00210       0.00210  0.04583
2   400        0.30010          0.00053       0.00052  0.02291
3  1600        0.30001          0.00013       0.00013  0.01146
```

The simulated variance tracks the formula, the mean stays at 0.3, and each fourfold increase in \(n\) halves the SE.

## 2.4 Bayes' theorem revisit, with new numbers

You may have met Bayes' theorem on a medical test. The same structure shows up in fraud alerts and in classifier precision, so it is worth one more pass with different numbers. Suppose a rare condition affects 1 person in 2,500. A test detects it with probability 85% (true positive rate, TPR) and wrongly flags 2% of healthy people (false positive rate, FPR). You test positive. What is the probability you have the condition?

Bayes' theorem says

\[
P(D\mid +)=\frac{P(+\mid D)\,P(D)}{P(+\mid D)\,P(D)+P(+\mid \neg D)\,P(\neg D)} .
\]

Here \(D\) means "has the condition", \(+\) means "test positive", \(\neg D\) means "does not have it". The numerator is the share of the population that is sick and flagged; the denominator is the share that is flagged at all. In natural frequencies, imagine 250,000 people: 100 are sick (1 in 2,500), and 85 of those test positive. 249,900 are healthy, and 2% of them, 4,998, test positive. So among 85 + 4,998 = 5,083 positives, only 85 are sick, about 1.7%. Verify exactly with fractions:

```python
prev = Fraction(1, 2500)
tpr = Fraction(85, 100)
fpr = Fraction(2, 100)

p_pos = tpr * prev + fpr * (1 - prev)
ppv = tpr * prev / p_pos
print("P(+)      =", p_pos, "=", float(p_pos))
print("P(D | +)  =", ppv, "=", float(ppv))

# Natural frequencies, as integers:
pop = 250_000
sick = pop // 2500
tp = sick * 85 // 100
healthy = pop - sick
fp = healthy * 2 // 100
print("sick:", sick, "TP:", tp, "healthy:", healthy, "FP:", fp, "PPV:", Fraction(tp, tp + fp))
assert Fraction(tp, tp + fp) == ppv
```

<!-- output -->
```text
P(+)      = 5083/250000 = 0.020332
P(D | +)  = 5/299 = 0.016722408026755852
sick: 100 TP: 85 healthy: 249900 FP: 4998 PPV: 5/299
```

The two methods give the same exact fraction. Python reduces 85/5083 (both divisible by 17) to 5/299, about 1.67%. A positive result raises the probability from 0.04% to about 1.7%, a factor of roughly 42, yet it is still very unlikely that the person is sick, because there are far more healthy people than sick ones. In odds form: prior odds 1:2499, likelihood ratio TPR/FPR = 0.85/0.02 = 42.5, posterior odds = 42.5/2499 = 85/4998. This is the same logic as a fraud alert system with a tiny fraud base rate.

> Note: connecting back to this lesson: PPV is a *proportion* estimated from counts, so the interval and sample-size ideas in Level 3 apply to it as well.

## 2.5 Warnings

### Warning 1: confusing likelihood with probability

Wrong reasoning: "The likelihood of \(p=0.7\) given 7 heads is 0.27, so there is a 27% chance that \(p=0.7\)." Check what happens if you take that literally and add up the "probabilities" across candidate values:

```python
n_w, k_w = 10, 7
cands = np.round(np.arange(0.05, 1.0, 0.05), 2)
L_c = np.array([binom_pmf(k_w, n_w, p) for p in cands])
print("sum of likelihoods across 19 candidates:", round(L_c.sum(), 3))
print("normalized (posterior with a flat prior over this grid):")
post = pd.Series(L_c / L_c.sum(), index=cands)
print(post.round(3).loc[[0.5, 0.6, 0.7, 0.8]])
```

<!-- output -->
```text
sum of likelihoods across 19 candidates: 1.818
normalized (posterior with a flat prior over this grid):
0.5    0.064
0.6    0.118
0.7    0.147
0.8    0.111
dtype: float64
```

The raw likelihoods add up to about 1.82, which is impossible for probabilities of exclusive hypotheses. The fix: a likelihood only ranks candidates. To get a probability for \(p\) you need a prior and Bayes' rule (the normalized row above assumes a flat prior), and even then the result is a posterior probability, not the likelihood.

### Warning 2: forgetting the maximum check

Setting \(\ell'(p)=0\) finds stationary points, not maxima. Compare the log-likelihood with its negative (the "loss" that optimizers minimize). Both have a zero derivative at the same \(p\), so the first-order condition alone cannot tell them apart:

```python
def second_diff(f, x, h=1e-4):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h**2

f_ll = lambda p: loglik(p, 7, 10)
f_nll = lambda p: -loglik(p, 7, 10)
print("at p=0.7  l' ~ 0 :", round((f_ll(0.7 + 1e-5) - f_ll(0.7 - 1e-5)) / 2e-5, 4))
print("l''(0.7)  (log-lik)     :", round(second_diff(f_ll, 0.7), 2))
print("l''(0.7)  (neg log-lik) :", round(second_diff(f_nll, 0.7), 2))
```

<!-- output -->
```text
at p=0.7  l' ~ 0 : -0.0
l''(0.7)  (log-lik)     : -47.62
l''(0.7)  (neg log-lik) : 47.62
```

The negative second derivative of \(\ell\) says maximum; the same stationary point of \(-\ell\) has a positive second derivative and is a minimum. For the binomial \(\ell\) is concave so the check always passes, but with mixtures, neural networks or latent variables it is a real question, and the boundary (k=0, k=n) needs a separate look as in 2.2. Fix: always state the sign of the second derivative, or argue concavity, and check the boundaries.

### Warning 3: treating \(\hat p\) as exact with tiny n

With 3 trials the estimate is wildly unstable. Say the true rate is 0.6 and you only observe 3 customers:

```python
rng = np.random.default_rng(2)
est = rng.binomial(3, 0.6, size=100_000) / 3
print(pd.Series(est).round(2).value_counts(normalize=True).sort_index().round(3))
print("share of samples where p_hat is exactly 0 or 1:", round(((est == 0) | (est == 1)).mean(), 3))
```

<!-- output -->
```text
0.00    0.065
0.33    0.289
0.67    0.430
1.00    0.216
Name: proportion, dtype: float64
share of samples where p_hat is exactly 0 or 1: 0.281
```

The possible estimates are only 0, 0.33, 0.67 and 1, and about 3 in 10 of these tiny datasets give exactly 0 or 1, both far from the truth of 0.6 in the sense that they claim certainty. The fix is to always report \(n\) next to \(\hat p\), attach an interval (Level 3), and prefer a prior that shrinks small samples toward something sensible.

## Level 2 self-check

- Can you derive \(\hat p=k/n\) on a whiteboard in under two minutes, including the second derivative?
- Can you explain in one sentence why \(\binom nk\) does not affect the answer?
- What is the MLE when \(k=0\), and why is the set-derivative-to-zero step not how you get it?
- Can you state \(\operatorname{SE}(\hat p)\) and how it changes when \(n\) quadruples?
- Can you compute a positive predictive value from a prevalence, TPR and FPR with natural frequencies?

---

# Level 3: Senior / Lead

Goal: fix the small-sample problem with a prior, build an honest interval, run the mechanics of an A/B test (test, p-value, power), and be able to say what can go wrong and what "significant" means.

## 3.1 A Beta prior, MAP and the posterior mean

Bayesian inference multiplies a prior by the likelihood. For a rate \(p\), a convenient prior is

\[
p\sim\text{Beta}(a,b),\qquad \pi(p)\propto p^{a-1}(1-p)^{b-1} .
\]

Here \(a\) and \(b\) are positive numbers. Read \(a-1\) as imaginary prior successes and \(b-1\) as imaginary prior failures (the prior mean is \(a/(a+b)\)). Multiply by the binomial likelihood and keep only the terms that contain \(p\):

\[
\text{posterior}(p)\propto p^{\,k+a-1}(1-p)^{\,n-k+b-1},
\]

which is again a Beta distribution, \(\text{Beta}(k+a,\;n-k+b)\). That is why Beta is called the **conjugate** prior of the binomial: prior and posterior live in the same family. The posterior peak (the MAP) comes from exactly the same derivation as in 2.1 with \(k\) replaced by \(k+a-1\) and \(n-k\) by \(n-k+b-1\):

\[
\hat p_{\text{MAP}}=\frac{k+a-1}{n+a+b-2},\qquad
\mathbb E[p\mid\text{data}]=\frac{k+a}{n+a+b}.
\]

The posterior mean can be written as a weighted average of the MLE and the prior mean: \(\frac{n}{n+a+b}\,\hat p+\frac{a+b}{n+a+b}\cdot\frac{a}{a+b}\). The prior acts like \(a+b\) extra observations, so it matters when \(n\) is small and fades when \(n\) is large. With \(a=b=1\) (a flat prior) the MAP equals the MLE.

Now fix \(k=0\). Twenty emails, zero clicks.

```python
def map_est(k, n, a, b):
    return (k + a - 1) / (n + a + b - 2)

def post_mean(k, n, a, b):
    return (k + a) / (n + a + b)

k0, n0 = 0, 20
rows = []
for a, b, label in [(1, 1, "flat Beta(1,1)"), (2, 2, "weak Beta(2,2)"), (2, 30, "informed Beta(2,30), prior mean 6%")]:
    rows.append({"prior": label, "MLE": k0 / n0, "MAP": map_est(k0, n0, a, b), "posterior mean": post_mean(k0, n0, a, b)})
print(pd.DataFrame(rows).round(4))

# Verify the MAP formula with a grid search of the log-posterior.
a, b = 2, 30
ps = np.linspace(0.0005, 0.9995, 9999)
log_post = (k0 + a - 1) * np.log(ps) + (n0 - k0 + b - 1) * np.log(1 - ps)
print("grid MAP:", round(ps[log_post.argmax()], 4), " formula:", round(map_est(k0, n0, a, b), 4))

# Posterior mean as a weighted average of MLE and prior mean.
k1, n1, a1, b1 = 9, 50, 2, 30
w = n1 / (n1 + a1 + b1)
print(round(w * (k1 / n1) + (1 - w) * a1 / (a1 + b1), 6), round(post_mean(k1, n1, a1, b1), 6))
```

<!-- output -->
```text
                                prior  MLE     MAP  posterior mean
0                      flat Beta(1,1)  0.0  0.0000          0.0455
1                      weak Beta(2,2)  0.0  0.0455          0.0833
2  informed Beta(2,30), prior mean 6%  0.0  0.0200          0.0385
grid MAP: 0.02  formula: 0.02
0.134146 0.134146
```

With a flat prior the MAP is 0, same as the MLE. With a weak Beta(2,2) the MAP is 1/22, about 4.5%, and the posterior mean is 2/24, about 8.3%. With an informed Beta(2,30) prior (prior mean 2/32, about 6%) the MAP is 1/50 = 2% and the posterior mean is 2/52, about 3.8%: after only 20 emails the estimate sits between the data (0%) and the prior (6%), and is nowhere near zero. The grid search agrees with the closed form, and the weighted average equals the posterior mean exactly.

> Note: the prior is a modeling choice you must be able to defend ("our historical click rate across campaigns is around 6%, and campaigns vary, so I use a prior worth about 32 emails"). Report how sensitive the answer is to it.

## 3.2 Confidence intervals: Wald versus Wilson

The **Wald** interval is the one most people write down. It uses the normal approximation to \(\hat p\):

\[
\hat p\;\pm\;z\sqrt{\frac{\hat p(1-\hat p)}{n}},\qquad z=1.96\text{ for 95\%}.
\]

It plugs \(\hat p\) into the standard error, which is a poor idea when \(\hat p\) is near 0 or 1 or \(n\) is small (the SE becomes 0 at \(k=0\)). The **Wilson** interval solves the inequality \(|\hat p-p|\le z\sqrt{p(1-p)/n}\) for \(p\) instead of plugging in:

\[
\frac{\hat p+\frac{z^{2}}{2n}}{1+\frac{z^{2}}{n}}\;\pm\;\frac{z}{1+\frac{z^{2}}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^{2}}{4n^{2}}} .
\]

Compute both on several cases:

```python
z95 = NormalDist().inv_cdf(0.975)

def wald(k, n, z=z95):
    p = k / n
    half = z * math.sqrt(p * (1 - p) / n)
    return p - half, p + half

def wilson(k, n, z=z95):
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return centre - half, centre + half

cases = [(0, 20), (1, 20), (5, 20), (50, 200), (190, 200), (20, 20)]
rows = []
for k_, n_ in cases:
    lw, uw = wald(k_, n_)
    ls, us = wilson(k_, n_)
    rows.append({"k": k_, "n": n_, "p_hat": k_ / n_, "Wald low": lw, "Wald high": uw, "Wilson low": ls, "Wilson high": us})
print(pd.DataFrame(rows).round(3))
```

<!-- output -->
```text
     k    n  p_hat  Wald low  Wald high  Wilson low  Wilson high
0    0   20   0.00     0.000      0.000       0.000        0.161
1    1   20   0.05    -0.046      0.146       0.009        0.236
2    5   20   0.25     0.060      0.440       0.112        0.469
3   50  200   0.25     0.190      0.310       0.195        0.314
4  190  200   0.95     0.920      0.980       0.910        0.973
5   20   20   1.00     1.000      1.000       0.839        1.000
```

Read the extremes. At \(k=0\), Wald gives \([0,0]\): zero width, claiming certainty about a rate from 20 trials. At \(k=1\), \(n=20\) the Wald lower end is negative, which is not a possible probability. Wilson stays inside \([0,1]\), and at \(k=0\) its upper end (about 0.16) is close to the exact bound of 0.139 and the rule of three (0.15). In the middle (\(k=50,n=200\)) the two nearly agree.

Do not take that on faith: measure **coverage** by simulation. For a true \(p\) and an \(n\), draw many datasets, build each interval and count how often it contains \(p\). A 95% interval should cover about 95% of the time.

```python
def coverage(p, n, reps=40_000, seed=0):
    rng = np.random.default_rng(seed)
    kk = rng.binomial(n, p, size=reps)
    ph = kk / n
    # Wald
    half_w = z95 * np.sqrt(ph * (1 - ph) / n)
    cov_w = ((ph - half_w <= p) & (p <= ph + half_w)).mean()
    # Wilson
    denom = 1 + z95**2 / n
    centre = (ph + z95**2 / (2 * n)) / denom
    half_s = z95 / denom * np.sqrt(ph * (1 - ph) / n + z95**2 / (4 * n**2))
    cov_s = ((centre - half_s <= p) & (p <= centre + half_s)).mean()
    return cov_w, cov_s

rows = []
for p_, n_ in [(0.5, 100), (0.5, 20), (0.1, 50), (0.05, 40), (0.02, 100), (0.02, 1000)]:
    cw, cs = coverage(p_, n_)
    rows.append({"p": p_, "n": n_, "Wald coverage": cw, "Wilson coverage": cs})
print(pd.DataFrame(rows).round(3))
```

<!-- output -->
```text
      p     n  Wald coverage  Wilson coverage
0  0.50   100          0.943            0.943
1  0.50    20          0.958            0.958
2  0.10    50          0.877            0.970
3  0.05    40          0.866            0.952
4  0.02   100          0.865            0.949
5  0.02  1000          0.951            0.947
```

Wald is fine at \(p=0.5\) with \(n=100\), but at \(p=0.05, n=40\) or \(p=0.02, n=100\) its real coverage falls far below 95%, because the samples contain few or no successes. Wilson stays closer to 95% across the table (it is not perfect either, as coverage of any interval for a discrete variable wiggles with \(n\)). The practical rule: for rates near 0 or 1, or small \(n\), use Wilson (or an exact/Bayesian interval); the usual guideline for Wald is that \(n\hat p\) and \(n(1-\hat p)\) should both be comfortably above about 10.

## 3.3 A/B test mechanics: z-test, p-value, power

Two arms, A (control) and B (treatment). Arm A has \(k_A\) signups out of \(n_A\) visitors, arm B has \(k_B\) of \(n_B\). The null hypothesis is \(H_0:p_A=p_B\). The **pooled** estimate under \(H_0\) is \(\hat p=\frac{k_A+k_B}{n_A+n_B}\), and the test statistic is

\[
z=\frac{\hat p_B-\hat p_A}{\sqrt{\hat p(1-\hat p)\left(\frac1{n_A}+\frac1{n_B}\right)}} .
\]

Under \(H_0\) and large samples, \(z\) is approximately standard normal. The two-sided **p-value** is \(2\,(1-\Phi(|z|))\), where \(\Phi\) is the standard normal CDF.

```python
N01 = NormalDist()

def two_prop_z(kA, nA, kB, nB):
    pA, pB = kA / nA, kB / nB
    pool = (kA + kB) / (nA + nB)
    se = math.sqrt(pool * (1 - pool) * (1 / nA + 1 / nB))
    z = (pB - pA) / se
    p_val = 2 * (1 - N01.cdf(abs(z)))
    return pA, pB, z, p_val

pA, pB, z, pv = two_prop_z(480, 10_000, 540, 10_000)
print(f"A={pA:.4f} B={pB:.4f} lift={pB - pA:.4f} z={z:.3f} p-value={pv:.4f}")
```

<!-- output -->
```text
A=0.0480 B=0.0540 lift=0.0060 z=1.928 p-value=0.0538
```

A converts 4.80%, B 5.40%, a lift of 0.6 points; \(z\approx 1.9\) and the two-sided p-value is just above 0.05, so we would **not** reject at \(\alpha=0.05\). Be able to say what that p-value means: "if the buttons were identical, a gap at least this large in either direction would show up in about 5.4% of experiments of this size". It is not the probability that the buttons are identical, and it is not the probability that the result is a fluke.

**Check the p-value claim by simulation.** If we run many A/A comparisons (both arms have the same true rate), the p-value should be below 0.05 about 5% of the time, and the p-values should be spread evenly between 0 and 1.

```python
rng = np.random.default_rng(3)
reps, n_arm, p_null = 20_000, 2000, 0.05
kA = rng.binomial(n_arm, p_null, size=reps)
kB = rng.binomial(n_arm, p_null, size=reps)
pool = (kA + kB) / (2 * n_arm)
se = np.sqrt(pool * (1 - pool) * (2 / n_arm))
zs = (kB / n_arm - kA / n_arm) / se
pvals = 2 * (1 - np.vectorize(N01.cdf)(np.abs(zs)))
print("share of p < 0.05 under H0:", round((pvals < 0.05).mean(), 4))
print("deciles of p-values:", np.round(np.quantile(pvals, [0.1, 0.3, 0.5, 0.7, 0.9]), 2))
```

<!-- output -->
```text
share of p < 0.05 under H0: 0.0494
deciles of p-values: [0.1  0.3  0.5  0.71 0.89]
```

**Power and sample size.** To detect a true lift from \(p_1\) to \(p_2\) with significance \(\alpha\) (two-sided) and power \(1-\beta\), a standard approximation for the sample size per arm is

\[
n=\frac{\left(z_{1-\alpha/2}\sqrt{2\bar p(1-\bar p)}+z_{1-\beta}\sqrt{p_1(1-p_1)+p_2(1-p_2)}\right)^{2}}{(p_2-p_1)^{2}},\qquad \bar p=\frac{p_1+p_2}{2}.
\]

Here \(z_{1-\alpha/2}\) is the normal quantile for the two-sided level (1.96 for 5%) and \(z_{1-\beta}\) is the quantile for the power (0.84 for 80%). Compute it for a baseline of 10% and a hoped-for 11%, then check by simulation that the test really has about 80% power at that \(n\).

```python
def n_per_arm(p1, p2, alpha=0.05, power=0.8):
    za = N01.inv_cdf(1 - alpha / 2)
    zb = N01.inv_cdf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return num / (p2 - p1) ** 2

n_need = math.ceil(n_per_arm(0.10, 0.11))
print("n per arm:", n_need)

rng = np.random.default_rng(4)
reps = 4000
kA = rng.binomial(n_need, 0.10, size=reps)
kB = rng.binomial(n_need, 0.11, size=reps)
pool = (kA + kB) / (2 * n_need)
se = np.sqrt(pool * (1 - pool) * (2 / n_need))
zs = (kB - kA) / n_need / se
print("simulated power:", round((zs > N01.inv_cdf(0.975)).mean(), 3), "(one-sided rejection in the right direction)")

for delta in (0.02, 0.01, 0.005):
    print(f"lift of {delta:.3f} absolute from 10%: n per arm = {math.ceil(n_per_arm(0.10, 0.10 + delta))}")
```

<!-- output -->
```text
n per arm: 14751
simulated power: 0.806 (one-sided rejection in the right direction)
lift of 0.020 absolute from 10%: n per arm = 3841
lift of 0.010 absolute from 10%: n per arm = 14751
lift of 0.005 absolute from 10%: n per arm = 57763
```

You need about 14,750 visitors per arm. The simulated power comes out near 0.8. Halving the lift to detect roughly quadruples the sample, because \(n\) scales with \(1/\delta^2\). That is the sentence to say when a Product Owner asks "can't we just run it for a day?".

## 3.4 Peeking, multiple comparisons, SRM and novelty

**Peeking.** The p-value guarantee (5% false positives) holds for **one** look at a pre-planned sample size. If you check every day and stop when \(p<0.05\), you give chance many opportunities to fool you. Simulate A/A tests (no true difference), with 10 evenly spaced looks:

```python
rng = np.random.default_rng(5)
S, looks, per_look, p_null = 5000, 10, 1000, 0.10
ka = rng.binomial(per_look, p_null, size=(S, looks)).cumsum(axis=1)
kb = rng.binomial(per_look, p_null, size=(S, looks)).cumsum(axis=1)
n_cum = per_look * np.arange(1, looks + 1)
pool = (ka + kb) / (2 * n_cum)
se = np.sqrt(pool * (1 - pool) * (2 / n_cum))
z = (kb / n_cum - ka / n_cum) / se
crit = N01.inv_cdf(0.975)
sig = np.abs(z) > crit
print("false positive rate, one look at the end :", round(sig[:, -1].mean(), 4))
print("false positive rate, stop at first p<0.05:", round(sig.any(axis=1).mean(), 4))
print("per-look rejection rate:", np.round(sig.mean(axis=0), 3))

# A conservative fix: split alpha over the looks (Bonferroni-style).
crit_b = N01.inv_cdf(1 - 0.05 / looks / 2)
print("with alpha/10 per look  :", round((np.abs(z) > crit_b).any(axis=1).mean(), 4))
```

<!-- output -->
```text
false positive rate, one look at the end : 0.0484
false positive rate, stop at first p<0.05: 0.191
per-look rejection rate: [0.053 0.049 0.044 0.05  0.044 0.049 0.047 0.043 0.045 0.048]
with alpha/10 per look  : 0.0268
```

Each individual look rejects about 5% of the time, yet the chance that **some** look rejects is several times higher. Splitting alpha across looks restores the error rate (a bit conservatively). Proper sequential designs (alpha-spending, always-valid p-values) do better; Lesson `lesson_ab_testing.md` covers the idea in more detail.

**Multiple comparisons.** If you test 20 independent metrics at 5%, the chance of at least one false positive is \(1-0.95^{20}\):

```python
m = 20
print("P(at least one false positive among 20):", round(1 - 0.95**m, 4))
rng = np.random.default_rng(6)
pv = rng.uniform(size=(20_000, m))        # p-values are uniform under H0
print("simulated                              :", round((pv.min(axis=1) < 0.05).mean(), 4))
print("Bonferroni (alpha/m) simulated         :", round((pv.min(axis=1) < 0.05 / m).mean(), 4))
```

<!-- output -->
```text
P(at least one false positive among 20): 0.6415
simulated                              : 0.6358
Bonferroni (alpha/m) simulated         : 0.0497
```

About 64% of the time you would "find" something. Fix: name one primary metric before the test, correct the rest (Bonferroni, or Holm / Benjamini-Hochberg), and label the others as exploratory.

**Sample ratio mismatch (SRM).** If the plan is a 50/50 split and you see 10,400 vs 9,600 users, is that chance? Under a fair split the count in arm A is Binomial\((N, 0.5)\). Use the z-score of that count:

```python
nA, nB = 10_400, 9_600
N = nA + nB
z_srm = (nA - N / 2) / math.sqrt(N * 0.25)
print("z =", round(z_srm, 2), " two-sided p =", 2 * (1 - N01.cdf(abs(z_srm))))
```

<!-- output -->
```text
z = 5.66  two-sided p = 1.5417257914762672e-08
```

\(z\approx 5.7\) and \(p\) is of order \(10^{-8}\): an imbalance that large does not happen by chance with a correct 50/50 randomizer. Something upstream is broken (bots filtered in one arm, a redirect that drops users, a logging bug). Do not analyze the metric until you find out why. The other lesson shows the standard chi-square form of the same check.

**Novelty effect.** Users click a shiny new button because it is new. The lift is real on day 1 and gone by day 10. Simulate a lift that decays:

```python
rng = np.random.default_rng(7)
days = np.arange(1, 15)
n_day = 4000
base = 0.05
lift = 0.02 * np.exp(-days / 4)            # a lift that decays with time
kA = rng.binomial(n_day, base, size=days.size)
kB = rng.binomial(n_day, base + lift, size=days.size)
daily = pd.DataFrame({"day": days, "rate_A": kA / n_day, "rate_B": kB / n_day})
daily["lift"] = daily["rate_B"] - daily["rate_A"]
print(daily.round(4).iloc[[0, 1, 2, 4, 7, 10, 13]])
print("mean lift, days 1-3 :", round(daily["lift"].iloc[:3].mean(), 4))
print("mean lift, days 4-7 :", round(daily["lift"].iloc[3:7].mean(), 4))
print("mean lift, days 8-14:", round(daily["lift"].iloc[7:].mean(), 4))
print("pooled over 14 days :", round(daily["lift"].mean(), 4))
```

<!-- output -->
```text
    day  rate_A  rate_B    lift
0     1  0.0508  0.0600  0.0092
1     2  0.0475  0.0662  0.0188
2     3  0.0448  0.0615  0.0168
4     5  0.0498  0.0552  0.0055
7     8  0.0512  0.0522  0.0010
10   11  0.0490  0.0530  0.0040
13   14  0.0490  0.0460 -0.0030
mean lift, days 1-3 : 0.0149
mean lift, days 4-7 : 0.0027
mean lift, days 8-14: 0.0025
pooled over 14 days : 0.0052
```

Single days are noisy (a day-level standard error of roughly half a percentage point, so day 14 can even come out negative), but the block means show the pattern: a large lift in the first days that shrinks later. The pooled number averages the early spike with the later weaker lift and overstates what will happen in steady state. Fix: run long enough (at least one or two full weekly cycles), plot lift by day, and separate new users (no habit) from returning users.

## 3.5 Statistical versus practical significance, and what "significant" does not prove

A tiny effect becomes "significant" if the sample is large enough, because the standard error shrinks like \(1/\sqrt n\). Whether the effect is worth shipping is a business question about the **size** of the effect, not about the p-value.

```python
big_n = 4_000_000
a_rate, b_rate = 0.0500, 0.0505
kA, kB = round(a_rate * big_n), round(b_rate * big_n)
_, _, z_big, p_big = two_prop_z(kA, big_n, kB, big_n)
print(f"lift = {(b_rate - a_rate) * 100:.3f} points  z = {z_big:.2f}  p = {p_big:.2g}")
visitors_per_year = 10_000_000
value_per_signup = 8.0
print("extra signups per year:", round(visitors_per_year * (b_rate - a_rate)),
      " value:", round(visitors_per_year * (b_rate - a_rate) * value_per_signup))
```

<!-- output -->
```text
lift = 0.050 points  z = 3.24  p = 0.0012
extra signups per year: 5000  value: 40000
```

The result is highly significant (a p-value around 0.001 for a 0.05-point lift), but the lift is 0.05 points, worth roughly 5,000 extra signups a year. Whether that justifies the engineering cost, added complexity or a worse mobile layout is a different question. Always report the **effect size with a confidence interval** and translate it into units the business cares about.

What "statistically significant" does **not** prove:

- **Not "the effect is real with 95% probability".** The p-value is computed assuming the null is true. It is not the probability of the null.
- **Not causation outside randomization.** In a randomized experiment the design supports a causal claim for the tested population and period. In observational data (users who chose the feature) significance only shows association.
- **Not a large or useful effect.** Size and business value are separate.
- **Not that the result will replicate or generalize.** Novelty, seasonality and a different user mix can change it.
- **Not that the test was valid.** An SRM, logging bug, or peeking invalidates the p-value regardless of how small it is.
- **Not "no effect" when the result is insignificant.** It might be a low-powered test. Look at the interval.

## 3.6 Warnings

### Warning 1: reading the p-value as the probability that the result is real

"p = 0.03 means a 97% chance the new button works." Counter-example with base rates: suppose only 10% of the ideas you test truly work, tests have 80% power, and you use \(\alpha=0.05\). Out of 1,000 ideas, 100 work (80 detected) and 900 do not (45 falsely "significant"):

```python
ideas, works, power, alpha = 1000, 0.10, 0.80, 0.05
true_pos = ideas * works * power
false_pos = ideas * (1 - works) * alpha
print("significant results:", true_pos + false_pos, " of which real:", true_pos)
print("share of significant results that are real:", round(true_pos / (true_pos + false_pos), 3))
```

<!-- output -->
```text
significant results: 125.0  of which real: 80.0
share of significant results that are real: 0.64
```

Of 125 significant results only 80 are real (64%), not 95%. This is Bayes' theorem again, with "idea works" in place of "sick". Fix: say "if there were no effect, a result this extreme would be rare", and mention base rates and replication for surprising wins.

### Warning 2: using Wald at the extremes and then reporting it

An analyst reports 1 conversion in 30 (a niche segment) with a Wald interval:

```python
lo, hi = wald(1, 30)
print("Wald 1/30 :", round(lo, 4), round(hi, 4))
print("Wilson 1/30:", tuple(round(v, 4) for v in wilson(1, 30)))
```

<!-- output -->
```text
Wald 1/30 : -0.0309 0.0976
Wilson 1/30: (0.0059, 0.1667)
```

The Wald lower limit is negative, which cannot be a probability; the upper end (9.8%) is also much lower than Wilson's 16.7%, so the interval is too narrow upward, which is where the risk of being wrong is. The fix is Wilson (or a Beta posterior interval), as measured in 3.2.

### Warning 3: stopping at the first significant day

The peeking simulation in 3.4 is the reproduction: a plan for one look at the end has 5% false positives, but the "check daily and stop when significant" habit has far more. Fix: pre-register sample size and duration, or use a sequential method designed for repeated looks.

### Warning 4: a significant result on the wrong denominator

The test's unit of randomization was the user, but the analysis counted every page view as an independent trial. Sessions from the same user are correlated, so the real variance is bigger than the formula says and the p-value is too small. Fix: analyze at the level of randomization (per user), or use clustered/delta-method standard errors.

## Level 3 self-check

- Can you derive the MAP for a Beta\((a,b)\) prior and describe the posterior mean as shrinkage?
- Can you explain why Wald fails at \(k=0\) and what you would use instead?
- Can you compute a sample size per arm for a given baseline and lift, and say how it changes if the lift halves?
- Can you describe four ways a p-value can be small and still misleading?
- Can you give a 30-second answer to "the lift is significant, should we ship?"

---

# Say it out loud (60-90 seconds)

"I will use a rate that is estimated from successes and trials. The likelihood is the probability of the data I saw as a function of the unknown rate. Taking logs, differentiating and setting to zero gives p hat equals k over n, and the second derivative is negative, so it is a maximum. The binomial coefficient does not depend on p, so it drops out. The estimate has variance p times one minus p over n, so it gets precise like one over root n. With very few successes I would not trust the plain estimate: I would give a Wilson interval, not a Wald one, and possibly add a Beta prior so zero clicks does not mean zero probability.

For the experiment: a two-proportion z-test with a sample size computed up front from the baseline and the smallest lift worth detecting. I would check the split first, because a sample ratio mismatch invalidates everything. I would not peek and stop early, I would pick one primary metric, and I would report the lift with its interval. Significant means 'unlikely if there were no effect', not 'big' and not 'proven good'. I would say: the lift is statistically significant, the interval is this wide, it translates to about this many extra signups, and I would ship if that beats the cost and if guardrail metrics are fine."

---

# Practice ladder

Each solution defines its own data and can be run on its own after the shared imports at the top of the lesson.

## Easy 1: find the MLE on a grid

You saw 3 conversions out of 12 trials. Find the maximum of the likelihood on a grid of step 0.01 and compare with \(k/n\).

<details>
<summary>Solution</summary>

```python
ex1_k, ex1_n = 3, 12
ex1_grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
ex1_L = np.array([binom_pmf(ex1_k, ex1_n, p) for p in ex1_grid])
ex1_best = ex1_grid[ex1_L.argmax()]
print("grid best:", ex1_best, " k/n:", ex1_k / ex1_n)
assert abs(ex1_best - ex1_k / ex1_n) < 1e-9
```

<!-- output -->
```text
grid best: 0.25  k/n: 0.25
```

</details>

## Easy 2: the coefficient is a constant

Show that for a specific sequence of flips the log-likelihood differs from the binomial log-likelihood only by the constant \(\log\binom nk\), for every \(p\).

<details>
<summary>Solution</summary>

```python
ex2_seq = [1, 0, 1, 1, 0, 0, 1, 1, 1, 0]
ex2_n, ex2_k = len(ex2_seq), sum(ex2_seq)
for p in (0.2, 0.5, 0.8):
    seq_ll = sum(math.log(p) if x else math.log(1 - p) for x in ex2_seq)
    bin_ll = math.log(binom_pmf(ex2_k, ex2_n, p))
    diff = bin_ll - seq_ll
    print(p, round(diff, 6))
    assert abs(diff - math.log(math.comb(ex2_n, ex2_k))) < 1e-9
```

<!-- output -->
```text
0.2 5.347108
0.5 5.347108
0.8 5.347108
```

</details>

## Medium 1: MAP and posterior mean with a prior

An email test had 0 clicks in 50 sends. With a Beta(1, 9) prior (prior mean 10%), compute the MAP and the posterior mean, and verify the MAP with a grid.

<details>
<summary>Solution</summary>

```python
ex3_k, ex3_n, ex3_a, ex3_b = 0, 50, 1, 9
ex3_map = (ex3_k + ex3_a - 1) / (ex3_n + ex3_a + ex3_b - 2)
ex3_mean = (ex3_k + ex3_a) / (ex3_n + ex3_a + ex3_b)
ex3_ps = np.linspace(0.0005, 0.9995, 9999)
ex3_lp = (ex3_k + ex3_a - 1) * np.log(ex3_ps) + (ex3_n - ex3_k + ex3_b - 1) * np.log(1 - ex3_ps)
print("MAP:", ex3_map, " posterior mean:", round(ex3_mean, 4))
print("grid MAP:", round(ex3_ps[ex3_lp.argmax()], 4))
assert abs(ex3_ps[ex3_lp.argmax()] - ex3_map) < 1e-3
```

<!-- output -->
```text
MAP: 0.0  posterior mean: 0.0167
grid MAP: 0.0005
```

With a = 1 the term \(p^{a-1}\) is 1, so the MAP stays at 0 here; the posterior mean is still positive at 1/60. This is a useful point to make out loud: the MAP and the posterior mean can differ when the mode is on the boundary.

</details>

## Medium 2: Wilson versus Wald on a small sample

Compute 95% Wald and Wilson intervals for 3 successes in 40 trials, and check that Wilson sits within \([0,1]\) and contains the sample proportion.

<details>
<summary>Solution</summary>

```python
ex4_k, ex4_n = 3, 40
ex4_w = wald(ex4_k, ex4_n)
ex4_s = wilson(ex4_k, ex4_n)
print("Wald  :", tuple(round(v, 4) for v in ex4_w))
print("Wilson:", tuple(round(v, 4) for v in ex4_s))
assert 0 <= ex4_s[0] < ex4_s[1] <= 1
assert ex4_s[0] < ex4_k / ex4_n < ex4_s[1]
```

<!-- output -->
```text
Wald  : (-0.0066, 0.1566)
Wilson: (0.0258, 0.1986)
```

</details>

## Senior 1: sample size and a power check

Baseline signup 4%. You want to detect a 10% relative lift (to 4.4%) with 80% power at 5% significance. Compute the sample size per arm and verify the power by simulation.

<details>
<summary>Solution</summary>

```python
ex5_p1, ex5_p2 = 0.04, 0.044
ex5_n = math.ceil(n_per_arm(ex5_p1, ex5_p2))
print("n per arm:", ex5_n)
ex5_rng = np.random.default_rng(11)
ex5_reps = 3000
ex5_ka = ex5_rng.binomial(ex5_n, ex5_p1, size=ex5_reps)
ex5_kb = ex5_rng.binomial(ex5_n, ex5_p2, size=ex5_reps)
ex5_pool = (ex5_ka + ex5_kb) / (2 * ex5_n)
ex5_se = np.sqrt(ex5_pool * (1 - ex5_pool) * 2 / ex5_n)
ex5_z = (ex5_kb - ex5_ka) / ex5_n / ex5_se
ex5_power = (ex5_z > N01.inv_cdf(0.975)).mean()
print("simulated power:", round(ex5_power, 3))
assert abs(ex5_power - 0.8) < 0.04
```

<!-- output -->
```text
n per arm: 39475
simulated power: 0.8
```

</details>

## Senior 2: peeking and a correction

Simulate 4,000 A/A tests with 5 equally spaced looks. Show the false positive rate when you stop at the first \(p<0.05\), then show that using a per-look level of 0.05/5 brings it to about 5% or below.

<details>
<summary>Solution</summary>

```python
ex6_rng = np.random.default_rng(12)
ex6_S, ex6_L, ex6_per = 4000, 5, 800
ex6_a = ex6_rng.binomial(ex6_per, 0.2, size=(ex6_S, ex6_L)).cumsum(axis=1)
ex6_b = ex6_rng.binomial(ex6_per, 0.2, size=(ex6_S, ex6_L)).cumsum(axis=1)
ex6_n = ex6_per * np.arange(1, ex6_L + 1)
ex6_pool = (ex6_a + ex6_b) / (2 * ex6_n)
ex6_se = np.sqrt(ex6_pool * (1 - ex6_pool) * 2 / ex6_n)
ex6_z = np.abs((ex6_b - ex6_a) / ex6_n / ex6_se)
naive = (ex6_z > N01.inv_cdf(0.975)).any(axis=1).mean()
fixed = (ex6_z > N01.inv_cdf(1 - 0.05 / ex6_L / 2)).any(axis=1).mean()
print("naive:", round(naive, 4), " corrected:", round(fixed, 4))
assert naive > 0.09 and fixed < 0.06
```

<!-- output -->
```text
naive: 0.1385  corrected: 0.0362
```

</details>

## Explain it to an interviewer

In under a minute: "Our test shows a significant lift of 0.3 percentage points on signup. Product wants to ship. What do you say?" Use the words effect size, interval, guardrails, validity checks and base rate.

---

# Cheat sheet

- Binomial: \(P(K=k)=\binom nk p^k(1-p)^{n-k}\). Likelihood: the same formula as a function of \(p\) for fixed data. It does not sum or integrate to 1 over \(p\).
- MLE derivation: \(\ell=k\log p+(n-k)\log(1-p)+\text{const}\); \(\ell'=k/p-(n-k)/(1-p)=0\Rightarrow\hat p=k/n\); \(\ell''<0\Rightarrow\) maximum. The binomial coefficient is a constant in \(p\).
- Edge cases: \(k=0\) or \(k=n\) puts the maximum on the boundary; the derivative equation has no interior solution. Rule of three: upper bound \(\approx 3/n\).
- \(\operatorname{Var}(\hat p)=p(1-p)/n\); SE shrinks like \(1/\sqrt n\).
- Beta\((a,b)\) prior: posterior Beta\((k+a,n-k+b)\); MAP \((k+a-1)/(n+a+b-2)\); mean \((k+a)/(n+a+b)\). A prior acts like \(a+b\) extra observations.
- Wald fails for small \(n\) or extreme \(p\); use Wilson (or Bayesian/exact).
- Two-proportion z-test uses the pooled rate; p-value is about the data under \(H_0\), not about \(H_0\).
- Sample size grows like \(1/\delta^2\); halving the lift means about four times the data.
- Peeking, many metrics and SRM invalidate the nominal error rate; decide design, primary metric and stopping rule up front.
- Significant is not large, not causal outside randomization, not replicated, and not valid if the design was broken.
- Bayes: rare condition plus imperfect test gives a low PPV; natural frequencies make it checkable.
