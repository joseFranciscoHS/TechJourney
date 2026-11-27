# Lesson: probability foundations - counting, expectation, variance, bounds, entropy and classic puzzles

This lesson is self-contained. You do not need any other file to follow it. Every claim is either computed exactly (with fractions or by listing all outcomes) or checked with a seeded simulation, and every printed output was produced by running the code with Python 3, NumPy 2.5 and pandas 3.0.

**Who it is for:** you, preparing for a data-science / machine-learning interview where "a deep understanding of probability and statistics" is a requirement. It starts with two dice and a deck of cards and ends with entropy, cross-entropy, softmax and the puzzles interviewers like (birthday, Monty Hall, waiting times).

**Example world:** dice and cards at first, because you can list every outcome and check by hand. Later, card transactions and fraud alerts, because that is where the same ideas get used.

## Why this gets asked

Interviewers use short probability questions to see how you think, not whether you remember a formula. They want to see:

1. You define the **sample space** before computing ("what are the equally likely outcomes?").
2. You pick the easiest method: count, complement, condition, or use linearity of expectation.
3. You **check** the answer with a limiting case or a quick simulation.
4. You know which assumption each formula needs (independence, non-negativity, finite variance).

A strong answer sounds like: "Let me define the outcomes first. There are 36 equally likely pairs. I want the pairs whose sum is 8 given the first die is even. That is 3 pairs out of 18, so one sixth. I would also confirm by simulation."

For a model-building role the same ideas appear in disguise: expectation and variance in evaluation noise, independence assumptions in naive Bayes and feature stacking, Markov/Chebyshev in "how many samples do I need", cross-entropy as the training loss, softmax as a distribution over classes.

## Glossary (read once, refer back)

- **Experiment / outcome / sample space:** a random process, one possible result, the set of all possible results. Two dice: 36 outcomes.
- **Event:** a set of outcomes ("the sum is 7"). **Probability of an event** when all outcomes are equally likely: favorable outcomes / total outcomes.
- **Complement:** "not A". P(not A) = 1 - P(A).
- **Mutually exclusive:** two events that cannot both happen.
- **Addition rule:** P(A or B) = P(A) + P(B) - P(A and B).
- **Conditional probability:** P(A | B) = P(A and B) / P(B). The chance of A once you know B happened.
- **Independent events:** knowing one tells you nothing about the other: P(A and B) = P(A) P(B), equivalently P(A | B) = P(A).
- **Permutation:** an ordered arrangement. **Combination:** an unordered selection. `n! = n x (n-1) x ... x 1`. Written `C(n, k)` ("n choose k").
- **Random variable (RV):** a number produced by a random experiment (the sum of two dice). A **PMF** lists P(X = x) for each value.
- **Expectation / mean E[X]:** the probability-weighted average of the values. The long-run average.
- **Variance Var(X):** the expected squared distance from the mean, E[(X - E[X])^2]. **Standard deviation:** its square root.
- **Indicator variable:** a 0/1 variable that is 1 when an event happens. Its expectation is the event's probability.
- **Covariance:** Cov(X, Y) = E[XY] - E[X] E[Y]. **Correlation:** covariance divided by the two standard deviations; always between -1 and 1.
- **Joint / marginal / conditional distribution:** the table of probabilities of pairs; the totals of one variable obtained by summing over the other; and a row of the table rescaled to sum to 1.
- **Law of total probability / total expectation:** split into non-overlapping cases and add the weighted pieces.
- **Entropy:** the average surprise of a distribution, in bits if the logarithm is base 2.
- **Cross-entropy, KL divergence:** a cost of using the wrong distribution q to describe data from p; the extra cost over the best possible.
- **Softmax:** a function that turns any list of numbers (logits) into a probability distribution.

---

# Level 1: Foundations

Goal: list outcomes, count without listing, apply the addition, complement and multiplication rules, compute conditional probabilities, and test independence.

## 1.1 Sample space and events: two dice

With two fair dice there are 36 equally likely outcomes. Listing them is the most reliable way to avoid mistakes.

```python
import itertools
import math
from fractions import Fraction as F

import numpy as np
import pandas as pd

dice = list(itertools.product(range(1, 7), repeat=2))
print(len(dice), dice[:6])

def prob(event, space):
    return F(sum(1 for o in space if event(o)), len(space))

print("P(sum = 7)           =", prob(lambda o: sum(o) == 7, dice))
print("P(sum is even)       =", prob(lambda o: sum(o) % 2 == 0, dice))
print("P(at least one six)  =", prob(lambda o: 6 in o, dice))
```

<!-- output -->
```text
36 [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6)]
P(sum = 7)           = 1/6
P(sum is even)       = 1/2
P(at least one six)  = 11/36
```

The first line lists 36 ordered pairs. The pair (1, 2) is a different outcome from (2, 1), and that is why a sum of 7 has probability 6/36 and not 3/36 (there are six ordered pairs: 1+6, 2+5, 3+4 and their mirrors).

**Complement:** "at least one six" is awkward to count directly but easy as "not zero sixes": 1 - (5/6) x (5/6) = 11/36. The complement trick is the first thing to try for any "at least one" question.

## 1.2 The addition rule

P(A or B) = P(A) + P(B) - P(A and B). The subtraction removes the overlap, which was counted twice.

```python
A = lambda o: sum(o) >= 10
B = lambda o: o[0] == o[1]               # doubles
pa, pb = prob(A, dice), prob(B, dice)
p_and = prob(lambda o: A(o) and B(o), dice)
p_or = prob(lambda o: A(o) or B(o), dice)
print(pa, pb, p_and, p_or)
assert p_or == pa + pb - p_and
```

<!-- output -->
```text
1/6 1/6 1/18 5/18
```

The sum is at least 10 in 6 outcomes, doubles occur in 6, and 2 outcomes are both: (5, 5) and (6, 6). So the union has 6 + 6 - 2 = 10 outcomes, probability 10/36 = 5/18.

## 1.3 Counting without listing

You cannot list 2.6 million poker hands, but you can count them.

- **Ordered arrangements** (permutations): choose k of n in order: n x (n-1) x ... x (n-k+1) = `math.perm(n, k)`. A podium of 3 from 10 runners: 10 x 9 x 8 = 720.
- **Unordered selections** (combinations): `C(n, k) = n! / (k! (n-k)!)` = `math.comb(n, k)`. A team of 3 from 10 people: 120. It is the permutation count divided by the 3! = 6 orderings of the same team.

```python
print("podium:", math.perm(10, 3), " team:", math.comb(10, 3), " 720 / 3! =", math.perm(10, 3) // math.factorial(3))
print("5-card hands:", math.comb(52, 5))

# P(exactly 2 aces in a 5-card hand): choose 2 of 4 aces, 3 of the 48 others
p_two_aces = F(math.comb(4, 2) * math.comb(48, 3), math.comb(52, 5))
print("exact:", p_two_aces, "=", float(p_two_aces))
```

<!-- output -->
```text
podium: 720  team: 120  720 / 3! = 120
5-card hands: 2598960
exact: 2162/54145 = 0.03992981808107859
```

Check it with a simulation: shuffle a deck many times (seeded), take the first five cards, count aces. Cards 0 to 3 stand for the four aces.

```python
rng = np.random.default_rng(0)
n_hands = 400_000
deck_order = rng.random((n_hands, 52)).argsort(axis=1)    # each row is a random shuffle of cards 0..51
hands = deck_order[:, :5]
aces_in_hand = (hands < 4).sum(axis=1)
print("simulated P(exactly 2 aces):", (aces_in_hand == 2).mean().round(4))
assert abs((aces_in_hand == 2).mean() - float(p_two_aces)) < 0.003
```

<!-- output -->
```text
simulated P(exactly 2 aces): 0.0395
```

The simulation lands within a few thousandths of the exact 0.0399. We will reuse `hands` and `deck_order` later.

## 1.4 Conditional probability

P(A | B) = P(A and B) / P(B): restrict to the outcomes where B holds, then ask how many of those also satisfy A. Equivalent counting view: the new sample space is B.

```python
def cond(event, given, space):
    sub = [o for o in space if given(o)]
    return F(sum(1 for o in sub if event(o)), len(sub))

first_even = lambda o: o[0] % 2 == 0
print("P(sum = 8 | first die even) =", cond(lambda o: sum(o) == 8, first_even, dice))
print("P(sum = 8)                  =", prob(lambda o: sum(o) == 8, dice))
print("P(sum >= 10 | at least one six) =", cond(lambda o: sum(o) >= 10, lambda o: 6 in o, dice))
```

<!-- output -->
```text
P(sum = 8 | first die even) = 1/6
P(sum = 8)                  = 5/36
P(sum >= 10 | at least one six) = 5/11
```

Knowing the first die is even leaves 18 outcomes; among them (2, 6), (4, 4), (6, 2) have sum 8, so 3/18 = 1/6. That is higher than the unconditional 5/36, so the information mattered.

A card example, **without replacement**: the chance that the second card is an ace given the first was an ace is 3/51 (three aces left in 51 cards), which reduces to 1/17.

```python
first_ace = deck_order[:, 0] < 4
second_ace = deck_order[:, 1] < 4
print("exact P(2nd ace | 1st ace) =", F(3, 51), "=", round(3 / 51, 4))
print("simulated                  =", second_ace[first_ace].mean().round(4))
print("exact P(both aces) =", F(4, 52) * F(3, 51), "=", round(float(F(4, 52) * F(3, 51)), 5))
print("simulated          =", (first_ace & second_ace).mean().round(5))
```

<!-- output -->
```text
exact P(2nd ace | 1st ace) = 1/17 = 0.0588
simulated                  = 0.0576
exact P(both aces) = 1/221 = 0.00452
simulated          = 0.00441
```

The multiplication rule: P(A and B) = P(A) x P(B | A). For two aces: 4/52 x 3/51 = 1/221.

## 1.5 Independence

Two events are independent if P(A and B) = P(A) P(B). Test it on the dice.

```python
def independent(a, b, space):
    return prob(lambda o: a(o) and b(o), space) == prob(a, space) * prob(b, space)

sum7 = lambda o: sum(o) == 7
sum8 = lambda o: sum(o) == 8
print("first even vs sum 7 :", independent(first_even, sum7, dice))
print("first even vs sum 8 :", independent(first_even, sum8, dice))
print(prob(first_even, dice), prob(sum7, dice), prob(lambda o: first_even(o) and sum7(o), dice))
```

<!-- output -->
```text
first even vs sum 7 : True
first even vs sum 8 : False
1/2 1/6 1/12
```

Surprise: "first die even" and "sum is 7" **are** independent. Reason: whatever the first die shows, exactly one value of the second die makes the sum 7, so the chance stays 1/6. But "first die even" and "sum is 8" are not independent, because after a 1 on the first die, an 8 is impossible.

**Independence is a property of the probabilities, not something you can see from the story.** Always check it with numbers when it matters.

### Warnings at this level

**Warning 1: multiplying probabilities that are not independent.**

```python
naive = F(4, 52) * F(4, 52)
right = F(4, 52) * F(3, 51)
print("naive (with replacement):", naive, "=", round(float(naive), 5))
print("correct (without):       ", right, "=", round(float(right), 5))
```

<!-- output -->
```text
naive (with replacement): 1/169 = 0.00592
correct (without):        1/221 = 0.00452
```

Drawing without replacement makes the second draw depend on the first. The naive product overstates the chance of two aces by about 30%. The same error happens in real life when you multiply "fraud on this card" by "fraud on the next payment from the same card" as if they were unrelated. Fix: multiply conditional probabilities, P(A) x P(B | A).

**Warning 2: adding probabilities of overlapping events.** P(sum >= 10) + P(doubles) = 12/36, but the right answer is 10/36 (see 1.2). Fix: subtract the overlap, or count the union directly.

## Level 1 self-check

- Can you list the sample space for two dice and say why (1, 2) and (2, 1) are different outcomes?
- Can you count "choose 3 of 10" with and without order?
- Can you use the complement for "at least one"?
- Can you state the difference between P(A | B) and P(A and B)?
- Can you check independence with numbers, not intuition?

---

# Level 2: Working practitioner

Goal: random variables with their expectation and variance, linearity of expectation (including the indicator trick), covariance and correlation, the law of total probability and expectation, and joint/marginal distributions.

## 2.1 A random variable: the sum of two dice

A random variable assigns a number to each outcome. Its **PMF** lists the probability of each value.

```python
sums = pd.Series([sum(o) for o in dice])
pmf = sums.value_counts().sort_index() / 36
mean = float((pmf.index.to_series() * pmf).sum())
var = float(((pmf.index.to_series() - mean) ** 2 * pmf).sum())
print(pmf.round(4).to_dict())
print("E[X] =", round(mean, 6), " Var(X) =", round(var, 4), " exact Var = 35/6 =", round(35 / 6, 4))
```

<!-- output -->
```text
{2: 0.0278, 3: 0.0556, 4: 0.0833, 5: 0.1111, 6: 0.1389, 7: 0.1667, 8: 0.1389, 9: 0.1111, 10: 0.0833, 11: 0.0556, 12: 0.0278}
E[X] = 7.0  Var(X) = 5.8333  exact Var = 35/6 = 5.8333
```

Expectation: E[X] = sum of x P(X = x) = 7. Variance: Var(X) = E[(X - 7)^2] = 35/6 = 5.8333. Standard deviation 2.415. A useful identity: Var(X) = E[X^2] - (E[X])^2.

Two rules you will use constantly (for any constants a and b):

- E[aX + b] = a E[X] + b.
- Var(aX + b) = a^2 Var(X). Shifting does not change spread; scaling by a scales the variance by a^2.

## 2.2 Linearity of expectation

For **any** random variables X and Y, even dependent ones: E[X + Y] = E[X] + E[Y]. No independence needed. It is the most powerful tool in this lesson because it lets you compute an expectation without knowing the distribution.

**The indicator trick:** write the quantity as a sum of 0/1 indicators; the expectation of each indicator is the probability of its event; add them up.

*Example 1: aces in a five-card hand.* Let I_j = 1 if card j of the hand is an ace. Each card is an ace with probability 4/52 (by symmetry), and the cards are dependent, but linearity does not care. E[aces] = 5 x 4/52.

```python
exact_aces = 5 * F(4, 52)
print("E[aces in 5 cards] =", exact_aces, "=", round(float(exact_aces), 4))
print("simulated mean     =", aces_in_hand.mean().round(4))
```

<!-- output -->
```text
E[aces in 5 cards] = 5/13 = 0.3846
simulated mean     = 0.3835
```

*Example 2: fixed points of a random permutation.* Shuffle 10 numbered cards; a "match" is when the card at position j is number j. P(match at j) = 1/10 for every j. So E[matches] = 10 x 1/10 = 1, **for any number of cards** (the answer 1 does not depend on n). Counting by hand would be painful because the matches are dependent.

```python
rng = np.random.default_rng(1)
n_cards, trials = 10, 200_000
perms = rng.random((trials, n_cards)).argsort(axis=1)
matches = (perms == np.arange(n_cards)).sum(axis=1)
print("simulated E[matches] =", matches.mean().round(4), " exact = 1")
```

<!-- output -->
```text
simulated E[matches] = 1.0005  exact = 1
```

*Example 3: empty terminals.* 20 card payments are routed independently and uniformly to 10 payment terminals. How many terminals get no payment, on average? Indicator J_t = 1 if terminal t is empty; P = (9/10)^20; so E[empty] = 10 x 0.9^20.

```python
exact_empty = 10 * 0.9 ** 20
rng = np.random.default_rng(2)
assign = rng.integers(0, 10, size=(100_000, 20))
empty = np.array([10 - len(np.unique(row)) for row in assign[:20_000]])
print("exact:", round(exact_empty, 4), " simulated:", empty.mean().round(4))
```

<!-- output -->
```text
exact: 1.2158  simulated: 1.2151
```

(The simulation uses the first 20,000 rows to keep the loop short.) About 1.2 of the 10 terminals stay empty, though the 20 payments go to terminals independently.

## 2.3 Covariance and correlation

Covariance measures whether two variables move together: Cov(X, Y) = E[XY] - E[X] E[Y]. Positive: when one is above its mean the other tends to be too. Correlation rescales it: Corr(X, Y) = Cov(X, Y) / (sd(X) sd(Y)), always in [-1, 1].

Take X = the first die, S = the sum of both. Exact enumeration:

```python
d1 = np.array([o[0] for o in dice], dtype=float)
ssum = np.array([sum(o) for o in dice], dtype=float)
cov = (d1 * ssum).mean() - d1.mean() * ssum.mean()
corr = cov / (d1.std() * ssum.std())
print("Cov(first die, sum) =", round(cov, 4), " (= Var(first die) = 35/12 =", round(35 / 12, 4), ")")
print("Corr =", round(corr, 4), " expected 1/sqrt(2) =", round(1 / math.sqrt(2), 4))
```

<!-- output -->
```text
Cov(first die, sum) = 2.9167  (= Var(first die) = 35/12 = 2.9167 )
Corr = 0.7071  expected 1/sqrt(2) = 0.7071
```

The sum is first die + second die, the two dice are independent, so Cov(first, sum) = Var(first) + 0 = 35/12 and the correlation is 1/sqrt(2) = 0.7071.

**Variance of a sum:** Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y). For independent variables the covariance is 0 and variances simply add.

## 2.4 Joint, marginal and conditional distributions with transactions

Now the transaction world. Each card payment has a channel (card-present, online, contactless) and either raises a fraud alert or not. Made-up numbers:

```python
channels = ["present", "online", "contactless"]
p_channel = np.array([0.55, 0.35, 0.10])
p_alert_given_channel = np.array([0.002, 0.020, 0.004])
mean_amount = np.array([42.0, 95.0, 18.0])

joint = pd.DataFrame(
    {"alert": p_channel * p_alert_given_channel, "no alert": p_channel * (1 - p_alert_given_channel)},
    index=channels,
)
print(joint.round(5))
print("marginal over channel:", joint.sum(axis=1).round(3).to_dict())
print("marginal over alert  :", joint.sum(axis=0).round(5).to_dict())
print("conditional P(alert | channel):")
print(joint.div(joint.sum(axis=1), axis=0)["alert"].round(4).to_dict())
```

<!-- output -->
```text
              alert  no alert
present      0.0011    0.5489
online       0.0070    0.3430
contactless  0.0004    0.0996
marginal over channel: {'present': 0.55, 'online': 0.35, 'contactless': 0.1}
marginal over alert  : {'alert': 0.0085, 'no alert': 0.9915}
conditional P(alert | channel):
{'present': 0.002, 'online': 0.02, 'contactless': 0.004}
```

The **joint** table gives P(channel and alert-status). Summing a row gives the channel **marginal**. Summing a column gives the alert marginal. Dividing a row by its total gives the **conditional** P(alert | channel).

**Law of total probability:** P(alert) = sum over channels of P(alert | channel) P(channel). **Law of total expectation:** E[amount] = sum over channels of E[amount | channel] P(channel).

```python
p_alert = float((p_alert_given_channel * p_channel).sum())
e_amount = float((mean_amount * p_channel).sum())
print("P(alert) =", round(p_alert, 5), " E[amount] =", round(e_amount, 3))

# E[amount | alert]: reweight the channels by P(channel | alert)
p_ch_given_alert = p_channel * p_alert_given_channel / p_alert
e_amount_given_alert = float((mean_amount * p_ch_given_alert).sum())
print("P(channel | alert):", {c: round(float(v), 3) for c, v in zip(channels, p_ch_given_alert)})
print("E[amount | alert] =", round(e_amount_given_alert, 3))
```

<!-- output -->
```text
P(alert) = 0.0085  E[amount] = 58.15
P(channel | alert): {'present': 0.129, 'online': 0.824, 'contactless': 0.047}
E[amount | alert] = 84.518
```

Check with a seeded simulation: draw 3 million payments (amounts exponential around each channel's mean, an assumption only used for the simulation), apply the alert rates, and measure.

```python
rng = np.random.default_rng(3)
n = 3_000_000
ch = rng.choice(3, size=n, p=p_channel)
amount = rng.exponential(mean_amount[ch])
alert = rng.random(n) < p_alert_given_channel[ch]
print("simulated P(alert) =", alert.mean().round(5), " E[amount] =", amount.mean().round(3))
print("simulated E[amount | alert] =", amount[alert].mean().round(3))
assert abs(alert.mean() - p_alert) < 5e-4
assert abs(amount.mean() - e_amount) < 0.5
assert abs(amount[alert].mean() - e_amount_given_alert) < 1.5
```

<!-- output -->
```text
simulated P(alert) = 0.00847  E[amount] = 58.19
simulated E[amount | alert] = 83.88
```

Alerts skew toward the online channel, where amounts are larger, so the average amount among alerted payments (about 84.5) is much higher than the overall average (58.15). The simulation reproduces all three numbers.

### Notes at this level

- Linearity of expectation needs no independence. Additivity of variance does.
- To compute an expectation of a count, write it as a sum of indicators; each term is a single probability.
- Whenever you split into cases, make sure the cases do not overlap and cover everything (a partition).
- A conditional expectation can be very different from the overall one (as with the amounts above).

### Warnings at this level

**Warning 1: "independent" and "uncorrelated" are not the same.** Independent implies uncorrelated, but not the other way round.

```python
xs = np.array([-1, 0, 1])
p = np.array([1 / 3, 1 / 3, 1 / 3])
ys = xs ** 2                                  # Y is a function of X, so completely dependent on it
cov_xy = (p * xs * ys).sum() - (p * xs).sum() * (p * ys).sum()
print("Cov(X, X^2) =", cov_xy)
print("P(Y = 0) =", p[ys == 0].sum().round(4), " P(Y = 0 | X = 0) = 1.0")
```

<!-- output -->
```text
Cov(X, X^2) = 0.0
P(Y = 0) = 0.3333  P(Y = 0 | X = 0) = 1.0
```

The covariance is exactly 0, yet Y is determined by X. Correlation only detects **linear** association. Fix: when you need independence, check the full table or a plot, not only the correlation.

**Warning 2: the gambler's fallacy.** After five heads in a row, is tails "due"?

```python
rng = np.random.default_rng(4)
flips = rng.random(4_000_000) < 0.5
streak = flips[:-5] & flips[1:-4] & flips[2:-3] & flips[3:-2] & flips[4:-1]   # five heads in a row
next_flip = flips[5:]
print("number of 5-head streaks:", int(streak.sum()))
print("P(next is heads | previous five heads) =", next_flip[streak].mean().round(4))
```

<!-- output -->
```text
number of 5-head streaks: 125692
P(next is heads | previous five heads) = 0.5023
```

After five heads the next flip is still heads about half the time. The coin has no memory: the flips are independent. The fallacy confuses "the whole sequence of six heads is unlikely" (1/64) with "the next flip is unlikely" (1/2). If the process does have memory (a fraud ring striking repeatedly), then independence is the wrong model, and you need data, not a coin.

**Warning 3: variance of a sum needs independence; the expectation does not.**

```python
d = np.array([o[0] for o in dice], dtype=float)
e = np.array([o[1] for o in dice], dtype=float)
print("Var(D1) =", round(d.var(), 4))
print("Var(D1 + D2), independent dice =", round((d + e).var(), 4), " = 2 Var(D1)")
print("Var(D1 + D1), same die twice   =", round((d + d).var(), 4), " = 4 Var(D1), not 2 Var(D1)")
```

<!-- output -->
```text
Var(D1) = 2.9167
Var(D1 + D2), independent dice = 5.8333  = 2 Var(D1)
Var(D1 + D1), same die twice   = 11.6667  = 4 Var(D1), not 2 Var(D1)
```

Adding a variable to itself is the extreme case of positive correlation. The mean doubles in both cases (linearity), but the variance doubles only for independent terms.

**Warning 4: averaging conditional averages without weights.** E[amount | alert] was 84.5, not the plain average of the three channel means (51.7). The weights are P(channel | alert), not 1/3 each. Fix: always weight by the probability of each case.

```python
print("plain mean of channel means:", round(mean_amount.mean(), 2), " weighted by P(channel | alert):", round(e_amount_given_alert, 2))
```

<!-- output -->
```text
plain mean of channel means: 51.67  weighted by P(channel | alert): 84.52
```

## Level 2 self-check

- Can you compute E[X] and Var(X) for a small PMF and state E[aX+b] and Var(aX+b)?
- Can you use the indicator trick to find the expected number of matches in a random permutation, and explain why independence is not needed?
- Can you say why Cov(X, X^2) = 0 for a symmetric X and still conclude X and X^2 are dependent?
- Can you build a conditional table from a joint table and apply the law of total probability to it?
- Can you explain why Var(D1 + D1) = 4 Var(D1)?

---

# Level 3: Senior / Lead

Goal: conditional expectation and the tower rule, variance of sums with correlated terms, Markov and Chebyshev bounds, the law of large numbers, entropy, cross-entropy and KL divergence (and why cross-entropy is the classification loss), softmax, and the classic puzzles, each checked by simulation.

## 3.1 Conditional expectation and the tower rule

E[X | Y] is a number that depends on the value of Y: the average of X among cases with that Y. As a random variable it satisfies the **tower rule**: E[ E[X | Y] ] = E[X]. The variance has a similar decomposition (**law of total variance**): Var(X) = E[Var(X | Y)] + Var(E[X | Y]).

Example: roll a die to get N (1 to 6), then flip N fair coins and let X be the number of heads. Given N, X is Binomial(N, 1/2): mean N/2 and variance N/4.

```python
Ns = np.arange(1, 7)
pN = np.full(6, 1 / 6)
mean_N = (pN * Ns).sum()
var_N = (pN * (Ns - mean_N) ** 2).sum()
EX = (pN * Ns / 2).sum()                       # E[E[X|N]] = E[N]/2
exp_cond_var = (pN * Ns / 4).sum()             # E[Var(X|N)]
var_cond_exp = (pN * (Ns / 2 - EX) ** 2).sum() # Var(E[X|N])
print("E[X] =", round(EX, 4), " (= E[N]/2 =", mean_N / 2, ")")
print("Var(X) =", round(exp_cond_var + var_cond_exp, 4), "=", round(exp_cond_var, 4), "+", round(var_cond_exp, 4))

rng = np.random.default_rng(5)
n = 2_000_000
N_sim = rng.integers(1, 7, n)
X_sim = rng.binomial(N_sim, 0.5)
print("simulated E[X] =", X_sim.mean().round(4), " Var(X) =", X_sim.var().round(4))
```

<!-- output -->
```text
E[X] = 1.75  (= E[N]/2 = 1.75 )
Var(X) = 1.6042 = 0.875 + 0.7292
simulated E[X] = 1.7502  Var(X) = 1.6044
```

The tower rule gives E[X] = 1.75 without enumerating the 6 cases of the mixture. The total variance splits into "noise inside each N" (0.875) and "noise from N itself" (0.7292). This decomposition is how you reason about **mixtures**, such as a transaction amount that depends on a hidden customer segment.

## 3.2 Variance of a sum with correlated terms

For X_1, ..., X_n with the same variance sigma^2 and pairwise correlation rho:

Var(sum) = n sigma^2 (1 + (n - 1) rho).

For the average this is Var(mean) = sigma^2 (1/n + (n-1) rho / n), which tends to rho sigma^2 as n grows. **Averaging many correlated predictions does not drive the error to zero.** This is the reason ensembles of very similar models help little.

```python
n_terms, sigma, rho = 10, 2.0, 0.3
cov_matrix = sigma**2 * (rho * np.ones((n_terms, n_terms)) + (1 - rho) * np.eye(n_terms))
rng = np.random.default_rng(6)
draws = rng.multivariate_normal(np.zeros(n_terms), cov_matrix, size=400_000)
total = draws.sum(axis=1)
formula = n_terms * sigma**2 * (1 + (n_terms - 1) * rho)
print("Var(sum): formula", formula, " simulated", total.var().round(2))
print("Var(mean): formula", formula / n_terms**2, " simulated", draws.mean(axis=1).var().round(3), " independent would be", sigma**2 / n_terms)
print("limit as n grows: rho * sigma^2 =", rho * sigma**2)
```

<!-- output -->
```text
Var(sum): formula 148.0  simulated 148.11
Var(mean): formula 1.48  simulated 1.481  independent would be 0.4
limit as n grows: rho * sigma^2 = 1.2
```

With ten terms and correlation 0.3 the variance of the mean is 1.48, nearly four times the 0.4 you would get if the terms were independent, and it can never go below 1.2. The same formula explains why standard errors computed as if user events were independent are too small when events cluster by user.

## 3.3 Markov and Chebyshev: bounds that need almost nothing

Sometimes you know only the mean (and maybe the variance), not the distribution. Two bounds hold for **every** distribution that qualifies:

- **Markov:** if X >= 0 then P(X >= a) <= E[X] / a for a > 0.
- **Chebyshev:** if X has mean mu and variance sigma^2 then P(|X - mu| >= k sigma) <= 1 / k^2.

Take transaction amounts that are exponential with mean 50 (standard deviation 50). The true tail probabilities are known, so we can see how loose the bounds are.

```python
mu = 50.0
rng = np.random.default_rng(7)
amt = rng.exponential(mu, 3_000_000)

rows = []
for a in [100, 200, 500]:
    rows.append({"bound": f"Markov P(X >= {a})", "bound value": mu / a, "exact": math.exp(-a / mu), "simulated": (amt >= a).mean()})
for k in [2, 3, 4]:
    sd = mu
    exact = math.exp(-(mu + k * sd) / mu)    # lower tail is impossible here (X >= 0 and mu - k*sd < 0 for k >= 1)
    rows.append({"bound": f"Chebyshev k={k}", "bound value": 1 / k**2, "exact": exact, "simulated": (np.abs(amt - mu) >= k * sd).mean()})
print(pd.DataFrame(rows).round(5).to_string(index=False))
```

<!-- output -->
```text
             bound  bound value   exact  simulated
Markov P(X >= 100)      0.50000 0.13534    0.13526
Markov P(X >= 200)      0.25000 0.01832    0.01827
Markov P(X >= 500)      0.10000 0.00005    0.00005
     Chebyshev k=2      0.25000 0.04979    0.04971
     Chebyshev k=3      0.11111 0.01832    0.01827
     Chebyshev k=4      0.06250 0.00674    0.00673
```

Every bound holds and every bound is **loose**: Markov says "at most 25% above 200" when the truth is 1.8%. The bounds are not estimates; they are guarantees without assumptions. That is exactly their use: "even in the worst case, at most 1 in 9 payments is more than three standard deviations from the mean". Chebyshev also gives a quick, assumption-free sample-size argument: P(|mean - mu| >= eps) <= sigma^2 / (n eps^2), which is the proof of the law of large numbers below.

## 3.4 The law of large numbers (and when it does not apply)

The sample mean of independent draws with the same finite mean converges to that mean as n grows. The typical error shrinks like sigma / sqrt(n).

```python
rng = np.random.default_rng(8)
p_true = 0.3
draws = rng.random(1_000_000) < p_true
print(" n         sample mean   typical error sqrt(p(1-p)/n)")
for n in [10, 100, 10_000, 1_000_000]:
    print(f"{n:>9,}  {draws[:n].mean():.4f}        {math.sqrt(p_true * (1 - p_true) / n):.4f}")
```

<!-- output -->
```text
 n         sample mean   typical error sqrt(p(1-p)/n)
       10  0.1000        0.1449
      100  0.3200        0.0458
   10,000  0.2875        0.0046
1,000,000  0.2999        0.0005
```

Each 100-fold increase in n shrinks the typical error 10-fold (the square root). The condition "finite mean" is not decoration. The Cauchy distribution has no mean, and its running average never settles:

```python
rng = np.random.default_rng(9)
cauchy = rng.standard_cauchy(1_000_000)
running = np.cumsum(cauchy) / np.arange(1, cauchy.size + 1)
for n in [100, 10_000, 1_000_000]:
    print(f"{n:>9,}  running mean of Cauchy: {running[n - 1]: .3f}")
normal_running = np.cumsum(rng.standard_normal(1_000_000)) / np.arange(1, 1_000_001)
print("normal running mean at 1,000,000:", round(float(normal_running[-1]), 4))
```

<!-- output -->
```text
      100  running mean of Cauchy: -0.227
   10,000  running mean of Cauchy: -0.205
1,000,000  running mean of Cauchy:  0.367
normal running mean at 1,000,000: 0.0018
```

The Cauchy running mean shows no sign of settling (-0.227, -0.205, then 0.367, with occasional huge jumps from single extreme draws), while the normal running mean is near 0 (0.0018). The exact Cauchy values depend on the seed; the lack of convergence does not. Heavy-tailed data (some payment amounts, latencies) deserves the same suspicion: medians and trimmed means are safer than raw means.

## 3.5 Entropy, cross-entropy, KL divergence

Entropy measures the average surprise of a distribution p: H(p) = -sum p(x) log2 p(x) bits. If p is concentrated, the entropy is low; uniform over k outcomes gives log2 k bits.

Cross-entropy H(p, q) = -sum p(x) log2 q(x) is the average cost (in bits) of encoding events from p using a code designed for q. KL divergence KL(p || q) = sum p(x) log2 (p(x) / q(x)) is the extra cost, and:

**H(p, q) = H(p) + KL(p || q),** with KL >= 0, equal to 0 only when q = p.

```python
def entropy(p):
    p = np.asarray(p, float)
    return float(-(p[p > 0] * np.log2(p[p > 0])).sum())

def cross_entropy(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(-(p * np.log2(q)).sum())

p = np.array([0.5, 0.25, 0.125, 0.125])      # true distribution of 4 ticket categories
q = np.array([0.4, 0.3, 0.2, 0.1])           # a model's distribution
H, CE = entropy(p), cross_entropy(p, q)
KL = CE - H
print("H(p) =", H, " H(p,q) =", round(CE, 4), " KL(p||q) =", round(KL, 4))
print("KL by definition:", round(float((p * np.log2(p / q)).sum()), 4))
print("uniform over 4 outcomes:", entropy([0.25] * 4), "bits")

# the average cost over many samples converges to the cross-entropy
rng = np.random.default_rng(10)
labels = rng.choice(4, size=2_000_000, p=p)
print("average -log2 q(label):", (-np.log2(q[labels])).mean().round(4))
```

<!-- output -->
```text
H(p) = 1.75  H(p,q) = 1.8007  KL(p||q) = 0.0507
KL by definition: 0.0507
uniform over 4 outcomes: 2.0 bits
average -log2 q(label): 1.8003
```

The entropy of p is exactly 1.75 bits (a good code uses 1, 2, 3, 3 bits). Coding with q costs about 1.80 bits per event, so the model wastes about 0.05 bits. The simulated average cost matches the formula.

**Why cross-entropy is the classification loss.** A classifier outputs a distribution q over classes. The data has the true distribution p (one-hot for a single labeled example). The loss for one example is -log q(true class). Averaged over data it estimates H(p, q) = H(p) + KL(p || q). Since H(p) does not depend on the model, minimizing cross-entropy is the same as minimizing the KL divergence from the data distribution to the model. It is also the **negative log-likelihood** of the labels under the model, so training with cross-entropy is maximum-likelihood estimation. Check on a coin: data from p = 0.3, scan q.

```python
qs = np.linspace(0.05, 0.95, 19)
ce_scan = [-(0.3 * np.log(q_) + 0.7 * np.log(1 - q_)) for q_ in qs]
best = qs[int(np.argmin(ce_scan))]
print("best q on the grid:", round(float(best), 2), " (true p = 0.3)")
print("CE at q=0.3:", round(-(0.3 * math.log(0.3) + 0.7 * math.log(0.7)), 4), " CE at q=0.5:", round(-(0.3 * math.log(0.5) + 0.7 * math.log(0.5)), 4))
```

<!-- output -->
```text
best q on the grid: 0.3  (true p = 0.3)
CE at q=0.3: 0.6109  CE at q=0.5: 0.6931
```

(Natural logarithm here; the loss in deep learning libraries uses it, so the unit is "nats" instead of bits. The minimizer does not depend on the base.)

## 3.6 Softmax as a probability distribution

A network outputs real numbers z (logits). Softmax turns them into a distribution: softmax(z)_i = exp(z_i) / sum_j exp(z_j). The outputs are positive and sum to 1. Adding the same constant to every logit does not change the result; a higher **temperature** T (dividing logits by T) flattens the distribution and a lower one sharpens it.

```python
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    z = z - z.max()                 # shift for numerical stability; the result is unchanged
    e = np.exp(z)
    return e / e.sum()

z = np.array([2.0, 1.0, 0.1])
print("softmax(z)         :", softmax(z).round(4), " sum =", softmax(z).sum().round(6))
print("softmax(z + 100)   :", softmax(z + 100).round(4))
print("T=0.5 (sharper)    :", softmax(z, 0.5).round(4))
print("T=5   (flatter)    :", softmax(z, 5).round(4))
```

<!-- output -->
```text
softmax(z)         : [0.659  0.2424 0.0986]  sum = 1.0
softmax(z + 100)   : [0.659  0.2424 0.0986]
T=0.5 (sharper)    : [0.8638 0.1169 0.0193]
T=5   (flatter)    : [0.3996 0.3272 0.2733]
```

For one labeled example with the true class 0, the cross-entropy loss is -log softmax(z)_0, and the gradient of the loss with respect to the logits is the beautifully simple **softmax(z) - onehot(label)**. Verify numerically with finite differences:

```python
def ce_loss(z, y):
    return -math.log(softmax(z)[y])

y = 0
analytic = softmax(z) - np.eye(3)[y]
eps = 1e-6
numeric = np.array([(ce_loss(z + eps * np.eye(3)[i], y) - ce_loss(z - eps * np.eye(3)[i], y)) / (2 * eps) for i in range(3)])
print("analytic gradient:", analytic.round(5))
print("numeric gradient :", numeric.round(5))
assert np.allclose(analytic, numeric, atol=1e-6)
```

<!-- output -->
```text
analytic gradient: [-0.341    0.24243  0.09857]
numeric gradient : [-0.341    0.24243  0.09857]
```

### Warning (here because it bites in practice): a naive softmax overflows

```python
big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(big) / np.exp(big).sum()
print("naive :", naive)
print("stable:", softmax(big).round(4))
```

<!-- output -->
```text
naive : [nan nan nan]
stable: [0.09   0.2447 0.6652]
```

`exp(1000)` overflows to infinity and infinity divided by infinity is `nan`. Subtracting the maximum first is mathematically identical and numerically safe. Deep-learning libraries do this internally (and their loss functions usually fuse log-softmax and the loss, so you pass logits, not probabilities).

## 3.7 Classic puzzle: the birthday problem

How many people are needed for a better-than-even chance that two share a birthday (365 equally likely days, ignore leap years)? Use the complement: P(all different) = (365/365)(364/365)...((365-n+1)/365).

```python
def p_shared(n, days=365):
    p_all_different = 1.0
    for i in range(n):
        p_all_different *= (days - i) / days
    return 1 - p_all_different

print({n: round(p_shared(n), 4) for n in [10, 22, 23, 30, 50, 70]})

rng = np.random.default_rng(11)
def sim_shared(n, trials=100_000):
    b = np.sort(rng.integers(0, 365, size=(trials, n)), axis=1)
    return (np.diff(b, axis=1) == 0).any(axis=1).mean()

print("simulated n=23:", round(float(sim_shared(23)), 4), " n=50:", round(float(sim_shared(50)), 4))
```

<!-- output -->
```text
{10: 0.1169, 22: 0.4757, 23: 0.5073, 30: 0.7063, 50: 0.9704, 70: 0.9992}
simulated n=23: 0.5089  n=50: 0.9698
```

With 23 people the chance is 50.7%: 23 people form 253 pairs, and each pair is a chance for a match. The intuition "365 days, so I need about 180 people" confuses "somebody shares **my** birthday" (needs many people) with "**any** pair shares" (needs few). The same effect appears in hash collisions and in duplicate ids generated at random.

## 3.8 Classic puzzle: Monty Hall

Three doors, one prize. You pick door 1. The host, who knows where the prize is, opens another door that has no prize. Should you switch? Reasoning: your first pick is right with probability 1/3, and it stays 1/3. The host's action gives no information about your door, so the remaining 2/3 sits on the other closed door.

```python
rng = np.random.default_rng(12)
trials = 200_000
prize = rng.integers(0, 3, trials)
pick = np.zeros(trials, dtype=int)          # always pick door 0 (wlog)
# the host opens a door that is neither the pick nor the prize (pick randomly if two choices)
opened = np.empty(trials, dtype=int)
for t in range(trials):
    options = [d for d in range(3) if d != pick[t] and d != prize[t]]
    opened[t] = options[rng.integers(0, len(options))]
switch_to = 3 - pick - opened
print("win rate if you stay  :", (prize == pick).mean().round(4))
print("win rate if you switch:", (prize == switch_to).mean().round(4))
```

<!-- output -->
```text
win rate if you stay  : 0.3342
win rate if you switch: 0.6658
```

Switching wins about 2/3 of the time. The host's behavior is the key assumption: if the host opened a random door and it just happened to be empty, switching would give 1/2. State the host's rule when you answer.

## 3.9 Classic puzzle: expected waiting times

The number of fair-die rolls until the first six is Geometric with success probability 1/6, so the expectation is 6. A cleaner derivation: let E be the expectation. With probability 1/6 you stop after one roll, otherwise you have used one roll and are back at the start: E = 1 + (5/6) E, so E = 6.

Two harder cases:

- **Coupon collector:** the expected number of rolls to see all six faces is 6 (1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6) = 14.7. After seeing k faces the waiting time for a new one is geometric with success probability (6-k)/6, with mean 6/(6-k); add the six stages.
- **Coin patterns:** the expected number of fair coin flips until the pattern HH appears is 6, but until HT it is only 4, although both patterns have probability 1/4 at any given position. After an H, the pattern HT needs a T to finish, and if you get another H you are still "just after an H" (no progress lost). For HH, after an H you need another H to finish, and a T throws you back to the very start.

```python
rng = np.random.default_rng(13)

def wait_first_six(rng):
    k = 1
    while rng.integers(1, 7) != 6:
        k += 1
    return k

def wait_all_faces(rng):
    seen, k = set(), 0
    while len(seen) < 6:
        seen.add(int(rng.integers(1, 7)))
        k += 1
    return k

def wait_pattern(rng, pattern):
    last2 = ""
    k = 0
    while last2 != pattern:
        last2 = (last2 + ("H" if rng.integers(0, 2) else "T"))[-2:]
        k += 1
    return k

T = 40_000
print("first six :", np.mean([wait_first_six(rng) for _ in range(T)]).round(3), " exact 6")
print("all faces :", np.mean([wait_all_faces(rng) for _ in range(T)]).round(3), " exact", round(6 * sum(1 / k for k in range(1, 7)), 3))
print("HH        :", np.mean([wait_pattern(rng, "HH") for _ in range(T)]).round(3), " exact 6")
print("HT        :", np.mean([wait_pattern(rng, "HT") for _ in range(T)]).round(3), " exact 4")
```

<!-- output -->
```text
first six : 6.013  exact 6
all faces : 14.685  exact 14.7
HH        : 6.021  exact 6
HT        : 4.001  exact 4
```

The simulated values match the exact ones. The two coin-pattern answers (6 and 4) come from a small system of equations over "states" (start, just saw H), solved in Senior 1 below.

## 3.10 Simpson's paradox with a worked table

A trend that appears in every subgroup can reverse when the groups are combined. Two fraud rules are compared on cases of two sizes. "Caught" is the share of real fraud cases the rule detected.

```python
simpson = pd.DataFrame(
    {
        "rule": ["A", "A", "B", "B"],
        "size": ["small", "large", "small", "large"],
        "caught": [180, 240, 640, 40],
        "cases": [200, 800, 800, 200],
    }
)
simpson["rate"] = simpson["caught"] / simpson["cases"]
print(simpson.to_string(index=False))

overall = simpson.groupby("rule")[["caught", "cases"]].sum()
overall["rate"] = overall["caught"] / overall["cases"]
print(overall)

pivot = simpson.pivot(index="size", columns="rule", values="rate")
print(pivot)
assert (pivot["A"] > pivot["B"]).all()            # A is better in every subgroup
assert overall.loc["B", "rate"] > overall.loc["A", "rate"]   # yet B looks better overall
```

<!-- output -->
```text
rule  size  caught  cases  rate
   A small     180    200   0.9
   A large     240    800   0.3
   B small     640    800   0.8
   B large      40    200   0.2
      caught  cases  rate
rule                     
A        420   1000  0.42
B        680   1000  0.68
rule     A    B
size           
large  0.3  0.2
small  0.9  0.8
```

Rule A catches more in the small cases (90% against 80%) and in the large cases (30% against 20%). Yet overall B looks better (68% against 42%). The reason is the **mix**: rule B was evaluated mostly on small, easy cases (800 of 1,000) while rule A was evaluated mostly on large, hard ones (800 of 1,000). The overall rate is a weighted average of the subgroup rates, and the weights differ. A weighted average with different weights can reverse the order.

Which number to trust depends on a causal question: if size is a **confounder** (it affects both which rule was used and the outcome), compare within size, or reweight both rules to the same mix. If size is on the causal path from the rule to the outcome, the overall number may be the right one. State the assumption.

```python
common_mix = simpson.groupby("size")["cases"].sum() / simpson["cases"].sum()
adjusted = (pivot.mul(common_mix, axis=0)).sum()
print("standardized to a common mix:", adjusted.round(3).to_dict())
```

<!-- output -->
```text
standardized to a common mix: {'A': 0.6, 'B': 0.5}
```

### Notes at this level

- Reach for simulation to check any puzzle answer. It takes five lines and catches wrong reasoning.
- State the model assumptions that make a puzzle answer true (host's rule in Monty Hall, equal day probabilities in the birthday problem, independence in the coin patterns).
- Bounds (Markov, Chebyshev) are guarantees under minimal assumptions, not estimates.
- Use cross-entropy with logits, and compute softmax stably.

### Warnings at this level

**Warning 1: Simpson's paradox when comparing aggregated rates.** Shown in 3.10. Fix: compare within strata and standardize to a common mix.

**Warning 2: treating Chebyshev or Markov as a tight estimate.** Shown in 3.3: "at most 25%" versus a true 1.8%. Fix: use them for guarantees, and use the distribution or the bootstrap for an estimate.

**Warning 3: assuming independence of correlated terms in a sum or an average.**

```python
naive_var_mean = sigma**2 / n_terms
true_var_mean = sigma**2 * (1 / n_terms + (n_terms - 1) * rho / n_terms)
print("assuming independence:", naive_var_mean, " truth:", true_var_mean, " ratio:", round(true_var_mean / naive_var_mean, 2))
```

<!-- output -->
```text
assuming independence: 0.4  truth: 1.48  ratio: 3.7
```

The confidence interval built from the naive variance is about half as wide as it should be (square root of the ratio 3.7 is 1.9). Fix: account for the correlation (cluster the standard errors by user, or model the covariance).

**Warning 4: a softmax before a loss that already applies softmax.** Passing probabilities into a function that expects logits applies the softmax twice and flattens the distribution:

```python
logits = np.array([4.0, 0.0, 0.0])
once = softmax(logits)
twice = softmax(once)
print("softmax once :", once.round(3))
print("softmax twice:", twice.round(3))
```

<!-- output -->
```text
softmax once : [0.965 0.018 0.018]
softmax twice: [0.563 0.218 0.218]
```

The model looks far less confident, and gradients become small. Fix: know whether your loss expects logits or probabilities.

## Level 3 self-check

- Can you state the tower rule and use it on the "roll a die, flip that many coins" example?
- Can you give the formula for the variance of an average of correlated terms and say what it tends to for large n?
- Can you state Markov and Chebyshev, name their assumptions, and say why they are loose?
- Can you write H(p, q) = H(p) + KL(p || q) and explain why minimizing cross-entropy is maximum likelihood?
- Can you explain Monty Hall in two sentences and name the assumption about the host?
- Can you explain Simpson's paradox with the weights of a weighted average?

---

# Say it out loud (60-90 seconds)

"For any probability question I start by defining the sample space and saying which outcomes are equally likely. Then I choose the easiest tool: counting with combinations, a complement for 'at least one', conditioning, or linearity of expectation with indicator variables, which works even when the pieces are dependent. I keep three facts straight: expectation is always linear; variance adds only for independent or uncorrelated terms, and with correlation rho the variance of an average of n terms never goes below rho times the single-term variance; and independent implies uncorrelated, but not the other way round. When I know only a mean I can bound a tail with Markov, and with a variance I can use Chebyshev, but they are guarantees, not estimates. For machine learning: softmax turns logits into a distribution, cross-entropy is the average of minus the log of the probability given to the true class, it equals entropy plus KL, so minimizing it is maximum likelihood. For classic puzzles I check my answer with a seeded simulation: in the birthday problem 23 people give about 51%, in Monty Hall switching wins two thirds of the time if the host knows where the prize is. And if rates look contradictory between subgroups and overall, I think of Simpson's paradox and ask about the mix."

---

# Practice ladder

## Easy 1: counting with a restriction

A committee of 3 is chosen from 8 people. Two of them, Ana and Ben, refuse to serve together. How many valid committees are there? Verify by listing all of them.

<details>
<summary>Solution</summary>

```python
import itertools
import math

people = ["Ana", "Ben", "C", "D", "E", "F", "G", "H"]
all_committees = list(itertools.combinations(people, 3))
valid = [c for c in all_committees if not ("Ana" in c and "Ben" in c)]
by_formula = math.comb(8, 3) - math.comb(6, 1)      # total minus committees containing both (choose 1 more of the other 6)
print(len(all_committees), len(valid), by_formula)
assert len(all_committees) == 56
assert len(valid) == by_formula == 50
```

<!-- output -->
```text
56 50 50
```

</details>

## Easy 2: conditional probability by listing

Roll two dice. Compute P(sum is at least 9 | the dice differ) by listing the outcomes, and then by the formula P(A and B) / P(B). Verify with a seeded simulation.

<details>
<summary>Solution</summary>

```python
import itertools
from fractions import Fraction as F
import numpy as np

space = list(itertools.product(range(1, 7), repeat=2))
given = [o for o in space if o[0] != o[1]]
favorable = [o for o in given if sum(o) >= 9]
listing = F(len(favorable), len(given))

p_and = F(sum(1 for o in space if o[0] != o[1] and sum(o) >= 9), 36)
p_b = F(len(given), 36)
formula = p_and / p_b
print(len(favorable), len(given), listing, formula, float(listing))
assert listing == formula == F(8, 30)

rng = np.random.default_rng(0)
a = rng.integers(1, 7, 1_000_000)
b = rng.integers(1, 7, 1_000_000)
mask = a != b
sim = ((a + b) >= 9)[mask].mean()
print("simulated", sim.round(4))
assert abs(sim - float(listing)) < 0.005
```

<!-- output -->
```text
8 30 4/15 4/15 0.26666666666666666
simulated 0.2668
```

</details>

## Medium 1: linearity of expectation with indicators

30 people each have a uniformly random birthday among 365 days. What is the expected number of distinct birthdays? Use indicators (one per day), then verify by simulation.

<details>
<summary>Solution</summary>

```python
import numpy as np

days, people = 365, 30
# I_d = 1 if at least one person has birthday d; P = 1 - (364/365)^30
exact = days * (1 - ((days - 1) / days) ** people)
print("exact:", round(exact, 4))

rng = np.random.default_rng(1)
b = rng.integers(0, days, size=(100_000, people))
b.sort(axis=1)
distinct = 1 + (np.diff(b, axis=1) != 0).sum(axis=1)
print("simulated:", distinct.mean().round(4))
assert abs(distinct.mean() - exact) < 0.02
assert exact < people          # fewer than 30 distinct on average: collisions happen
```

<!-- output -->
```text
exact: 28.8381
simulated: 28.8365
```

</details>

## Medium 2: Markov and Chebyshev against reality

Session lengths are exponential with mean 8 minutes. Give the Markov bound for P(length >= 40), the Chebyshev bound for P(|length - 8| >= 24), the exact values, and verify the bounds with a simulation.

<details>
<summary>Solution</summary>

```python
import math
import numpy as np

mean = 8.0
sd = 8.0                                 # for an exponential, sd = mean
markov = mean / 40
cheb_k = 24 / sd                         # k = 3
cheb = 1 / cheb_k**2
exact_tail = math.exp(-40 / mean)        # P(X >= 40)
exact_two_sided = math.exp(-(8 + 24) / mean)   # lower tail impossible: 8 - 24 < 0
print(f"Markov bound {markov:.4f}  exact P(X>=40) {exact_tail:.5f}")
print(f"Chebyshev bound {cheb:.4f}  exact P(|X-8|>=24) {exact_two_sided:.5f}")

rng = np.random.default_rng(2)
x = rng.exponential(mean, 3_000_000)
sim_markov = (x >= 40).mean()
sim_cheb = (np.abs(x - mean) >= 24).mean()
print("simulated:", sim_markov.round(5), sim_cheb.round(5))
assert sim_markov <= markov and sim_cheb <= cheb
assert abs(sim_markov - exact_tail) < 5e-4
```

<!-- output -->
```text
Markov bound 0.2000  exact P(X>=40) 0.00674
Chebyshev bound 0.1111  exact P(|X-8|>=24) 0.01832
simulated: 0.00672 0.01835
```

</details>

## Senior 1: expected waiting time

Compute the expected number of fair-coin flips until the first time you see two heads in a row (HH), using the equation method with states, and verify by simulation. Then explain in a sentence why HT is faster.

<details>
<summary>Solution</summary>

```python
import numpy as np

# States: S = start (no useful progress), H = last flip was heads.
# E_S = 1 + 0.5 E_H + 0.5 E_S ; E_H = 1 + 0.5 * 0 + 0.5 E_S
# Solve the linear system.
A = np.array([[0.5, -0.5], [-0.5, 1.0]])    # unknowns [E_S, E_H]
b = np.array([1.0, 1.0])
E_S, E_H = np.linalg.solve(A, b)
print("E_S =", E_S, " E_H =", E_H)
assert abs(E_S - 6) < 1e-12

rng = np.random.default_rng(3)
def wait_hh():
    k, prev = 0, False
    while True:
        k += 1
        h = rng.random() < 0.5
        if h and prev:
            return k
        prev = h

sim = np.mean([wait_hh() for _ in range(60_000)])
print("simulated:", round(float(sim), 3))
assert abs(sim - 6) < 0.1
# HT is faster because after an H you only need a T; a failed attempt (another H) leaves you still in state H.
# For HH a failed attempt (a T) sends you back to the start.
```

<!-- output -->
```text
E_S = 6.0  E_H = 4.0
simulated: 6.023
```

</details>

## Senior 2: softmax, cross-entropy and the gradient

For logits z = [1.5, -0.5, 0.2, 3.0] and true class 2: compute the softmax (stably), the cross-entropy loss, and its gradient with respect to the logits. Verify the gradient with finite differences, and show that the loss is invariant to adding a constant to every logit.

<details>
<summary>Solution</summary>

```python
import math
import numpy as np

def softmax_s(z):
    z = np.asarray(z, float)
    e = np.exp(z - z.max())
    return e / e.sum()

z_s = np.array([1.5, -0.5, 0.2, 3.0])
y_s = 2
q_s = softmax_s(z_s)
loss_s = -math.log(q_s[y_s])
grad_s = q_s - np.eye(4)[y_s]
print("softmax:", q_s.round(4), " sum", q_s.sum().round(6))
print("loss:", round(loss_s, 4))
print("gradient:", grad_s.round(4))

def loss_fn(z):
    return -math.log(softmax_s(z)[y_s])

eps = 1e-6
num = np.array([(loss_fn(z_s + eps * np.eye(4)[i]) - loss_fn(z_s - eps * np.eye(4)[i])) / (2 * eps) for i in range(4)])
assert np.allclose(grad_s, num, atol=1e-6)
assert abs(loss_fn(z_s + 50.0) - loss_s) < 1e-9
assert abs(grad_s.sum()) < 1e-12            # gradient entries sum to zero
assert abs(q_s.sum() - 1) < 1e-12
```

<!-- output -->
```text
softmax: [0.1698 0.023  0.0463 0.761 ]  sum 1.0
loss: 3.0732
gradient: [ 0.1698  0.023  -0.9537  0.761 ]
```

</details>

## Explain it to an interviewer

Out loud, in under a minute: "A colleague says two features are uncorrelated, so we can treat them as independent in our model. What is wrong with that, and how would you check?" Use the words covariance, dependence, and a concrete example such as X and X squared.

---

# Cheat sheet

- Define the sample space. Equally likely outcomes: probability = favorable / total. Complement for "at least one". Addition rule subtracts the overlap.
- `math.perm(n, k)` ordered; `math.comb(n, k)` unordered. 5-card hands: `math.comb(52, 5)` = 2,598,960.
- P(A | B) = P(A and B) / P(B). Independent: P(A and B) = P(A) P(B). Check with numbers; do not assume.
- E[X] = sum of x P(x). Var(X) = E[X^2] - E[X]^2. E[aX+b] = aE[X]+b; Var(aX+b) = a^2 Var(X).
- Linearity: E[X+Y] = E[X]+E[Y] always. Indicator trick: count = sum of 0/1 indicators; expectation = sum of probabilities.
- Var(X+Y) = Var X + Var Y + 2 Cov. Average of n terms with correlation rho: variance floor = rho sigma^2.
- Independent implies uncorrelated; not the reverse (X and X^2).
- Total probability / expectation: sum over a partition, weighted by case probabilities. Tower rule: E[E[X|Y]] = E[X]. Law of total variance.
- Markov: P(X >= a) <= E[X]/a for X >= 0. Chebyshev: P(|X - mu| >= k sigma) <= 1/k^2. Loose guarantees.
- LLN: sample mean tends to the mean at rate sigma / sqrt(n), if the mean exists (Cauchy: no).
- Entropy H(p) = -sum p log p. Cross-entropy H(p,q) = H(p) + KL(p||q). Minimizing cross-entropy = maximum likelihood.
- Softmax: positive, sums to 1, shift-invariant; subtract the max for stability; the gradient of cross-entropy with respect to logits is softmax minus one-hot.
- Puzzles: birthday 23 -> 50.7%; Monty Hall switch -> 2/3 (host knows); die first six -> 6; all six faces -> 14.7; HH -> 6; HT -> 4.
- Simpson's paradox: a weighted average with different weights can reverse the order; compare within strata, standardize the mix.
- Check every puzzle with a seeded simulation.
