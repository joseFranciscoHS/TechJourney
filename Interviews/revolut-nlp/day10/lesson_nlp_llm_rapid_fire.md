# Lesson: NLP and LLM rapid-fire - short answers, follow-up chains and open diagnosis cases

This lesson is self-contained and introduces no new topic. It trains you to answer, out loud and briefly, the questions that come up in a data-science interview for an NLP or LLM role, and to keep answering when the interviewer probes. Every printed output below was produced by running the code with pandas 3.0 and NumPy. No deep-learning framework is needed: the ideas are shown in plain NumPy.

**Who it is for:** you, the week of the interview. It starts with 23 one-breath answers (Level 1), then shows 15 follow-up dialogues where each answer gets challenged (Level 2), and ends with three open "something is wrong in production" cases that you work through step by step (Level 3).

**Example world:** a banking support assistant that answers customer questions about cards, fees and transfers, backed by help articles. Customers have a language and a tier (standard or premium). Every number in the lesson is synthetic and illustrative. Nothing here describes a real company's system or results.

Optional further reading, in the order the questions use them: [probability foundations](../day03/lesson_probability_foundations.md), [Bayes](../day03/lesson_bayes.md), [deep-learning fundamentals](../day04/lesson_deep_learning_fundamentals.md), [core statistics](../day04/lesson_stats_core.md), [NLP foundations](../day05/lesson_nlp_foundations.md), [transformers and LLMs](../day06/lesson_transformers_and_llms.md), [fraud system design](../day06/lesson_fraud_system_design.md), [RAG support bot](../day07/lesson_rag_support_bot.md), [LLM applications](../day07/lesson_llm_applications.md), [production ML](../day08/lesson_production_ml.md), [MLE and statistics](../day09/lesson_stats_mle.md), [A/B testing](../day09/lesson_ab_testing.md), [bot evaluation](../day09/lesson_bot_evaluation.md). You do not need to open any of them to use this lesson.

## Why this gets asked

Rapid-fire questions check breadth and clarity under time pressure. The interviewer wants to know whether you can state the core idea of something in two or three sentences, say when it breaks, and stay accurate when pushed. They also use follow-ups ("you said X, why not Y?") to find the edge of your knowledge. Reaching an edge is normal. What counts is how you behave there.

A strong answer has four parts, delivered in about 20 seconds: the one-sentence definition, why it matters (the problem it solves), one limit or failure case, and where you have seen it or how you would check it. A weak answer is a list of buzzwords, or a long derivation nobody asked for.

The open diagnosis cases in Level 3 are different. There is no single right answer. They check whether you work in a structure: define the metric, localize the change, form hypotheses, test the cheapest first, and say what you would do next.

## Glossary

- **Token:** a piece of text a model reads, often a word or a part of a word.
- **Subword tokenization:** splitting text into pieces from a fixed vocabulary of frequent fragments, so rare words become several known pieces instead of "unknown".
- **TF-IDF:** a weighting of words in a document: how often the word appears in the document (term frequency) times how rare it is across documents (inverse document frequency).
- **Cosine similarity:** the cosine of the angle between two vectors. 1 means the same direction, 0 means unrelated (orthogonal).
- **Embedding:** a vector of numbers that represents a word, sentence or document, such that similar meanings are close.
- **Attention:** a mechanism where each position builds its output as a weighted mix of other positions, the weights coming from similarity between a query and keys.
- **Logit:** the raw score a model gives each class or token before softmax.
- **Softmax:** converts a vector of logits into probabilities that sum to 1.
- **Temperature:** a number dividing the logits before softmax. Low values make output more peaked, high values flatter.
- **Cross-entropy:** the loss for classification; the negative log of the probability the model gave the true class.
- **Perplexity:** the exponential of the average negative log-probability per token. Roughly, how many equally likely choices the model is "choosing between".
- **RAG (retrieval-augmented generation):** retrieve relevant passages first, then let the model answer using them.
- **Grounded answer:** an answer that is supported by the retrieved text.
- **Abstain:** to decline to answer and hand over, instead of guessing.
- **Precision, recall, F1:** precision is the share of predicted positives that are right, recall the share of real positives found, F1 their harmonic mean.
- **Micro and macro averaging:** micro pools all examples (big classes dominate); macro averages the per-class scores equally (small classes count as much as big ones).
- **PPV (positive predictive value):** among positives flagged by a test, the share that are truly positive. It depends on the base rate.
- **Base rate:** how common the thing is in the population.
- **p-value:** the probability, if the null hypothesis were true, of a result at least as extreme as the one seen. It is not the probability that the null is true.
- **MLE (maximum likelihood estimate):** the parameter value that makes the observed data most probable.
- **Training-serving skew:** a difference between how features are prepared in training and in production.
- **Drift:** change over time in the inputs (data drift), the model's outputs (prediction drift), or the input-output relationship (concept drift).
- **Percentile, p95:** the value below which 95% of observations fall. Tail latency means the slow end, like p95 or p99.
- **Segment (slice):** a subgroup of the data, for example "Spanish-language card disputes".
- **Mix shift:** the share of each segment changed, even if each segment's own rate did not.
- **Golden set:** a fixed, labelled set of examples used to test a system before release.

---

## The data used in this lesson

Level 1 and 2 use small hand-made inputs defined next to each example. A small table of predicted versus true intents is used in several places. Level 3 generates synthetic conversation logs with fixed seeds.

```python
import math
from collections import Counter

import numpy as np
import pandas as pd

# 100 support tickets: true intent vs a model's prediction
y_true = ["balance"] * 90 + ["dispute"] * 6 + ["fraud"] * 4
pred_always_balance = ["balance"] * 100

pred_real = (
    ["balance"] * 80 + ["dispute"] * 7 + ["fraud"] * 3   # 90 true balance: 80 right, 10 wrong
    + ["dispute"] * 5 + ["balance"] * 1                   # 6 true dispute: 5 right, 1 sent to balance
    + ["fraud"] * 4                                       # 4 true fraud: all 4 right
)

print(len(y_true), len(pred_always_balance), len(pred_real))
print(Counter(y_true))
```

<!-- output -->
```text
100 100 100
Counter({'balance': 90, 'dispute': 6, 'fraud': 4})
```

The data has 90 balance, 6 dispute and 4 fraud tickets. Fraud is rare and matters most, which is the usual shape of support and risk data.

---

# Level 1: Foundations - 23 questions, short answers

Goal: a clear 2-4 sentence answer for each core question. Each answer links to the lesson that teaches it. Read the answer, cover it, say it aloud, then compare. Four small demos sit between the groups so you have numbers to quote.

## 1.1 NLP

**Q1. What is tokenization and why do models use subwords?**
Tokenization splits text into units the model can index. Word-level vocabularies are huge and fail on unseen words, character-level sequences are long, so most modern systems use subword pieces: frequent words stay whole and rare words split into known fragments. That keeps the vocabulary fixed and avoids "unknown". A limit is that numbers and whitespace can split in odd ways, so tokenization differences between training and serving cause bugs. See [NLP foundations](../day05/lesson_nlp_foundations.md).

**Q2. TF-IDF versus embeddings: when would you use each?**
TF-IDF counts words, so it is fast, cheap, explainable and strong when the vocabulary overlap decides the label (error codes, product names). Embeddings capture meaning, so "block my card" can match "freeze my debit card" with no shared words. I start with a TF-IDF plus linear-model baseline, and only move to embeddings or an LLM if the baseline fails on a measured slice. See [NLP foundations](../day05/lesson_nlp_foundations.md).

**Q3. Accuracy is 90% on intents. Is that good?**
Not by itself. If 90% of tickets are one intent, a model that always predicts it scores 90%. I look at per-class precision and recall and at macro F1, which weights each class equally, and I check the rare intents that carry the risk. See [NLP foundations](../day05/lesson_nlp_foundations.md) and [ML fundamentals](../day04/lesson_ml_fundamentals.md).

**Q4. Why are BLEU and ROUGE weak for evaluating generated answers, and what is perplexity?**
BLEU and ROUGE count overlapping words with a reference, so a correct answer worded differently scores low and a fluent wrong answer with shared words scores well. Perplexity is the exponential of the average negative log-probability a language model gives each true token, which measures how surprised the model is by text. It is useful for comparing language models on the same data but does not measure whether an answer is correct. See [NLP foundations](../day05/lesson_nlp_foundations.md).

## 1.2 Demo block A: words as numbers, and a few quantities worth knowing

```python
# A greedy longest-match subword tokenizer over a tiny vocabulary (an illustration,
# similar in spirit to WordPiece; it is not the byte-pair-encoding training procedure).
vocab = {"un", "block", "able", "card", "s", "a", "b", "c", "d", "e", "k", "l", "n", "o", "r", "u"}

def subword_tokenize(word, vocab):
    pieces, i = [], 0
    while i < len(word):
        for j in range(len(word), i, -1):
            if word[i:j] in vocab:
                pieces.append(word[i:j])
                i = j
                break
        else:
            pieces.append("<unk>")
            i += 1
    return pieces

print(subword_tokenize("unblockable", vocab))
print(subword_tokenize("cards", vocab))
print(subword_tokenize("zebra", vocab))
```

<!-- output -->
```text
['un', 'block', 'able']
['card', 's']
['<unk>', 'e', 'b', 'r', 'a']
```

"unblockable" is split into "un", "block", "able", a word the vocabulary never stored whole. "zebra" produces an unknown piece for "z" because that letter is not in this toy vocabulary, which is why real tokenizers include every byte or character.

```python
docs = {
    "d1": "how do i block my card",
    "d2": "how do i freeze my debit card",
    "d3": "what are the fees for international transfers",
    "d4": "where is my transfer",
}
query = "block my lost card"

tokens = {k: v.split() for k, v in docs.items()}
vocab_words = sorted({w for t in tokens.values() for w in t} | set(query.split()))
N = len(docs)
df = {w: sum(w in t for t in tokens.values()) for w in vocab_words}
idf = {w: math.log(N / df[w]) if df[w] else 0.0 for w in vocab_words}

def tfidf_vec(words):
    c = Counter(words)
    return np.array([c[w] * idf[w] for w in vocab_words])

def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))

qv = tfidf_vec(query.split())
scores = {k: round(cosine(qv, tfidf_vec(t)), 3) for k, t in tokens.items()}
print(scores)
```

<!-- output -->
```text
{'d1': 0.796, 'd2': 0.148, 'd3': 0.0, 'd4': 0.022}
```

The query shares "block", "my" and "card" with `d1`, so `d1` scores highest. `d2` shares "my" and "card" and gets a lower score. `d3` shares nothing with the query and scores exactly 0, and `d4` gets a tiny score only because it contains "my". The word "my" appears in 3 of 4 documents so its idf is small, and that is why `d1` wins by a wide margin. This is the whole idea of TF-IDF retrieval, and also its limit: it cannot see that "freeze" means "block".

```python
def f1_report(y_true, y_pred):
    labels = sorted(set(y_true))
    rows = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append((lab, tp, fp, fn, round(prec, 3), round(rec, 3), round(f1, 3)))
    df_ = pd.DataFrame(rows, columns=["label", "tp", "fp", "fn", "precision", "recall", "f1"])
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    return df_, acc

for name, pred in [("always balance", pred_always_balance), ("real model", pred_real)]:
    table, acc = f1_report(y_true, pred)
    print(name, "accuracy:", round(acc, 3), "macro F1:", round(table["f1"].mean(), 3))
print(f1_report(y_true, pred_real)[0])
```

<!-- output -->
```text
always balance accuracy: 0.9 macro F1: 0.316
real model accuracy: 0.89 macro F1: 0.74
     label  tp  fp  fn  precision  recall     f1
0  balance  80   1  10      0.988   0.889  0.936
1  dispute   5   7   1      0.417   0.833  0.556
2    fraud   4   3   0      0.571   1.000  0.727
```

The model that always answers "balance" has 90% accuracy and a macro F1 near 0.32, because it never finds a dispute or a fraud ticket. The real model has 89% accuracy (slightly lower) but a much higher macro F1, about 0.74, because it finds 5 of 6 disputes and all 4 fraud tickets, at the price of some false alarms (its dispute precision is only 5 out of 12 flagged). Accuracy ranks the two models the wrong way round. Use this example whenever the interviewer asks "is 90% good?".

```python
# perplexity: exp of the average negative log-probability of the true tokens
p_true_tokens = np.array([0.5, 0.25, 0.1, 0.4])
nll = -np.log(p_true_tokens)
print("mean NLL:", round(nll.mean(), 3), "perplexity:", round(float(np.exp(nll.mean())), 3))
print("uniform over 4 choices:", round(float(np.exp(-np.log(1 / 4))), 3))
```

<!-- output -->
```text
mean NLL: 1.325 perplexity: 3.761
uniform over 4 choices: 4.0
```

A perplexity of 4 means the model is as uncertain as a fair choice among 4 options. Here the model is a little better than that.

## 1.3 LLMs

**Q5. What is attention, in one breath?**
For each token the model computes a query, and compares it to a key from every visible token. The scores go through softmax into weights, and the output is a weighted sum of the value vectors. So each token gathers information from the tokens that matter for it. See [transformers and LLMs](../day06/lesson_transformers_and_llms.md).

**Q6. Why is the score divided by the square root of the key dimension?**
A dot product of two vectors with independent unit-variance components has variance equal to the dimension, so scores grow with d. Large scores push softmax into a near one-hot regime where gradients are tiny. Dividing by the square root of d keeps the score variance near 1.

**Q7. What is the difference between encoder, decoder and encoder-decoder models, and where is each used?**
Encoder-only models (BERT-style) read the whole text in both directions and are used for classification, retrieval and embeddings. Decoder-only models (GPT-style) predict the next token left to right and are used for generation and chat. Encoder-decoder models (T5-style) read the input with an encoder and generate with a decoder, used for translation and summarization. See [transformers and LLMs](../day06/lesson_transformers_and_llms.md).

**Q8. What do temperature and top-p do, and why do models hallucinate?**
Temperature divides the logits before softmax: low temperature concentrates probability on the top tokens, high temperature spreads it. Top-p samples from the smallest set of tokens whose probabilities add up to p. Models hallucinate because they are trained to produce plausible next tokens, not to check facts, so a fluent answer is not evidence of a correct one. See [transformers and LLMs](../day06/lesson_transformers_and_llms.md).

```python
rng = np.random.default_rng(0)
for d in [4, 64, 1024]:
    q = rng.normal(size=(20_000, d))
    k = rng.normal(size=(20_000, d))
    dots = (q * k).sum(axis=1)
    print(f"d={d:5d} var(dot)={dots.var():9.1f} var(dot/sqrt(d))={(dots / math.sqrt(d)).var():.2f}")

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()

for scale, label in [(1.0, "scaled"), (math.sqrt(1024), "unscaled, d=1024")]:
    scores = rng.normal(size=8) * scale
    w = softmax(scores)
    print(f"{label:18s} max attention weight: {w.max():.3f}")

logits = np.array([2.0, 1.0, 0.5, 0.1])
for T in [0.5, 1.0, 2.0]:
    p = softmax(logits / T)
    entropy = float(-(p * np.log(p)).sum())
    print(f"T={T}: probs={np.round(p, 3)} entropy={entropy:.3f}")
```

<!-- output -->
```text
d=    4 var(dot)=      4.0 var(dot/sqrt(d))=1.00
d=   64 var(dot)=     64.5 var(dot/sqrt(d))=1.01
d= 1024 var(dot)=   1023.5 var(dot/sqrt(d))=1.00
scaled             max attention weight: 0.498
unscaled, d=1024   max attention weight: 1.000
T=0.5: probs=[0.828 0.112 0.041 0.019] entropy=0.607
T=1.0: probs=[0.575 0.211 0.128 0.086] entropy=1.121
T=2.0: probs=[0.406 0.246 0.192 0.157] entropy=1.318
```

The variance of the raw dot product is close to d (about 4, 64 and 1024), and dividing by the square root of d brings it to about 1. With unscaled scores at d=1024 the largest attention weight is close to 1, which is the saturation that scaling prevents (a single random draw, so the exact value varies by seed). Lower temperature gives lower entropy, so a more peaked distribution.

## 1.4 LLM applications

**Q9. Prompting, RAG or fine-tuning - how do you choose?**
Start with prompting, it is the cheapest to try and iterate. Use RAG when the answer depends on facts that change or that the model never saw, such as help articles, because you can update the documents without retraining and show sources. Fine-tune when you need a consistent style, format or skill that prompting cannot reach, and you have good labelled examples. They combine: RAG for knowledge, fine-tuning for behaviour. See [LLM applications](../day07/lesson_llm_applications.md) and [transformers and LLMs](../day06/lesson_transformers_and_llms.md).

**Q10. Why do RAG support bots fail, and what is abstaining?**
Common failures are retrieving the wrong passage, retrieving the right passage but chunking it badly, the model ignoring the passage, and answering when nothing relevant exists. Abstaining means declining and handing over to a person when evidence is weak, for example when the best retrieval score is below a tuned threshold or the answer is not supported by the passage. See [RAG support bot](../day07/lesson_rag_support_bot.md).

**Q11. How do you make an LLM that can call tools safe?**
Treat model output as untrusted input: validate it against a schema before it reaches an API, limit what each tool is allowed to do, require human confirmation for actions that move money, make calls idempotent so a retry does not repeat a payment, and bound the number of steps. Also assume that text from tools or documents can contain instructions (prompt injection) and must not be allowed to change permissions. See [LLM applications](../day07/lesson_llm_applications.md).

**Q22. Offline versus online evaluation of a support bot.**
Offline, on a labelled set, I measure retrieval recall@k and whether answers are grounded in the passages. Online I measure resolution without re-contact, escalation rate and customer feedback. They can disagree: a correct answer can still leave a customer unresolved, and a high offline score on old questions can miss new ones. See [bot evaluation](../day09/lesson_bot_evaluation.md).

## 1.5 Deep learning

**Q12. What are softmax and cross-entropy, and what loss should you see at the start of training?**
Softmax turns logits into probabilities. Cross-entropy is the negative log of the probability assigned to the true class, so it punishes confident wrong answers heavily. With K classes and an untrained model giving near-uniform outputs, the initial loss should be about the natural log of K. If it is far from that, suspect a bug in labels, shapes or the loss. See [deep-learning fundamentals](../day04/lesson_deep_learning_fundamentals.md) and [probability foundations](../day03/lesson_probability_foundations.md).

**Q13. How do you fight overfitting?**
First, more or better data and a proper validation split. Then regularization: weight decay (an L2-style penalty), dropout, early stopping, a smaller model or data augmentation. Read the gap between training and validation loss: a large gap means overfitting, both high means underfitting. See [deep-learning fundamentals](../day04/lesson_deep_learning_fundamentals.md).

**Q14. Why do transformers use layer norm and residual connections?**
Residual connections let the signal and the gradient flow around a block, which makes deep stacks trainable. Layer norm normalizes across the features of each example, so it does not depend on batch size or on other sequences in the batch, which is why it suits variable-length text better than batch norm. See [deep-learning fundamentals](../day04/lesson_deep_learning_fundamentals.md).

**Q15. A network does not learn. What do you check?**
In order: can it overfit one small batch, does the initial loss match the log of K, are the labels aligned with the inputs, are shapes and dtypes what I think, is the learning rate sensible, are gradients flowing and are train and eval modes set correctly. Start with the cheapest checks. See [deep-learning fundamentals](../day04/lesson_deep_learning_fundamentals.md).

## 1.6 Demo block B: loss, base rates, likelihood and sample size

```python
K = 5
logits0 = np.zeros(K)
p0 = softmax(logits0)
print("initial CE for K=5:", round(float(-np.log(p0[2])), 4), "ln(5):", round(math.log(5), 4))

# softmax + cross-entropy: the gradient with respect to the logits is p - y
y = np.array([0, 0, 1, 0, 0])
logits1 = np.array([0.2, -0.1, 1.0, 0.0, 0.3])
p1 = softmax(logits1)
grad = p1 - y
eps = 1e-6
num = np.zeros(K)
for i in range(K):
    up, dn = logits1.copy(), logits1.copy()
    up[i] += eps
    dn[i] -= eps
    num[i] = (-np.log(softmax(up)[2]) + np.log(softmax(dn)[2])) / (2 * eps)
print("analytic:", np.round(grad, 4))
print("numeric: ", np.round(num, 4))
```

<!-- output -->
```text
initial CE for K=5: 1.6094 ln(5): 1.6094
analytic: [ 0.1698  0.1258 -0.6222  0.139   0.1876]
numeric:  [ 0.1698  0.1258 -0.6222  0.139   0.1876]
```

At a uniform start the loss equals ln 5, about 1.609. The analytic gradient (probabilities minus the one-hot label) matches the numerical one, which is the standard way to check a hand-derived gradient.

**Q16. What does a p-value mean?**
If there were no real effect, the p-value is how often you would see a difference at least this large by chance alone. It is not the probability that the null is true, and not the probability that the result will replicate. A small p-value says the data would be surprising under "no effect"; it says nothing about the size or importance of the effect. See [core statistics](../day04/lesson_stats_core.md).

**Q17. A fraud test is 90% sensitive with a 2% false-positive rate. Fraud is 0.5% of transactions. A transaction is flagged: how likely is it fraud?**
Use natural frequencies. In 100,000 transactions, 500 are fraud and the test flags 450 of them. Of the 99,500 legitimate ones it flags 1,990. So 450 of 2,440 flagged are fraud, about 18%. The base rate dominates. See [Bayes](../day03/lesson_bayes.md).

**Q18. What is the maximum likelihood estimate of a conversion rate?**
For k successes in n independent trials the likelihood is proportional to p^k (1-p)^(n-k), and it is maximized at p = k/n, the observed rate. It is the value that makes the data most probable. See [MLE and statistics](../day09/lesson_stats_mle.md).

**Q19. How do you size an A/B test?**
Choose the metric, the smallest effect worth detecting, the significance level and the power (often 0.05 and 0.8, by convention). The needed users per arm for a difference in proportions grows with the variance of the metric and with the inverse square of the effect, so halving the detectable effect roughly quadruples the sample. See [A/B testing](../day09/lesson_ab_testing.md).

```python
tp, fp_rate, prevalence = 0.90, 0.02, 0.005
n_tx = 100_000
fraud = n_tx * prevalence
flagged_fraud = fraud * tp
flagged_legit = (n_tx - fraud) * fp_rate
ppv = flagged_fraud / (flagged_fraud + flagged_legit)
print(f"flagged fraud={flagged_fraud:.0f} flagged legit={flagged_legit:.0f} PPV={ppv:.3f}")

# MLE by brute force: the grid point with the highest log-likelihood
k, n = 3, 20
grid = np.linspace(0.01, 0.99, 99)
loglik = k * np.log(grid) + (n - k) * np.log(1 - grid)
print("grid argmax:", round(float(grid[loglik.argmax()]), 2), "k/n:", k / n)

# approximate sample size per arm (two-sided alpha=0.05, power=0.8, normal approximation)
nd = __import__("statistics").NormalDist()
z_a, z_b = nd.inv_cdf(0.975), nd.inv_cdf(0.80)

def n_per_arm(p_base, delta):
    return 2 * (z_a + z_b) ** 2 * p_base * (1 - p_base) / delta**2

print("5% base, detect +0.5pp:", round(n_per_arm(0.05, 0.005)))
print("5% base, detect +1.0pp:", round(n_per_arm(0.05, 0.010)))
```

<!-- output -->
```text
flagged fraud=450 flagged legit=1990 PPV=0.184
grid argmax: 0.15 k/n: 0.15
5% base, detect +0.5pp: 29826
5% base, detect +1.0pp: 7456
```

The PPV of 0.184 says that about 4 of 5 flags are false alarms despite a "90% accurate" test. The grid maximum of the likelihood sits at 0.15, which is 3/20. Halving the detectable effect from 1.0 to 0.5 percentage points multiplies the sample size by about 4 (this is an approximation using the baseline variance, not an exact power calculation).

## 1.7 Production

**Q20. What is training-serving skew and drift, and how do you catch them?**
Skew means the model sees different features in production than in training, for example a different tokenization or a different default for a missing value. Drift is the world changing: inputs shift, outputs shift, or the relationship to the label changes. Catch skew by logging the exact features at serving time and comparing them to training. Catch drift by monitoring input distributions, prediction distributions and, when labels arrive, quality, per segment. See [production ML](../day08/lesson_production_ml.md).

**Q21. Describe a fraud-detection system in one breath.**
Clarify the decision and latency budget, build features from the customer's history and the transaction, combine business rules with a model, handle the extreme imbalance and delayed labels, choose a threshold from review capacity and cost, route borderline cases to human review, and monitor for drift and feedback loops. See [fraud system design](../day06/lesson_fraud_system_design.md).

**Q23 (bonus). Linearity of expectation in one line.**
The expected value of a sum is the sum of the expected values, even when the variables are dependent. That is why counting expected matches with indicator variables is easy. See [probability foundations](../day03/lesson_probability_foundations.md).

## Notes for Level 1

- Keep each answer to 20 seconds, then stop. A short, correct answer invites a follow-up, which is what you want.
- Always attach one failure case ("a limit is..."). It signals you have used the thing.
- Quote one number from a demo above if it fits: "an always-balance model gets 90% accuracy and a macro F1 around 0.32".
- It is fine to say "that is the standard answer; I have not measured it myself".

## Level 1 self-check

- Can you answer Q1 to Q23 in under 25 seconds each without notes?
- Can you give an example where accuracy and macro F1 rank two models in opposite order?
- Can you say why attention scores are scaled by the square root of the dimension?
- Can you compute a PPV from natural frequencies without a formula?
- Can you state the initial loss for K classes and what to do if it is far off?

---

# Level 2: Working practitioner - 15 follow-up chains

Goal: stay accurate when each answer is probed. In each chain the interviewer takes something you said and asks "why not the other thing?". The pattern for your replies: acknowledge the trade-off, state the condition under which each option wins, and name how you would check. Dialogues are abbreviated. The parts that carry the content are in bold.

## 2.1 Chains

**Chain 1: baseline first**

> **Interviewer:** You said you would start with TF-IDF and logistic regression. Why not just use an LLM?
> **You:** Because the baseline gives me a number to beat, it is cheap, fast and easy to explain, and for intent classification it is often hard to beat by much. An LLM adds cost, latency and variability.
> **Interviewer:** And if the LLM scores higher?
> **You:** Then I ask by how much, on which slices, and at what cost per request. **If the gain is a few points overall but large on the rare intents that matter, it is worth it. If it is within noise, I keep the baseline.**
> **Interviewer:** How would you know it is noise?
> **You:** Evaluate on the same held-out set, compare per-class results and use a confidence interval or a bootstrap on the difference.

**Chain 2: macro F1**

> **Interviewer:** You said macro F1 instead of accuracy. Why not weighted F1?
> **You:** Weighted F1 weights each class by its support, so it behaves like accuracy when one class dominates. **Macro treats each class equally, which is what I want when the rare classes carry the risk.** I would still report per-class numbers, because any single average hides something.
> **Interviewer:** What if one class has only 4 examples?
> **You:** Then its F1 is very noisy: one more correct prediction changes it a lot. I would say so, get more labelled examples for that class, and report an interval rather than a point.

**Chain 3: the square root**

> **Interviewer:** What happens if you forget the square root of d in attention?
> **You:** The scores have variance about d, so softmax saturates toward one-hot, gradients become tiny, and training is unstable or slow. **The model may still run, which is why the bug is quiet.**
> **Interviewer:** How would you notice?
> **You:** Attention maps that are nearly one-hot from the start, a loss that plateaus, and a check of the score variance.

**Chain 4: RAG versus fine-tuning**

> **Interviewer:** You chose RAG. Why not fine-tune on the help articles?
> **You:** Help articles change, and I want the answer to cite its source. **Fine-tuning bakes knowledge into weights, which is hard to update, hard to attribute and can still hallucinate.** RAG lets me update a document and see which passage was used.
> **Interviewer:** When would you fine-tune then?
> **You:** For style, format or a narrow skill, for example always answering in a fixed structure or classifying intents, when I have enough labelled examples. Often both: fine-tune for behaviour, retrieve for facts.

**Chain 5: temperature**

> **Interviewer:** You said lowering temperature reduces hallucinations.
> **You:** I should be more careful. **Lower temperature reduces randomness, not wrongness.** A model can confidently and consistently give the same wrong answer. It can reduce variation, which helps with reproducibility.
> **Interviewer:** So temperature 0 is deterministic?
> **You:** It is greedy decoding, which is close to deterministic, but I would not promise bit-for-bit reproducibility in practice, since batching and floating-point effects on hardware can change results in rare cases. I would hedge and test it.

**Chain 6: the abstain threshold**

> **Interviewer:** You said the bot abstains below a threshold. How do you choose it?
> **You:** On a labelled validation set I plot answer rate against accuracy-when-answered for several thresholds, then choose where the cost of a wrong answer balances the cost of a handover.
> **Interviewer:** And if the score distribution changes after launch?
> **You:** **The threshold is only valid for the score distribution it was tuned on.** A new embedding model or new articles shift scores, so I re-tune and monitor the abstain rate as a health signal.

**Chain 7: LLM as judge**

> **Interviewer:** You use an LLM to grade answers. Why trust it?
> **You:** I do not trust it blindly. I calibrate it against human labels on a sample, and measure agreement. Known issues include preferring longer answers, preferring its own style and being sensitive to the order of options.
> **Interviewer:** So when is it acceptable?
> **You:** For fast regression checks and ranking changes, once it agrees well enough with humans on my data. **For launch decisions I still sample human review.**

**Chain 8: layer norm versus batch norm**

> **Interviewer:** Why layer norm, and not batch norm, in a transformer?
> **You:** Batch norm uses statistics across the batch, which are noisy for small batches and awkward for variable-length sequences and for autoregressive inference with batch size 1. **Layer norm computes statistics per example, so training and inference behave the same.**
> **Interviewer:** Does batch norm ever win?
> **You:** In convolutional vision models with large batches it is common and works well.

**Chain 9: weight decay**

> **Interviewer:** Is weight decay the same as L2 regularization?
> **You:** With plain SGD they are equivalent up to a scaling of the coefficient. **With adaptive optimizers like Adam they are not the same**, which is why the decoupled form (AdamW) was introduced, and it is the one commonly used for transformers.
> **Interviewer:** Would you tune it?
> **You:** Yes, on a validation set, together with the learning rate. I would hedge on exact values: good ones depend on the model and data.

**Chain 10: peeking**

> **Interviewer:** The experiment hit p below 0.05 on day 3 of 14. Why not stop?
> **You:** **If I look repeatedly and stop at the first significant result, the false-positive rate is higher than 5%.** The nominal level only holds for one pre-planned look.
> **Interviewer:** Can I ever look early?
> **You:** Yes, with a sequential design set up in advance, which adjusts the thresholds, or by treating early looks as monitoring for harm only.

The demo for chain 10 is below, so you can quote a number.

```python
rng = np.random.default_rng(42)
n_exp, n_per_look, looks = 2000, 1000, 5
x_c = rng.random((n_exp, n_per_look * looks)) < 0.10
x_t = rng.random((n_exp, n_per_look * looks)) < 0.10   # same rate: any "win" is a false positive

hit_any, hit_final = 0, 0
for e in range(n_exp):
    rejected_at_any = False
    for j in range(1, looks + 1):
        n = n_per_look * j
        pc, pt = x_c[e, :n].mean(), x_t[e, :n].mean()
        pp = (pc * n + pt * n) / (2 * n)
        se = math.sqrt(pp * (1 - pp) * 2 / n)
        z = (pt - pc) / se if se > 0 else 0.0
        if abs(z) > 1.96:
            rejected_at_any = True
            if j == looks:
                hit_final += 1
    hit_any += rejected_at_any
print("false positive rate, one look at the end:", round(hit_final / n_exp, 3))
print("false positive rate, stop at first significant of 5 looks:", round(hit_any / n_exp, 3))
```

<!-- output -->
```text
false positive rate, one look at the end: 0.053
false positive rate, stop at first significant of 5 looks: 0.143
```

Both arms share the same true rate, so every "significant" result is wrong. The single final look gives a false-positive rate of 0.053, near the nominal 5%, and the stop-at-first-significant policy gives 0.143, almost three times as high. Two thousand simulated experiments give a rate with some noise of its own, so read the numbers as approximate.

**Chain 11: AUC versus a budget**

> **Interviewer:** You said recall at a fixed alert budget. Why not AUC?
> **You:** ROC-AUC summarizes ranking quality across all thresholds, but the business operates at one point: the review team handles N alerts a day. **Recall at that N is what they feel.** With very rare positives, PR-AUC is also more informative than ROC-AUC.
> **Interviewer:** Is AUC useless then?
> **You:** No, it is a good quick comparison of ranking quality between models. I just do not stop there.

**Chain 12: MLE versus MAP**

> **Interviewer:** You said MLE. Why not use a prior?
> **You:** MLE is simple and unbiased in large samples, but with little data it is extreme. **If I see 0 conversions in 10 users, MLE says the rate is 0, which I do not believe.** A prior pulls the estimate toward something reasonable.
> **Interviewer:** Show me.
> **You:** With a Beta(a, b) prior the posterior mode (MAP) is (k + a - 1) / (n + a + b - 2).

```python
k, n = 0, 10
a, b = 2, 2
mle = k / n
map_ = (k + a - 1) / (n + a + b - 2)
posterior_mean = (k + a) / (n + a + b)
print("MLE:", mle, "MAP:", round(map_, 4), "posterior mean:", round(posterior_mean, 4))
```

<!-- output -->
```text
MLE: 0.0 MAP: 0.0833 posterior mean: 0.1429
```

With the weak Beta(2, 2) prior the MAP is 1/12, about 0.083, and the posterior mean is 2/14, about 0.143. The data are the same; the prior is what keeps the estimate away from zero. Say which prior and why, because the choice is an assumption.

**Chain 13: monitoring drift**

> **Interviewer:** You said monitor drift. Which metric, and what if labels arrive late?
> **You:** For a numeric or bucketed feature I can compare the live distribution to the training one with the population stability index, or a KS test. **If labels are delayed, I watch inputs and predictions as leading indicators and compute quality once labels land.**
> **Interviewer:** What threshold on the index?
> **You:** Rules of thumb like 0.1 and 0.25 are common conventions, not laws. I would calibrate against how much quality actually moved in the past.

```python
def psi(expected_counts, actual_counts, eps=1e-6):
    e = np.asarray(expected_counts, dtype=float)
    a = np.asarray(actual_counts, dtype=float)
    e, a = e / e.sum() + eps, a / a.sum() + eps
    return float(((a - e) * np.log(a / e)).sum())

train_bins = [400, 300, 200, 100]
live_same = [410, 290, 205, 95]
live_shifted = [250, 250, 250, 250]
print("PSI similar:", round(psi(train_bins, live_same), 4))
print("PSI shifted:", round(psi(train_bins, live_shifted), 4))
```

<!-- output -->
```text
PSI similar: 0.001
PSI shifted: 0.2282
```

A near-zero value for a similar distribution and a clearly larger one for a shifted distribution is the behaviour you want. The absolute thresholds are a convention.

**Chain 14: accuracy of a test**

> **Interviewer:** The test is 90% accurate, so a positive means 90% likely fraud, right?
> **You:** No. **That confuses sensitivity with the probability of fraud given a flag.** The second depends on the base rate. With fraud at 0.5% and a 2% false-positive rate, only about 18% of flags are real.
> **Interviewer:** So what can we do?
> **You:** Raise precision with a better model or more features, use a second, independent signal (the odds multiply when evidence is independent), or route flags to cheap review first.

**Chain 15: cross-entropy versus squared error**

> **Interviewer:** Why cross-entropy for classification, not mean squared error?
> **You:** Cross-entropy is the negative log-likelihood of a categorical model, and with softmax its gradient with respect to the logit is simply the probability minus the label. **With a sigmoid and squared error the gradient is multiplied by p(1-p), which vanishes exactly when the model is confidently wrong.**
> **Interviewer:** Can you show that?

```python
p_wrong = np.array([0.5, 0.1, 0.01])        # model probability for the true class (y = 1)
grad_ce = p_wrong - 1                        # d CE / d logit (binary, sigmoid)
grad_mse = 2 * (p_wrong - 1) * p_wrong * (1 - p_wrong)   # d (p - y)^2 / d logit
print("p(true class):", p_wrong)
print("CE gradient:  ", np.round(grad_ce, 4))
print("MSE gradient: ", np.round(grad_mse, 4))
```

<!-- output -->
```text
p(true class): [0.5  0.1  0.01]
CE gradient:   [-0.5  -0.9  -0.99]
MSE gradient:  [-0.25   -0.162  -0.0196]
```

When the model is confident and wrong (p = 0.01), the cross-entropy gradient stays near -1 while the squared-error gradient nearly vanishes, so squared error learns slowest where it most needs to move.

## 2.2 Warnings

### Warning 1: accuracy on imbalanced intents

Wrong: report accuracy for the intent classifier.

```python
acc_always = sum(t == p for t, p in zip(y_true, pred_always_balance)) / len(y_true)
acc_real = sum(t == p for t, p in zip(y_true, pred_real)) / len(y_true)
print("always balance:", acc_always, "real model:", acc_real)
```

<!-- output -->
```text
always balance: 0.9 real model: 0.89
```

The always-"balance" model gets the higher accuracy, 0.90 against 0.89, and has never found a dispute or a fraud ticket. Why it is wrong: accuracy rewards the majority class. Fix: per-class precision and recall, macro F1, and an explicit look at the rare classes, as in the demo in Level 1.

### Warning 2: peeking at an experiment

Wrong: stop the test the first time p drops below 0.05.

The simulation in chain 10 showed the false-positive rate for "stop at the first significant of five looks" is above the nominal 5%, even though both arms had identical rates. Why it is wrong: each look is another chance for noise to cross the line. Fix: fix the sample size and the end date before the test, or use a pre-registered sequential method.

### Warning 3: "temperature 0 means deterministic and correct"

Conceptual warning. Two separate mistakes. Temperature 0 (greedy decoding) removes sampling randomness but not wrongness, so a model can repeat a wrong answer reliably. And bit-for-bit reproducibility across runs is not guaranteed in practice, since changes in batching, hardware or numerical precision can alter results rarely. How to reproduce the first: ask a model a question whose answer it consistently gets wrong; it will be consistently wrong. Fix: evaluate answers against references, never infer correctness from consistency, and test reproducibility where it matters.

### Warning 4: "the offline score is high so the bot is good"

Conceptual warning. An offline score measures performance on the examples you chose, in the way you scored them. Customers ask new questions, in other languages, after policy changes. A high retrieval recall on an old golden set can coexist with a falling resolution rate online. Why it matters: it is the exact situation of the diagnosis cases in Level 3. Fix: pair every offline metric with an online one and a segment breakdown, and refresh the golden set from recent conversations.

## Level 2 self-check

- Can you explain peeking, and quote the inflated false-positive rate from the simulation?
- Can you explain why weighted F1 and accuracy behave alike on skewed data?
- Can you say when you would fine-tune, when RAG, and when both?
- Can you give the MAP formula for a Beta prior and say what it fixes?
- Can you say why a sigmoid with squared error learns slowly when the model is confidently wrong?

---

# Level 3: Senior / Lead - three open diagnosis cases

Goal: no single right answer; show a structure. In each case you are told a symptom with almost no detail. The structure below applies to all three:

1. **Define the metric precisely** and check it was not changed (definition, logging, time window).
2. **Confirm the change is real:** size versus noise, when it began, whether it is on the whole population.
3. **Localize:** break the metric down by segment (intent, language, tier, channel, version) and decompose into mix effect versus rate effect.
4. **List hypotheses** from cheapest to most expensive to test, with what evidence would confirm each.
5. **Decide on a safe action** (roll back, route, alert) and what you would monitor next.
6. **Say what you do not know yet** and who to ask.

All data below are synthetic with fixed seeds, built to illustrate the method.

## 3.1 Case A: "The assistant's resolution rate dropped after a model upgrade"

Step 1: ask what "resolved" means. Suppose it means the customer did not contact support again about the same topic within seven days, and ask whether that definition or its logging changed with the release. Step 2: ask how many conversations are on each version and for how long. Then localize.

The log has one row per conversation with the model version, intent, language and a resolved flag.

```python
rng = np.random.default_rng(7)

def make_log(n, version, mix, rates):
    intents = list(mix)
    it = rng.choice(intents, size=n, p=[mix[i] for i in intents])
    lang = rng.choice(["EN", "ES"], size=n, p=[0.7, 0.3])
    p = np.array([rates[(i, l)] for i, l in zip(it, lang)])
    return pd.DataFrame({"model": version, "intent": it, "lang": lang, "resolved": rng.random(n) < p})

mix_v1 = {"card_block": 0.35, "card_dispute": 0.15, "fees": 0.25, "transfer_status": 0.25}
mix_v2 = {"card_block": 0.33, "card_dispute": 0.22, "fees": 0.23, "transfer_status": 0.22}
rates_v1 = {}
for intent, base in [("card_block", 0.84), ("card_dispute", 0.62), ("fees", 0.80), ("transfer_status", 0.72)]:
    for lang in ["EN", "ES"]:
        rates_v1[(intent, lang)] = base
rates_v2 = dict(rates_v1)
rates_v2[("card_dispute", "ES")] = 0.38        # the planted problem

log = pd.concat(
    [make_log(3000, "v1", mix_v1, rates_v1), make_log(3000, "v2", mix_v2, rates_v2)],
    ignore_index=True,
)
overall = log.groupby("model")["resolved"].agg(n="size", rate="mean")
print(overall.round(4))
```

<!-- output -->
```text
          n    rate
model              
v1     3000  0.7567
v2     3000  0.7427
```

Step 2, is the drop real? Compute the difference and an approximate interval.

```python
r1, r2 = overall.loc["v1", "rate"], overall.loc["v2", "rate"]
n1, n2 = overall.loc["v1", "n"], overall.loc["v2", "n"]
se = math.sqrt(r1 * (1 - r1) / n1 + r2 * (1 - r2) / n2)
diff = r2 - r1
print(f"difference v2 - v1: {diff:.4f}  approx 95% interval: ({diff - 1.96 * se:.4f}, {diff + 1.96 * se:.4f})")
```

<!-- output -->
```text
difference v2 - v1: -0.0140  approx 95% interval: (-0.0359, 0.0079)
```

The overall drop is 1.4 points and the interval includes zero, so on the aggregate alone you could not call it real. This is realistic: a large problem in a small segment is easily lost in the aggregate. The overall number alone would lead you to say "probably noise". Step 3 is to localize.

```python
by_intent = log.pivot_table(index="intent", columns="model", values="resolved", aggfunc=["size", "mean"])
by_intent.columns = [f"{a}_{b}" for a, b in by_intent.columns]
print(by_intent.round(3))

by_seg = log.pivot_table(index=["intent", "lang"], columns="model", values="resolved", aggfunc=["size", "mean"])
by_seg.columns = [f"{a}_{b}" for a, b in by_seg.columns]
by_seg["change"] = by_seg["mean_v2"] - by_seg["mean_v1"]
print(by_seg.round(3).sort_values("change"))
```

<!-- output -->
```text
                 size_v1  size_v2  mean_v1  mean_v2
intent                                             
card_block          1049      982    0.828    0.826
card_dispute         447      645    0.647    0.532
fees                 739      693    0.769    0.818
transfer_status      765      680    0.711    0.746
                      size_v1  size_v2  mean_v1  mean_v2  change
intent          lang                                            
card_dispute    ES        137      195    0.657    0.282  -0.375
card_block      EN        732      665    0.831    0.824  -0.007
card_dispute    EN        310      450    0.642    0.640  -0.002
card_block      ES        317      317    0.823    0.830   0.006
transfer_status ES        229      222    0.681    0.707   0.026
                EN        536      458    0.724    0.764   0.040
fees            EN        552      487    0.777    0.821   0.044
                ES        187      206    0.743    0.811   0.067
```

One slice stands out: Spanish-language card disputes fall from about 0.66 to 0.28, while the other slices move by at most about 7 points, and the biggest moves in the other slices are upward (fees), which with slices of a few hundred conversations is mostly noise. The `size_v1` and `size_v2` columns matter: a slice with 137 and 195 conversations has a wide interval, so check before accusing the model.

Now separate the two ways a rate can change: the share of each intent in the traffic (mix effect), and the rate within each intent (rate effect). With segment shares w and rates r, the overall change equals the sum of (w2 - w1) times r1 (mix) plus the sum of w2 times (r2 - r1) (rate). This is exact.

```python
tab = log.groupby(["model", "intent"])["resolved"].agg(n="size", rate="mean").unstack(0)
w1 = tab[("n", "v1")] / tab[("n", "v1")].sum()
w2 = tab[("n", "v2")] / tab[("n", "v2")].sum()
rr1, rr2 = tab[("rate", "v1")], tab[("rate", "v2")]

mix_effect = ((w2 - w1) * rr1).sum()
rate_effect = (w2 * (rr2 - rr1)).sum()
total = (w2 * rr2).sum() - (w1 * rr1).sum()
print(pd.DataFrame({"w_v1": w1, "w_v2": w2, "rate_v1": rr1, "rate_v2": rr2}).round(3))
print(f"mix effect: {mix_effect:.4f}  rate effect: {rate_effect:.4f}  total: {total:.4f}")
print("rate effect by intent:", (w2 * (rr2 - rr1)).round(4).to_dict())
assert abs(mix_effect + rate_effect - total) < 1e-12
```

<!-- output -->
```text
                  w_v1   w_v2  rate_v1  rate_v2
intent                                         
card_block       0.350  0.327    0.828    0.826
card_dispute     0.149  0.215    0.647    0.532
fees             0.246  0.231    0.769    0.818
transfer_status  0.255  0.227    0.711    0.746
mix effect: -0.0078  rate effect: -0.0062  total: -0.0140
rate effect by intent: {'card_block': -0.0008, 'card_dispute': -0.0247, 'fees': 0.0115, 'transfer_status': 0.0078}
```

Disputes grew from about 15% to about 21% of traffic, and they are the hardest intent, so about 0.8 points of the 1.4-point fall is mix, not model quality. The rate effect is about 0.6 points net, and by intent it is a loss of about 2.5 points from disputes partly offset by small gains elsewhere (fees and transfers, which are within noise here). Both stories are true at once, and you must say both: the model got worse on one slice, and the traffic got harder.

Step 4, hypotheses from cheapest to most expensive:

| Hypothesis | Cheap test | If true |
| --- | --- | --- |
| The resolved definition or its logging changed | read the release diff; compare the share of conversations with a missing flag | metric artifact, no model problem |
| Mix shift (more disputes after a campaign) | the decomposition above | not a model regression; plan capacity |
| Spanish dispute articles are missing or stale in the index | search the index for those topics in Spanish | fix content, not the model |
| New model handles Spanish dispute wording worse | replay a sample of those conversations through v1 and v2 side by side | prompt, language or model fix |
| The new model abstains less or hallucinates more on disputes | read 30 transcripts of that slice | tighten abstain rule or prompt |

Step 5, a safe action: route Spanish disputes to the old version or to humans while investigating, keep monitoring that slice, and set an alert on per-segment resolution. Step 6, what you do not know: the exact definition, the traffic volume of the slice, whether the upgrade changed the prompt or retrieval, not only the model.

## 3.2 Case B: "Answers are right in tests but wrong for premium users"

Step 1: ask what "wrong" means and who reports it (users, agents, a metric). Step 2: compare the test set to production. The usual cause is that the test set does not look like production. Suppose the golden set was written from standard-tier conversations.

```python
rng = np.random.default_rng(11)

golden = pd.DataFrame(
    {
        "tier": rng.choice(["standard", "premium"], size=300, p=[0.94, 0.06]),
    }
)
golden["correct"] = rng.random(300) < np.where(golden["tier"] == "standard", 0.90, 0.62)

prod = pd.DataFrame(
    {
        "tier": rng.choice(["standard", "premium"], size=4000, p=[0.82, 0.18]),
    }
)
prod["correct"] = rng.random(4000) < np.where(prod["tier"] == "standard", 0.90, 0.62)

print("tier share, golden set:", golden["tier"].value_counts(normalize=True).round(3).to_dict())
print("tier share, production:", prod["tier"].value_counts(normalize=True).round(3).to_dict())
print("accuracy, golden overall:", round(golden["correct"].mean(), 3))
print("accuracy, production overall:", round(prod["correct"].mean(), 3))
print(golden.groupby("tier")["correct"].agg(n="size", acc="mean").round(3))
print(prod.groupby("tier")["correct"].agg(n="size", acc="mean").round(3))
```

<!-- output -->
```text
tier share, golden set: {'standard': 0.957, 'premium': 0.043}
tier share, production: {'standard': 0.83, 'premium': 0.17}
accuracy, golden overall: 0.877
accuracy, production overall: 0.857
            n    acc
tier                
premium    13  0.615
standard  287  0.889
             n    acc
tier                 
premium    678  0.646
standard  3322  0.900
```

The golden set holds only 13 premium conversations (4% of it), while premium is 17% of production. Overall it looks only mildly optimistic, 0.877 against 0.857, and that small gap is the trap: the aggregate hides a gap of about 25 points between standard (0.900) and premium (0.646) in production, and the test could not show it because 13 conversations give a very wide interval for premium. Reweighting the golden accuracies by production shares gives the number you should have expected.

```python
acc_by_tier = golden.groupby("tier")["correct"].mean()
prod_share = prod["tier"].value_counts(normalize=True)
reweighted = float((acc_by_tier * prod_share).sum())
print("golden accuracy reweighted to production mix:", round(reweighted, 3))
print("premium golden n:", int((golden["tier"] == "premium").sum()))
```

<!-- output -->
```text
golden accuracy reweighted to production mix: 0.842
premium golden n: 13
```

The reweighted number, 0.842, is within about 1.5 points of the production figure of 0.857. That supports "coverage gap" over "something broke in production", with the caveat that the premium estimate rests on 13 conversations. Always state the premium sample size next to the number.

Step 3, why premium might truly be worse (not just under-tested). Check retrieval per tier:

```python
rng = np.random.default_rng(12)
kb = pd.DataFrame(
    {
        "tier": ["standard"] * 400 + ["premium"] * 400,
        "retrieval_hit": np.concatenate([rng.random(400) < 0.93, rng.random(400) < 0.58]),
    }
)
print(kb.groupby("tier")["retrieval_hit"].mean().round(3))
```

<!-- output -->
```text
tier
premium     0.588
standard    0.928
Name: retrieval_hit, dtype: float64
```

If the right passage is retrieved far less often for premium questions, the problem is upstream of the language model. A plausible reason: premium products (priority support, metal cards, higher limits) are described in documents that are missing from the index or live in a different knowledge base. This is a hypothesis to verify, not a conclusion.

Hypotheses and tests:

| Hypothesis | Cheap test | If true |
| --- | --- | --- |
| Test set under-represents premium | compare tier shares; reweight | rebuild the golden set with a stratified sample |
| Premium documents are missing from the index | search for known premium questions; check retrieval hit by tier | add content, re-index |
| Premium policies differ (limits, fees) and the model gives the standard answer | read 20 premium transcripts | add tier to the prompt and retrieval filters |
| Premium users ask more complex or multi-step questions | compare question length and intent mix by tier | different workflow, possibly human handover |
| A feature flag or a permission differs by tier | compare request metadata | engineering fix |

Say what you would deliver: a stratified evaluation set with a minimum count per tier, a per-tier dashboard, and an agreed owner for premium content. Say what you do not know: whether premium users are really worse off or only rated by different annotators.

## 3.3 Case C: "Latency doubled"

Step 1: define it. Which percentile (p50, p95, p99), measured where (client or server), since when, for which route? Step 2: decompose by stage. A request goes through retrieval, reranking, the prompt being processed by the model (prefill), generation token by token (decode) and post-processing. Total latency is the sum of the stages for each request. Percentiles of a sum are not the sum of percentiles.

```python
def simulate_requests(n, seed, top_k, tokens_out_mean, timeout_prob):
    r = np.random.default_rng(seed)
    retrieval = r.lognormal(mean=np.log(70), sigma=0.35, size=n)
    timeouts = r.random(n) < timeout_prob
    retrieval = retrieval + timeouts * 800
    rerank = r.lognormal(mean=np.log(5 * top_k), sigma=0.2, size=n)
    prompt_tokens = 300 + 120 * top_k + r.integers(0, 200, size=n)
    prefill = prompt_tokens * 0.25
    out_tokens = r.gamma(shape=4, scale=tokens_out_mean / 4, size=n)
    decode = out_tokens * 12
    post = r.lognormal(mean=np.log(10), sigma=0.2, size=n)
    return pd.DataFrame(
        {
            "retrieval": retrieval, "rerank": rerank, "prefill": prefill,
            "decode": decode, "post": post,
        }
    ).assign(total=lambda d: d.sum(axis=1))

before = simulate_requests(5000, 1, top_k=5, tokens_out_mean=120, timeout_prob=0.002)
after = simulate_requests(5000, 2, top_k=10, tokens_out_mean=190, timeout_prob=0.03)

summary = pd.DataFrame(
    {
        "p50_before": before.quantile(0.5), "p50_after": after.quantile(0.5),
        "p95_before": before.quantile(0.95), "p95_after": after.quantile(0.95),
    }
).round(0)
summary["p95_ratio"] = (summary["p95_after"] / summary["p95_before"]).round(2)
print(summary)
print("retrieval p99 before/after:", round(before["retrieval"].quantile(0.99)), round(after["retrieval"].quantile(0.99)))
print("share of requests with retrieval above 500 ms before/after:",
      round((before["retrieval"] > 500).mean(), 4), round((after["retrieval"] > 500).mean(), 4))
```

<!-- output -->
```text
           p50_before  p50_after  p95_before  p95_after  p95_ratio
retrieval        69.0       71.0       125.0      147.0       1.18
rerank           25.0       50.0        35.0       70.0       2.00
prefill         249.0      400.0       272.0      422.0       1.55
decode         1313.0     2089.0      2834.0     4397.0       1.55
post             10.0       10.0        14.0       14.0       1.00
total          1667.0     2646.0      3201.0     4971.0       1.55
retrieval p99 before/after: 168 879
share of requests with retrieval above 500 ms before/after: 0.0018 0.0334
```

The symptom said "doubled"; in this synthetic data the total grows by about 1.55 times at both the median (1667 to 2646 ms) and p95 (3201 to 4971 ms), and the method is the same whatever the ratio. Read the stages: which ones grew, and does the growth appear in the median (everyone is slower) or only in the tail (some requests are much slower)? Decode, prefill and rerank all grew at the median too, so this is more work per request (longer outputs, longer prompts from retrieving more passages). Retrieval is different: its median and even its p95 barely move (69 to 71 ms and 125 to 147 ms), but its p99 jumps from 168 to 879 ms, and requests slower than 500 ms rise from 0.2% to 3.3%. That is an occasional slow path (timeouts or retries) affecting too few requests to show at p95. Looking at one percentile would have missed it.

The key technique is to attribute the tail. Take the slowest 5% of requests in each period and compute the average of each stage inside that group.

```python
def tail_profile(df, q=0.95):
    cut = df["total"].quantile(q)
    tail = df[df["total"] >= cut]
    return tail.drop(columns="total").mean()

prof = pd.DataFrame({"tail_before": tail_profile(before), "tail_after": tail_profile(after)}).round(0)
prof["change_ms"] = prof["tail_after"] - prof["tail_before"]
prof["share_of_change"] = (prof["change_ms"] / prof["change_ms"].sum()).round(2)
print(prof)
print("tail mean total before/after:", round(before[before.total >= before.total.quantile(0.95)].total.mean()),
      round(after[after.total >= after.total.quantile(0.95)].total.mean()))
```

<!-- output -->
```text
           tail_before  tail_after  change_ms  share_of_change
retrieval         80.0       151.0       71.0             0.03
rerank            25.0        51.0       26.0             0.01
prefill          248.0       400.0      152.0             0.07
decode          3316.0      5162.0     1846.0             0.88
post              10.0        10.0        0.0             0.00
tail mean total before/after: 3680 5774
```

Within the slowest 5%, the decode stage accounts for about 88% of the added time (1846 of about 2100 ms), prefill for 7% and retrieval for 3%. The long outputs dominate the tail because decoding takes time proportional to the number of generated tokens. The retrieval timeouts are a real but smaller issue, visible at p99, not at p95. These are the planted causes (longer outputs, more retrieved passages, a 3% timeout path). In real life you would confirm with traces for a few slow requests before believing the attribution, and you would look at more than one percentile.

Hypotheses and tests:

| Hypothesis | Cheap test | If true |
| --- | --- | --- |
| Longer prompts (retrieving more passages) | prompt token counts before and after | cut top-k, compress context, cache |
| Longer outputs (new model is more verbose) | output token counts; check the prompt for length limits | cap output length, change the prompt |
| Retrieval timeouts and retries | tail profile; the share of requests that retried | fix the dependency, shorter timeouts with fallback |
| Less batching or more load on the model server | queue time; requests per second | scale, tune batching |
| Cold starts or a new model size | latency by instance and time since start | warm pools, right-size |
| A client-side change (the metric includes network) | compare server-side and client-side timings | not a backend problem |

Say what you would do: set a per-stage timing log on every request (it makes this exercise a lookup instead of a hunt), put alerts on p95 per stage, and decide with the Product Owner what trade is acceptable: a slightly longer answer for fewer escalations may be worth the latency, or not. State the trade-off in their language: "answers take about X seconds longer and cost Y more per conversation, and resolution rose by Z points".

## 3.4 Warnings

### Warning 5: adding up percentiles

Wrong: estimate total p95 as the sum of stage p95s.

```python
stage_p95_sum = before.drop(columns="total").quantile(0.95).sum()
total_p95 = before["total"].quantile(0.95)
print("sum of stage p95:", round(stage_p95_sum), "actual total p95:", round(total_p95))
```

<!-- output -->
```text
sum of stage p95: 3280 actual total p95: 3201
```

The sum of stage p95s is larger than the p95 of the total, because the slowest requests in different stages are different requests. Why it is wrong: a percentile is a property of a distribution, not additive. Fix: add the stages per request first, then take the percentile of the total, and attribute the tail with a profile of the slowest requests (as in Case C).

### Warning 6: reading an aggregate (Simpson's paradox)

Wrong: conclude a model is better because its overall rate is higher.

```python
simpson = pd.DataFrame(
    {
        "model": ["old", "old", "new", "new"],
        "segment": ["easy", "hard", "easy", "hard"],
        "n": [900, 100, 200, 800],
        "resolved": [810, 40, 190, 360],
    }
)
by_model = simpson.groupby("model")[["n", "resolved"]].sum()
by_model["rate"] = (by_model["resolved"] / by_model["n"]).round(3)
simpson["rate"] = (simpson["resolved"] / simpson["n"]).round(3)
print(simpson)
print(by_model)
```

<!-- output -->
```text
  model segment    n  resolved  rate
0   old    easy  900       810  0.90
1   old    hard  100        40  0.40
2   new    easy  200       190  0.95
3   new    hard  800       360  0.45
          n  resolved  rate
model                      
new    1000       550  0.55
old    1000       850  0.85
```

The new model has the higher rate in each segment (easy: 0.95 against 0.90, hard: 0.45 against 0.40) but a lower overall rate (0.55 against 0.85), because it was given far more hard conversations. Why it is wrong: the overall rate mixes segment rates and segment shares. Fix: compare within segments, or standardize to a common mix, and state the mix.

### Warning 7: slicing until something is "significant"

Wrong: cut the data into many segments and report the worst one as the cause.

```python
rng = np.random.default_rng(3)
rows = []
for s in range(40):
    a = rng.random(150) < 0.75   # same true rate in both arms: no real effect anywhere
    b = rng.random(150) < 0.75
    pa, pb = a.mean(), b.mean()
    pp = (a.sum() + b.sum()) / 300
    z = (pb - pa) / math.sqrt(pp * (1 - pp) * 2 / 150)
    rows.append((f"segment_{s:02d}", round(pb - pa, 3), round(z, 2)))
noise = pd.DataFrame(rows, columns=["segment", "change", "z"])
print(noise.sort_values("z").head(3))
print("segments with |z| > 1.96:", int((noise["z"].abs() > 1.96).sum()), "of", len(noise))
```

<!-- output -->
```text
       segment  change     z
18  segment_18   -0.12 -2.43
14  segment_14   -0.10 -1.98
32  segment_32   -0.08 -1.64
segments with |z| > 1.96: 2 of 40
```

Every segment has the same true rate before and after, yet with 40 slices the worst one typically looks like a real drop, and about 5% of slices (around 2 of 40) cross the 1.96 line by chance alone. Why it is wrong: with many comparisons some will look significant by luck. Fix: decide the slices in advance from hypotheses, adjust for multiple comparisons, and confirm a suspect segment on fresh data or by reading examples.

### Warning 8: blaming the model first

Conceptual warning. When a metric moves after a release, the model is only one candidate. Prompts, retrieval indexes, tool integrations, traffic mix and the metric's own definition changed too. Why it matters: a wrong first guess burns days and may lead to a pointless rollback. Fix: use the six-step structure, and check definition and logging before touching the model.

## Level 3 self-check

- Can you give the six-step structure and apply it to a symptom you have not seen?
- Can you decompose a change in an overall rate into mix and rate effects, and say what each means?
- Can you explain why the test set can look fine while one tier is badly served?
- Can you explain why total p95 is not the sum of stage p95s, and how you would find the slow stage?
- Can you name two reasons a segment drop may be noise or an artifact?

---

# Say it out loud (60-90 seconds)

"For a quick question I give the definition in one sentence, why it matters, one failure case, and where I would check it. For example: attention lets each token take a weighted mix of the other tokens, the scores are scaled by the square root of the dimension so softmax does not saturate, and if I forget it, training can still run but badly. When I am challenged, I do not defend, I state the condition under which each option wins and how I would test it. For an open problem like a drop in resolution rate, I first pin down the metric definition and confirm the change is real. Then I break it down by segment and separate a mix shift from a rate change. I list hypotheses from the cheapest test to the most expensive, take a safe action while I investigate, and say clearly what I do not know yet. For latency I look at the tail, per stage, because percentiles do not add. I finish by telling the Product Owner the trade in their terms: seconds, cost per conversation and resolution."

---

# Practice ladder

## Easy 1: softmax with temperature

For logits `[3.0, 1.0, 0.2]`, compute the probabilities at temperatures 0.5, 1 and 2, and check each sums to 1 and that entropy rises with temperature.

<details><summary>Solution</summary>

```python
import numpy as np

logits_e1 = np.array([3.0, 1.0, 0.2])

def softmax_e1(z, T):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

entropies = []
for T in [0.5, 1.0, 2.0]:
    p = softmax_e1(logits_e1, T)
    h = float(-(p * np.log(p)).sum())
    entropies.append(h)
    print(T, np.round(p, 3), round(h, 3))
    assert abs(p.sum() - 1) < 1e-12

assert entropies == sorted(entropies)
print("entropy rises with temperature")
```

<!-- output -->
```text
0.5 [0.978 0.018 0.004] 0.114
1.0 [0.836 0.113 0.051] 0.548
2.0 [0.619 0.228 0.153] 0.921
entropy rises with temperature
```

</details>

## Easy 2: PPV from natural frequencies

A screening rule flags 80% of true cases and 5% of non-cases. The base rate is 2%. In 10,000 customers, compute how many are flagged correctly, how many are flagged wrongly, and the PPV.

<details><summary>Solution</summary>

```python
n_e2 = 10_000
base, sens, fpr = 0.02, 0.80, 0.05

cases = n_e2 * base                 # 200
true_flags = cases * sens           # 160
false_flags = (n_e2 - cases) * fpr  # 490
ppv_e2 = true_flags / (true_flags + false_flags)
print(true_flags, false_flags, round(ppv_e2, 4))

assert true_flags == 160 and false_flags == 490
assert abs(ppv_e2 - 160 / 650) < 1e-12

# Bayes' theorem gives the same number
bayes = sens * base / (sens * base + fpr * (1 - base))
assert abs(bayes - ppv_e2) < 1e-12
```

<!-- output -->
```text
160.0 490.0 0.2462
```

</details>

## Medium 1: macro and micro F1 by hand

Given the labels below, compute per-class precision and recall, macro F1 and micro F1, and check micro F1 equals accuracy for single-label data.

<details><summary>Solution</summary>

```python
t_m1 = ["a"] * 8 + ["b"] * 1 + ["c"] * 1
p_m1 = ["a"] * 8 + ["a"] + ["a"]          # the two rare classes are never found

labels = sorted(set(t_m1))
f1s, tp_all, fp_all, fn_all = [], 0, 0, 0
for lab in labels:
    tp = sum(t == lab and p == lab for t, p in zip(t_m1, p_m1))
    fp = sum(t != lab and p == lab for t, p in zip(t_m1, p_m1))
    fn = sum(t == lab and p != lab for t, p in zip(t_m1, p_m1))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    f1s.append(f1)
    tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
    print(lab, tp, fp, fn, round(prec, 3), round(rec, 3), round(f1, 3))

macro = sum(f1s) / len(f1s)
micro_p = tp_all / (tp_all + fp_all)
micro_r = tp_all / (tp_all + fn_all)
micro = 2 * micro_p * micro_r / (micro_p + micro_r)
acc = sum(t == p for t, p in zip(t_m1, p_m1)) / len(t_m1)
print("macro:", round(macro, 3), "micro:", round(micro, 3), "accuracy:", acc)

assert abs(micro - acc) < 1e-12
assert macro < micro   # the two missed rare classes pull macro down
```

<!-- output -->
```text
a 8 2 0 0.8 1.0 0.889
b 0 0 1 0.0 0.0 0.0
c 0 0 1 0.0 0.0 0.0
macro: 0.296 micro: 0.8 accuracy: 0.8
```

</details>

## Medium 2: size an A/B test and check it by simulation

Baseline conversion 20%, you want to detect an absolute lift of 4 percentage points with power about 0.8 at a two-sided 5% level. Compute the sample size per arm with the normal approximation, then simulate that many users per arm and check the share of simulated tests that reach significance.

<details><summary>Solution</summary>

```python
import math
import statistics

import numpy as np

nd_m2 = statistics.NormalDist()
z_a2, z_b2 = nd_m2.inv_cdf(0.975), nd_m2.inv_cdf(0.80)
p0, delta = 0.20, 0.04
p1 = p0 + delta

# variance of each arm uses its own rate; this is the common unpooled form
n_arm = math.ceil((z_a2 + z_b2) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / delta**2)
print("n per arm:", n_arm)

rng = np.random.default_rng(5)
sims, rejected = 2000, 0
for _ in range(sims):
    a = rng.random(n_arm) < p0
    b = rng.random(n_arm) < p1
    pc, pt = a.mean(), b.mean()
    pp = (a.sum() + b.sum()) / (2 * n_arm)
    z = (pt - pc) / math.sqrt(pp * (1 - pp) * 2 / n_arm)
    rejected += abs(z) > 1.96
power = rejected / sims
print("simulated power:", round(power, 3))
assert 0.74 < power < 0.86
```

<!-- output -->
```text
n per arm: 1680
simulated power: 0.796
```

</details>

## Senior 1: localize a drop and reconcile mix versus rate

Using the `calls` table below (before and after a change), find the segment responsible for most of the drop, then split the overall change into mix and rate effects and verify they add up exactly.

<details><summary>Solution</summary>

```python
import numpy as np
import pandas as pd

segments = ["cards", "fees", "transfers"]
calls = pd.DataFrame(
    {
        "period": ["before"] * 3 + ["after"] * 3,
        "segment": segments * 2,
        "n": [500, 300, 200, 400, 300, 300],
        "resolved": [400, 240, 140, 300, 240, 210],
    }
)
calls["rate"] = calls["resolved"] / calls["n"]

pivot = calls.pivot(index="segment", columns="period", values=["n", "rate"])
w_b = pivot[("n", "before")] / pivot[("n", "before")].sum()
w_a = pivot[("n", "after")] / pivot[("n", "after")].sum()
r_b, r_a = pivot[("rate", "before")], pivot[("rate", "after")]

mix = ((w_a - w_b) * r_b).sum()
rate = (w_a * (r_a - r_b)).sum()
total = (w_a * r_a).sum() - (w_b * r_b).sum()

contrib = (w_a * (r_a - r_b)).round(4)
print(pd.DataFrame({"w_before": w_b, "w_after": w_a, "r_before": r_b, "r_after": r_a}).round(3))
print("rate contribution by segment:", contrib.to_dict())
print(f"mix {mix:.4f} + rate {rate:.4f} = {mix + rate:.4f}  total {total:.4f}")

assert abs(mix + rate - total) < 1e-12
assert contrib.idxmin() == "cards"
```

<!-- output -->
```text
           w_before  w_after  r_before  r_after
segment                                        
cards           0.5      0.4       0.8     0.75
fees            0.3      0.3       0.8     0.80
transfers       0.2      0.3       0.7     0.70
rate contribution by segment: {'cards': -0.02, 'fees': 0.0, 'transfers': 0.0}
mix -0.0100 + rate -0.0200 = -0.0300  total -0.0300
```

Cards is the only segment whose own rate fell (0.80 to 0.75), so it accounts for all of the rate effect (-0.02). The mix effect (-0.01) arises because transfers, the weakest segment at 0.70, grew from 20% to 30% of calls while cards, a strong segment, shrank.

</details>

## Senior 2: attribute a latency regression to a stage

Generate synthetic per-request stage times for two releases. Show that the sum of stage p95s is not the total p95, then profile the slowest 5% and name the stage responsible for most of the change.

<details><summary>Solution</summary>

```python
import numpy as np
import pandas as pd

def make_requests(seed, slow_decode_share):
    r = np.random.default_rng(seed)
    n = 4000
    retrieval = r.lognormal(np.log(60), 0.3, n)
    prefill = r.lognormal(np.log(150), 0.25, n)
    decode = r.lognormal(np.log(600), 0.3, n)
    slow = r.random(n) < slow_decode_share
    decode = np.where(slow, decode * 3, decode)
    return pd.DataFrame({"retrieval": retrieval, "prefill": prefill, "decode": decode}).assign(
        total=lambda d: d.sum(axis=1)
    )

old, new = make_requests(1, 0.02), make_requests(2, 0.12)

assert (old["total"] - old[["retrieval", "prefill", "decode"]].sum(axis=1)).abs().max() < 1e-9
print("old: sum of stage p95:", round(old[["retrieval", "prefill", "decode"]].quantile(0.95).sum()),
      "total p95:", round(old["total"].quantile(0.95)))

def tail_means(df, q=0.95):
    tail = df[df["total"] >= df["total"].quantile(q)]
    return tail[["retrieval", "prefill", "decode"]].mean()

delta = (tail_means(new) - tail_means(old)).round(0)
print(delta.to_dict())
assert delta.idxmax() == "decode"
assert old[["retrieval", "prefill", "decode"]].quantile(0.95).sum() > old["total"].quantile(0.95)
```

<!-- output -->
```text
old: sum of stage p95: 1371 total p95: 1263
{'retrieval': -3.0, 'prefill': -5.0, 'decode': 913.0}
```

</details>

## Explain it to an interviewer

"Latency doubled after the release. Walk me through your first ten minutes." Write your answer as five numbered steps a Product Owner could follow.

<details><summary>Solution</summary>

```python
steps = [
    "Pin down what 'doubled' means: which percentile, measured where, and since which release or time.",
    "Check whether it affects everyone or only the slowest requests, by comparing the median and the 95th percentile.",
    "Look at per-request timings by stage (search, preparing the question, writing the answer) and find the stage that grew in the slow requests.",
    "Check the cheapest explanations first: longer answers, more documents sent to the model, a timeout or retry, or more traffic.",
    "Tell you what is known, what is guessed, and propose a safe step such as limiting answer length while we confirm the cause.",
]
for i, s in enumerate(steps, 1):
    print(i, s)
assert len(steps) == 5
```

<!-- output -->
```text
1 Pin down what 'doubled' means: which percentile, measured where, and since which release or time.
2 Check whether it affects everyone or only the slowest requests, by comparing the median and the 95th percentile.
3 Look at per-request timings by stage (search, preparing the question, writing the answer) and find the stage that grew in the slow requests.
4 Check the cheapest explanations first: longer answers, more documents sent to the model, a timeout or retry, or more traffic.
5 Tell you what is known, what is guessed, and propose a safe step such as limiting answer length while we confirm the cause.
```

The answer names the metric, the scope, the stage, the cheap hypotheses and a safe action, in plain words.

</details>

---

# Cheat sheet

**Answer shape (20 s):** definition, why it matters, one failure case, how I would check.

**NLP:** subwords avoid "unknown"; TF-IDF plus linear baseline first; macro F1 for rare classes; BLEU and ROUGE measure word overlap, perplexity measures surprise.

**LLMs:** attention is a weighted mix of values with softmax(QK^T / sqrt(d)); scale to avoid saturation; encoder (understand), decoder (generate), encoder-decoder (transform); temperature reshapes the distribution, not truth; prompting first, RAG for facts, fine-tuning for behaviour; abstain on weak evidence; validate model output before tools; confirm money-moving actions.

**Deep learning:** softmax plus cross-entropy, gradient p - y; initial loss is about ln K; overfit one batch to debug; layer norm and residuals for transformers; weight decay is not the same as L2 with Adam (use decoupled).

**Stats and probability:** p-value is not P(null); PPV depends on the base rate; MLE of a rate is k/n; MAP with Beta prior is (k + a - 1)/(n + a + b - 2); sample size grows with the inverse square of the effect; do not peek.

**Production:** skew versus drift; monitor inputs, predictions and quality by segment; canary and rollback; log per-stage timings.

**Diagnosis structure:** metric definition, real or noise, localize by segment (mix versus rate), hypotheses cheapest first, safe action, what I do not know.

**Latency:** percentiles do not add; profile the slowest requests by stage; check prompt length, output length, retries, load.

**Warnings:** accuracy on skewed data; peeking; temperature 0 is not truth; offline score is not online quality; adding percentiles; Simpson's paradox; slicing until significant; blaming the model first.
