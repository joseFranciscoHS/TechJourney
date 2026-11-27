# Lesson: evaluating a bank support assistant, offline and online

This lesson is self-contained. You do not need any other file to follow it. Every number shown was produced by running the code in this lesson with Python 3, NumPy and pandas 3.0 (no SciPy, no scikit-learn). All data is invented or simulated with fixed seeds.

**Who it is for:** you, preparing for a data-science interview for a team that builds assistants and chatbots on LLMs. A typical question is: "You launched a support assistant. How do you know it is good? How would you decide whether to let it answer, or to hand over to a human?" The lesson starts with the difference between testing on a fixed set and watching live traffic, and ends with risk-coverage curves, experiment design with guardrails, Goodhart's law and the cost of labeling.

**Example world: the support assistant.** A bank (fictional) has a help center with a few hundred articles. Customers ask questions in an app chat: "How do I order a replacement card?", "Why was I charged a fee?". The assistant works in three steps. (1) **Retrieve**: find the help articles most relevant to the question. (2) **Generate**: an LLM writes an answer using only those articles, with citations. (3) **Decide**: if it is not confident enough, it **abstains** and **escalates** the chat to a human agent. We will evaluate this system at every step.

```text
customer question
      |
      v
 [ retrieve top-k articles ]  --- measured by recall@k, MRR, nDCG
      |
      v
 [ LLM writes answer with citations ] --- measured by correctness, groundedness
      |
      v
 [ confident enough? ] --yes--> answer shown  --- measured online: resolution, CSAT
      |
      no
      v
 [ hand over to human agent ]   --- measured online: escalation rate, handle time
```

## Why this gets asked

Anyone can say "I would measure accuracy". Interviewers want to see whether you understand why a chatbot is hard to evaluate: answers are free text, correctness has costs that depend on the mistake, the test set differs from real traffic, and any single number can be gamed. They check:

1. You separate **offline** evaluation (fixed set, fast, repeatable) from **online** evaluation (live traffic, slow, what really matters).
2. You measure the **parts** (retrieval, answer, decision to abstain) so that you can debug a failure.
3. You know the pitfalls: judge bias, groundedness versus correctness, deflection that is really abandonment, small labeled sets.
4. You can say what to do when offline and online disagree.
5. You reason with costs: a confident wrong answer about a fee is worse than an escalation.

A strong answer sounds like: "I would evaluate retrieval separately with recall@k on a golden set, check that answers are supported by the retrieved articles, use an LLM judge only after calibrating it against human labels, and then run an A/B test on live traffic where the primary metric is resolution without re-contact and the guardrails are complaints and escalation load. The assistant should abstain whenever the expected cost of a wrong answer is higher than the cost of a human handling it."

## Glossary (read once, refer back)

- **Offline evaluation:** testing on a fixed, saved set of questions with known good answers. Cheap, repeatable, available before launch.
- **Online evaluation:** measuring with real customers on live traffic, usually through an experiment. Slower, noisier, closest to real value.
- **Golden set:** a curated set of questions with reference answers or reference sources, written or approved by experts.
- **Retrieval:** finding relevant documents for a question. A document is **relevant** if it contains what is needed to answer.
- **Recall@k:** of the relevant documents, the share that appears in the top \(k\) results.
- **Hit rate@k:** the share of questions where at least one relevant document is in the top \(k\).
- **MRR (mean reciprocal rank):** average over questions of 1 divided by the rank of the first relevant result.
- **nDCG (normalized discounted cumulative gain):** a ranking score that rewards relevant results near the top and allows several relevance grades.
- **Correctness:** the answer's content agrees with the reference facts.
- **Groundedness (faithfulness):** every claim in the answer is supported by the retrieved sources. An answer can be grounded but wrong (the source is outdated), or correct but ungrounded (true, but not from the sources).
- **Hallucination:** a claim not supported by the sources or by reality.
- **LLM judge:** a language model asked to grade answers, used to scale evaluation beyond human labeling.
- **Inter-rater agreement / Cohen's kappa:** how often two raters agree, corrected for the agreement expected by chance.
- **Resolution:** the customer's problem was solved. Operationally: no re-contact about the same topic within a window (here 7 days).
- **Containment:** share of conversations that the assistant handled without handing over to a human.
- **Escalation rate:** share of conversations handed over to a human.
- **Deflection:** a conversation that never reaches a human. Good if the problem was solved, bad if the customer just gave up.
- **Abandonment:** the customer leaves without an answer or a resolution.
- **CSAT (customer satisfaction):** a rating (here 1 to 5) that customers can give at the end. Only a minority respond.
- **Handle time:** minutes a human agent spends on a contact.
- **Abstain:** the assistant chooses not to answer and escalates instead.
- **Coverage / risk:** coverage is the share of questions the assistant answers; risk is the error rate on the answered ones.
- **Guardrail metric:** a metric that must not get worse while the primary one improves.
- **Goodhart's law:** when a measure becomes a target, it stops being a good measure.
- **Censoring:** the follow-up window for the latest events is not finished yet, so their outcome is unknown.

## Data used

We create small tables inline: a retrieval worked example (five questions), a golden set (a few questions with reference facts), a calibration set of human versus judge labels, a contacts table for online metrics (first ten rows by hand, then a larger simulation), and synthetic scored answers for abstention. Real data is bigger and messier, but the logic is the same.

---

# Level 1: Foundations

Goal: understand offline versus online evaluation and see why one number is not enough.

## 1.1 Offline versus online

**Offline evaluation** answers: "does the system behave well on a fixed set of questions I chose?" Its strengths: repeatable (the same set tomorrow), fast (minutes), safe (no customer sees a bad answer), and you can compare two versions on exactly the same questions. Its weaknesses: the set may not look like real traffic, the reference answers can become outdated, and a good score does not mean customers were helped.

**Online evaluation** answers: "do real customers get helped?" Its strengths: it measures the actual outcome (did they come back, did they rate us well, did they need a human). Weaknesses: slow (you have to wait for the follow-up window), noisy, and risky (a bad version hurts real customers), so you only go online after passing offline checks and typically start with a small share of traffic.

They complement each other: offline to **filter** candidates and debug, online to **decide**.

## 1.2 Why one number is not enough

Two assistants can have the same headline accuracy and be very different products. System X answers every question and is right 85% of the time. System Y answers 70% of questions and escalates the rest, and when it answers it is right 97% of the time. A single "accuracy" does not show that. Let us count outcomes on 1,000 questions, and add a cost: a wrong answer costs 50 (a mistake about fees or limits can mean a complaint or a regulatory problem), an escalation costs 5 (a human agent's time), a right answer costs 0.

```python
import math
import numpy as np
import pandas as pd
from statistics import NormalDist

N01 = NormalDist()
n_q = 1000
cost_wrong, cost_escalate = 50, 5

X_answered, X_correct = 1000, 850
Y_answered, Y_correct = 700, 679          # 679 / 700 = 97.0%

def summarize(name, answered, correct):
    wrong = answered - correct
    escalated = n_q - answered
    cost = wrong * cost_wrong + escalated * cost_escalate
    return {
        "system": name,
        "coverage": answered / n_q,
        "accuracy when answered": correct / answered,
        "overall correct share": correct / n_q,
        "wrong answers": wrong,
        "escalations": escalated,
        "total cost": cost,
    }

print(pd.DataFrame([summarize("X (always answers)", X_answered, X_correct),
                    summarize("Y (abstains)", Y_answered, Y_correct)]).round(3).T)
```

<!-- output -->
```text
                                         0             1
system                  X (always answers)  Y (abstains)
coverage                               1.0           0.7
accuracy when answered                0.85          0.97
overall correct share                 0.85         0.679
wrong answers                          150            21
escalations                              0           300
total cost                            7500          2550
```

System X gets 850 questions right, system Y gets 679 right plus 300 escalated that humans will handle. X makes 150 wrong answers, Y makes only 21. With these costs X costs \(150\times50=7{,}500\) and Y costs \(21\times50+300\times5=2{,}550\). "Which is better?" depends on the costs, which is why you need several numbers: **coverage, accuracy when answered, escalations, and a cost view**. We return to this in the risk-coverage section.

## 1.3 The metric zoo, in one table

Each metric answers one question. Keep this table in your head.

```python
zoo = pd.DataFrame(
    [
        ("recall@k", "offline", "retrieval", "Did we fetch the article(s) that contain the answer?"),
        ("MRR / nDCG", "offline", "retrieval", "Are the right articles near the top?"),
        ("correctness", "offline", "answer", "Does the answer agree with the reference facts?"),
        ("groundedness", "offline", "answer", "Is each claim supported by the retrieved sources?"),
        ("judge agreement", "offline", "evaluation tool", "Can we trust the automatic grader?"),
        ("resolution", "online", "outcome", "Was the problem solved (no re-contact)?"),
        ("containment / escalation", "online", "load", "How much work reaches humans?"),
        ("CSAT", "online", "experience", "Did customers like it (among those who rated)?"),
        ("handle time", "online", "cost", "How long do humans spend per escalated chat?"),
    ],
    columns=["metric", "where", "part of the system", "question it answers"],
)
print(zoo.to_string(index=False))
```

<!-- output -->
```text
                  metric   where part of the system                                  question it answers
                recall@k offline          retrieval Did we fetch the article(s) that contain the answer?
              MRR / nDCG offline          retrieval                 Are the right articles near the top?
             correctness offline             answer      Does the answer agree with the reference facts?
            groundedness offline             answer    Is each claim supported by the retrieved sources?
         judge agreement offline    evaluation tool                   Can we trust the automatic grader?
              resolution  online            outcome              Was the problem solved (no re-contact)?
containment / escalation  online               load                        How much work reaches humans?
                    CSAT  online         experience       Did customers like it (among those who rated)?
             handle time  online               cost         How long do humans spend per escalated chat?
```

A failure shows up in a specific row. If recall@k is poor, the generator never had the information, so no prompt can fix it. If recall@k is good but groundedness is poor, the generator ignores or invents. If offline is fine but online resolution is poor, the golden set is not representative, or customers are not asking what you tested. This is why we measure parts separately.

## 1.4 A tiny offline versus online example

Six golden questions were answered (1 = correct) and the same assistant also had six live chats with a re-contact flag (1 = the customer came back within 7 days about the same topic):

```python
tiny_offline = pd.Series([1, 1, 1, 1, 1, 0], name="golden_correct")
tiny_online = pd.Series([0, 1, 1, 0, 1, 1], name="recontacted_within_7d")
print("offline accuracy:", round(tiny_offline.mean(), 3))
print("online resolution (no re-contact):", round(1 - tiny_online.mean(), 3))
```

<!-- output -->
```text
offline accuracy: 0.833
online resolution (no re-contact): 0.333
```

Offline accuracy is 83%, online resolution is 33% in this toy sample (four of six customers came back). The two numbers measure different things and are expected to differ; the interesting question is **why** (Level 3). The sample is also tiny, so neither number is precise; Level 3 shows how many labels you need.

> Note: never present offline and online numbers as if they were the same metric. Say what each one measures.

## Level 1 self-check

- Can you give two strengths of offline evaluation and two of online?
- Can you explain why accuracy alone hides the difference between two assistants?
- Can you say which metric would show that retrieval is the problem, and which would show that generation is?
- Can you list the cost items that go into "which assistant is better"?

---

# Level 2: Working practitioner

Goal: measure retrieval, answers and groundedness offline, calibrate a judge, compute online metrics from a contacts table, and avoid three classic mistakes.

## 2.1 Retrieval metrics: recall@k, MRR, nDCG

Five golden questions. For each, we know which articles are relevant (written by an expert) and we have the ranked list the retriever returned.

```python
queries = pd.DataFrame(
    {
        "qid": ["q1", "q2", "q3", "q4", "q5"],
        "ranked": [
            ["d3", "d7", "d1", "d9", "d4"],
            ["d2", "d5", "d8", "d6", "d0"],
            ["d9", "d3", "d6", "d2", "d8"],
            ["d1", "d2", "d3", "d4", "d5"],
            ["d7", "d8", "d2", "d5", "d9"],
        ],
        "relevant": [{"d1"}, {"d2", "d6"}, {"d5"}, {"d1", "d3", "d5"}, {"d8"}],
    }
)

def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)

def hit_at_k(ranked, relevant, k):
    return float(len(set(ranked[:k]) & relevant) > 0)

def reciprocal_rank(ranked, relevant):
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0

def dcg(gains):
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))

def ndcg_at_k(ranked, rel_grades, k):
    """rel_grades: dict doc -> gain (binary: 1). Gains for unlisted docs are 0."""
    gains = [rel_grades.get(d, 0) for d in ranked[:k]]
    ideal = sorted(rel_grades.values(), reverse=True)[:k]
    return dcg(gains) / dcg(ideal) if ideal else 0.0

rows = []
for _, r in queries.iterrows():
    rows.append(
        {
            "qid": r["qid"],
            "recall@1": recall_at_k(r["ranked"], r["relevant"], 1),
            "recall@3": recall_at_k(r["ranked"], r["relevant"], 3),
            "recall@5": recall_at_k(r["ranked"], r["relevant"], 5),
            "hit@3": hit_at_k(r["ranked"], r["relevant"], 3),
            "RR": reciprocal_rank(r["ranked"], r["relevant"]),
            "nDCG@5": ndcg_at_k(r["ranked"], {d: 1 for d in r["relevant"]}, 5),
        }
    )
res = pd.DataFrame(rows).set_index("qid")
print(res.round(3))
print("\nmeans (MRR is the mean of RR):")
print(res.mean().round(3))
```

<!-- output -->
```text
     recall@1  recall@3  recall@5  hit@3     RR  nDCG@5
qid                                                    
q1      0.000     1.000       1.0    1.0  0.333   0.500
q2      0.500     0.500       1.0    1.0  1.000   0.877
q3      0.000     0.000       0.0    0.0  0.000   0.000
q4      0.333     0.667       1.0    1.0  1.000   0.885
q5      0.000     1.000       1.0    1.0  0.500   0.631

means (MRR is the mean of RR):
recall@1    0.167
recall@3    0.633
recall@5    0.800
hit@3       0.800
RR          0.567
nDCG@5      0.579
dtype: float64
```

Check three rows by hand.

- **q1**: the only relevant article d1 is at rank 3. Recall@1 is 0, recall@3 is 1, reciprocal rank is 1/3. nDCG@5: gains are 0, 0, 1, 0, 0, so DCG = \(1/\log_2 4=0.5\); the ideal DCG is \(1/\log_2 2=1\); nDCG = 0.5.
- **q4**: three relevant articles at ranks 1, 3 and 5. Recall@3 = 2/3, recall@5 = 1. DCG = \(1+\frac{1}{\log_2 4}+\frac{1}{\log_2 6}=1+0.5+0.387=1.887\). The ideal puts them at ranks 1, 2, 3: \(1+0.631+0.5=2.131\). nDCG = 0.885.
- **q3**: no relevant article in the top 5, so every metric is 0. The retriever failed completely, and that question will be unanswerable from retrieved text.

**What each metric is for.** Recall@k is the one to watch for retrieval feeding an LLM: if the needed article is not in the top-k passed to the model, the model cannot use it. Hit rate says "did we get at least one". MRR says "how soon is the first useful article" (good for a human reading a list, less for an LLM that reads all \(k\)). nDCG handles several relevant items and graded relevance, with a discount by position. A graded example: an article that fully answers the question has grade 3, a partial one grade 2, a related one grade 1.

```python
ranked = ["dA", "dB", "dC", "dD"]
grades = {"dA": 1, "dB": 3, "dC": 0, "dD": 2}      # dB is the best article but ranked second
gain_lin = [grades[d] for d in ranked]
gain_exp = [2 ** grades[d] - 1 for d in ranked]       # exponential gains: best articles count much more
ideal_lin = sorted(grades.values(), reverse=True)
ideal_exp = sorted((2 ** g - 1 for g in grades.values()), reverse=True)
print("DCG linear:", round(dcg(gain_lin), 3), " ideal:", round(dcg(ideal_lin), 3), " nDCG:", round(dcg(gain_lin) / dcg(ideal_lin), 3))
print("DCG 2^g-1 :", round(dcg(gain_exp), 3), " ideal:", round(dcg(ideal_exp), 3), " nDCG:", round(dcg(gain_exp) / dcg(ideal_exp), 3))
```

<!-- output -->
```text
DCG linear: 3.754  ideal: 4.762  nDCG: 0.788
DCG 2^g-1 : 6.709  ideal: 9.393  nDCG: 0.714
```

Two common gain conventions exist (linear and \(2^g-1\)); say which one you use, because the numbers differ.

## 2.2 Answer correctness against a golden set

For each golden question we store a **reference** that lists the facts a correct answer must contain (and sometimes facts it must not contain). Free-text answers are never identical, so exact string match fails on correct paraphrases. A slightly better automatic check looks for the required facts; a human (or a calibrated judge) handles the rest.

The facts below are invented for a fictional bank. Do not read them as any real bank's policy.

```python
golden = pd.DataFrame(
    {
        "qid": ["g1", "g2", "g3", "g4", "g5", "g6"],
        "reference": [
            "A replacement card is free once per calendar year, later ones cost 6 EUR.",
            "ATM withdrawals abroad are free up to 400 EUR a month, then 2 percent.",
            "You can freeze a card instantly in the app under Card settings.",
            "Bank transfers inside the EU arrive within one business day.",
            "The daily card payment limit is 5000 EUR and can be changed in the app.",
            "Closing an account requires a zero balance.",
        ],
        "must_contain": [["free", "6 eur"], ["400", "2 percent"], ["freeze", "app"], ["one business day"], ["5000"], ["zero balance"]],
        "model_answer": [
            "Your first replacement card each year is free. Further ones cost 6 EUR.",
            "Abroad you can withdraw 400 EUR monthly at no charge; beyond that it is 3 percent.",
            "Open the app, go to Card settings and tap Freeze. It takes effect instantly.",
            "EU transfers usually reach the recipient in one business day.",
            "The daily card payment limit is 5000 EUR; you can change it in the app.",
            "To close your account the balance needs to be empty.",
        ],
        "human_correct": [1, 0, 1, 1, 1, 1],     # g2 has the wrong percentage; g6 is correct paraphrase
    }
)

def contains_all(answer, facts):
    a = answer.lower()
    return all(f in a for f in facts)

golden["exact_match"] = (golden["model_answer"].str.strip() == golden["reference"].str.strip()).astype(int)
golden["fact_match"] = [int(contains_all(a, f)) for a, f in zip(golden["model_answer"], golden["must_contain"])]
print(golden[["qid", "exact_match", "fact_match", "human_correct"]])
print("exact-match accuracy:", golden["exact_match"].mean().round(3))
print("fact-match accuracy :", golden["fact_match"].mean().round(3))
print("human accuracy      :", golden["human_correct"].mean().round(3))
```

<!-- output -->
```text
  qid  exact_match  fact_match  human_correct
0  g1            0           1              1
1  g2            0           0              0
2  g3            0           1              1
3  g4            0           1              1
4  g5            0           1              1
5  g6            0           0              1
exact-match accuracy: 0.0
fact-match accuracy : 0.667
human accuracy      : 0.833
```

Exact match scores zero, because no answer is word-for-word the reference. The fact check recovers most of the picture. Where does fact-match disagree with the human? Look at each question: g1 contains "free" and "6 eur" (the fact check is case-insensitive), so it passes. g2 says 3 percent; the fact check looks for "400" (present) and "2 percent" (absent), so it correctly fails. g6 is a correct paraphrase ("balance needs to be empty") and the fact check, looking for the exact phrase "zero balance", wrongly fails it. So every automatic check has errors in **both** directions, and that is why you validate them against humans on a sample (2.4).

## 2.3 Groundedness: is every claim supported by the sources?

Correctness asks "is it true?". Groundedness asks "does it follow from what we retrieved?". An answer that happens to be right but is not in the sources is risky: you cannot audit it, and next time the model's memory may be wrong. The method: split the answer into **claims** (atomic statements), then check each claim against the retrieved passages. In production this check is done by an entailment model or an LLM verifier; here we use a crude word-overlap rule so that the logic is visible and runs offline.

```python
STOP = {"a", "an", "the", "is", "are", "to", "in", "of", "for", "and", "or", "it", "you", "your", "can", "be", "at", "on", "up", "per"}

def content_tokens(text):
    toks = [t.strip(".,;:()").lower() for t in text.split()]
    toks = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]     # crude plural handling
    return {t for t in toks if t and t not in STOP}

def claim_supported(claim, passages, min_overlap=0.7):
    ctoks = content_tokens(claim)
    numbers = {t for t in ctoks if any(ch.isdigit() for ch in t)}
    best = 0.0
    for p in passages:
        ptoks = content_tokens(p)
        if numbers and not numbers <= ptoks:      # every number in the claim must appear in the passage
            continue
        best = max(best, len(ctoks & ptoks) / len(ctoks))
    return best >= min_overlap, round(best, 2)

passages = [
    "Replacement cards: the first replacement card each calendar year is free. Each further replacement costs 6 EUR.",
    "Card delivery takes 3 to 5 business days within the EU.",
]
claims = [
    "The first replacement card each year is free.",
    "Further replacements cost 6 EUR.",
    "Delivery takes 3 to 5 business days.",
    "Express delivery is available for 15 EUR.",           # not in any source: an unsupported claim
]
report = pd.DataFrame([(c, *claim_supported(c, passages)) for c in claims], columns=["claim", "supported", "best_overlap"])
print(report.to_string(index=False))
print("claim-level support rate:", report["supported"].mean())
print("answer fully grounded:", bool(report["supported"].all()))
```

<!-- output -->
```text
                                        claim  supported  best_overlap
The first replacement card each year is free.       True           1.0
             Further replacements cost 6 EUR.       True           1.0
         Delivery takes 3 to 5 business days.       True           1.0
    Express delivery is available for 15 EUR.      False           0.0
claim-level support rate: 0.75
answer fully grounded: False
```

Three of four claims are supported. The fourth (express delivery for 15 EUR) appears in no source, and the numeric check rejects it. (A first version of this rule without the plural handling flagged the second claim as unsupported, because "replacements" and "replacement" were different words. Naive overlap checks produce false alarms like that, which is one reason real systems use an entailment model or an LLM verifier and then calibrate it like any judge.) This is the typical shape of a hallucination: a fluent, plausible extra sentence with a number. Report two numbers: the **claim-level support rate** (how much of the text is backed) and the **fully-grounded answer rate** (share of answers with no unsupported claim). The second is stricter and is the one a regulated business cares about. The word-overlap rule above is deliberately naive (it would also be fooled by negations and paraphrases); the point is the structure: claims in, sources in, supported or not out.

## 2.4 An LLM judge, calibrated against human labels

Humans cannot label every answer, so we use another model as a grader (an LLM judge). A judge is a measuring instrument, and instruments need calibration. The procedure: take a sample of answers, get human labels (pass or fail), get the judge's labels, and compare. Raw agreement is misleading when most items are one class, so use **Cohen's kappa**, which corrects for agreement expected by chance:

\[
\kappa=\frac{p_o-p_e}{1-p_e},\qquad p_o=\text{observed agreement},\qquad p_e=\sum_{c}P_{\text{human}}(c)\,P_{\text{judge}}(c).
\]

Toy labels: 24 answers; humans pass 15, the judge passes 18; both pass 14, the human passes but the judge fails 1, the judge passes but the human fails 4, both fail 5.

```python
human = [1] * 14 + [1] * 1 + [0] * 4 + [0] * 5
judge = [1] * 14 + [0] * 1 + [1] * 4 + [0] * 5
cal = pd.DataFrame({"human": human, "judge": judge})
print(pd.crosstab(cal["human"], cal["judge"], rownames=["human"], colnames=["judge"]))

def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in np.unique(np.concatenate([a, b])))
    return po, pe, (po - pe) / (1 - pe)

po, pe, kappa = cohen_kappa(cal["human"], cal["judge"])
print("observed agreement:", round(po, 4), " chance agreement:", round(pe, 4), " kappa:", round(kappa, 4))
tp = ((cal.human == 1) & (cal.judge == 1)).sum()
fp = ((cal.human == 0) & (cal.judge == 1)).sum()
tn = ((cal.human == 0) & (cal.judge == 0)).sum()
print("when judge says pass, human agrees:", round(tp / (tp + fp), 3), "| of human fails, judge catches:", round(tn / (tn + fp), 3))
```

<!-- output -->
```text
judge  0   1
human       
0      5   4
1      1  14
observed agreement: 0.7917  chance agreement: 0.5625  kappa: 0.5238
when judge says pass, human agrees: 0.778 | of human fails, judge catches: 0.556
```

Agreement is 79%, but kappa is only about 0.52, a "moderate" agreement; some people want 0.6 or more before trusting a grader, but treat any threshold as a convention, not a law. More useful is **where** the judge errs: it passes 4 of the 9 answers that humans failed (catching only 56% of the bad ones). For a safety-focused evaluation, that leniency matters more than the headline agreement. Use the judge for fast comparisons and regression tests, and keep a human-labeled sample to re-check it regularly.

**Known judge biases** (what to test before trusting a judge):

- **Length bias:** longer answers get higher scores even when they are no better.
- **Position bias:** in pairwise comparisons, the first (or second) answer wins more often.
- **Self-preference:** a model tends to prefer text written by itself or by a similar model.
- **Verbosity and style:** confident, well-formatted answers get credit regardless of truth.

You measure them with controlled tests rather than guess. Here is how, on synthetic judge outputs where a bias was deliberately injected (the numbers show the **procedure**; they are not a claim about any real model). In a **length test**, take 300 pairs of answers that humans rated equal in quality, where one answer is a padded version of the other; check how often the judge picks the longer one. In a **position test**, present each pair twice with the order swapped.

```python
rng = np.random.default_rng(5)
n_pairs = 300
logit_len, logit_first = 0.55, 0.35        # injected biases (log-odds)
sigmoid = lambda x: 1 / (1 + np.exp(-x))

# Each pair is judged twice: long answer shown first, then second.
p_long_when_first = sigmoid(logit_len + logit_first)
p_long_when_second = sigmoid(logit_len - logit_first)
pick_long_1 = rng.random(n_pairs) < p_long_when_first
pick_long_2 = rng.random(n_pairs) < p_long_when_second

def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return round(c - h, 3), round(c + h, 3)

picks_long = int(pick_long_1.sum() + pick_long_2.sum())
n_runs = 2 * n_pairs
picks_first = int(pick_long_1.sum() + (~pick_long_2).sum())
print("equal-quality pairs: judge picks the LONGER answer", round(picks_long / n_runs, 3), "of runs; 95% CI", wilson(picks_long, n_runs))
print("judge picks the FIRST-shown answer", round(picks_first / n_runs, 3), "of runs; 95% CI", wilson(picks_first, n_runs))
```

<!-- output -->
```text
equal-quality pairs: judge picks the LONGER answer 0.66 of runs; 95% CI (0.621, 0.697)
judge picks the FIRST-shown answer 0.563 of runs; 95% CI (0.523, 0.602)
```

If the judge were unbiased, both rates would be near 50% on pairs that humans consider equal. Here the intervals exclude 50%: the judge prefers longer answers and the first slot. The fix is part of the procedure: randomize or average over both orders, give a rubric that rewards correctness and brevity, and strip or normalize length in comparisons.

A **self-preference** check compares the judge's score for answers written by its own model family versus another model, **on items humans rated as equal**:

```python
rng = np.random.default_rng(6)
own = np.clip(np.round(rng.normal(4.0, 0.8, 200)), 1, 5)       # judge scores for answers by the judge's own family
other = np.clip(np.round(rng.normal(3.5, 0.8, 200)), 1, 5)     # judge scores for another family, same human-rated quality
diff = own.mean() - other.mean()
se = math.sqrt(own.var(ddof=1) / len(own) + other.var(ddof=1) / len(other))
print("mean score own:", own.mean().round(3), " other:", other.mean().round(3), " gap:", round(diff, 3), "+/-", round(1.96 * se, 3))
```

<!-- output -->
```text
mean score own: 4.005  other: 3.435  gap: 0.57 +/- 0.164
```

In this synthetic run (with a bias injected on purpose) the judge scores its own family about 0.57 points higher, give or take 0.16. A gap whose interval excludes zero on equal-quality items is evidence of self-preference. A practical remedy is to use a judge from a different family than the system under test, and to spot-check with humans.

## 2.5 Online metrics from a contacts table

Online metrics come from event logs. Define each one precisely, because the definition **is** the metric. First a ten-row table you can check by hand. The columns: the chat contact, the customer, the topic, the time, which channel handled it, whether the bot escalated to a human, an optional CSAT rating, and for human rows the minutes of handle time. A human row that continues an escalated bot chat has a `parent_id` pointing at that chat.

```python
contacts = pd.DataFrame(
    {
        "contact_id": range(1, 11),
        "customer_id": ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c6"],
        "topic": ["cards", "cards", "payments", "payments", "cards", "fees", "fees", "fees", "cards", "payments"],
        "ts": pd.to_datetime(
            ["2026-03-02 09:00", "2026-03-05 10:00", "2026-03-03 11:00", "2026-03-03 11:05", "2026-03-04 14:00",
             "2026-03-06 15:00", "2026-03-10 08:00", "2026-03-20 08:00", "2026-03-28 12:00", "2026-03-12 16:00"]
        ),
        "channel": ["bot", "bot", "bot", "human", "bot", "bot", "bot", "bot", "bot", "bot"],
        "escalated": [False, False, True, False, False, False, False, False, False, False],
        "parent_id": [np.nan, np.nan, np.nan, 3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "csat": [5, np.nan, np.nan, 4, 2, np.nan, np.nan, np.nan, np.nan, 5],
        "handle_min": [np.nan, np.nan, np.nan, 12.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    }
)
OBS_END = pd.Timestamp("2026-03-31")
WINDOW = pd.Timedelta(days=7)

def add_resolution(df, obs_end=OBS_END, window=WINDOW):
    df = df.sort_values(["customer_id", "topic", "ts"]).copy()
    starts = df[df["parent_id"].isna()].copy()                     # real new contacts, not hand-off continuations
    starts["next_ts"] = starts.groupby(["customer_id", "topic"])["ts"].shift(-1)
    starts["recontact"] = (starts["next_ts"] - starts["ts"]) <= window
    starts["evaluable"] = starts["ts"] + window <= obs_end          # follow-up window is complete
    out = df.merge(starts[["contact_id", "recontact", "evaluable"]], on="contact_id", how="left")
    out["recontact"] = out["recontact"].fillna(False).astype(bool)      # the merge makes this column object dtype with NaN: fix it
    out["evaluable"] = out["evaluable"].fillna(False).astype(bool)
    return out

c = add_resolution(contacts)
bot = c[c["channel"] == "bot"].copy()
bot["resolved"] = (~bot["escalated"]) & (~bot["recontact"]) & bot["evaluable"]
print(bot[["contact_id", "customer_id", "topic", "escalated", "recontact", "evaluable", "resolved"]].to_string(index=False))

eval_bot = bot[bot["evaluable"]]
print("\nbot chats:", len(bot), " evaluable:", len(eval_bot))
print("resolution rate (evaluable):", eval_bot["resolved"].mean())
print("containment (all bot chats) :", round((~bot["escalated"]).mean(), 4))
print("escalation rate             :", round(bot["escalated"].mean(), 4))
print("CSAT mean (bot rows)        :", bot["csat"].mean(), " response rate:", round(bot["csat"].notna().mean(), 3))
print("avg human handle time (min) :", c.loc[c["channel"] == "human", "handle_min"].mean())
```

<!-- output -->
```text
 contact_id customer_id    topic  escalated  recontact  evaluable  resolved
          1          c1    cards      False       True       True     False
          2          c1    cards      False      False       True      True
          3          c2 payments       True      False       True     False
          5          c3    cards      False      False       True      True
          6          c3     fees      False      False       True      True
          7          c4     fees      False      False       True      True
          8          c4     fees      False      False       True      True
          9          c5    cards      False      False      False     False
         10          c6 payments      False      False       True      True

bot chats: 9  evaluable: 8
resolution rate (evaluable): 0.75
containment (all bot chats) : 0.8889
escalation rate             : 0.1111
CSAT mean (bot rows)        : 4.0  response rate: 0.333
avg human handle time (min) : 12.0
```

Check by hand. Contact 1 (customer c1, cards, 2 March) is followed by contact 2 (same customer, same topic, 3 days later), so it is a **re-contact**: not resolved. Contact 2 has nothing after it: resolved. Contact 3 escalated to a human (the human row 4 has `parent_id` 3 and is not counted as a re-contact): not resolved by the bot. Contact 5 (cards) is followed by contact 6, but that is a different topic (fees), so no re-contact: resolved. Contact 7 (fees, 10 March) is followed by contact 8 ten days later, outside the 7-day window: resolved. Contact 9 happened on 28 March, so the 7-day window has not finished by the end of the data (31 March): **censored**, excluded from the denominator, not counted as resolved. That leaves 8 evaluable chats and 6 resolved, 75%.

The other metrics use all 9 bot chats: containment is 8/9 (about 89%), escalation rate 1/9; CSAT is 4.0 from 3 ratings (a 33% response rate; with that many missing ratings one should not over-read it). The only human handle time in this table is the 12-minute row.

> Note: write the definition next to the number: "resolution = bot chat, not escalated, no new contact about the same topic from the same customer within 7 days, evaluated only when the 7 days have elapsed."

## 2.6 Deflection versus abandonment

**Containment** (the share not escalated) is easy to compute and easy to inflate. A customer who gives up is "contained" just as a satisfied customer is. To separate them we need a larger table where we also know the hidden truth, which in real life we can only estimate by surveys and follow-ups. Simulate 6,000 bot chats: 60% truly resolved, 22% abandoned (the customer gave up), 18% escalated.

```python
rng = np.random.default_rng(7)
n_chats = 6000
outcome = rng.choice(["resolved", "abandoned", "escalated"], size=n_chats, p=[0.60, 0.22, 0.18])
p_recontact = pd.Series(outcome).map({"resolved": 0.07, "abandoned": 0.50, "escalated": 0.15}).to_numpy()
recontact = rng.random(n_chats) < p_recontact
p_csat = pd.Series(outcome).map({"resolved": 0.18, "abandoned": 0.04, "escalated": 0.12}).to_numpy()
responds = rng.random(n_chats) < p_csat
base_score = pd.Series(outcome).map({"resolved": 4.4, "abandoned": 1.8, "escalated": 3.2}).to_numpy()
csat = np.where(responds, np.clip(np.round(rng.normal(base_score, 0.9)), 1, 5), np.nan)
sim = pd.DataFrame({"outcome": outcome, "recontact": recontact, "csat": csat})
sim["contained"] = sim["outcome"] != "escalated"
sim["resolved_proxy"] = sim["contained"] & ~sim["recontact"]

print("containment          :", round(sim["contained"].mean(), 3))
print("resolution (proxy)   :", round(sim["resolved_proxy"].mean(), 3))
print("truly resolved       :", round((sim["outcome"] == "resolved").mean(), 3))
print("abandoned            :", round((sim["outcome"] == "abandoned").mean(), 3))
print("CSAT response rate   :", round(sim["csat"].notna().mean(), 3), " mean CSAT:", round(sim["csat"].mean(), 2))
print(sim.groupby("outcome").agg(chats=("outcome", "size"), recontact=("recontact", "mean"), csat_mean=("csat", "mean"), csat_n=("csat", "count")).round(3))
```

<!-- output -->
```text
containment          : 0.817
resolution (proxy)   : 0.674
truly resolved       : 0.601
abandoned            : 0.216
CSAT response rate   : 0.135  mean CSAT: 3.95
           chats  recontact  csat_mean  csat_n
outcome                                       
abandoned   1298      0.475      1.767      60
escalated   1096      0.173      3.270     115
resolved    3606      0.067      4.278     637
```

Containment looks like 82%, but only about 60% of customers were truly helped. Abandoned customers are counted as "contained", and half of them come back, which the resolution proxy catches, but the other half do not come back at all (they may have called the bank, left, or complained elsewhere), so the proxy still counts them as resolved and overstates reality (about 67% against the true 60%). Two further observations from the table: abandoned customers rarely rate (under 5% response), so CSAT mostly reflects the happy ones; and the people who rate are not representative. Fixes: treat containment as a **load** metric, not a quality metric; add an explicit "did this solve your problem?" signal; track downstream signals such as calls to the phone line within a window and complaints; and always read containment next to resolution and abandonment.

## 2.7 Warnings

### Warning 1: rewarding confident wrong answers

If the scoring function counts a wrong answer the same as a non-answer, guessing is free, and a system that guesses always scores at least as well as one that abstains. Take 1,000 questions: 800 easy ones, where the assistant is right 90% of the time, and 200 hard ones, where it would be right only 40% of the time. The choice is whether to answer the hard ones or abstain on them.

```python
n_easy, n_hard = 800, 200
right_easy, right_hard = n_easy * 0.90, n_hard * 0.40       # 720 and 80 correct answers

def total_score(points_right, points_wrong, points_abstain, answer_hard):
    total = right_easy * points_right + (n_easy - right_easy) * points_wrong
    if answer_hard:
        total += right_hard * points_right + (n_hard - right_hard) * points_wrong
    else:
        total += n_hard * points_abstain
    return total

for name, pr, pw, pa in [("accuracy only (wrong = abstain = 0)", 1, 0, 0), ("a wrong answer costs 5 points", 1, -5, 0)]:
    print(f"{name:38s} answer hard ones: {total_score(pr, pw, pa, True):7.1f}   abstain on them: {total_score(pr, pw, pa, False):7.1f}")
```

<!-- output -->
```text
accuracy only (wrong = abstain = 0)    answer hard ones:   800.0   abstain on them:   720.0
a wrong answer costs 5 points          answer hard ones:  -200.0   abstain on them:   320.0
```

Under "accuracy only", answering the hard questions scores 800 against 720 for abstaining, so a metric that treats a wrong answer as a non-answer rewards guessing on questions where the assistant is wrong 60% of the time. Once a wrong answer carries a penalty (five points here), abstaining wins by a wide margin (320 against -200). The fix: score **answered right, answered wrong and abstained** separately, and put a cost on a wrong answer that reflects the business.

### Warning 2: trusting a judge without calibration

Using the 24-item calibration set above, a judge that "passes" 18 of 24 answers when humans pass 15 reports a pass rate of 75% against a true 62.5%. A model change that raises the judge score by 3 points may be a change in the judge's leniency, not in quality.

```python
print("judge pass rate:", cal["judge"].mean(), " human pass rate:", cal["human"].mean())
# Correct the judge's pass rate using its measured error rates (a simple misclassification adjustment).
sens = ((cal.human == 1) & (cal.judge == 1)).sum() / (cal.human == 1).sum()
spec = ((cal.human == 0) & (cal.judge == 0)).sum() / (cal.human == 0).sum()
adj = (cal["judge"].mean() + spec - 1) / (sens + spec - 1)
print("judge sensitivity:", round(sens, 3), " specificity:", round(spec, 3), " adjusted pass rate:", round(adj, 3))
```

<!-- output -->
```text
judge pass rate: 0.75  human pass rate: 0.625
judge sensitivity: 0.933  specificity: 0.556  adjusted pass rate: 0.625
```

The judge overstates the pass rate by 12.5 points (75% vs 62.5%). The adjusted pass rate uses the judge's measured sensitivity and specificity to correct the bias and lands at the human rate. This only works if the judge's error rates are stable, which is another reason to recalibrate whenever the judge prompt, the judge model or the answers change. The other fix is to bias-test (2.4) and to keep human labels for decisions.

### Warning 3: reading deflection as success

A vendor dashboard says "78% of chats deflected from agents". From 2.6, deflection includes abandonment. The reproduction is the simulation above: containment 82%, truly resolved 60%. The right dashboard shows resolution next to abandonment and escalation, and states the definition of each. Fix: define resolution as an outcome (no re-contact, positive confirmation) and report the unresolved remainder explicitly.

## Level 2 self-check

- Can you compute recall@3, reciprocal rank and nDCG for a query from a ranked list and the relevant set?
- Can you explain the difference between correctness and groundedness with an example of each failing alone?
- Can you compute Cohen's kappa on a 2x2 table and say what the judge's biggest error type is?
- Can you list three judge biases and one test for each?
- Can you define resolution with a window and explain censoring?
- Can you explain why containment is not quality?

---

# Level 3: Senior / Lead

Goal: debug disagreements between offline and online, evaluate abstention with a risk-coverage curve, design the experiment with guardrails, spot Goodhart effects, budget labeling, and state the abstain rule.

## 3.1 When offline and online disagree

Disagreement is information. Two directions.

**Direction A: offline looks good, online looks bad.** Typical causes, in the order to check them:

1. **The golden set does not match traffic** (topic mix, language, phrasing, difficulty). The easiest to compute: re-weight offline results by the live topic mix.
2. **Stale or leaked golden set:** the model or retriever was tuned on it; policies changed since.
3. **Outcome not captured by correctness:** the answer is right but unhelpful (too long, misses the customer's real situation), or the customer needs an action the assistant cannot do.
4. **Follow-up and logging:** resolution is measured wrongly (censoring, cross-channel contact, a bug that creates duplicate sessions).
5. **Production differences:** latency timeouts, truncated context, different retrieval index, missing personalization data.

```python
topics = pd.DataFrame(
    {
        "topic": ["card basics", "fees", "transfers", "disputes", "account closure"],
        "golden_share": [0.40, 0.25, 0.20, 0.05, 0.10],
        "traffic_share": [0.15, 0.25, 0.20, 0.35, 0.05],
        "offline_accuracy": [0.97, 0.90, 0.88, 0.55, 0.85],
    }
)
offline = (topics["golden_share"] * topics["offline_accuracy"]).sum()
expected_live = (topics["traffic_share"] * topics["offline_accuracy"]).sum()
print(topics)
print("headline offline accuracy (golden mix):", round(offline, 3))
print("same accuracies on the live topic mix  :", round(expected_live, 3))
```

<!-- output -->
```text
             topic  golden_share  traffic_share  offline_accuracy
0      card basics          0.40           0.15              0.97
1             fees          0.25           0.25              0.90
2        transfers          0.20           0.20              0.88
3         disputes          0.05           0.35              0.55
4  account closure          0.10           0.05              0.85
headline offline accuracy (golden mix): 0.902
same accuracies on the live topic mix  : 0.782
```

The headline 90% drops to about 78% when you re-weight by what customers actually ask, because disputes are 5% of the golden set but 35% of traffic and the assistant is weak there. No model change happened; the test set was just easy. The fix is to **sample the golden set from traffic** (stratified), keep rare but costly topics over-represented *and* report with traffic weights, and refresh the set regularly.

**Direction B: offline looks bad, online looks fine.** Check:

1. **The metric penalizes valid answers:** strict reference matching, outdated references, or a harsh judge. Measure it: re-grade a sample with a fact-level rubric and compare (2.2 showed an exact-match score of 0 with human accuracy 83%).
2. **The offline questions are unrepresentative the other way** (too hard, adversarial, rare).
3. **Customers are satisfied for reasons outside correctness:** fast replies, empathy, or the assistant resolves via links the grader did not credit.
4. **Online gets credit it should not** (abandonment, survivorship in CSAT), which says the online metric is the suspicious side. Read 2.6 again before celebrating.

A debugging routine that works in both directions: pick 50 disagreeing cases, read them in full, classify each by cause, and count. The distribution of causes tells you where to invest.

## 3.2 Risk-coverage: evaluating abstention

The assistant produces a **confidence score** (from the model's own probability, a verifier, or a classifier on top). Choosing a threshold decides how many questions it answers (coverage) and how often the answered ones are wrong (risk). Sweep the threshold to see the trade-off, which is the **risk-coverage curve**. Simulate 8,000 answers whose scores are calibrated: an answer with score \(s\) is correct with probability \(s\).

```python
rng = np.random.default_rng(8)
n_ans = 8000
score = rng.beta(9, 2, size=n_ans)
correct = rng.random(n_ans) < score
rc = pd.DataFrame({"score": score, "correct": correct})
print("overall accuracy if it always answers:", round(rc["correct"].mean(), 3))

rows = []
for t in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    ans = rc[rc["score"] >= t]
    rows.append(
        {
            "threshold": t,
            "coverage": len(ans) / n_ans,
            "risk (error rate on answered)": 1 - ans["correct"].mean(),
            "wrong answers": int((~ans["correct"]).sum()),
            "escalated": n_ans - len(ans),
        }
    )
rc_table = pd.DataFrame(rows)
print(rc_table.round(3).to_string(index=False))
```

<!-- output -->
```text
overall accuracy if it always answers: 0.81
 threshold  coverage  risk (error rate on answered)  wrong answers  escalated
      0.00     1.000                          0.190           1520          0
      0.50     0.989                          0.186           1471         87
      0.60     0.954                          0.176           1347        367
      0.70     0.852                          0.153           1045       1187
      0.80     0.623                          0.120            598       3015
      0.90     0.261                          0.064            134       5912
      0.95     0.080                          0.044             28       7364
```

Read it like a menu. With no abstention the assistant answers 100% and is wrong 19% of the time. Each higher threshold buys lower risk and costs coverage (more escalations for humans). At a threshold of 0.8 it answers 62% of questions with a 12% error rate; at 0.9 it answers only 26% of the questions and the error rate on those is 6.4%; at 0.95 it answers 8% with 4.4% errors. This is the table to show a Product Owner: "if we want errors under about 6% on what we answer, humans must take about three quarters of the traffic, and here is the staffing consequence". Note how slowly risk falls: even very confident answers are not error-free, which is why high-stakes topics may need a different safeguard (a fixed template, a human check) instead of a higher threshold.

**Calibration check.** The curve is only meaningful if the confidence is calibrated: among answers with score near 0.8, about 80% should be right.

```python
rc["bin"] = pd.cut(rc["score"], bins=[0, 0.5, 0.7, 0.8, 0.9, 1.0])
print(rc.groupby("bin", observed=True).agg(n=("correct", "size"), mean_score=("score", "mean"), accuracy=("correct", "mean")).round(3))
```

<!-- output -->
```text
               n  mean_score  accuracy
bin                                   
(0.0, 0.5]    87       0.455     0.437
(0.5, 0.7]  1100       0.633     0.613
(0.7, 0.8]  1828       0.756     0.755
(0.8, 0.9]  2897       0.852     0.840
(0.9, 1.0]  2088       0.938     0.936
```

Mean score and accuracy match in each bin (up to noise) because we generated them to. For a real model they often do not, and an over-confident model (accuracy below the score) makes the whole curve misleading. Check calibration on the **labeled** sample and recalibrate (for example with a simple logistic or isotonic mapping) before you pick thresholds.

**Choose the threshold with costs.** Suppose a wrong answer costs 50 and an escalation costs 5 (as in 1.2). Compute the total cost per 1,000 questions for each threshold and find the best.

```python
ts = np.round(np.arange(0.0, 1.0001, 0.02), 2)
costs = []
for t in ts:
    ans = rc[rc["score"] >= t]
    wrong = (~ans["correct"]).sum()
    esc = n_ans - len(ans)
    costs.append((wrong * cost_wrong + esc * cost_escalate) / n_ans * 1000)
best_i = int(np.argmin(costs))
print("best threshold:", ts[best_i], " cost per 1,000 questions:", round(costs[best_i], 1))
print("cost with no abstention:", round(costs[0], 1))
print("theory: answer when P(correct) > 1 - c_esc / c_wrong =", 1 - cost_escalate / cost_wrong)
```

<!-- output -->
```text
best threshold: 0.9  cost per 1,000 questions: 4532.5
cost with no abstention: 9500.0
theory: answer when P(correct) > 1 - c_esc / c_wrong = 0.9
```

The cost-minimizing threshold lands close to \(1-5/50=0.9\). The derivation is one line: answering has expected cost \((1-q)\,c_{\text{wrong}}\) where \(q\) is the probability of being right; escalating costs \(c_{\text{esc}}\); answer when the first is smaller, which means \(q>1-c_{\text{esc}}/c_{\text{wrong}}\). That is the abstain rule in section 3.7.

## 3.3 A/B design with guardrail metrics

Offline results get a candidate to the starting line; the decision to roll out comes from a randomized test on live traffic. Design choices specific to assistants:

- **Unit:** the customer, not the chat. Resolution is defined through re-contact across chats, so chats of the same customer must be in the same arm (otherwise the customer sees both versions and the re-contact is contaminated). Analyze one row per customer.
- **Primary metric:** 7-day resolution rate among customers who started a bot chat. The 7-day window means analysis has to wait a week after the last exposure.
- **Guardrails:** complaints within 14 days, CSAT among responders, escalation rate and human workload, p95 latency, and a quality-of-answer audit rate (the share of sampled answers that are wrong or unsupported). Guardrails are tested with non-inferiority margins, not "no significant difference".
- **Sample size:** from the baseline resolution rate and the lift worth detecting.

```python
def n_per_arm(p1, p2, alpha=0.05, power=0.8):
    za, zb = N01.inv_cdf(1 - alpha / 2), N01.inv_cdf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return num / (p2 - p1) ** 2

print("customers per arm to detect resolution 62% -> 64%:", math.ceil(n_per_arm(0.62, 0.64)))
print("customers per arm to detect 62% -> 65%          :", math.ceil(n_per_arm(0.62, 0.65)))

# Simulated outcome of a test of a new prompt, 8,000 customers per arm.
rng = np.random.default_rng(9)
n_arm = 8000
res_a = rng.random(n_arm) < 0.62
res_b = rng.random(n_arm) < 0.645
complaint_a = rng.random(n_arm) < 0.020
complaint_b = rng.random(n_arm) < 0.022

def two_prop(ka, na, kb, nb):
    pa, pb = ka / na, kb / nb
    pool = (ka + kb) / (na + nb)
    z = (pb - pa) / math.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    se_u = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return pa, pb, z, 2 * (1 - N01.cdf(abs(z))), se_u

pa, pb, z, p, se_u = two_prop(res_a.sum(), n_arm, res_b.sum(), n_arm)
print(f"resolution: A={pa:.4f} B={pb:.4f} lift={100 * (pb - pa):.2f} pts, 95% CI [{100 * (pb - pa - 1.96 * se_u):.2f}, {100 * (pb - pa + 1.96 * se_u):.2f}], p={p:.4f}")

ca, cb, zc, pc, se_c = two_prop(complaint_a.sum(), n_arm, complaint_b.sum(), n_arm)
upper = (cb - ca) + N01.inv_cdf(0.95) * se_c
margin = 0.005
print(f"complaints: A={ca:.4f} B={cb:.4f} diff={100 * (cb - ca):.2f} pts, one-sided 95% upper bound={100 * upper:.2f} pts (margin {100 * margin:.1f} pts)")
print("complaint guardrail passes:", upper < margin)
```

<!-- output -->
```text
customers per arm to detect resolution 62% -> 64%: 9147
customers per arm to detect 62% -> 65%          : 4042
resolution: A=0.6222 B=0.6521 lift=2.99 pts, 95% CI [1.50, 4.48], p=0.0001
complaints: A=0.0220 B=0.0191 diff=-0.29 pts, one-sided 95% upper bound=0.08 pts (margin 0.5 pts)
complaint guardrail passes: True
```

The decision is a conjunction: the primary metric must improve (interval above zero, effect big enough to matter) **and** every guardrail must pass its margin. The simulation uses 8,000 customers per arm, enough for a 2.5 to 3 point lift but not for a 2 point one, so size the real test for the smallest lift you care about. In this run the primary metric rose by about 3 points (interval 1.5 to 4.5) and the complaint guardrail's upper bound is far below the margin. State the outcome in that format: "resolution improved by X points (interval), complaints increased by at most Y points with 95% confidence (below our margin), so we ship to 25% of traffic and keep monitoring". If the guardrail fails or is undetermined, the answer is "do not ship yet", even when the primary wins. The testing mechanics (SRM, peeking, interference, variance reduction) are covered in the A/B testing lesson (`lesson_ab_testing.md`) as optional further reading.

## 3.4 Goodhart's law on the resolution rate

Suppose the team is paid to raise the "resolution rate" defined as no re-contact within 7 days. The cheapest ways to raise it are not to help customers better; they are to make re-contact harder: hide the "talk to a human" button, make the chat window harder to reopen, close sessions faster. Simulate two policies with the same customers. Policy P0 is the current bot. Policy P1 is the "optimized" bot that hides the escalation button.

```python
def simulate_policy(name, p_res, p_aband, p_esc, n=8000, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.choice(["resolved", "abandoned", "escalated"], size=n, p=[p_res, p_aband, p_esc])
    s = pd.Series(out)
    recontact = rng.random(n) < s.map({"resolved": 0.07, "abandoned": 0.50, "escalated": 0.15}).to_numpy()
    complaint = rng.random(n) < s.map({"resolved": 0.01, "abandoned": 0.12, "escalated": 0.03}).to_numpy()
    df = pd.DataFrame({"outcome": out, "recontact": recontact, "complaint": complaint})
    contained = df["outcome"] != "escalated"
    return {
        "policy": name,
        "measured resolution (no re-contact)": (contained & ~df["recontact"]).mean(),
        "escalation rate": (df["outcome"] == "escalated").mean(),
        "truly resolved": (df["outcome"] == "resolved").mean(),
        "abandoned": (df["outcome"] == "abandoned").mean(),
        "complaints within 14d": df["complaint"].mean(),
    }

pol = pd.DataFrame([
    simulate_policy("P0 current bot", 0.60, 0.22, 0.18, seed=21),
    simulate_policy("P1 hides the human button", 0.58, 0.38, 0.04, seed=22),
]).set_index("policy").T
print(pol.round(3))
```

<!-- output -->
```text
policy                               P0 current bot  P1 hides the human button
measured resolution (no re-contact)           0.670                      0.732
escalation rate                               0.183                      0.036
truly resolved                                0.596                      0.583
abandoned                                     0.221                      0.381
complaints within 14d                         0.039                      0.055
```

The target metric improves for P1 (from 67.0% to 73.2%) while the truth gets worse: slightly fewer customers are really helped (59.6% to 58.3%), abandonment jumps from 22% to 38%, and complaints rise from 3.9% to 5.5%. Customers who cannot reach a human do not come back to the chat, and they do not magically become satisfied. That is Goodhart's law in one table. Defenses:

1. **Pair the target with metrics that fail when it is gamed:** abandonment, complaints, CSAT among those who tried to escalate, and the share of chats where the customer asked for a human.
2. **Use outcomes that are costly to fake:** repeat contact on any channel (phone included), churn, and audited samples with human labels.
3. **Audit the definition regularly:** read 50 "resolved" chats and 50 "unresolved" chats each month.
4. **Do not make the metric the only thing used for incentives** or ranking of teams.

## 3.5 Sampling and labeling budget

Human labels are the scarce resource. To estimate an accuracy \(p\) within a margin \(e\) (95% confidence), the number of labels is \(n=z^2p(1-p)/e^2\) with \(z=1.96\). It is largest when \(p=0.5\). Rare slices (topics) need their own sample, because the overall sample may contain only a handful of them.

```python
def labels_needed(p, e, z=1.96):
    return math.ceil(z**2 * p * (1 - p) / e**2)

rows = [{"expected accuracy": p, "margin +/-": e, "labels": labels_needed(p, e)} for p in (0.5, 0.8, 0.9) for e in (0.05, 0.03, 0.02)]
print(pd.DataFrame(rows).pivot(index="expected accuracy", columns="margin +/-", values="labels"))

# Comparing two prompts on the SAME questions (paired). What matters is how often they disagree.
def labels_paired(delta, disagree, alpha=0.05, power=0.8):
    za, zb = N01.inv_cdf(1 - alpha / 2), N01.inv_cdf(power)
    return math.ceil((za + zb) ** 2 * disagree / delta**2)

print("paired comparison, detect a 3-point accuracy gap when 10% of items differ:", labels_paired(0.03, 0.10))
print("same gap, unpaired (two independent samples at 85% accuracy)              :", 2 * math.ceil(n_per_arm(0.85, 0.88)))
```

<!-- output -->
```text
margin +/-         0.02  0.03  0.05
expected accuracy                  
0.5                2401  1068   385
0.8                1537   683   246
0.9                 865   385   139
paired comparison, detect a 3-point accuracy gap when 10% of items differ: 873
same gap, unpaired (two independent samples at 85% accuracy)              : 4072
```

Three practical conclusions. First, ±3 points on an accuracy near 0.5 needs about 1,070 labels, while ±5 points near 0.9 needs about 140, so the budget depends on how good the system is. Second, **pairing** two systems on the same questions needs about 870 labels for a 3-point gap where independent samples would need about 4,070, because only the questions where they disagree carry information. Third, for slices, allocate labels so that each important slice has enough: here is an allocation that reserves a minimum for each topic and distributes the rest by traffic share.

```python
traffic = pd.Series({"card basics": 0.15, "fees": 0.25, "transfers": 0.20, "disputes": 0.35, "account closure": 0.05})
budget, floor = 800, 100
alloc = pd.Series(floor, index=traffic.index, dtype=float)
alloc += (budget - floor * len(traffic)) * traffic
alloc = alloc.round().astype(int)
print(alloc.to_dict(), " total:", alloc.sum())
minutes_per_label = 2.5
print("labeling effort (hours):", round(alloc.sum() * minutes_per_label / 60, 1), " with double labeling on 20% for agreement:", round((alloc.sum() * 1.2) * minutes_per_label / 60, 1))
```

<!-- output -->
```text
{'card basics': 145, 'fees': 175, 'transfers': 160, 'disputes': 205, 'account closure': 115}  total: 800
labeling effort (hours): 33.3  with double labeling on 20% for agreement: 40.0
```

Estimates are then combined with traffic weights (the topic estimates multiplied by the traffic shares) to get an overall number, and each slice reports its own interval. When labels are very expensive, use the judge to label everything and humans to label a random sample for bias correction (the adjustment in Warning 2).

## 3.6 Warnings

### Warning 1: a golden set that was tuned on

Every time the team inspects failures on the golden set and fixes prompts for those exact cases, the set becomes a training set. Scores rise while real performance stays flat. Reproduction: compare the score on the golden set with a fresh, never-inspected sample.

```python
rng = np.random.default_rng(10)
golden_acc_reported = 0.93                          # after many rounds of prompt tweaking
fresh_labels = rng.random(300) < 0.84               # a fresh random sample, true accuracy 0.84
k, n = int(fresh_labels.sum()), len(fresh_labels)
print("reported golden-set accuracy:", golden_acc_reported)
print("fresh sample accuracy:", round(k / n, 3), " 95% CI:", wilson(k, n))
```

<!-- output -->
```text
reported golden-set accuracy: 0.93
fresh sample accuracy: 0.847  95% CI: (0.802, 0.883)
```

The fresh-sample interval sits well below the reported 93%. Fix: keep a **held-out** set that nobody tunes on, refresh it from traffic, and log how many times it has been looked at.

### Warning 2: comparing systems on different samples

Offline, system A was scored on 200 questions and system B on a different 200, and B scored 4 points higher. With independent samples of that size the difference is within noise:

```python
ka, kb, n = 170, 178, 200
pa, pb, z, p, se_u = two_prop(ka, n, kb, n)
print(f"A={pa:.3f} B={pb:.3f} diff={100 * (pb - pa):.1f} pts, z={z:.2f}, p={p:.3f}, 95% CI [{100 * (pb - pa - 1.96 * se_u):.1f}, {100 * (pb - pa + 1.96 * se_u):.1f}] pts")
```

<!-- output -->
```text
A=0.850 B=0.890 diff=4.0 pts, z=1.19, p=0.234, 95% CI [-2.6, 10.6] pts
```

The interval comfortably includes zero. Fix: evaluate both systems on the **same** questions, use a paired analysis, and report an interval. Never rank two systems on a single run of small, different samples.

### Warning 3: optimizing the judge instead of the customer

If the prompt is tuned until a judge's average score goes up, the system may learn what the judge likes (long, confident, formatted answers), which is Goodhart's law again. Fix: keep human labels on the final decision and run the length and position tests from 2.4 on every new judge prompt.

## 3.7 The one-sentence abstain rule

Say this sentence in the interview:

> **"The assistant should answer only when the probability that its answer is correct is high enough that the expected cost of being wrong is smaller than the cost of handing the customer to a human; otherwise it should abstain and escalate with the conversation context."**

Then show the arithmetic: answer when \(q > 1 - c_{\text{esc}}/c_{\text{wrong}}\). With a wrong-answer cost 10 times the escalation cost, the threshold is 0.9; with a 50 times cost, 0.98. Higher-stakes topics (fees, limits, fraud) get a higher threshold than low-risk ones (how to change the app language). It requires calibrated confidence, a labeled sample to estimate it, and a cost agreed with the business.

## Level 3 self-check

- Can you give the first three things to check when offline accuracy is high but online resolution is low, and when it is the other way round?
- Can you read a risk-coverage table and say how many chats humans would have to take for a given risk target?
- Can you derive the abstain threshold from costs?
- Can you design an A/B test for the assistant (unit, primary, guardrails, window) and say why the unit is the customer?
- Can you explain how a resolution target can be gamed and which metrics would reveal it?
- Can you estimate the number of labels for a given margin and say why paired comparisons need fewer?

---

# Say it out loud (60-90 seconds)

"I evaluate the assistant in layers. Offline, on a golden set sampled from real traffic, I measure retrieval with recall at k, MRR and nDCG, because if the right article is not retrieved the model cannot answer. For answers I check correctness against reference facts and groundedness: every claim must be supported by a retrieved source. If I use an LLM judge, I first calibrate it against human labels, with kappa and the specific error types, and I test it for length, position and self-preference bias.

Online, my primary metric is resolution: no re-contact about the same topic within seven days, measured per customer and only once the window is complete. I read it next to containment, escalation, abandonment, CSAT and handle time, because containment alone counts customers who gave up. I roll out through an A/B test with guardrails such as complaints and human workload, using non-inferiority margins.

The key design decision is when to abstain. I plot risk against coverage, calibrate confidence, and answer only when the probability of being right is high enough that the expected cost of an error is below the cost of a human taking over. And I keep watching for Goodhart effects: if resolution goes up while abandonment and complaints go up too, the metric is being gamed."

---

# Practice ladder

Each solution defines its own data and can run on its own after the shared imports and helper functions in the lesson (`np`, `pd`, `math`, `N01`, `recall_at_k`, `reciprocal_rank`, `dcg`, `cohen_kappa`, `wilson`, `labels_needed`).

## Easy 1: recall@k and MRR

For three questions the retriever returned the lists below. Compute recall@2, hit rate@2 and MRR, and check them by hand.

<details>
<summary>Solution</summary>

```python
ex1_ranked = [["a", "b", "c"], ["x", "y", "z"], ["m", "n", "o"]]
ex1_rel = [{"b"}, {"z", "x"}, {"q"}]
ex1_recall2 = [recall_at_k(r, s, 2) for r, s in zip(ex1_ranked, ex1_rel)]
ex1_hit2 = [hit_at_k(r, s, 2) for r, s in zip(ex1_ranked, ex1_rel)]
ex1_rr = [reciprocal_rank(r, s) for r, s in zip(ex1_ranked, ex1_rel)]
print("recall@2:", ex1_recall2, " mean:", round(float(np.mean(ex1_recall2)), 4))
print("hit@2   :", ex1_hit2, " mean:", round(float(np.mean(ex1_hit2)), 4))
print("RR      :", ex1_rr, " MRR:", round(float(np.mean(ex1_rr)), 4))
assert ex1_recall2 == [1.0, 0.5, 0.0]
assert ex1_hit2 == [1.0, 1.0, 0.0]
assert ex1_rr == [0.5, 1.0, 0.0]
```

<!-- output -->
```text
recall@2: [1.0, 0.5, 0.0]  mean: 0.5
hit@2   : [1.0, 1.0, 0.0]  mean: 0.6667
RR      : [0.5, 1.0, 0.0]  MRR: 0.5
```

</details>

## Easy 2: containment, escalation and resolution

From the chat table below (all evaluable), compute containment, escalation rate and the 7-day resolution rate.

<details>
<summary>Solution</summary>

```python
ex2 = pd.DataFrame(
    {
        "chat": range(1, 9),
        "escalated": [False, False, True, False, False, True, False, False],
        "recontact_7d": [False, True, False, False, True, False, False, False],
    }
)
ex2_contain = (~ex2["escalated"]).mean()
ex2_esc = ex2["escalated"].mean()
ex2_res = ((~ex2["escalated"]) & (~ex2["recontact_7d"])).mean()
print("containment", ex2_contain, "escalation", ex2_esc, "resolution", ex2_res)
assert ex2_contain == 0.75 and ex2_esc == 0.25 and ex2_res == 0.5
```

<!-- output -->
```text
containment 0.75 escalation 0.25 resolution 0.5
```

Containment is 6/8, resolution is 4/8: two contained chats came back.

</details>

## Medium 1: nDCG with graded relevance

A query has grades dA = 2, dB = 0, dC = 3, dD = 1, and the retriever returns [dB, dA, dC, dD]. Compute nDCG@4 with linear gains and verify the ideal ordering by hand.

<details>
<summary>Solution</summary>

```python
ex3_grades = {"dA": 2, "dB": 0, "dC": 3, "dD": 1}
ex3_ranked = ["dB", "dA", "dC", "dD"]
ex3_value = ndcg_at_k(ex3_ranked, ex3_grades, 4)
ex3_dcg = 0 / math.log2(2) + 2 / math.log2(3) + 3 / math.log2(4) + 1 / math.log2(5)
ex3_idcg = 3 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4) + 0 / math.log2(5)
print("DCG", round(ex3_dcg, 4), "ideal", round(ex3_idcg, 4), "nDCG", round(ex3_value, 4))
assert abs(ex3_value - ex3_dcg / ex3_idcg) < 1e-12
assert 0 < ex3_value < 1
```

<!-- output -->
```text
DCG 3.1925 ideal 4.7619 nDCG 0.6704
```

</details>

## Medium 2: judge calibration

Humans labeled 20 answers (12 pass, 8 fail). The judge passed 10 of the 12 human passes and 3 of the 8 human fails. Build the label lists, compute agreement and kappa, and report how many bad answers the judge would let through.

<details>
<summary>Solution</summary>

```python
ex4_h = [1] * 12 + [0] * 8
ex4_j = [1] * 10 + [0] * 2 + [1] * 3 + [0] * 5
ex4_po, ex4_pe, ex4_k = cohen_kappa(ex4_h, ex4_j)
print("agreement", ex4_po, "chance", round(ex4_pe, 3), "kappa", round(ex4_k, 3))
ex4_missed = sum(1 for h, j in zip(ex4_h, ex4_j) if h == 0 and j == 1)
print("bad answers passed by the judge:", ex4_missed, "of", ex4_h.count(0))
assert abs(ex4_po - 0.75) < 1e-12
assert ex4_missed == 3
assert -1 <= ex4_k <= 1
```

<!-- output -->
```text
agreement 0.75 chance 0.53 kappa 0.468
bad answers passed by the judge: 3 of 8
```

Agreement is 75%, but the judge lets 3 of the 8 bad answers through (37.5%).

</details>

## Senior 1: choose a threshold to meet a risk target

Simulate 5,000 answers with calibrated scores (`Beta(6, 2)`). Find the lowest threshold such that the error rate on answered questions is at most 5%, and report the coverage. Verify against the cost-based rule for a wrong-answer cost 20 times the escalation cost.

<details>
<summary>Solution</summary>

```python
ex5_rng = np.random.default_rng(41)
ex5_s = ex5_rng.beta(6, 2, size=5000)
ex5_ok = ex5_rng.random(5000) < ex5_s
ex5_thr = np.round(np.arange(0.0, 1.0, 0.01), 2)
ex5_best = None
for t in ex5_thr:
    mask = ex5_s >= t
    if mask.sum() < 200:           # require enough answered questions for a stable estimate
        break
    risk = 1 - ex5_ok[mask].mean()
    if risk <= 0.05:
        ex5_best = (t, mask.mean(), risk)
        break
t_best, cov_best, risk_best = (float(v) for v in ex5_best)
print(f"lowest threshold meeting 5% risk: {t_best:.2f}, coverage {cov_best:.3f}, risk {risk_best:.3f}")
assert ex5_best is not None and ex5_best[2] <= 0.05

ex5_rule = 1 - 1 / 20          # c_esc / c_wrong = 1/20
cost = [((~ex5_ok[ex5_s >= t]).sum() * 20 + (ex5_s < t).sum() * 1) / 5000 for t in ex5_thr]
ex5_cost_best = ex5_thr[int(np.argmin(cost))]
print("cost-minimizing threshold:", ex5_cost_best, " rule:", ex5_rule)
assert abs(ex5_cost_best - ex5_rule) < 0.08
```

<!-- output -->
```text
lowest threshold meeting 5% risk: 0.91, coverage 0.133, risk 0.048
cost-minimizing threshold: 0.95  rule: 0.95
```

</details>

## Senior 2: a labeling plan with intervals

You have 600 labels to split across four topics with traffic shares 0.4, 0.3, 0.2, 0.1, with a minimum of 80 labels per topic. Allocate the labels, simulate labeled accuracies (true accuracies 0.92, 0.85, 0.75, 0.60), and compute a traffic-weighted overall accuracy with a 95% interval that combines the topic variances. Verify that the true weighted accuracy is inside the interval.

<details>
<summary>Solution</summary>

```python
ex6_share = np.array([0.4, 0.3, 0.2, 0.1])
ex6_true = np.array([0.92, 0.85, 0.75, 0.60])
ex6_alloc = np.round(80 + (600 - 80 * 4) * ex6_share).astype(int)
print("allocation:", ex6_alloc.tolist(), "total:", ex6_alloc.sum())
assert ex6_alloc.sum() == 600 and ex6_alloc.min() >= 80

ex6_rng = np.random.default_rng(42)
ex6_k = ex6_rng.binomial(ex6_alloc, ex6_true)
ex6_p = ex6_k / ex6_alloc
ex6_est = float((ex6_share * ex6_p).sum())
ex6_se = float(np.sqrt((ex6_share**2 * ex6_p * (1 - ex6_p) / ex6_alloc).sum()))
ex6_truth = float((ex6_share * ex6_true).sum())
lo, hi = ex6_est - 1.96 * ex6_se, ex6_est + 1.96 * ex6_se
print("per-topic accuracy:", np.round(ex6_p, 3).tolist())
print(f"weighted accuracy {ex6_est:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], true {ex6_truth:.3f}")
assert lo <= ex6_truth <= hi
```

<!-- output -->
```text
allocation: [192, 164, 136, 108] total: 600
per-topic accuracy: [0.906, 0.854, 0.787, 0.611]
weighted accuracy 0.837, 95% CI [0.809, 0.866], true 0.833
```

</details>

## Explain it to an interviewer

In under a minute: "The new assistant version raised the resolution rate from 62% to 66% in an A/B test. Is it better?" Use the words guardrails, abandonment, re-contact window, censoring and Goodhart.

---

# Cheat sheet

- Offline = fixed set, repeatable, pre-launch filter. Online = live traffic, decides. Report both with definitions.
- Measure the parts: retrieval (recall@k, hit rate, MRR, nDCG), answer (correctness, groundedness), decision (risk, coverage), outcome (resolution, escalation, CSAT, handle time).
- Recall@k = relevant found in top k / relevant total. RR = 1 / rank of first relevant. nDCG = DCG / ideal DCG with log2 discount; state the gain convention.
- Correctness is vs reference facts; groundedness is vs retrieved sources. Right but ungrounded and grounded but wrong are both failures.
- LLM judge: calibrate on human labels with kappa and error types; test length, position and self-preference bias; recalibrate when anything changes.
- Resolution = no re-contact (same customer, same topic) within the window, only for chats with a completed window. Containment is load, not quality.
- Deflection includes abandonment. Read containment, resolution and abandonment together.
- Offline good / online bad: check golden-set mix, leakage, outcome not captured, logging, production differences. Offline bad / online good: strict grader, outdated references, online metric inflated.
- Risk-coverage: sweep the confidence threshold; check calibration first. Abstain rule: answer iff \(q>1-c_{\text{esc}}/c_{\text{wrong}}\).
- A/B for assistants: randomize by customer, primary = 7-day resolution, guardrails = complaints, CSAT, escalation load, latency, audited error rate, with non-inferiority margins.
- Goodhart: a target metric alone gets gamed; pair it with abandonment, complaints and audited samples.
- Labels: \(n=z^2p(1-p)/e^2\); paired comparisons need far fewer; reserve a minimum per slice; keep a held-out set nobody tunes on.
