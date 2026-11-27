# Lesson: NLP foundations - from text to numbers, baselines, tokenizers and honest evaluation

This lesson is self-contained. Everything runs with NumPy, pandas and the Python standard library. Every printed output was produced by running the code (pandas 3.0, NumPy 2.5). scikit-learn versions appear only as short optional blocks that are **not executed** in this lesson's environment.

**Who it is for:** you, preparing for a Data Scientist (NLP / deep learning) interview. You may be asked "how would you classify support tickets?", "what is TF-IDF?", "why is accuracy misleading here?", "how do you know your test set is clean?", or "why not just call an LLM?". The lesson starts with "what is a token?" and ends with how a senior person argues for a cheap baseline before an expensive model, with numbers.

**Example world:** a bank's customer-support inbox. Each ticket is a short text and a category label: `card`, `login`, `payment` or `fees`. The goal is to route the ticket to the right team.

## Why this gets asked

NLP interviews test whether you understand the pipeline underneath the libraries: how text becomes numbers, why splitting data wrongly gives fantasy accuracy, which metric to quote for rare classes, and when a model is worth its cost. A strong answer:

1. Starts with a baseline (TF-IDF + a linear model or nearest centroid) and states its number before mentioning anything bigger.
2. Splits data so that near-copies of a ticket do not sit on both sides of the split.
3. Fits every preprocessing step (vocabulary, IDF, scalers) on the training data only.
4. Picks metrics that match the task (macro F1 for rare classes, entity-level F1 for NER) and knows why BLEU/ROUGE are weak signals.
5. Talks about labels too: how much annotators agree, and what that means for the ceiling.

A strong answer sounds like: "I would start with TF-IDF and logistic regression on a time-based or group-based split, report macro F1 per class, look at the confusion matrix, and only then ask what an LLM adds for the confusions that remain, and at what cost."

## Glossary

- **Token:** a unit of text the model sees. Could be a word, a word piece (subword), or a character. "Tokenization" is the splitting step.
- **Vocabulary:** the set of tokens the model knows. **OOV** (out of vocabulary) means a token not in it.
- **Bag of words (BoW):** represent a text as counts of each vocabulary token, ignoring order.
- **TF-IDF:** term frequency times inverse document frequency. Up-weights words frequent in this document and rare across documents.
- **Document frequency (df):** in how many documents a word appears.
- **Cosine similarity:** cosine of the angle between two vectors; 1 means same direction, 0 unrelated (for non-negative vectors).
- **Centroid:** the average vector of a group; a nearest-centroid classifier assigns the class whose centroid is most similar.
- **Logistic (softmax) regression:** a linear classifier that outputs class probabilities.
- **Subword tokenization / BPE (byte-pair encoding):** build a vocabulary by repeatedly merging the most frequent adjacent pair of symbols.
- **Embedding:** a dense vector (tens to thousands of numbers) representing a token, sentence or document.
- **Static embedding:** one vector per word, regardless of context (word2vec, GloVe style). **Contextual embedding:** the vector of a word depends on the sentence (BERT-style).
- **Co-occurrence matrix, PPMI, SVD:** counts of words appearing near each other; positive pointwise mutual information re-scales them; singular value decomposition compresses them to dense vectors.
- **Precision, recall, F1:** of items predicted positive, how many were right; of true positives, how many were found; their harmonic mean.
- **Micro vs macro F1:** micro pools all decisions (dominated by big classes); macro averages the per-class F1 (every class counts equally).
- **BIO tags / entity-level F1:** NER labels per token (B-begin, I-inside, O-outside); an entity counts as correct only if type and exact span both match.
- **BLEU / ROUGE:** metrics based on word n-gram overlap with a reference text (translation / summarization).
- **Perplexity:** exponential of the average negative log-probability per token. Lower is better; "how many equally likely choices the model is torn between".
- **Language model (LM):** a model of P(next token | previous tokens).
- **Leakage:** information from the test set (or the future) reaching training, producing optimistic scores.
- **Cohen's kappa:** agreement between two annotators corrected for agreement expected by chance.
- **PII:** personally identifiable information (names, card numbers, emails).

## Data used

Thirty-two short tickets, eight per category, written for this lesson. The first six of every category are the training set, the last two are the test set. (Eight test tickets is tiny: later we explain why a real evaluation needs far more.)

```python
import re
import math
import numpy as np
import pandas as pd
from collections import Counter

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 70)

TICKETS = [
    # card
    ("my card was lost please block it", "card"),
    ("I lost my card yesterday and need a replacement", "card"),
    ("card stopped working at the shop terminal", "card"),
    ("please freeze my card it was stolen", "card"),
    ("new card has not arrived yet", "card"),
    ("card declined at the shop but I have money", "card"),
    ("I want to order a replacement card", "card"),
    ("my card is blocked and I do not know why", "card"),
    # login
    ("I cannot log in to the app", "login"),
    ("forgot my password and the reset email never arrives", "login"),
    ("the app says my login failed", "login"),
    ("face id does not work and I cannot sign in", "login"),
    ("locked out of my account after a password change", "login"),
    ("I did not receive the verification code to log in", "login"),
    ("cannot open my profile on the new phone", "login"),
    ("login keeps failing with an error", "login"),
    # payment
    ("my transfer to a friend has not arrived", "payment"),
    ("payment to the shop is still pending", "payment"),
    ("the money I sent yesterday is missing", "payment"),
    ("transfer failed but the money left my account", "payment"),
    ("I sent a payment to the wrong person", "payment"),
    ("bank transfer is taking too long", "payment"),
    ("payment stuck on pending for two days", "payment"),
    ("my salary payment did not arrive", "payment"),
    # fees
    ("why was I charged a fee for the transfer", "fees"),
    ("how much is the monthly fee for the premium plan", "fees"),
    ("what are the fees for withdrawing cash abroad", "fees"),
    ("I was charged twice for the same fee", "fees"),
    ("is there a fee for exchanging currency on weekends", "fees"),
    ("please explain the charge on my statement", "fees"),
    ("what does the account maintenance fee cover", "fees"),
    ("the fee for my card replacement seems too high", "fees"),
]
tickets = pd.DataFrame(TICKETS, columns=["text", "label"])
tickets["split"] = np.where(tickets.groupby("label").cumcount() < 6, "train", "test")
print(tickets.shape)
print(tickets.groupby(["split", "label"]).size().unstack())
print(tickets.sample(4, random_state=0))
```

<!-- output -->
```text
(32, 3)
label  card  fees  login  payment
split                            
test      2     2      2        2
train     6     6      6        6
                                          text    label  split
11  face id does not work and I cannot sign in    login  train
22       payment stuck on pending for two days  payment   test
10                the app says my login failed    login  train
2    card stopped working at the shop terminal     card  train
```

Planted on purpose: some tickets mention words from another category ("transfer" appears in a fees ticket, "card" in a fees ticket, "shop" in both a card and a payment ticket), and several use negations ("did not", "has not arrived"). Real routing is rarely clean.

---

# Level 1: Foundations - turning text into numbers

Goal: tokenize, build a vocabulary, count words, weight them with TF-IDF, compare texts with cosine similarity, and train a first baseline.

## 1.1 Tokenization, vocabulary and bag of words

A model cannot read letters; it needs numbers. The simplest pipeline:

1. **Tokenize:** lowercase the text and cut it into words.
2. **Vocabulary:** list the distinct tokens and give each an index.
3. **Count:** for every document, count how often each vocabulary token occurs. That row of counts is the bag-of-words vector.

We use a regular expression that keeps tokens of two or more word characters. (This is the default of scikit-learn's vectorizer, and it has a side effect we will see: one-letter words such as "I" and "a" disappear.)

```python
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

def tokenize(text):
    return TOKEN_RE.findall(text.lower())

tiny = ["block my card", "lost my card", "reset my password", "card fee"]
tiny_tokens = [tokenize(t) for t in tiny]
vocab = sorted({tok for toks in tiny_tokens for tok in toks})
index = {tok: i for i, tok in enumerate(vocab)}
print(vocab)

counts = np.zeros((len(tiny), len(vocab)), dtype=int)
for row, toks in enumerate(tiny_tokens):
    for tok in toks:
        counts[row, index[tok]] += 1
print(pd.DataFrame(counts, columns=vocab, index=tiny))
```

<!-- output -->
```text
['block', 'card', 'fee', 'lost', 'my', 'password', 'reset']
                   block  card  fee  lost  my  password  reset
block my card          1     1    0     0   1         0      0
lost my card           0     1    0     1   1         0      0
reset my password      0     0    0     0   1         1      1
card fee               0     1    1     0   0         0      0
```

Hand check: the vocabulary has 7 tokens (`block`, `card`, `fee`, `lost`, `my`, `password`, `reset`). The first document has 1 in `block`, `card` and `my`; the word `card` has a column sum of 3 because it appears in three documents.

What a bag of words throws away: **order**. "dog bites man" and "man bites dog" get the same vector. For ticket routing that is often fine; for negation it is not (Level 2).

## 1.2 TF-IDF by hand

Counts treat "card" and "password" equally, but "card" appears in three of the four documents, so it says little about which document you are in, while "password" says a lot. **Inverse document frequency** captures this:

\[ \text{idf}(t) = \ln\!\frac{1+n}{1+\text{df}(t)} + 1 \]

where \(n\) is the number of documents. TF-IDF weight = raw count in the document times idf, then each document vector is scaled to length 1 (L2 normalisation) so long and short texts are comparable. These are the same formulas as scikit-learn's default ("smooth" idf).

```python
class Tfidf:
    """TF-IDF from scratch. fit() learns vocabulary and idf from the documents it is given."""

    def fit(self, docs):
        toks = [tokenize(d) for d in docs]
        self.vocab = sorted({t for ts in toks for t in ts})
        self.index = {t: i for i, t in enumerate(self.vocab)}
        df = np.zeros(len(self.vocab))
        for ts in toks:
            for t in set(ts):
                df[self.index[t]] += 1
        self.n_docs = len(docs)
        self.df = df
        self.idf = np.log((1 + self.n_docs) / (1 + df)) + 1
        return self

    def counts(self, docs):
        X = np.zeros((len(docs), len(self.vocab)))
        for r, d in enumerate(docs):
            for t in tokenize(d):
                if t in self.index:          # tokens never seen in fit() are ignored (OOV)
                    X[r, self.index[t]] += 1
        return X

    def transform(self, docs):
        X = self.counts(docs) * self.idf
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms

tiny_vec = Tfidf().fit(tiny)
Xtiny = tiny_vec.transform(tiny)
print(pd.Series(tiny_vec.idf, index=tiny_vec.vocab).round(4))
print(pd.DataFrame(Xtiny, columns=tiny_vec.vocab, index=tiny).round(3))
```

<!-- output -->
```text
block       1.9163
card        1.2231
fee         1.9163
lost        1.9163
my          1.2231
password    1.9163
reset       1.9163
dtype: float64
                   block   card    fee   lost     my  password  reset
block my card      0.742  0.474  0.000  0.000  0.474     0.000  0.000
lost my card       0.000  0.474  0.000  0.742  0.474     0.000  0.000
reset my password  0.000  0.000  0.000  0.000  0.411     0.645  0.645
card fee           0.000  0.538  0.843  0.000  0.000     0.000  0.000
```

Hand check for "block my card": `block` appears in 1 of 4 documents so idf = ln(5/2) + 1 = 1.9163; `card` and `my` appear in 3 of 4 so idf = ln(5/4) + 1 = 1.2231. The raw vector is (1.9163, 1.2231, 1.2231); its length is the square root of 1.9163^2 + 2 * 1.2231^2 = 2.5815; dividing gives about 0.742 for `block` and 0.474 for each of `card`, `my`. Compare with the printed row: the rare word dominates.

## 1.3 Cosine similarity

With unit-length vectors, cosine similarity is the dot product. Two documents sharing only common words are less similar than two sharing a rare word.

```python
sim = Xtiny @ Xtiny.T
print(pd.DataFrame(sim, index=tiny, columns=tiny).round(2))
```

<!-- output -->
```text
                   block my card  lost my card  reset my password  card fee
block my card               1.00          0.45               0.19      0.25
lost my card                0.45          1.00               0.19      0.25
reset my password           0.19          0.19               1.00      0.00
card fee                    0.25          0.25               0.00      1.00
```

Every document has similarity 1.00 with itself (diagonal). "block my card" and "lost my card" share `my` and `card`, so they are the closest pair. "reset my password" and "card fee" share nothing, so their similarity is 0.

Search by similarity is the heart of retrieval: vectorize the query with the **same fitted vectorizer**, then rank documents by cosine.

```python
query = Xtiny[0]  # "block my card"
order = np.argsort(-(Xtiny @ query))
print([tiny[i] for i in order])
```

<!-- output -->
```text
['block my card', 'lost my card', 'card fee', 'reset my password']
```

## 1.4 A baseline classifier on the tickets

First, fit the vectorizer on the **training tickets only**. The test tickets are transformed with the training vocabulary and idf, exactly as new tickets would be in production.

```python
train = tickets[tickets["split"] == "train"].reset_index(drop=True)
test = tickets[tickets["split"] == "test"].reset_index(drop=True)
classes = ["card", "login", "payment", "fees"]
cls_index = {c: i for i, c in enumerate(classes)}
ytr = train["label"].map(cls_index).to_numpy()
yte = test["label"].map(cls_index).to_numpy()

vec = Tfidf().fit(train["text"])
Xtr = vec.transform(train["text"])
Xte = vec.transform(test["text"])
print("vocabulary size:", len(vec.vocab), "| train matrix:", Xtr.shape, "| test matrix:", Xte.shape)
print("top idf (rare words):", [vec.vocab[i] for i in np.argsort(-vec.idf)[:5]])
print("lowest idf (common words):", [vec.vocab[i] for i in np.argsort(vec.idf)[:5]])
```

<!-- output -->
```text
vocabulary size: 97 | train matrix: (24, 97) | test matrix: (8, 97)
top idf (rare words): ['abroad', 'replacement', 'receive', 'premium', 'plan']
lowest idf (common words): ['the', 'my', 'card', 'for', 'to']
```

Baseline 1, **nearest centroid**: average the training vectors of each class, normalise, and predict the class whose centroid has the highest cosine similarity.

```python
def fit_centroids(X, y, k):
    C = np.vstack([X[y == c].mean(axis=0) for c in range(k)])
    return C / np.linalg.norm(C, axis=1, keepdims=True)

def predict_centroid(X, C):
    return (X @ C.T).argmax(axis=1)

C = fit_centroids(Xtr, ytr, len(classes))
pred_c = predict_centroid(Xte, C)
res = test.assign(pred=[classes[i] for i in pred_c])
print(res[["text", "label", "pred"]])
print("accuracy:", (pred_c == yte).mean())
```

<!-- output -->
```text
                                             text    label     pred
0              I want to order a replacement card     card     card
1        my card is blocked and I do not know why     card     card
2         cannot open my profile on the new phone    login    login
3               login keeps failing with an error    login    login
4           payment stuck on pending for two days  payment     fees
5                my salary payment did not arrive  payment  payment
6     what does the account maintenance fee cover     fees     fees
7  the fee for my card replacement seems too high     fees     fees
accuracy: 0.875
```

Baseline 2, **softmax (multinomial logistic) regression** trained with plain gradient descent. Before training, the model knows nothing, so its probabilities are uniform and the cross-entropy loss must equal \(\ln 4 = 1.3863\) for four classes. If the first printed loss is not that number, there is a bug.

```python
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def fit_softmax(X, y, k, lr=5.0, epochs=300, l2=1e-3):
    n, d = X.shape
    W, b = np.zeros((d, k)), np.zeros(k)
    Y = np.eye(k)[y]
    losses = []
    for _ in range(epochs):
        P = softmax(X @ W + b)
        losses.append(-np.log(P[np.arange(n), y]).mean() + 0.5 * l2 * (W ** 2).sum())
        G = (P - Y) / n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b, losses

W, b, losses = fit_softmax(Xtr, ytr, len(classes))
print("initial loss:", round(losses[0], 4), "| ln(4) =", round(math.log(4), 4), "| final loss:", round(losses[-1], 4))
pred_s = softmax(Xte @ W + b).argmax(axis=1)
print("train accuracy:", (softmax(Xtr @ W + b).argmax(axis=1) == ytr).mean(), "| test accuracy:", (pred_s == yte).mean())
print(pd.crosstab(pd.Series([classes[i] for i in yte], name="true"), pd.Series([classes[i] for i in pred_s], name="predicted")))
```

<!-- output -->
```text
initial loss: 1.3863 | ln(4) = 1.3863 | final loss: 0.161
train accuracy: 1.0 | test accuracy: 0.75
predicted  card  fees  login  payment
true                                 
card          2     0      0        0
fees          0     2      0        0
login         0     1      1        0
payment       0     1      0        1
```

> Note: with 8 test tickets, one mistake moves accuracy by 12.5 points. Read the confusion matrix, not only the number, and remember that this is a demonstration, not an evaluation.

Which test tickets did each model get wrong, and why?

```python
wrong = res.assign(softmax_pred=[classes[i] for i in pred_s])
print(wrong[(wrong["label"] != wrong["pred"]) | (wrong["label"] != wrong["softmax_pred"])][["text", "label", "pred", "softmax_pred"]])
```

<!-- output -->
```text
                                      text    label   pred softmax_pred
2  cannot open my profile on the new phone    login  login         fees
4    payment stuck on pending for two days  payment   fees         fees
```

Read the two models' misses. Most of the informative words in the wrong tickets (`profile`, `open`, `phone`; `stuck`, `days`, `two`) never appeared in the 24 training tickets, so the prediction rests on common words such as `on`, `for` and `the`, which are frequent in the `fees` training tickets. Nearest centroid got 7 of 8 right (0.875) and softmax regression 6 of 8 (0.75); with 8 test tickets that difference is one ticket and should not be read as "centroid beats softmax". The honest conclusion is that the baseline is a sensible first model and that the training set is far too small.

Optional (not executed in this lesson's environment, but verified with scikit-learn 1.9.1 in a scratch environment, where the from-scratch vectorizer above matched `TfidfVectorizer` to within 1e-15 on the same train/test split): the scikit-learn version of the same baseline. The from-scratch vectorizer uses scikit-learn's default formulas on purpose.

```python
# skip
# optional: scikit-learn equivalent (not executed here)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
model.fit(train["text"], train["label"])      # the vectorizer is fitted on train only, inside the pipeline
print(model.score(test["text"], test["label"]))
```

## Level 1 self-check

- Can you explain what a vocabulary and a bag of words are, and what information they drop?
- Can you compute an idf by hand and say why a rare word gets a larger weight?
- Do you know why cosine similarity is a dot product after L2 normalisation?
- Is your vectorizer fitted on the training set only?
- Can you state the expected initial loss of a 4-class softmax model and why?

---

# Level 2: Working practitioner

Goal: subword tokenization, embeddings (static vs contextual), NLP tasks, the right metrics, and the traps that make text results look better or worse than they are.

## 2.1 Subword tokenization: byte-pair encoding by hand

Word-level vocabularies have two problems: huge size and OOV words ("unblockable" was never seen). Characters are never OOV but make sequences long. **Subword** tokenizers sit in between. **BPE** (byte-pair encoding) works like this:

1. Start with each word split into characters, plus an end-of-word marker `</w>`.
2. Count how often each adjacent pair of symbols occurs (weighted by word frequency).
3. Merge the most frequent pair into one new symbol. Repeat for a chosen number of merges.

New text is encoded by replaying the learned merges in order. The classic textbook corpus (word: frequency) is `low` 5, `lower` 2, `newest` 6, `widest` 3.

```python
def get_pair_counts(corpus):
    pairs = Counter()
    for symbols, freq in corpus.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge_pair(corpus, pair):
    merged = {}
    for symbols, freq in corpus.items():
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        merged[tuple(out)] = merged.get(tuple(out), 0) + freq
    return merged

words = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
corpus = {tuple(w) + ("</w>",): f for w, f in words.items()}
print(corpus)
print("pair counts before any merge (top 6):", get_pair_counts(corpus).most_common(6))
```

<!-- output -->
```text
{('l', 'o', 'w', '</w>'): 5, ('l', 'o', 'w', 'e', 'r', '</w>'): 2, ('n', 'e', 'w', 'e', 's', 't', '</w>'): 6, ('w', 'i', 'd', 'e', 's', 't', '</w>'): 3}
pair counts before any merge (top 6): [(('e', 's'), 9), (('s', 't'), 9), (('t', '</w>'), 9), (('w', 'e'), 8), (('l', 'o'), 7), (('o', 'w'), 7)]
```

Hand check some counts: the pair `e s` occurs in `newest` (6) and `widest` (3), total 9. The pair `l o` occurs in `low` (5) and `lower` (2), total 7. The pairs `e s`, `s t` and `t </w>` all have count 9, a **tie**. A deterministic rule is needed (here: highest count, then the alphabetically smallest pair), otherwise two runs could learn different vocabularies.

```python
merges = []
state = dict(corpus)
for step in range(1, 9):
    counts = get_pair_counts(state)
    best_count = max(counts.values())
    best = min(p for p, c in counts.items() if c == best_count)   # tie-break: smallest pair
    merges.append(best)
    state = merge_pair(state, best)
    print(f"merge {step}: {best} (count {best_count})")
print()
for symbols, freq in state.items():
    print(freq, symbols)
```

<!-- output -->
```text
merge 1: ('e', 's') (count 9)
merge 2: ('es', 't') (count 9)
merge 3: ('est', '</w>') (count 9)
merge 4: ('l', 'o') (count 7)
merge 5: ('lo', 'w') (count 7)
merge 6: ('e', 'w') (count 6)
merge 7: ('ew', 'est</w>') (count 6)
merge 8: ('n', 'ewest</w>') (count 6)

5 ('low', '</w>')
2 ('low', 'e', 'r', '</w>')
6 ('newest</w>',)
3 ('w', 'i', 'd', 'est</w>')
```

Read the printed merges. The first three are the tied pairs with count 9 (`e s`, then `es t`, then `est </w>`), taken in alphabetical order because of the tie-break. Note that `w e` (count 8, from `lower` 2 and `newest` 6) was close but lower. Merges 4 and 5 build `low`. Merges 6 to 8 (count 6 each) happen to glue all of `newest` into one symbol because that word is frequent. After 8 merges `widest` is `w i d est</w>`, so it shares the subword `est</w>` with `newest`: the tokenizer discovered a reusable suffix. A real tokenizer would run tens of thousands of merges on a huge corpus. Now encode words, including one never seen in training:

```python
def bpe_encode(word, merges):
    symbols = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i:i + 2] = [a + b]
            else:
                i += 1
    return symbols

for w in ["lowest", "newer", "wide", "zzz"]:
    print(w, "->", bpe_encode(w, merges))
```

<!-- output -->
```text
lowest -> ['low', 'est</w>']
newer -> ['n', 'ew', 'e', 'r', '</w>']
wide -> ['w', 'i', 'd', 'e', '</w>']
zzz -> ['z', 'z', 'z', '</w>']
```

`lowest` was never in the corpus, yet it is encoded as two familiar pieces (`low` plus `est</w>`), and `newer` as `n ew e r`. `zzz` falls back to single characters: **a subword tokenizer has no OOV**, it just produces more, smaller tokens. Real tokenizers (GPT-style) operate on bytes, so any string can be encoded. The vocabulary size (the number of merges) is a trade-off: bigger vocabularies give shorter sequences but larger embedding tables and rarer tokens.

## 2.2 Static vs contextual embeddings

A **static embedding** gives each word one vector. A classic way to build one without a neural network:

1. Count how often each pair of words occurs within 2 words of each other (co-occurrence).
2. Convert counts to positive pointwise mutual information (PPMI): \(\max(0, \ln \frac{P(w,c)}{P(w)P(c)})\). It highlights pairs that co-occur more than chance.
3. Compress with SVD and keep the first few dimensions.

Words used in similar contexts end up with similar vectors ("you shall know a word by the company it keeps"). This is the idea behind word2vec and GloVe. Our corpus is tiny (32 tickets), so expect rough neighbours; with millions of sentences the structure becomes meaningful.

```python
corpus_tokens = [tokenize(t) for t in tickets["text"]]
cvocab = sorted({t for ts in corpus_tokens for t in ts})
cidx = {t: i for i, t in enumerate(cvocab)}
V = len(cvocab)
cooc = np.zeros((V, V))
WINDOW = 2
for ts in corpus_tokens:
    for i, w in enumerate(ts):
        for j in range(max(0, i - WINDOW), min(len(ts), i + WINDOW + 1)):
            if j != i:
                cooc[cidx[w], cidx[ts[j]]] += 1

total = cooc.sum()
pw = cooc.sum(axis=1, keepdims=True) / total
pc = cooc.sum(axis=0, keepdims=True) / total
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log((cooc / total) / (pw * pc))
ppmi = np.where(np.isfinite(pmi), np.maximum(pmi, 0), 0.0)

U, S, Vt = np.linalg.svd(ppmi, full_matrices=False)
K = 8
emb = U[:, :K] * S[:K]
emb_n = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
print("vocabulary:", V, "| embedding matrix:", emb.shape)

def neighbours(word, n=4):
    sims = emb_n @ emb_n[cidx[word]]
    order = [i for i in np.argsort(-sims) if cvocab[i] != word][:n]
    return [(cvocab[i], round(float(sims[i]), 2)) for i in order]

for w in ["password", "transfer", "fee", "card"]:
    print(w, "->", neighbours(w))
```

<!-- output -->
```text
vocabulary: 119 | embedding matrix: (119, 8)
password -> [('after', 0.99), ('change', 0.99), ('account', 0.98), ('forgot', 0.98)]
transfer -> [('bank', 0.95), ('much', 0.92), ('is', 0.91), ('missing', 0.91)]
fee -> [('same', 0.96), ('for', 0.94), ('cover', 0.93), ('exchanging', 0.92)]
card -> [('stopped', 0.89), ('freeze', 0.87), ('working', 0.87), ('declined', 0.86)]
```

Read the neighbours critically. They are words that appeared in similar local contexts in 32 sentences, so some are meaningful and some are accidents of the tiny corpus. That honesty is part of the answer: embeddings are only as good as the text they were trained on.

The key limit of a static vector: "card" has **one** vector whether the ticket is about a bank card or a birthday card. **Contextual embeddings** (BERT-style transformers) compute a vector for each token *in its sentence*, so the same word gets different vectors in different contexts. A real contextual model is far beyond a few lines of NumPy. The toy below is **not** a real model; it only shows the principle that a token's representation should depend on its neighbours, by mixing a word's static vector with the average of its neighbours' vectors:

```python
def toy_contextual(sentence, target, alpha=0.5):
    toks = tokenize(sentence)
    pos = toks.index(target)
    neighbours_idx = [cidx[t] for k, t in enumerate(toks) if k != pos and abs(k - pos) <= 2 and t in cidx]
    ctx = emb_n[neighbours_idx].mean(axis=0)
    v = (1 - alpha) * emb_n[cidx[target]] + alpha * ctx
    return v / np.linalg.norm(v)

a = toy_contextual("why was I charged a fee for the transfer", "transfer")
b = toy_contextual("my transfer to a friend has not arrived", "transfer")
static = emb_n[cidx["transfer"]]
cos = lambda u, v: float(u @ v)
print("static vector is the same in both sentences: cosine =", round(cos(static, static), 2))
print("toy contextual vectors differ across sentences: cosine =", round(cos(a, b), 2))
print("each context vs the static vector:", round(cos(a, static), 2), round(cos(b, static), 2))
```

<!-- output -->
```text
static vector is the same in both sentences: cosine = 1.0
toy contextual vectors differ across sentences: cosine = 0.84
each context vs the static vector: 0.88 0.92
```

The static vector is identical in both tickets (cosine with itself is 1); the toy contextual vectors differ. In a real transformer, self-attention does a learned version of "mix in the relevant neighbours", across many layers.

**Sentence and document embeddings** use the same idea at a larger grain: one vector per ticket, so that similar meaning gives high cosine similarity even with different words. A classic non-neural version is LSA: SVD of the TF-IDF matrix. Compare it with plain TF-IDF on a paraphrase query that shares few words with the ticket it should find.

```python
Xall = vec.transform(train["text"])
Ud, Sd, Vtd = np.linalg.svd(Xall, full_matrices=False)
R = 6
docs_lsa = Xall @ Vtd[:R].T
docs_lsa /= np.maximum(np.linalg.norm(docs_lsa, axis=1, keepdims=True), 1e-12)

def search(query, k=3):
    q = vec.transform([query])
    tfidf_hits = np.argsort(-(Xall @ q[0]))[:k]
    ql = q @ Vtd[:R].T
    ql /= max(np.linalg.norm(ql), 1e-12)
    lsa_hits = np.argsort(-(docs_lsa @ ql[0]))[:k]
    return [train["text"][i] for i in tfidf_hits], [train["text"][i] for i in lsa_hits]

for q in ["cannot get into the app", "my money has not been delivered"]:
    t_hits, l_hits = search(q)
    print("QUERY:", q)
    print("  tf-idf:", t_hits)
    print("  lsa   :", l_hits)
```

<!-- output -->
```text
QUERY: cannot get into the app
  tf-idf: ['I cannot log in to the app', 'the app says my login failed', 'face id does not work and I cannot sign in']
  lsa   : ['I cannot log in to the app', 'I did not receive the verification code to log in', 'face id does not work and I cannot sign in']
QUERY: my money has not been delivered
  tf-idf: ['my transfer to a friend has not arrived', 'new card has not arrived yet', 'transfer failed but the money left my account']
  lsa   : ['my transfer to a friend has not arrived', 'new card has not arrived yet', 'bank transfer is taking too long']
```

Both methods agree on the first hit for each query. The differences are in the lower ranks: for the first query LSA brings up the verification-code ticket (plausibly relevant), and for the second it prefers "bank transfer is taking too long" over "transfer failed but the money left my account". With 24 documents we cannot say LSA is better; what the example shows is the mechanism: TF-IDF only sees query words that exist in the vocabulary (`get`, `into`, `delivered` contribute nothing), while LSA also matches through words that co-occur. Dense retrieval with a trained sentence encoder does this far better, at higher cost; it is the retrieval half of a RAG system.

> Note: the vectors must come from the **same** model for query and documents, and be compared with the same metric (cosine here).

## 2.3 NLP tasks in one table

| Task | Input -> output | Typical metric | Notes |
|---|---|---|---|
| Text classification (our routing) | text -> one label | accuracy, macro F1, per-class precision/recall | baseline: TF-IDF + linear model |
| Multi-label classification | text -> set of labels | micro/macro F1, subset accuracy | one sigmoid per label |
| Named entity recognition (NER) | tokens -> tag per token (BIO) | entity-level F1 | amounts, names, dates, IBANs |
| Question answering | question (+ context) -> answer | exact match, token F1, human rating | extractive vs generative |
| Summarization | long text -> short text | ROUGE (weak), human or LLM judge | factual consistency matters |
| Machine translation | text -> text in other language | BLEU / chrF (weak), human | |
| Semantic similarity / retrieval | query -> ranked documents | recall@k, MRR | embeddings + index |
| Language modelling | previous tokens -> next token | perplexity | pretraining objective |

## 2.4 Metrics for classification: accuracy, macro and micro F1

Suppose the inbox has an **imbalanced** label distribution: 90 `card`, 8 `login`, 2 `fraud` tickets. A model that sends almost everything to `card` gets high accuracy and is useless for the rare classes.

```python
# rows = true class, columns = predicted class
labels3 = ["card", "login", "fraud"]
cm = np.array([
    [88, 2, 0],
    [ 6, 2, 0],
    [ 2, 0, 0],
])
print(pd.DataFrame(cm, index=labels3, columns=labels3))

tp = np.diag(cm).astype(float)
recall = tp / cm.sum(axis=1)
with np.errstate(invalid="ignore", divide="ignore"):
    precision = tp / cm.sum(axis=0)         # fraud is never predicted: 0/0 gives NaN
    f1 = 2 * precision * recall / (precision + recall)
f1 = np.nan_to_num(f1)             # a class never predicted and never found: define F1 as 0
per_class = pd.DataFrame({"precision": precision.round(3), "recall": recall.round(3), "f1": f1.round(3), "support": cm.sum(axis=1)}, index=labels3)
print(per_class)

accuracy = tp.sum() / cm.sum()
macro_f1 = f1.mean()
micro_p = tp.sum() / cm.sum()      # for single-label multi-class, pooled precision = pooled recall = accuracy
micro_f1 = micro_p
weighted_f1 = (f1 * cm.sum(axis=1)).sum() / cm.sum()
print("accuracy:", accuracy, "| micro F1:", micro_f1, "| macro F1:", round(macro_f1, 3), "| weighted F1:", round(weighted_f1, 3))
```

<!-- output -->
```text
       card  login  fraud
card     88      2      0
login     6      2      0
fraud     2      0      0
       precision  recall     f1  support
card       0.917   0.978  0.946       90
login      0.500   0.250  0.333        8
fraud        NaN   0.000  0.000        2
accuracy: 0.9 | micro F1: 0.9 | macro F1: 0.427 | weighted F1: 0.878
```

Hand check: accuracy = (88 + 2 + 0) / 100 = 0.90. `card` precision is 88 / (88 + 6 + 2) = 0.917, recall 88 / 90 = 0.978, F1 0.946. `login` precision is 2 / 4 = 0.5, recall 2 / 8 = 0.25, F1 = 0.333. `fraud` is never predicted, so its precision is undefined (NaN, 0/0) and we define its F1 as 0 (scikit-learn warns and does the same by default). Macro F1 is (0.946 + 0.333 + 0) / 3 = 0.427. The model looks 90% accurate and has a macro F1 of 0.43, because macro F1 gives the rare classes a vote equal to the big one.

Rules of thumb:

- **Micro F1** (single-label multi-class equals accuracy): reflects the overall volume of correct decisions; dominated by big classes.
- **Macro F1:** equal weight per class; the number to quote when rare classes matter (fraud, urgent complaints).
- **Weighted F1:** per-class F1 weighted by support; close to micro in behaviour.
- Always show per-class precision and recall and the confusion matrix.

## 2.5 Entity-level F1 for NER

In NER every token gets a tag: `B-TYPE` starts an entity, `I-TYPE` continues it, `O` is outside. A model can get 90% of the *tokens* right and still miss entities because one wrong boundary token makes the whole entity wrong. Entity-level F1 counts an entity as correct only if the type **and** the exact span match.

```python
def spans(tags):
    """Convert a BIO tag list into a set of (type, start, end) spans (end exclusive)."""
    out, start, typ = set(), None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag == "O" or tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != typ):
            if start is not None:
                out.add((typ, start, i))
                start, typ = None, None
            if tag.startswith("B-") or tag.startswith("I-"):
                start, typ = i, tag[2:]
    return out

tokens = "send 50 EUR to Maria Lopez on Friday".split()
gold = ["O", "B-AMT", "I-AMT", "O", "B-PER", "I-PER", "O", "B-DATE"]
pred = ["O", "B-AMT", "O",     "O", "B-PER", "O",     "O", "B-DATE"]
print(list(zip(tokens, gold, pred)))

g, p = spans(gold), spans(pred)
print("gold spans:", sorted(g, key=lambda s: s[1]))
print("pred spans:", sorted(p, key=lambda s: s[1]))
tp_e = len(g & p)
prec_e, rec_e = tp_e / len(p), tp_e / len(g)
f1_e = 2 * prec_e * rec_e / (prec_e + rec_e)
token_acc = np.mean([a == b for a, b in zip(gold, pred)])
print("token accuracy:", token_acc, "| entity precision/recall/F1:", round(prec_e, 3), round(rec_e, 3), round(f1_e, 3))
```

<!-- output -->
```text
[('send', 'O', 'O'), ('50', 'B-AMT', 'B-AMT'), ('EUR', 'I-AMT', 'O'), ('to', 'O', 'O'), ('Maria', 'B-PER', 'B-PER'), ('Lopez', 'I-PER', 'O'), ('on', 'O', 'O'), ('Friday', 'B-DATE', 'B-DATE')]
gold spans: [('AMT', 1, 3), ('PER', 4, 6), ('DATE', 7, 8)]
pred spans: [('AMT', 1, 2), ('PER', 4, 5), ('DATE', 7, 8)]
token accuracy: 0.75 | entity precision/recall/F1: 0.333 0.333 0.333
```

Hand check: 6 of 8 tokens are tagged correctly (token accuracy 0.75), but only the `DATE` entity matches exactly: the amount lost its currency (`50` instead of `50 EUR`) and the name lost the surname. Predicted spans 3, gold spans 3, true positives 1, so precision = recall = F1 = 0.333. For payments, "50" without "EUR" is a wrong answer, which is why exact-span entity F1 is the honest metric. (Some benchmarks also report a lenient partial-match F1; say which you use.)

## 2.6 Why BLEU and ROUGE are weak signals

BLEU and ROUGE count overlapping word n-grams between a model's text and a reference. Overlap is not meaning. A faithful paraphrase scores low; a sentence that reverses the meaning with one extra word scores high.

```python
def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def rouge1_f(ref, cand):
    r, c = Counter(ref), Counter(cand)
    overlap = sum((r & c).values())
    p, rec = overlap / len(cand), overlap / len(ref)
    return 0.0 if overlap == 0 else 2 * p * rec / (p + rec)

def bleu2(ref, cand):
    """Simplified BLEU up to bigrams, no smoothing."""
    logs = []
    for n in (1, 2):
        c, r = ngrams(cand, n), ngrams(ref, n)
        clipped = sum((c & r).values())
        total = max(sum(c.values()), 1)
        if clipped == 0:
            return 0.0
        logs.append(math.log(clipped / total))
    bp = 1.0 if len(cand) >= len(ref) else math.exp(1 - len(ref) / len(cand))
    return bp * math.exp(sum(logs) / 2)

ref = "you can block your card in the app settings".split()
cands = {
    "faithful paraphrase": "open the app settings and freeze the card".split(),
    "meaning reversed": "you can not block your card in the app settings".split(),
    "irrelevant, same words shuffled": "settings app the in card your block can you".split(),
}
rows = [{"candidate": k, "ROUGE-1 F1": round(rouge1_f(ref, v), 2), "BLEU-2": round(bleu2(ref, v), 2)} for k, v in cands.items()]
print(pd.DataFrame(rows))
```

<!-- output -->
```text
                         candidate  ROUGE-1 F1  BLEU-2
0              faithful paraphrase        0.47    0.33
1                 meaning reversed        0.95    0.84
2  irrelevant, same words shuffled        1.00    0.00
```

The reversed sentence ("you can **not** block your card") scores 0.95 and 0.84, far above the faithful paraphrase (0.47 and 0.33), and it is the worst answer for a customer. The shuffled gibberish gets a perfect ROUGE-1 of 1.00 because it uses exactly the reference words; BLEU-2 gives it 0.00 only because the bigrams are destroyed. Use these metrics only as cheap regression signals for a *fixed* task with several references, and pair them with human review, task-specific checks (is the answer grounded, is the number right) or a calibrated judge.

## 2.7 Perplexity on a toy bigram model

A **language model** assigns probability to the next token. A bigram model estimates P(next | previous) from counts. **Perplexity** on a test text is

\[ \text{PPL} = \exp\!\Big(-\frac{1}{N}\sum_{i=1}^{N}\ln P(w_i \mid w_{i-1})\Big) \]

Start with a case you can do by hand. Training sentences: "the card is blocked", "the card is lost". Test sentence: "the card is blocked". With sentence markers `<s>` and `</s>`, the model must predict 5 tokens.

```python
def bigram_counts(sentences):
    uni, bi = Counter(), Counter()
    for s in sentences:
        toks = ["<s>"] + s.split() + ["</s>"]
        for a, b in zip(toks, toks[1:]):
            uni[a] += 1
            bi[(a, b)] += 1
    return uni, bi

def perplexity(sentences, uni, bi, vocab_size, k=0.0):
    logp, n = 0.0, 0
    for s in sentences:
        toks = ["<s>"] + s.split() + ["</s>"]
        for a, b in zip(toks, toks[1:]):
            p = (bi[(a, b)] + k) / (uni[a] + k * vocab_size)
            if p == 0:
                return float("inf")
            logp += math.log(p)
            n += 1
    return math.exp(-logp / n)

uni_h, bi_h = bigram_counts(["the card is blocked", "the card is lost"])
print("P(blocked | is) =", bi_h[("is", "blocked")] / uni_h["is"])
print("perplexity on 'the card is blocked':", round(perplexity(["the card is blocked"], uni_h, bi_h, 6), 4))
print("hand check: 0.5 ** (-1/5) =", round(0.5 ** (-1 / 5), 4))
print("unseen test sentence 'the card is stolen' without smoothing:", perplexity(["the card is stolen"], uni_h, bi_h, 6))
print("with add-one smoothing:", round(perplexity(["the card is stolen"], uni_h, bi_h, 6, k=1.0), 3))
```

<!-- output -->
```text
P(blocked | is) = 0.5
perplexity on 'the card is blocked': 1.1487
hand check: 0.5 ** (-1/5) = 1.1487
unseen test sentence 'the card is stolen' without smoothing: inf
with add-one smoothing: 3.907
```

By hand: four of the five predictions are certain (probability 1), and `blocked` after `is` has probability 1/2, so the product is 0.5 and perplexity is \(0.5^{-1/5} = 1.1487\): the model is "torn between about 1.15 choices" per token. A test word the model never saw gives probability 0 and an infinite perplexity: that is why **smoothing** (add-k, or in neural models a softmax that never outputs exactly 0) is needed. On the ticket corpus:

```python
train_sents = [" ".join(tokenize(t)) for t in train["text"]]
test_sents = [" ".join(tokenize(t)) for t in test["text"]]
uni_t, bi_t = bigram_counts(train_sents)
vocab_size = len({w for s in train_sents + test_sents for w in s.split()}) + 2
for k in [0.01, 0.1, 1.0]:
    print(f"add-{k}: perplexity train {perplexity(train_sents, uni_t, bi_t, vocab_size, k):.1f} | test {perplexity(test_sents, uni_t, bi_t, vocab_size, k):.1f}")
print("vocabulary size used:", vocab_size, "(a uniform guess over it would give perplexity", vocab_size, ")")
```

<!-- output -->
```text
add-0.01: perplexity train 4.2 | test 165.0
add-0.1: perplexity train 13.2 | test 104.0
add-1.0: perplexity train 57.0 | test 107.9
vocabulary size used: 121 (a uniform guess over it would give perplexity 121 )
```

Training perplexity is far lower than test perplexity: the model memorised bigrams. Among the three values of k, 0.1 gives the lowest test perplexity (104.0), but choosing k by looking at the test set is itself a small leak; choose k on a validation split. Also notice that the best test perplexity (about 104) is not much better than a uniform guess over the vocabulary (121): 24 training sentences teach very little. Perplexity is only comparable between models using **the same tokenization and test set** (a model with a bigger vocabulary predicts different units).

## 2.8 Warnings

### Warning 1: stop-word removal and lowercasing can destroy the meaning

Removing "stop words" (very common words) shrinks the vocabulary, but negation words are on most stop lists.

```python
STOP = {"not", "do", "i", "to", "my", "it", "want", "the", "a"}
def bow_without_stop(text):
    return sorted(Counter(t for t in tokenize(text) if t not in STOP).items())

a = "I want to block my card"
b = "I do not want to block my card"
print(bow_without_stop(a))
print(bow_without_stop(b))
print("identical after stop-word removal:", bow_without_stop(a) == bow_without_stop(b))
```

<!-- output -->
```text
[('block', 1), ('card', 1)]
[('block', 1), ('card', 1)]
identical after stop-word removal: True
```

The two sentences ask for opposite things, and the model sees the same input. Lowercasing has a similar cost: it merges "US" (the country) with "us" (the pronoun), and loses the urgency in "I need help NOW".

```python
for t in ["send dollars to the US", "please send it to us", "I need help NOW", "I need help now"]:
    print(repr(t), "->", tokenize(t), "| shouting:", sum(1 for w in t.split() if w.isupper() and len(w) > 1))
```

<!-- output -->
```text
'send dollars to the US' -> ['send', 'dollars', 'to', 'the', 'us'] | shouting: 1
'please send it to us' -> ['please', 'send', 'it', 'to', 'us'] | shouting: 0
'I need help NOW' -> ['need', 'help', 'now'] | shouting: 1
'I need help now' -> ['need', 'help', 'now'] | shouting: 0
```

Lowercased, "US" and "us" are the same token, and the two "now" sentences are identical to a bag of words. **Fix:** do not remove stop words by default for classification with small models (TF-IDF already down-weights common words); keep negations; add explicit features for what you lowercase away (an upper-case count), or use a cased tokenizer. Decide with a validation score, not by habit.

### Warning 2: fitting the vectorizer on all the data

The idf values come from document counts. If you fit on train + test, information about the test set enters training.

```python
all_vec = Tfidf().fit(tickets["text"])     # wrong: fitted on train AND test
print("vocabulary fitted on everything:", len(all_vec.vocab), "| on train only:", len(vec.vocab))
extra = sorted(set(all_vec.vocab) - set(vec.vocab))
print("tokens that exist only because of the test set:", extra[:12], "(first 12 of " + str(len(extra)) + ")")
print("example idf difference for 'card':", round(float(all_vec.idf[all_vec.index['card']]), 4), "vs", round(float(vec.idf[vec.index['card']]), 4))
```

<!-- output -->
```text
vocabulary fitted on everything: 119 | on train only: 97
tokens that exist only because of the test set: ['an', 'arrive', 'blocked', 'cover', 'days', 'do', 'error', 'failing', 'high', 'keeps', 'know', 'maintenance'] (first 12 of 22)
example idf difference for 'card': 2.1939 vs 2.273
```

The wrong vectorizer knows words that appear only in test tickets, and its idf values use test frequencies. With a small leak the score change may be tiny; with target-aware steps (feature selection, scalers, oversampling, target encoding) it can be large. **Fix:** every step that learns anything (`fit`) sees training data only; put steps in a pipeline and fit the pipeline on train. With cross-validation, refit inside each fold.

### Warning 3: accuracy on imbalanced intents

```python
y_true = np.array([0] * 95 + [1] * 5)       # 95 "card", 5 "fraud"
y_pred = np.zeros(100, dtype=int)             # always predict "card"
print("accuracy of the 'always card' model:", (y_true == y_pred).mean())
rec_fraud = ((y_pred == 1) & (y_true == 1)).sum() / (y_true == 1).sum()
print("recall for fraud:", rec_fraud)
```

<!-- output -->
```text
accuracy of the 'always card' model: 0.95
recall for fraud: 0.0
```

95% accuracy and zero detected fraud. **Fix:** report per-class precision and recall, macro F1, and for rare classes the PR curve and the number of rare examples behind each estimate (Level 3).

### Warning 4: tokenization quirks (one-letter words, apostrophes)

```python
for t in ["I can't log in", "don't block my card", "e-mail 3.5% fee"]:
    print(repr(t), "->", tokenize(t))
```

<!-- output -->
```text
"I can't log in" -> ['can', 'log', 'in']
"don't block my card" -> ['don', 'block', 'my', 'card']
'e-mail 3.5% fee' -> ['mail', 'fee']
```

`can't` becomes `can` (the `t` is dropped as a one-letter token) and `don't` becomes `don`: the negation is lost to the regex, not to a stop list. In the third line `e-mail` loses its `e`, and `3.5%` disappears entirely because its pieces are single characters. The regular expression is a modelling decision; look at the tokens your pipeline actually produces.

## Level 2 self-check

- Can you perform three BPE merges by hand, with a tie-break, and say why BPE has no OOV?
- Can you explain static vs contextual embeddings with the example of one word and two meanings?
- Given a confusion matrix, can you compute per-class precision and recall, macro and micro F1, and say which to report?
- Can you explain entity-level F1 and why token accuracy flatters NER?
- Can you give one example where BLEU/ROUGE score a bad answer higher than a good one?
- Can you compute a perplexity by hand and say why smoothing is needed?

---

# Level 3: Senior / Lead

Goal: language models from n-grams to neural, honest evaluation (leakage, label noise, rare intents, shift), the argument for a baseline before an LLM, and PII.

## 3.1 From n-gram counts to a neural language model

An n-gram model stores a table of counts. Its weakness: every unseen word pair has probability zero (or a crude smoothed value), and it cannot share knowledge between similar words ("blocked" and "frozen"). A **neural language model** replaces the table with a function: each token gets an embedding vector, and a softmax layer turns a combination of the context embeddings into P(next token). Similar tokens get similar vectors, so what is learned about one transfers to the other. Modern LLMs are the same idea at scale: a transformer reads the whole context (not just the previous word) and outputs P(next token); the training loss is the same cross-entropy, and perplexity is its exponential.

Here is the smallest neural LM in NumPy: embed the previous token (dimension 6), apply a softmax over the vocabulary, train by gradient descent on the training sentences. At the start the model is untrained, so its loss must be \(\ln |V|\).

```python
rng = np.random.default_rng(0)
lm_vocab = sorted({w for s in train_sents + test_sents for w in s.split()} | {"<s>", "</s>"})
lidx = {w: i for i, w in enumerate(lm_vocab)}
VL = len(lm_vocab)

def pairs_of(sentences):
    xs, ys = [], []
    for s in sentences:
        toks = ["<s>"] + s.split() + ["</s>"]
        for a, b in zip(toks, toks[1:]):
            xs.append(lidx[a])
            ys.append(lidx[b])
    return np.array(xs), np.array(ys)

xtr_l, ytr_l = pairs_of(train_sents)
xte_l, yte_l = pairs_of(test_sents)

D = 6

def train_lm(epochs, lr=1.0, seed=0):
    r = np.random.default_rng(seed)
    E = r.normal(0, 0.01, (VL, D))
    Wo, bo = np.zeros((D, VL)), np.zeros(VL)
    for _ in range(epochs):
        P = softmax(E[xtr_l] @ Wo + bo)
        G = P.copy()
        G[np.arange(len(ytr_l)), ytr_l] -= 1
        G /= len(ytr_l)
        gE = G @ Wo.T                       # gradient for the input embeddings (computed before Wo changes)
        Wo -= lr * (E[xtr_l].T @ G)
        bo -= lr * G.sum(axis=0)
        np.add.at(E, xtr_l, -lr * gE)
    return E, Wo, bo

def lm_ppl(params, x, y):
    E, Wo, bo = params
    P = softmax(E[x] @ Wo + bo)
    return math.exp(-np.log(P[np.arange(len(y)), y]).mean())

print("vocabulary:", VL, "| ln(V) =", round(math.log(VL), 4))
print("epochs  train_ppl  test_ppl")
for ep in [0, 20, 50, 100, 200, 600]:
    prm = train_lm(ep)
    print(f"{ep:6d}  {lm_ppl(prm, xtr_l, ytr_l):9.1f}  {lm_ppl(prm, xte_l, yte_l):8.1f}")
print("initial loss =", round(math.log(lm_ppl(train_lm(0), xtr_l, ytr_l)), 4), "(must equal ln V)")
```

<!-- output -->
```text
vocabulary: 121 | ln(V) = 4.7958
epochs  train_ppl  test_ppl
     0      121.0     121.0
    20       84.4      91.4
    50       72.1      85.1
   100       67.1      87.4
   200       43.4      93.0
   600        7.7     517.8
initial loss = 4.7958 (must equal ln V)
```

Read the table. At epoch 0 the model is untrained and both perplexities equal the vocabulary size (the loss equals \(\ln V\), the sanity check printed on the last line). Training perplexity keeps falling, while test perplexity first improves and then gets **much worse than a uniform guess**: the model pushes down the probability of every word that never follows anything in the training sentences, and the test sentences contain exactly such words. That is overfitting, and it is why neural LMs use validation-based early stopping, weight decay and (above all) far more data. The mechanism to remember: parameters instead of counts, a softmax that never outputs exactly zero, and a loss that starts at the uniform value and decreases with training. With only the previous token as context and a 6-dimensional embedding this model is basically a compressed bigram table; a transformer swaps the one-token context for attention over the whole text. Both numbers come from tiny data, so treat them as an illustration of the mechanism.

## 3.2 Near-duplicate text leaking across the train/test split

Support text is full of near-duplicates: the same complaint pasted again, templates, quoted replies, forwarded messages. If one copy lands in train and its twin in test, the model can score well by **memorising**, and the score says nothing about new tickets. This is leakage by near-duplicates.

We build a larger synthetic set to show it: each of the 32 tickets becomes a "base", with 12 noisy variants (greeting, sign-off, a dropped word), 384 rows in total. Then split in two ways and train a 1-nearest-neighbour classifier (which is pure memorisation).

```python
rng = np.random.default_rng(7)
prefix = ["", "hi ", "hello ", "please help: "]
suffix = ["", " thanks", " asap", " thank you"]

def make_variant(text):
    words = text.split()
    if len(words) > 4 and rng.random() < 0.3:
        words.pop(int(rng.integers(0, len(words))))
    return rng.choice(prefix) + " ".join(words) + rng.choice(suffix)

rows = []
for base_id, (text, label) in enumerate(TICKETS):
    for _ in range(12):
        rows.append({"base_id": base_id, "text": make_variant(text), "label": label})
big = pd.DataFrame(rows)
print(big.shape)
print(big[big["base_id"] == 0]["text"].head(5).tolist())

def one_nn_accuracy(train_df, test_df):
    v = Tfidf().fit(train_df["text"])
    Xa, Xb = v.transform(train_df["text"]), v.transform(test_df["text"])
    nearest = (Xb @ Xa.T).argmax(axis=1)
    pred = train_df["label"].to_numpy()[nearest]
    return (pred == test_df["label"].to_numpy()).mean(), (Xb @ Xa.T).max(axis=1)

# split A: random rows (what a careless pipeline does)
perm = np.random.default_rng(1).permutation(len(big))
cut = int(0.75 * len(big))
rand_train, rand_test = big.iloc[perm[:cut]], big.iloc[perm[cut:]]

# split B: hold out whole bases (every variant of a ticket goes to the same side)
held_out = {1, 6, 9, 14, 18, 22, 25, 30}          # two or three bases per class
grp_train = big[~big["base_id"].isin(held_out)]
grp_test = big[big["base_id"].isin(held_out)]

acc_rand, maxsim_rand = one_nn_accuracy(rand_train, rand_test)
acc_grp, maxsim_grp = one_nn_accuracy(grp_train, grp_test)
print(f"random split : test rows {len(rand_test)}, 1-NN accuracy {acc_rand:.3f}, median max-similarity to train {np.median(maxsim_rand):.2f}")
print(f"grouped split: test rows {len(grp_test)}, 1-NN accuracy {acc_grp:.3f}, median max-similarity to train {np.median(maxsim_grp):.2f}")
print("share of test rows with a train twin (cosine >= 0.8):", round((maxsim_rand >= 0.8).mean(), 2), "(random) vs", round((maxsim_grp >= 0.8).mean(), 2), "(grouped)")
```

<!-- output -->
```text
(384, 3)
['hello my card was lost please block it thank you', 'please help: my card was lost please block it', 'hi my card was lost please block it thank you', 'please help: my card was please block it', 'please help: my card was lost please block it thank you']
random split : test rows 96, 1-NN accuracy 1.000, median max-similarity to train 0.96
grouped split: test rows 96, 1-NN accuracy 0.677, median max-similarity to train 0.47
share of test rows with a train twin (cosine >= 0.8): 1.0 (random) vs 0.0 (grouped)
```

How to detect this in your own data: compute, for each test item, its highest similarity to any training item; a large mass near 1.0 means leakage. Remedies: group-aware splitting (by customer, thread, template or near-duplicate cluster), deduplicate before splitting (MinHash/LSH at scale, cosine threshold at small scale), and **time-based** splits for anything that will be deployed on future data. Note that the grouped score here is still computed on only a handful of tickets, so it has wide uncertainty.

## 3.3 Label noise and inter-annotator agreement (Cohen's kappa)

Labels are human judgments. Two annotators labelled the same 40 tickets as `card`, `login`, `payment` or `fees`; the table counts how often each pair of labels occurred. If humans disagree, a model cannot be "right" more often than humans agree, so agreement bounds what accuracy means.

**Cohen's kappa** corrects raw agreement for chance:

\[ \kappa = \frac{p_o - p_e}{1 - p_e} \]

where \(p_o\) is the observed agreement (the diagonal share) and \(p_e\) the agreement expected if both annotators labelled at random with their own label frequencies.

```python
cats = ["card", "login", "payment", "fees"]
ann = np.array([
    [9, 0, 1, 0],
    [0, 8, 1, 0],
    [1, 0, 7, 1],
    [0, 0, 2, 10],
])
n_ann = ann.sum()
p_o = np.trace(ann) / n_ann
row_marg, col_marg = ann.sum(axis=1) / n_ann, ann.sum(axis=0) / n_ann
p_e = (row_marg * col_marg).sum()
kappa = (p_o - p_e) / (1 - p_e)
print(pd.DataFrame(ann, index=[f"A:{c}" for c in cats], columns=[f"B:{c}" for c in cats]))
print("items:", n_ann, "| observed agreement p_o =", round(p_o, 3), "| chance agreement p_e =", round(p_e, 3), "| kappa =", round(kappa, 3))
```

<!-- output -->
```text
           B:card  B:login  B:payment  B:fees
A:card          9        0          1       0
A:login         0        8          1       0
A:payment       1        0          7       1
A:fees          0        0          2      10
items: 40 | observed agreement p_o = 0.85 | chance agreement p_e = 0.252 | kappa = 0.799
```

Hand check: the diagonal is 9 + 8 + 7 + 10 = 34 out of 40, so \(p_o = 0.85\). Annotator A's label shares are (10, 9, 9, 12)/40 and B's are (10, 8, 11, 11)/40, so \(p_e = (10 \cdot 10 + 9 \cdot 8 + 9 \cdot 11 + 12 \cdot 11)/1600 = 403/1600 = 0.252\), and \(\kappa = (0.85 - 0.252)/(1 - 0.252) = 0.80\). Rough conventions call values around 0.6-0.8 "substantial" and above 0.8 "almost perfect", but the thresholds are only guidelines.

Kappa is not the same as agreement: when one class dominates, raw agreement is high even for weak annotators.

```python
skew = np.array([
    [90, 3],
    [2, 5],
])
n_s = skew.sum()
po_s = np.trace(skew) / n_s
pe_s = (skew.sum(axis=1) / n_s * skew.sum(axis=0) / n_s).sum()
print("skewed labels: agreement", round(po_s, 3), "| chance agreement", round(pe_s, 3), "| kappa", round((po_s - pe_s) / (1 - pe_s), 3))
```

<!-- output -->
```text
skewed labels: agreement 0.95 | chance agreement 0.861 | kappa 0.64
```

95% agreement sounds excellent, but kappa is only about 0.64 because about 86% agreement would be expected by chance with these label frequencies. What to do with noise in practice: measure agreement before modelling; write labelling guidelines with examples for confusable classes; re-label the disagreements (adjudication); estimate the human ceiling (a model matching human-vs-human agreement is done); look at the model's "errors" on the test set because a share of them are label errors. Never tune hyperparameters on noisy labels until the noise level is known.

## 3.4 Domain and language shift, and evaluation of rare intents

**Shift.** A model trained on last year's English tickets meets new products, slang, typos and Spanish. The first signal is cheap: the **OOV rate**, the share of test tokens not in the training vocabulary.

```python
def oov_rate(vocab_set, texts):
    toks = [t for x in texts for t in tokenize(x)]
    return sum(1 for t in toks if t not in vocab_set) / len(toks)

vocab_set = set(vec.vocab)
shifted = {
    "in-domain test tickets": test["text"].tolist(),
    "new product words": ["my crypto wallet shows a staking error", "the widget on my watch does not sync"],
    "slang and typos": ["cant login lol", "card gone, pls freez it asap", "paymnt stuck again"],
    "Spanish": ["perdi mi tarjeta y necesito bloquearla", "no puedo entrar en la aplicacion"],
}
for name, texts in shifted.items():
    print(f"{name:24s} OOV rate {oov_rate(vocab_set, texts):.2f}")
```

<!-- output -->
```text
in-domain test tickets   OOV rate 0.39
new product words        OOV rate 0.57
slang and typos          OOV rate 0.75
Spanish                  OOV rate 1.00
```

Even the in-domain test tickets have an OOV rate of 0.39, because 24 training tickets give a vocabulary of only 97 words; with realistic training sets that number is much lower, so compare production against the in-domain baseline, not against zero. A TF-IDF model simply ignores unknown words (it sees an almost empty vector), so confident-looking predictions can be based on one or two surviving tokens. Monitor the OOV rate and the share of empty vectors in production; a rise is an early warning of drift (before labels arrive). A multilingual model or a subword tokenizer degrades more gently, but still needs evaluation on the new language.

**Rare intents.** Suppose the held-out set has 5 `fraud` tickets and the model finds 4. Recall is 80%, but how sure are we? The Wilson interval is a standard confidence interval for a proportion:

\[ \frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \quad z = 1.96 \text{ for 95\%.} \]

```python
def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)

for k, n in [(4, 5), (40, 50), (400, 500)]:
    print(f"recall {k}/{n} = {k / n:.2f}, 95% interval {wilson(k, n)}")
```

<!-- output -->
```text
recall 4/5 = 0.80, 95% interval (0.376, 0.964)
recall 40/50 = 0.80, 95% interval (0.67, 0.888)
recall 400/500 = 0.80, 95% interval (0.763, 0.833)
```

The same 80% recall is compatible with anything from about 38% to 96% with 5 examples, and is tight only with hundreds. For rare intents, build a dedicated evaluation set (collect or synthesise rare cases, stratify by class), report counts next to rates, and do not claim an improvement that sits inside the interval.

## 3.5 Baseline before LLM: the argument, with numbers

An LLM can classify tickets with a prompt; so why start with TF-IDF and a linear model?

1. **It sets the bar.** If the baseline gets macro F1 0.88 and the LLM 0.90, the extra two points must justify the cost.
2. **It is cheap, fast and private.** Runs in milliseconds on a CPU, no data leaves your systems, predictions are reproducible.
3. **It debugs your data.** If the baseline is bad, the labels or the split are probably the problem, and a bigger model would hide that.
4. **It gives a fallback** when the LLM service is slow or down.

When does the LLM (or a fine-tuned transformer) win? When there is little labelled data, many categories that change often, long and nuanced text, multilingual input, or when you need free-text generation (a drafted reply), not a label. A middle path: use embeddings plus a linear classifier, or fine-tune a small encoder, or route only the baseline's low-confidence tickets to the larger model.

Cost makes the trade-off concrete. The numbers below are **assumptions for illustration** (not quotes from any provider); replace them with real prices and traffic.

```python
tickets_per_day = 200_000
tokens_in, tokens_out = 150, 5                  # prompt with instructions + ticket, and a one-word label
price_in_per_m, price_out_per_m = 0.50, 1.50    # assumed currency units per million tokens
daily_llm = tickets_per_day * (tokens_in * price_in_per_m + tokens_out * price_out_per_m) / 1_000_000
print("assumed LLM cost per day:", round(daily_llm, 2), "| per year:", round(daily_llm * 365))

low_conf_share = 0.15                           # route only the least confident 15% of tickets to the LLM
daily_hybrid = daily_llm * low_conf_share
print("hybrid (baseline + LLM on 15%):", round(daily_hybrid, 2), "per day | saving per year:", round((daily_llm - daily_hybrid) * 365))
```

<!-- output -->
```text
assumed LLM cost per day: 16.5 | per year: 6022
hybrid (baseline + LLM on 15%): 2.48 per day | saving per year: 5119
```

Say the cost per correct decision, not only the quality: if the LLM adds 2 points of macro F1 and costs one hundred times more, the product owner decides; your job is to provide the numbers and a measured threshold for routing.

## 3.6 PII in text data

Support tickets contain names, card numbers, IBANs, emails, phone numbers and addresses. Before such text reaches a training set, a vector store or a third-party API, it needs a policy: minimise (do you need the raw text?), redact, restrict access, set a retention period, and check legal basis (GDPR). Regular expressions catch structured identifiers; they miss names and free-form addresses, where an NER model plus review is needed.

```python
def luhn_ok(digits):
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        s += d
        alt = not alt
    return s % 10 == 0

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")

def redact(text):
    text = EMAIL.sub("<EMAIL>", text)
    text = IBAN.sub("<IBAN>", text)
    def card_sub(m):
        digits = re.sub(r"\D", "", m.group())
        return "<CARD>" if luhn_ok(digits) else m.group()
    return CARD.sub(card_sub, text)

samples = [
    "my card 4111 1111 1111 1111 was charged twice, mail me at ana.lopez@example.com",
    "refund to ES9121000418450200051332 please, order number 1234567890123",
    "Maria Lopez from Calle Mayor 5 lost her card",
]
for s in samples:
    print(redact(s))
```

<!-- output -->
```text
my card <CARD> was charged twice, mail me at <EMAIL>
refund to <IBAN> please, order number 1234567890123
Maria Lopez from Calle Mayor 5 lost her card
```

The test card number (which passes the Luhn checksum) and the email and IBAN are replaced; the 13-digit order number is left alone because it fails the checksum (this limits false positives). The name and the street address in the last line pass through untouched: **regex redaction is necessary but not sufficient**. Never put raw tickets into prompts for external services unless the contract and the redaction policy allow it, and log the redaction, not the original text.

## 3.7 Warnings

### Warning 1: near-duplicates make the test score meaningless

```python
big_vec_leak = Tfidf().fit(rand_train["text"])
Xa_, Xb_ = big_vec_leak.transform(rand_train["text"]), big_vec_leak.transform(rand_test["text"])
sims = Xb_ @ Xa_.T
print("random-split test rows whose nearest train row has the same base ticket:",
      round(float((rand_train["base_id"].to_numpy()[sims.argmax(axis=1)] == rand_test["base_id"].to_numpy()).mean()), 3))
```

<!-- output -->
```text
random-split test rows whose nearest train row has the same base ticket: 1.0
```

The printed share is the fraction of test rows whose closest training row is a variant of the **same original ticket**. A high value means the test set is mostly a replay of training. **Fix:** split by group (customer, thread, near-duplicate cluster) or by time, then report that score instead.

### Warning 2: the model's tokenizer is not your pipeline's tokenizer

A pretrained model comes with its own tokenizer and vocabulary. Counting tokens, truncating text, or checking for OOV with a different tokenizer gives wrong numbers. Compare three views of the same strings using the BPE we learned in 2.1 (character-level fallbacks) as a stand-in:

```python
texts = ["unblockable", "lowest newest", "e-mail me 50 EUR"]
for t in texts:
    ws = t.split()
    regex = tokenize(t)
    bpe = [piece for w in ws for piece in bpe_encode(w, merges)]
    print(f"{t!r}: whitespace {len(ws)}, regex {len(regex)}, toy BPE {len(bpe)} -> {bpe}")
```

<!-- output -->
```text
'unblockable': whitespace 1, regex 1, toy BPE 11 -> ['u', 'n', 'b', 'lo', 'c', 'k', 'a', 'b', 'l', 'e', '</w>']
'lowest newest': whitespace 2, regex 2, toy BPE 3 -> ['low', 'est</w>', 'newest</w>']
'e-mail me 50 EUR': whitespace 4, regex 4, toy BPE 17 -> ['e', '-', 'm', 'a', 'i', 'l', '</w>', 'm', 'e', '</w>', '5', '0', '</w>', 'E', 'U', 'R', '</w>']
```

The same word `unblockable` is 1 token for whitespace and regex tokenizers and 11 for this toy BPE (which only learned 8 merges on 4 words); `e-mail me 50 EUR` is 4 tokens by whitespace but 17 here, and the regex tokenizer silently drops the `e` of `e-mail`. A production BPE has a far larger vocabulary and will be much less extreme, but the counts still differ. If a model has a context limit of N **its** tokens and you size your text with whitespace words, you will truncate unexpectedly or overflow. Always use the model's own tokenizer for counting, truncation and cost estimates, and version it with the model: changing it silently changes what every input means.

### Warning 3: label noise capped by annotators

```python
rng = np.random.default_rng(3)
true_labels = rng.integers(0, 4, 2000)
noisy = true_labels.copy()
flip = rng.random(2000) < 0.15                       # 15% of labels are wrong
noisy[flip] = (noisy[flip] + rng.integers(1, 4, flip.sum())) % 4
perfect_model = true_labels                           # a model that is always right
print("share of labels that are wrong:", round(flip.mean(), 3))
print("accuracy of a PERFECT model measured against the noisy test labels:", round((perfect_model == noisy).mean(), 3))
```

<!-- output -->
```text
share of labels that are wrong: 0.171
accuracy of a PERFECT model measured against the noisy test labels: 0.829
```

The labels were flipped with probability 0.15 and 17.1% ended up wrong in this sample, so a perfect model scores 0.829 against them. If you do not know the noise level you will chase an impossible number or reject a good model. **Fix:** estimate noise with agreement (3.3), clean the test set first (adjudicate), and compare against the human ceiling.

### Warning 4: raw PII copied into artifacts

```python
log_line = f"classified ticket: {samples[0]!r} -> card"
print(log_line)
```

<!-- output -->
```text
classified ticket: 'my card 4111 1111 1111 1111 was charged twice, mail me at ana.lopez@example.com' -> card
```

The log now contains a full card number and an email. **Fix:** redact before logging, keep ticket ids in logs rather than text, and apply the same policy to training exports, evaluation sheets and screenshots.

## Level 3 self-check

- Can you explain what a neural LM changes compared with an n-gram table, and what the starting loss should be?
- Can you describe how near-duplicates leak and how you would detect and prevent it?
- Can you compute Cohen's kappa and say why it differs from raw agreement?
- Can you argue for a TF-IDF baseline before an LLM, name when the LLM wins, and give a cost estimate?
- Can you explain why a rare-intent recall needs a confidence interval?
- Can you list what you would do about PII in a text pipeline?

---

# Say it out loud (60-90 seconds)

"For routing support tickets I would start with a baseline: lowercase, tokenize, TF-IDF fitted on the training split only, and a linear model such as logistic regression. It trains in seconds, it is easy to explain, and it gives me the number any bigger model has to beat. I would split by customer or by time so near-duplicate tickets do not sit on both sides, and I would check that with a nearest-neighbour similarity histogram. I would not quote accuracy: with imbalanced intents I would report per-class precision and recall and macro F1, with confidence intervals for the rare classes, and look at the confusion matrix. I would measure annotator agreement with Cohen's kappa to know the ceiling. For extraction tasks like amounts and names I would use entity-level F1, not token accuracy. I would warn that BLEU and ROUGE measure overlap, not meaning, so for generated text I would add human or grounded checks. Then I would ask what an LLM adds for the confusions that remain, estimate its cost per ticket, and consider routing only low-confidence tickets to it. Throughout I would redact PII and use the model's own tokenizer."

---

# Practice ladder

Every exercise defines its own data. Try it first, then open the solution.

## Easy 1: tokenize and count

Tokenize the three texts below with the lesson's rule (lowercase, tokens of two or more word characters), build the vocabulary, and print the count matrix. Verify that the sum of each row equals the number of tokens.

<details><summary>Solution</summary>

```python
ex1_docs = ["Card blocked, card lost!", "Lost password", "Fee on card"]
ex1_tokens = [tokenize(d) for d in ex1_docs]
ex1_vocab = sorted({t for ts in ex1_tokens for t in ts})
ex1_counts = np.array([[ts.count(w) for w in ex1_vocab] for ts in ex1_tokens])
print(ex1_vocab)
print(ex1_counts)
assert ex1_counts.sum(axis=1).tolist() == [len(ts) for ts in ex1_tokens]
assert ex1_vocab == ["blocked", "card", "fee", "lost", "on", "password"]
assert ex1_counts[0, ex1_vocab.index("card")] == 2     # "card" appears twice in the first text
```

<!-- output -->
```text
['blocked', 'card', 'fee', 'lost', 'on', 'password']
[[1 2 0 1 0 0]
 [0 0 0 1 0 1]
 [0 1 1 0 1 0]]
```

</details>

## Easy 2: cosine similarity by hand

Compute the cosine similarity between `a = (1, 2, 0)` and `b = (2, 0, 1)` by hand and with NumPy, and then say which of `b` or `c = (1, 3, 0)` is closer to `a`.

<details><summary>Solution</summary>

```python
a = np.array([1.0, 2.0, 0.0])
b = np.array([2.0, 0.0, 1.0])
c = np.array([1.0, 3.0, 0.0])
cosine = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
print("cos(a, b) =", round(cosine(a, b), 4), "| cos(a, c) =", round(cosine(a, c), 4))
# by hand: a.b = 1*2 + 2*0 + 0*1 = 2; |a| = sqrt(5), |b| = sqrt(5); cos = 2/5 = 0.4
assert abs(cosine(a, b) - 0.4) < 1e-12
assert cosine(a, c) > cosine(a, b)      # c points in almost the same direction as a
```

<!-- output -->
```text
cos(a, b) = 0.4 | cos(a, c) = 0.9899
```

</details>

## Medium 1: idf by hand, and the cost of fitting on all data

For the four documents below, compute the idf of `refund` with the formula \(\ln((1+n)/(1+df)) + 1\) using only the first three documents (train), then using all four (train + test). Show the value changes, and explain in a comment why that is leakage.

<details><summary>Solution</summary>

```python
ex3_docs = ["refund my payment", "payment failed", "reset password", "refund refund please"]
def idf_of(term, docs):
    n = len(docs)
    df = sum(1 for d in docs if term in tokenize(d))
    return math.log((1 + n) / (1 + df)) + 1

idf_train = idf_of("refund", ex3_docs[:3])
idf_all = idf_of("refund", ex3_docs)
print(round(idf_train, 4), round(idf_all, 4))
# train only: n=3, df=1 -> ln(4/2) + 1 = 1.6931 ; all data: n=4, df=2 -> ln(5/3) + 1 = 1.5108
assert abs(idf_train - (math.log(2) + 1)) < 1e-12
assert abs(idf_all - (math.log(5 / 3) + 1)) < 1e-12
# leakage: the "all data" value uses the test document's content, which is unavailable at training time.
```

<!-- output -->
```text
1.6931 1.5108
```

</details>

## Medium 2: macro vs micro F1

A 3-class classifier has the confusion matrix below (rows true, columns predicted). Compute accuracy, per-class F1, macro F1 and weighted F1, and state which number you would quote to a product owner who cares about the smallest class.

<details><summary>Solution</summary>

```python
ex4_cm = np.array([
    [50, 5, 0],
    [4, 30, 1],
    [3, 2, 5],
])
ex4_tp = np.diag(ex4_cm).astype(float)
ex4_p = ex4_tp / ex4_cm.sum(axis=0)
ex4_r = ex4_tp / ex4_cm.sum(axis=1)
ex4_f1 = 2 * ex4_p * ex4_r / (ex4_p + ex4_r)
ex4_acc = ex4_tp.sum() / ex4_cm.sum()
ex4_macro = ex4_f1.mean()
ex4_weighted = (ex4_f1 * ex4_cm.sum(axis=1)).sum() / ex4_cm.sum()
print("per-class F1:", ex4_f1.round(3), "| accuracy", round(ex4_acc, 3), "| macro", round(ex4_macro, 3), "| weighted", round(ex4_weighted, 3))
assert abs(ex4_acc - 85 / 100) < 1e-12
assert ex4_macro < ex4_acc                 # the weak small class pulls macro F1 below accuracy
# quote macro F1 (and the small class's own recall: 5/10 = 0.5): accuracy hides the weak third class
assert abs(ex4_r[2] - 0.5) < 1e-12
```

<!-- output -->
```text
per-class F1: [0.893 0.833 0.625] | accuracy 0.85 | macro 0.784 | weighted 0.845
```

</details>

## Senior 1: BPE by hand and in code

Corpus: `hug` 10, `pug` 5, `pun` 12, `bun` 4, `hugs` 5 (each with an end marker `</w>`). Perform the first three merges with the tie-break "highest count, then smallest pair", predict them by hand, and verify with the lesson's helper functions.

<details><summary>Solution</summary>

```python
ex5_words = {"hug": 10, "pug": 5, "pun": 12, "bun": 4, "hugs": 5}
ex5_corpus = {tuple(w) + ("</w>",): f for w, f in ex5_words.items()}
ex5_state, ex5_merges = dict(ex5_corpus), []
for _ in range(3):
    counts_ = get_pair_counts(ex5_state)
    top = max(counts_.values())
    pair = min(p for p, c in counts_.items() if c == top)
    ex5_merges.append((pair, top))
    ex5_state = merge_pair(ex5_state, pair)
print(ex5_merges)
# by hand: (u, g) = hug 10 + pug 5 + hugs 5 = 20 is the top pair -> "ug"
# next: (n, </w>) = pun 12 + bun 4 = 16 and (u, n) = 16 tie; ('n', '</w>') is the smaller pair -> "n</w>"
# then (u, n</w>) = 16 is still the top pair
assert ex5_merges == [(("u", "g"), 20), (("n", "</w>"), 16), (("u", "n</w>"), 16)]
print(list(ex5_state))
```

<!-- output -->
```text
[(('u', 'g'), 20), (('n', '</w>'), 16), (('u', 'n</w>'), 16)]
[('h', 'ug', '</w>'), ('p', 'ug', '</w>'), ('p', 'un</w>'), ('b', 'un</w>'), ('h', 'ug', 's', '</w>')]
```

After `ug` exists, `pug` is `p ug </w>`, so the pair `p u` only occurs in `pun` (12). The other competitors are `u n` (pun 12 + bun 4 = 16) and `n </w>` (pun 12 + bun 4 = 16). The tie between `u n` and `n </w>` is broken by the smaller pair, `n </w>`. Then `u n</w>` (16) is next. The final state shows `pun` and `bun` ending in `un</w>` and `hug`, `pug`, `hugs` containing `ug`.

</details>

## Senior 2: kappa, and what it means for the model

Two annotators labelled 50 tickets as `urgent` or `normal`: both urgent 8, A urgent and B normal 4, A normal and B urgent 2, both normal 36. Compute observed agreement and Cohen's kappa. A model scores 0.88 accuracy against annotator A's labels; comment on what that means.

<details><summary>Solution</summary>

```python
ex6 = np.array([[8, 4], [2, 36]])            # rows A: urgent, normal ; columns B: urgent, normal
n6 = ex6.sum()
po6 = np.trace(ex6) / n6
pe6 = (ex6.sum(axis=1) / n6 * ex6.sum(axis=0) / n6).sum()
kappa6 = (po6 - pe6) / (1 - pe6)
print("p_o:", round(po6, 3), "p_e:", round(pe6, 3), "kappa:", round(kappa6, 3))
assert abs(po6 - 0.88) < 1e-12
# marginals: A urgent 12/50, B urgent 10/50 -> p_e = 0.24*0.20 + 0.76*0.80 = 0.048 + 0.608 = 0.656
assert abs(pe6 - 0.656) < 1e-12
assert abs(kappa6 - (0.88 - 0.656) / (1 - 0.656)) < 1e-12
```

<!-- output -->
```text
p_o: 0.88 p_e: 0.656 kappa: 0.651
```

Observed agreement is 0.88, but a large share of that is expected by chance because most tickets are normal; kappa is about 0.65. A model scoring 0.88 against annotator A's labels is as good as a second human annotator by raw agreement, i.e. at the human ceiling, so the remaining 12% of "errors" cannot be separated from label disagreement without better labels. The sensible next step is to adjudicate the disagreements, then re-evaluate.

</details>

## Explain it to an interviewer

"Our new ticket classifier gets 97% accuracy offline and 80% in production. What could explain the gap, and how do you investigate?" Answer in 6-8 sentences, covering leakage, shift, label noise and metrics.

<details><summary>Solution</summary>

Model answer: "A 17-point gap usually means the offline number was optimistic or the world changed, so I would check both. First, leakage: were near-duplicate tickets, the same customer, or the same thread on both sides of the split? I would compute each test item's highest similarity to the training set; many values near 1 means the test set was a replay of training, and I would redo the split by group or by time. Second, was anything fitted on all data, such as the vectorizer, a scaler or a feature selector? Third, shift: I would compare the OOV rate and the class mix of production versus the test set, and look at new products, languages and slang. Fourth, labels: production feedback may come from a different process than the annotators, so I would compare agreement and adjudicate a sample. Fifth, the metric: 97% accuracy can hide a weak rare class, so I would look at per-class recall and macro F1 in both places. I would then fix the evaluation first, so that the offline number predicts production, and only afterwards consider a bigger model."

</details>

---

# Cheat sheet

**Pipeline:** tokenize -> vocabulary -> counts (BoW) -> TF-IDF -> cosine / linear model. Fit every learned step on train only.

**TF-IDF (smooth):** idf = ln((1+n)/(1+df)) + 1; weight = count * idf; L2-normalise rows. Cosine similarity = dot product of unit vectors.

**Baselines:** nearest centroid (average class vector), softmax regression. Initial loss = ln(#classes); if not, you have a bug.

**BPE:** characters + `</w>`; repeatedly merge the most frequent adjacent pair (deterministic tie-break); encode by replaying merges; no OOV; vocabulary size trades sequence length against table size.

**Embeddings:** static = one vector per word (co-occurrence -> PPMI -> SVD, word2vec/GloVe idea); contextual = vector depends on the sentence (transformers); sentence embeddings for retrieval with the same model for query and documents.

**Tasks and metrics:** classification (macro F1, per-class P/R), NER (entity-level F1 with exact span), retrieval (recall@k, MRR), summarization/translation (BLEU/ROUGE weak; add human or grounded checks), language modelling (perplexity: exp of mean negative log-prob; compare only with same tokenization and test set).

**Macro vs micro F1:** micro = pooled (accuracy for single-label), macro = mean per class. Rare classes -> macro, with per-class numbers and counts.

**Leakage:** near-duplicates across the split, fitting on all data, future information. Group or time-based splits; check max similarity of test to train.

**Labels:** Cohen's kappa = (p_o - p_e) / (1 - p_e); high raw agreement can hide low kappa; the human ceiling bounds accuracy.

**Rare intents:** report counts and a confidence interval (Wilson); build a dedicated evaluation set.

**Baseline before LLM:** sets the bar, cheap, private, debugs data, fallback. LLM wins with little data, many changing classes, nuanced or multilingual text, generation. Hybrid: route low-confidence tickets. Quote cost per correct decision.

**Preprocessing damage:** stop-word removal drops "not"; lowercasing merges "US"/"us" and hides "NOW"; regex tokenizers can turn `don't` into `don`.

**PII:** minimise, redact (regex + Luhn for cards; NER for names), restrict, set retention, redact before logging.

**Optional sklearn:** `make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))` fitted on train only (not executed here).
