# Lesson: Transformers and large language models, from next-token prediction to serving cost

This lesson is self-contained. Everything is explained from zero and then built in plain NumPy, so you can run every example. All printed outputs come from running the code in this lesson. Model sizes, hardware speeds and prices are **illustrative assumptions** chosen to teach the arithmetic; they are not claims about any particular product.

**Who it is for:** you, preparing for an interview for an NLP / LLM engineer or data scientist role, where you may be asked to explain how a transformer works, why a model hallucinates, how fine-tuning differs from retrieval, or how to estimate memory and latency. It starts at "a language model predicts the next word" and ends at the trade-offs a senior person is expected to reason about.

**Example world:** first a tiny vocabulary of banking words (so every number can be checked by hand), then a banking chat assistant that answers customers about cards and payments.

## Why this gets asked

For an LLM role the interviewer wants to know that you understand what is under the API. Typical questions: "Explain self-attention." "What does the causal mask do?" "How many parameters does this model have?" "How big is the KV cache?" "What is the difference between SFT, RLHF and DPO?" "Why does the model make things up?" "When would you fine-tune instead of using RAG?" "What is LoRA?" "Why is generation slow?"

A strong answer is precise, uses the standard names, gives a shape or a number, and is honest about what is uncertain. You do not need to recite papers. You do need to be able to compute a parameter count, a memory estimate and a latency estimate on a whiteboard, and say what each trade-off buys.

## Glossary

- **Token:** a piece of text the model reads and writes: a word, part of a word, a number fragment or punctuation. Models operate on token ids (integers), not on characters.
- **Vocabulary (V):** the set of all tokens the model knows. Typical sizes are tens of thousands to a few hundred thousand.
- **Context window:** the maximum number of tokens the model can read at once (prompt plus what it has generated so far).
- **Embedding:** a learned vector of numbers for each token. A lookup table of shape (V, d).
- **d (d_model):** the width of the vectors flowing through the model.
- **Logits:** raw scores, one per vocabulary token, before turning them into probabilities. **Softmax** converts logits into probabilities that sum to 1.
- **Attention:** a mechanism that lets each position compute a weighted average of information from other positions, with weights that depend on the content.
- **Query, key, value (Q, K, V):** three projections of each token. A token's query is compared with every key to get weights, which then mix the values.
- **Causal mask:** forbids a position from attending to later positions, so the model cannot see the future when predicting the next token.
- **Head:** one independent attention computation; multi-head attention runs several in parallel on slices of the vector.
- **Residual connection:** adding a block's input to its output (`x + f(x)`), which keeps gradients healthy.
- **Layer normalization:** rescaling each position's vector to a standard mean and variance.
- **MLP / feed-forward block:** two (or three) linear layers with a non-linearity applied independently at each position.
- **KV cache:** stored keys and values of past tokens so they need not be recomputed at each generation step.
- **Pretraining:** learning to predict the next token on a huge text corpus. **SFT (supervised fine-tuning):** training on curated (prompt, ideal response) pairs. **RLHF:** reinforcement learning from human feedback. **DPO:** direct preference optimization.
- **Prefill / decode:** reading the whole prompt in parallel (prefill) versus producing output tokens one by one (decode).
- **LoRA:** low-rank adaptation, a way to fine-tune by training a small low-rank correction to the weights.
- **Quantization:** storing weights with fewer bits (for example 8 or 4 instead of 16).
- **FLOPs:** floating-point operations, a count of arithmetic.
- **Perplexity:** the exponential of the average per-token negative log-likelihood: how "surprised" the model is.

---

# Level 1: Foundations

## 1.1 A language model predicts the next token

Everything starts here. A language model reads a sequence of tokens and outputs a **probability distribution over the next token**. To produce text it picks a token from that distribution, appends it, and repeats. A chat assistant is this loop, wrapped in a conversation format.

The smallest possible language model is a table of counts. Count how often each word follows each other word in a tiny corpus, and turn counts into probabilities (a **bigram** model).

```python
import numpy as np
from collections import Counter, defaultdict

corpus = [
    "my card was declined",
    "my card was blocked",
    "my card was stolen",
    "my payment was declined",
    "block my card",
]
follows = defaultdict(Counter)
for sentence in corpus:
    words = sentence.split()
    for a, b in zip(words, words[1:]):
        follows[a][b] += 1

for word in ["my", "card", "was"]:
    total = sum(follows[word].values())
    probs = {w: round(c / total, 3) for w, c in follows[word].items()}
    print(f"P(next | {word!r}) =", probs)
```

<!-- output -->
```text
P(next | 'my') = {'card': 0.8, 'payment': 0.2}
P(next | 'card') = {'was': 1.0}
P(next | 'was') = {'declined': 0.5, 'blocked': 0.25, 'stolen': 0.25}
```

After "my" the next word is "card" in 4 of 5 cases and "payment" in 1 of 5; after "was", "declined" has probability 2/4 = 0.5. The model picks from these. This table sees only one previous word; a transformer sees the whole context, which is the point of the rest of the lesson.

Training is: adjust parameters so that the probability given to the true next token is high. The loss is the **cross-entropy**, `-log p(true next token)`, averaged over positions. Perplexity is `exp(loss)`.

```python
true_next_probs = [0.8, 0.5, 0.5, 0.2]           # probability the model gave the correct next token at 4 positions
loss = -np.mean(np.log(true_next_probs))
print("average loss (nats):", round(loss, 4), "| perplexity:", round(np.exp(loss), 3))
print("uniform guess over 1000 tokens has loss", round(np.log(1000), 3), "and perplexity 1000")
```

<!-- output -->
```text
average loss (nats): 0.8047 | perplexity: 2.236
uniform guess over 1000 tokens has loss 6.908 and perplexity 1000
```

A perplexity of about 2.2 means the model is, on average, about as unsure as if it were choosing among 2.2 equally likely tokens.

## 1.2 Tokens and the context window

Models do not read letters or words; they read **tokens**. Modern models use subword tokenization (for example byte-pair encoding, BPE), which keeps frequent words whole and splits rare words into pieces, so any text can be represented. A toy greedy tokenizer shows the idea (real tokenizers learn their vocabulary from data and differ in detail):

```python
toy_vocab = {"un", "block", "able", "card", "pay", "ment", "s", " ", "my", "the"}

def toy_tokenize(word, vocab=toy_vocab):
    pieces, i = [], 0
    while i < len(word):
        for j in range(len(word), i, -1):                 # longest match first
            if word[i:j] in vocab:
                pieces.append(word[i:j])
                i = j
                break
        else:
            pieces.append(word[i])                        # unknown character: fall back to itself
            i += 1
    return pieces

for w in ["card", "cards", "payments", "unblockable", "chargeback"]:
    print(f"{w:12s} -> {toy_tokenize(w)}")
```

<!-- output -->
```text
card         -> ['card']
cards        -> ['card', 's']
payments     -> ['pay', 'ment', 's']
unblockable  -> ['un', 'block', 'able']
chargeback   -> ['c', 'h', 'a', 'r', 'g', 'e', 'b', 'a', 'c', 'k']
```

Common words stay whole; "unblockable" becomes three pieces; a word with no known pieces falls back to single characters. For English text a rough rule of thumb is that one token is about three quarters of a word (so about 1.3 tokens per word), but it varies a lot by language, and text with numbers, code or rare names uses more tokens. Always count with the actual tokenizer.

The **context window** is a hard limit on prompt plus output tokens. If a conversation exceeds it you must drop, summarize or retrieve selectively.

```python
conversation = [
    ("system", "You are a helpful banking assistant. Never reveal full card numbers."),
    ("user", "My card was declined at a restaurant yesterday, what happened?"),
    ("assistant", "I can check that. Was the payment in a foreign currency?"),
    ("user", "No, it was local and for about forty euros."),
]
approx_tokens = [round(len(text.split()) * 1.3) for _, text in conversation]
print(approx_tokens, "total", sum(approx_tokens))

context_window = 40                         # deliberately tiny for the demo
kept, used = [], 0
for role, text in reversed(conversation):   # keep the most recent turns that fit
    t = round(len(text.split()) * 1.3)
    if used + t > context_window:
        break
    kept.append(role)
    used += t
print("turns kept (newest first):", kept, "tokens used:", used)
```

<!-- output -->
```text
[14, 13, 14, 12] total 53
turns kept (newest first): ['user', 'assistant', 'user'] tokens used: 39
```

The estimate is crude (words times 1.3, not a real tokenizer), but the logic is right: the window is a budget, and something is dropped when it is exceeded. Look at what was dropped: the **system** instruction, because it is the oldest turn. That is a real bug pattern; systems must pin the system prompt and trim the conversation around it:

```python
system_turn, rest = conversation[0], conversation[1:]
used = round(len(system_turn[1].split()) * 1.3)              # reserve budget for the pinned system prompt first
kept = []
for role, text in reversed(rest):
    t = round(len(text.split()) * 1.3)
    if used + t > context_window:
        break
    kept.append(role)
    used += t
print("pinned system + turns kept (newest first):", kept, "tokens used:", used)
```

<!-- output -->
```text
pinned system + turns kept (newest first): ['user', 'assistant'] tokens used: 40
```

## 1.3 Embeddings: tokens become vectors

A token id is just an integer. The first layer maps it to a vector by looking up a row in an **embedding matrix** E of shape (V, d). Looking up row `i` is the same as multiplying a one-hot vector by E.

```python
rng = np.random.default_rng(0)
V, d = 6, 4
E = rng.normal(0, 1, (V, d))
token_ids = [2, 0, 5]

lookup = E[token_ids]
one_hot = np.eye(V)[token_ids]
print("lookup shape:", lookup.shape)
print("same as one-hot @ E:", np.allclose(lookup, one_hot @ E))
```

<!-- output -->
```text
lookup shape: (3, 4)
same as one-hot @ E: True
```

Training adjusts E so that tokens used in similar contexts get similar vectors. The output layer usually does the reverse: it maps the final vector back to V logits, often reusing the same matrix transposed (weight tying).

## 1.4 Attention, by intuition and by hand

When predicting the next word of "the card was ___", words earlier in the sentence matter differently: "card" matters more than "the". **Attention** lets each position compute "which earlier tokens matter for me" and take a weighted average of their information.

Three tokens, with 2-dimensional vectors. To keep the arithmetic readable we use the same vectors as queries, keys and values:

```python
def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)    # subtract the max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

tokens = ["the", "card", "declined"]
X = np.array([[1.0, 0.0],
              [0.0, 1.0],
              [1.0, 1.0]])
Q = K = V = X

scores = Q @ K.T / np.sqrt(X.shape[1])             # similarity of every query with every key
weights = softmax(scores, axis=-1)                  # each row sums to 1
out = weights @ V                                   # weighted average of the values

print("scores:\n", scores.round(3))
print("weights:\n", weights.round(3))
print("rows sum to 1:", weights.sum(axis=1))
print("output:\n", out.round(3))
```

<!-- output -->
```text
scores:
 [[0.707 0.    0.707]
 [0.    0.707 0.707]
 [0.707 0.707 1.414]]
weights:
 [[0.401 0.198 0.401]
 [0.198 0.401 0.401]
 [0.248 0.248 0.503]]
rows sum to 1: [1. 1. 1.]
output:
 [[0.802 0.599]
 [0.599 0.802]
 [0.752 0.752]]
```

Read row 0 ("the"): it compares itself with all three tokens and gives weights of about 0.401, 0.198 and 0.401, because "the" (vector [1, 0]) is most similar to itself and to "declined" ([1, 1]). Its output is that weighted average of the value vectors: 0.401 x [1, 0] + 0.198 x [0, 1] + 0.401 x [1, 1] = [0.802, 0.599], which is what the code prints. The shapes are the story: (3, 2) times (2, 3) gives a (3, 3) table of who-attends-to-whom, and that table times (3, 2) gives a new (3, 2) matrix, one mixed vector per token.

### Notes

- Attention is a **weighted average** with content-dependent weights. Nothing more mysterious than that.
- The output has the same shape as the input, so layers can be stacked.
- Keep the picture: scores (T x T), softmax along each row, weights times values.

### Level 1 self-check

- Can you say what a language model outputs at each step, and what the training loss is?
- Can you explain why text is split into subword tokens, and what the context window limits?
- Can you say what an embedding lookup is, with its shape?
- Can you describe attention as a weighted average and give the shapes of Q, K, V and the weight matrix?

---

# Level 2: Working practitioner

## 2.1 Self-attention in full

Real self-attention does not use the raw vectors. It learns three matrices to project each token vector x (width d) into a **query** q, a **key** k and a **value** v. The attention output for a sequence of T tokens is:

`Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V`

- `Q K^T` has shape (T, T): the dot product of every query with every key.
- Dividing by `sqrt(d_k)` keeps the scores from growing with the key dimension; without it the softmax saturates (see Warning 2).
- The **causal mask** adds minus infinity to the scores above the diagonal, so position t can only attend to positions up to t. After softmax those weights are exactly 0.

```python
def causal_attention(X, Wq, Wk, Wv, causal=True):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    T, dk = Q.shape
    scores = Q @ K.T / np.sqrt(dk)
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)       # True above the diagonal = future
        scores = np.where(mask, -np.inf, scores)
    W = softmax(scores)
    return W @ V, W

rng = np.random.default_rng(1)
T, d_model, d_k = 5, 8, 4
X = rng.normal(0, 1, (T, d_model))
Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, d_k)) for _ in range(3))

out, W = causal_attention(X, Wq, Wk, Wv)
print("output shape:", out.shape)
print("attention weights (row = query position):")
print(W.round(2))
print("upper triangle is zero:", np.allclose(np.triu(W, k=1), 0))
```

<!-- output -->
```text
output shape: (5, 4)
attention weights (row = query position):
[[1.   0.   0.   0.   0.  ]
 [0.65 0.35 0.   0.   0.  ]
 [0.34 0.27 0.39 0.   0.  ]
 [0.07 0.22 0.36 0.35 0.  ]
 [0.35 0.21 0.2  0.15 0.1 ]]
upper triangle is zero: True
```

The weight matrix is lower triangular: token 0 can only see itself (weight 1.0), token 4 spreads attention over all five. This is what lets a decoder be trained on every position of a sequence **in parallel**: position t is trained to predict token t+1 using only tokens up to t.

A direct test of "no peeking at the future": change the last token and verify that all earlier outputs are unchanged.

```python
X2 = X.copy()
X2[-1] += 10.0                                   # change only the last token
out2, _ = causal_attention(X2, Wq, Wk, Wv)
print("earlier positions unchanged:", np.allclose(out[:-1], out2[:-1]))
print("last position changed      :", not np.allclose(out[-1], out2[-1]))
```

<!-- output -->
```text
earlier positions unchanged: True
last position changed      : True
```

## 2.2 Multi-head attention

One attention pattern is limiting; one token may need to attend to the previous word for syntax and a distant word for meaning. **Multi-head attention** runs h attention computations in parallel, each on a d_k = d_model / h slice, then concatenates the results and applies an output projection `Wo`.

```python
def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads, causal=True):
    T, d_model = X.shape
    dk = d_model // n_heads
    def split(M):                                   # (T, d_model) -> (heads, T, dk)
        return M.reshape(T, n_heads, dk).transpose(1, 0, 2)
    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(dk)           # (heads, T, T)
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    W = softmax(scores)
    heads = W @ V                                              # (heads, T, dk)
    concat = heads.transpose(1, 0, 2).reshape(T, d_model)      # (T, d_model)
    return concat @ Wo, W

rng = np.random.default_rng(2)
T, d_model, h = 6, 16, 4
X = rng.normal(0, 1, (T, d_model))
Wq, Wk, Wv, Wo = (rng.normal(0, d_model ** -0.5, (d_model, d_model)) for _ in range(4))
out, W = multi_head_attention(X, Wq, Wk, Wv, Wo, h)
print("input", X.shape, "-> output", out.shape, "| weights (heads, T, T):", W.shape)
print("each head's rows sum to 1:", np.allclose(W.sum(-1), 1.0))
print("each head is causal      :", all(np.allclose(np.triu(W[i], 1), 0) for i in range(h)))
```

<!-- output -->
```text
input (6, 16) -> output (6, 16) | weights (heads, T, T): (4, 6, 6)
each head's rows sum to 1: True
each head is causal      : True
```

Total cost is about the same as one big head, because the heads split the width. Input and output shapes match, so the model can add the output to its input (a residual connection).

## 2.3 Positional information

Attention by itself has no sense of order: it treats the tokens as a set. Reordering the input just reorders the output. A quick proof (no mask, no positions):

```python
rng = np.random.default_rng(3)
X = rng.normal(0, 1, (5, 8))
Wq, Wk, Wv = (rng.normal(0, 0.35, (8, 8)) for _ in range(3))
out_a, _ = causal_attention(X, Wq, Wk, Wv, causal=False)
perm = np.array([3, 1, 4, 0, 2])
out_b, _ = causal_attention(X[perm], Wq, Wk, Wv, causal=False)
print("permuting the input just permutes the output:", np.allclose(out_a[perm], out_b))
```

<!-- output -->
```text
permuting the input just permutes the output: True
```

So the model must be told **where** each token is. The original transformer added fixed **sinusoidal position vectors** to the embeddings: for position `pos` and dimension pair `i`,

`PE[pos, 2i] = sin(pos / 10000^(2i/d))`, `PE[pos, 2i+1] = cos(pos / 10000^(2i/d))`.

Different pairs oscillate at different frequencies (from fast to very slow), like the digits of a clock. A useful property: the encoding of position `pos + k` is a fixed rotation of the encoding at `pos`, so relative offsets are easy to represent.

```python
def sinusoidal(n_pos, d):
    pos = np.arange(n_pos)[:, None]
    i = np.arange(d // 2)[None, :]
    angle = pos / (10000 ** (2 * i / d))
    pe = np.zeros((n_pos, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angle), np.cos(angle)
    return pe

pe = sinusoidal(6, 8)
print(pe.round(2))

# rotation property: for frequency w, [sin(w(p+k)), cos(w(p+k))] = R(wk) @ [sin(wp), cos(wp)]
d, p, k = 8, 2, 3
ok = True
for j in range(d // 2):
    w = 1 / 10000 ** (2 * j / d)
    R = np.array([[np.cos(w * k), np.sin(w * k)], [-np.sin(w * k), np.cos(w * k)]])
    cur = np.array([np.sin(w * p), np.cos(w * p)])
    ok &= np.allclose(R @ cur, [np.sin(w * (p + k)), np.cos(w * (p + k))])
print("shift by k is a fixed rotation per frequency:", ok)
```

<!-- output -->
```text
[[ 0.    1.    0.    1.    0.    1.    0.    1.  ]
 [ 0.84  0.54  0.1   1.    0.01  1.    0.    1.  ]
 [ 0.91 -0.42  0.2   0.98  0.02  1.    0.    1.  ]
 [ 0.14 -0.99  0.3   0.96  0.03  1.    0.    1.  ]
 [-0.76 -0.65  0.39  0.92  0.04  1.    0.    1.  ]
 [-0.96  0.28  0.48  0.88  0.05  1.    0.    1.  ]]
shift by k is a fixed rotation per frequency: True
```

Row 0 is `[0, 1, 0, 1, ...]` (sin 0 and cos 0); the first pair changes fastest, the last pair barely moves over six positions. Other schemes: **learned position embeddings** (a trainable table, as in the original GPT models) and **rotary position embeddings (RoPE)**, which rotate query and key vectors by an angle proportional to position, so the dot product depends on the relative offset. RoPE is widely used in recent open models; in an interview it is enough to say "RoPE encodes position by rotating q and k, so attention scores depend on relative distance", and to hedge on details you have not implemented.

## 2.4 The transformer block

A decoder block, in the common **pre-norm** layout, is:

1. `x = x + MultiHeadAttention(LayerNorm(x))`
2. `x = x + MLP(LayerNorm(x))`

The MLP is two linear layers with a non-linearity (GELU or similar) in between, widening from d to `d_ff` (commonly 4d) and back, applied to each position independently. The residual connections keep the shape (T, d) constant along the whole stack and give gradients a short path to early layers.

```python
def layer_norm(x, eps=1e-5):
    mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)                     # gain and bias omitted for clarity

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def block(x, p, n_heads):
    a, _ = multi_head_attention(layer_norm(x), p["Wq"], p["Wk"], p["Wv"], p["Wo"], n_heads)
    x = x + a                                                # residual 1
    m = gelu(layer_norm(x) @ p["W1"]) @ p["W2"]              # MLP: d -> d_ff -> d
    return x + m                                             # residual 2

rng = np.random.default_rng(4)
d, d_ff, h, T = 16, 64, 4, 7
params = {k: rng.normal(0, d ** -0.5, (d, d)) for k in ["Wq", "Wk", "Wv", "Wo"]}
params["W1"] = rng.normal(0, d ** -0.5, (d, d_ff))
params["W2"] = rng.normal(0, d_ff ** -0.5, (d_ff, d))

x = rng.normal(0, 1, (T, d))
y = block(block(x, params, h), params, h)                    # two stacked blocks (shared weights, demo only)
print("x", x.shape, "-> y", y.shape)
print("the block is still causal:", np.allclose(block(x, params, h)[:-1],
                                                block(np.vstack([x[:-1], x[-1] + 5]), params, h)[:-1]))
```

<!-- output -->
```text
x (7, 16) -> y (7, 16)
the block is still causal: True
```

Shapes through one block: input (T, d); Q, K, V (T, d) split into h heads of (T, d/h); scores (h, T, T); attention output (T, d); MLP hidden (T, d_ff); output (T, d). A full model is: token embedding + positions, N blocks, a final layer norm, and an output projection to V logits.

### Three families

| Family | Attention pattern | Trained on | Typical use | Examples |
|---|---|---|---|---|
| Encoder-only | every token sees every token (bidirectional) | masked-word prediction | classification, embeddings, NER, retrieval models | BERT-style |
| Decoder-only | causal (each token sees the past) | next-token prediction | text generation, chat assistants, general LLMs | GPT-style, most current chat LLMs |
| Encoder-decoder | encoder bidirectional; decoder causal and attends to encoder output (cross-attention) | text-to-text tasks | translation, summarization | T5-style |

Interview-grade summary: encoder-only models read, decoder-only models write, encoder-decoder models read then write. Today most general-purpose assistants are decoder-only, while encoder-style models remain popular for embeddings, classification and reranking because they are small, fast and cheap.

## 2.5 Parameter counting

You should be able to count parameters on a whiteboard. For a decoder with `L` layers, width `d`, MLP width `d_ff`, vocabulary `V` and context length `n_ctx` (learned positions, tied input/output embeddings), with biases:

- Attention per layer: Q, K, V and output projections: `4 (d^2 + d)`.
- MLP per layer: `2 d d_ff + d_ff + d`.
- Two layer norms per layer: `4 d` (gain and bias each).
- Token embeddings: `V d` (shared with the output layer if tied). Position embeddings: `n_ctx d`. Final layer norm: `2 d`.

Dominant term: with `d_ff = 4d`, each layer has about `4d^2 + 8d^2 = 12 d^2` weights, so total is roughly `12 L d^2` plus the embeddings. Implement the formula and verify it against actually allocating the weight arrays:

```python
def count_params(V, d, L, d_ff, n_ctx):
    attn = 4 * (d * d + d)
    mlp = 2 * d * d_ff + d_ff + d
    norms = 4 * d
    per_layer = attn + mlp + norms
    return {"per_layer": per_layer, "layers": L * per_layer, "token_emb": V * d,
            "pos_emb": n_ctx * d, "final_norm": 2 * d,
            "total": L * per_layer + V * d + n_ctx * d + 2 * d}

def allocate_and_count(V, d, L, d_ff, n_ctx):
    shapes = [(V, d), (n_ctx, d), (2 * d,)]
    for _ in range(L):
        shapes += [(d, d), (d,)] * 4 + [(d, d_ff), (d_ff,), (d_ff, d), (d,)] + [(2 * d,)] * 2
    return sum(int(np.prod(s)) for s in shapes)

tiny = dict(V=1000, d=64, L=2, d_ff=256, n_ctx=128)
formula = count_params(**tiny)
print(formula)
print("matches allocation:", formula["total"] == allocate_and_count(**tiny))
print("12 L d^2 approximation of the layers:", 12 * tiny["L"] * tiny["d"] ** 2, "vs exact", formula["layers"])

small = dict(V=50257, d=768, L=12, d_ff=3072, n_ctx=1024)    # the shape of the original GPT-2 "small"
f = count_params(**small)
print("small config total:", f["total"], "=", round(f["total"] / 1e6, 1), "million;",
      "embeddings share:", round((f["token_emb"] + f["pos_emb"]) / f["total"] * 100, 1), "%")
```

<!-- output -->
```text
{'per_layer': 49984, 'layers': 99968, 'token_emb': 64000, 'pos_emb': 8192, 'final_norm': 128, 'total': 172288}
matches allocation: True
12 L d^2 approximation of the layers: 98304 vs exact 99968
small config total: 124439808 = 124.4 million; embeddings share: 31.6 %
```

The second configuration has the shape usually quoted for the smallest GPT-2 model, whose widely cited size is about 124 million parameters (124,439,808); the formula reproduces that number, which is a good sanity check. Notice how the split changes with size: in a small model the embedding matrix is a visible share (about 32 percent here), while in models with billions of parameters the layers dominate. With **gated MLPs** (three matrices instead of two, as in many recent models), grouped-query attention or other variants, the formula changes in the obvious way; state your assumptions when counting.

## 2.6 The KV cache

When generating, each new token needs the keys and values of **all earlier tokens** at every layer. Recomputing them at each step would repeat work, so they are stored: the **KV cache**. Memory per sequence is:

`2 (K and V) x L x n_kv_heads x head_dim x seq_len x bytes_per_value`

```python
def kv_cache_bytes(L, n_kv_heads, head_dim, seq_len, batch=1, bytes_per=2):
    return 2 * L * n_kv_heads * head_dim * seq_len * batch * bytes_per

GiB = 1024 ** 3
# illustrative 7B-class shape: 32 layers, 32 heads of size 128 (d = 4096), fp16 values
mha = kv_cache_bytes(L=32, n_kv_heads=32, head_dim=128, seq_len=4096)
gqa = kv_cache_bytes(L=32, n_kv_heads=8, head_dim=128, seq_len=4096)
per_token = kv_cache_bytes(L=32, n_kv_heads=32, head_dim=128, seq_len=1)
print("per token (MHA)           :", per_token, "bytes =", per_token / 1024, "KiB")
print("one 4096-token sequence   :", round(mha / GiB, 2), "GiB with 32 KV heads,",
      round(gqa / GiB, 2), "GiB with 8 KV heads (grouped-query)")

weights_gib = 7e9 * 2 / GiB
gpu_gib = 80
for batch in (1, 8, 16, 32):
    total = weights_gib + kv_cache_bytes(32, 32, 128, 4096, batch) / GiB
    print(f"batch {batch:>2}: weights {weights_gib:.1f} GiB + cache -> {total:6.1f} GiB", "(fits in 80 GiB)" if total <= gpu_gib else "(does NOT fit)")
```

<!-- output -->
```text
per token (MHA)           : 524288 bytes = 512.0 KiB
one 4096-token sequence   : 2.0 GiB with 32 KV heads, 0.5 GiB with 8 KV heads (grouped-query)
batch  1: weights 13.0 GiB + cache ->   15.0 GiB (fits in 80 GiB)
batch  8: weights 13.0 GiB + cache ->   29.0 GiB (fits in 80 GiB)
batch 16: weights 13.0 GiB + cache ->   45.0 GiB (fits in 80 GiB)
batch 32: weights 13.0 GiB + cache ->   77.0 GiB (fits in 80 GiB)
```

The cache grows linearly with sequence length and batch size, and at long contexts or large batches it, not the weights, is what fills the accelerator memory. That is why grouped-query attention (fewer KV heads shared across query heads) and cache quantization exist. Treat the 7B-class numbers as an illustration of the arithmetic, since real models differ in head counts and layout.

## 2.7 How an LLM is trained: pretraining, SFT, RLHF, DPO

**Pretraining.** Predict the next token on a very large, mostly unlabelled corpus. The loss is the cross-entropy from 1.1. This stage gives the model language and a lot of world knowledge, but not the manners of an assistant: given "How do I reset my PIN?", a pretrained model might continue with more questions, because that is what the web does.

**Supervised fine-tuning (SFT, instruction tuning).** Train on curated (prompt, ideal response) pairs. It is the same next-token loss, but computed **only on the response tokens**; prompt tokens are masked out because we do not want the model to learn to produce the prompt.

```python
# per-token log-probabilities the model assigned to the true tokens of one training example
tokens = ["<user>", "reset", "my", "PIN", "?", "<assistant>", "Open", "the", "app", "settings"]
logp = np.array([-2.0, -4.0, -1.5, -3.0, -2.5, -0.5, -1.2, -0.3, -0.9, -1.1])
is_response = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)

loss_all = -logp.mean()
loss_sft = -logp[is_response].mean()
print("loss over all tokens   :", round(loss_all, 3))
print("SFT loss, response only:", round(loss_sft, 3))
```

<!-- output -->
```text
loss over all tokens   : 1.7
SFT loss, response only: 0.875
```

**Preference tuning with RLHF.** SFT shows what a good answer looks like but not which of two answers is *better*. Humans (or other models) compare pairs of answers. RLHF has two steps:

1. Train a **reward model** r(prompt, response) from pairs (winner `y_w`, loser `y_l`) with the Bradley-Terry loss `-log sigmoid(r(y_w) - r(y_l))`.
2. Optimize the policy (the LLM) with reinforcement learning (commonly PPO) to maximize the reward, with a **KL penalty** that keeps it close to a reference model (usually the SFT model): maximize `E[ r(y) ] - beta x KL(policy || reference)`. Without the penalty the policy finds gibberish that fools the reward model (reward hacking).

**DPO (direct preference optimization).** It uses the same pairs but skips the separate reward model and the RL loop. It optimizes the policy directly with a classification-style loss, where the implicit reward is `beta x log(policy / reference)`:

`loss = -log sigmoid( beta x [ (log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l)) ] )`

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# reward model loss on one preference pair
r_w, r_l = 1.2, 0.4
print("reward-model loss:", round(-np.log(sigmoid(r_w - r_l)), 4))

# DPO on one pair: sequence log-probabilities under the policy and the frozen reference
beta = 0.1
def dpo_loss(lp_w, lp_l, ref_w, ref_l, beta=0.1):
    margin = beta * ((lp_w - ref_w) - (lp_l - ref_l))
    return -np.log(sigmoid(margin)), margin

# each list is [loss, margin]
print("start (policy == reference):", [round(float(v), 4) for v in dpo_loss(-13.0, -14.0, -13.0, -14.0)])
print("policy favours winner       :", [round(float(v), 4) for v in dpo_loss(-12.0, -15.0, -13.0, -14.0)])
print("policy favours loser (bad)  :", [round(float(v), 4) for v in dpo_loss(-14.0, -13.0, -13.0, -14.0)])

# the RLHF per-sample objective with a KL-style penalty
reward, lp_policy, lp_ref = 2.0, -10.0, -12.0
print("reward minus KL penalty:", reward - beta * (lp_policy - lp_ref))
```

<!-- output -->
```text
reward-model loss: 0.3711
start (policy == reference): [0.6931, 0.0]
policy favours winner       : [0.5981, 0.2]
policy favours loser (bad)  : [0.7981, -0.2]
reward minus KL penalty: 1.8
```

At the start the policy equals the reference, the margin is 0 and the loss is `-log sigmoid(0) = log 2 = 0.6931`. Raising the winner's relative likelihood and lowering the loser's drives the margin up and the loss down. Precision matters for these claims: RLHF and DPO optimize the model toward human *preferences as recorded*, which can reward confident, agreeable or long answers; neither guarantees truthfulness. Variants and refinements exist and the practice changes quickly, so describe the principle and hedge on what any specific lab does.

## 2.8 Decoding: greedy, temperature, top-k, top-p, beam

The model gives logits for the next token; the **decoding strategy** turns that into a token.

- **Greedy:** always the highest-probability token. Deterministic, can be repetitive.
- **Temperature T:** divide the logits by T before softmax. T < 1 sharpens the distribution (more deterministic), T > 1 flattens it (more random). T near 0 approaches greedy.
- **Top-k:** keep only the k most likely tokens, renormalize, sample.
- **Top-p (nucleus):** keep the smallest set of tokens whose cumulative probability reaches p, renormalize, sample.
- **Beam search:** keep the b best partial sequences at every step; useful for translation, rarely for chat.

```python
vocab = ["Paris", "Lyon", "Marseille", "the", "banana", "Berlin"]
logits = np.array([4.0, 2.5, 2.0, 1.0, -1.0, 0.5])

def probs_with_temperature(logits, T):
    if T == 0:
        p = np.zeros_like(logits); p[np.argmax(logits)] = 1.0          # treat T = 0 as greedy
        return p
    return softmax(logits / T)

def top_k_filter(p, k):
    keep = np.argsort(p)[::-1][:k]
    out = np.zeros_like(p); out[keep] = p[keep]
    return out / out.sum()

def top_p_filter(p, top_p):
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    cutoff = np.searchsorted(cum, top_p) + 1             # smallest prefix whose mass reaches top_p
    keep = order[:cutoff]
    out = np.zeros_like(p); out[keep] = p[keep]
    return out / out.sum()

table = {"logits": logits}
for T in (0.5, 1.0, 2.0):
    table[f"T={T}"] = probs_with_temperature(logits, T)
base = probs_with_temperature(logits, 1.0)
table["top_k=2"] = top_k_filter(base, 2)
table["top_p=0.9"] = top_p_filter(base, 0.9)
import pandas as pd
print(pd.DataFrame(table, index=vocab).round(3))
print("greedy picks:", vocab[int(np.argmax(logits))])
```

<!-- output -->
```text
           logits  T=0.5  T=1.0  T=2.0  top_k=2  top_p=0.9
Paris         4.0  0.933  0.692  0.431    0.818      0.736
Lyon          2.5  0.046  0.154  0.204    0.182      0.164
Marseille     2.0  0.017  0.094  0.159    0.000      0.100
the           1.0  0.002  0.034  0.096    0.000      0.000
banana       -1.0  0.000  0.005  0.035    0.000      0.000
Berlin        0.5  0.001  0.021  0.075    0.000      0.000
greedy picks: Paris
```

Read the table: at T = 0.5, "Paris" dominates; at T = 2 the mass spreads to unlikely words. `top_k=2` keeps only Paris and Lyon; `top_p=0.9` keeps the smallest set reaching 90 percent of the mass, which here is the first three words, and its size would change from one context to another (confident predictions keep few tokens, uncertain ones keep many), unlike a fixed k. Sampling frequencies from the filtered distributions match the table:

```python
rng = np.random.default_rng(5)
draws = rng.choice(len(vocab), size=20_000, p=table["top_p=0.9"])
print({vocab[i]: round(float(np.mean(draws == i)), 3) for i in range(len(vocab))})
```

<!-- output -->
```text
{'Paris': 0.734, 'Lyon': 0.165, 'Marseille': 0.101, 'the': 0.0, 'banana': 0.0, 'Berlin': 0.0}
```

Beam search can find a higher-probability *sequence* than greedy decoding, because the best first token is not always on the best path:

```python
step1 = {"A": 0.5, "B": 0.4, "C": 0.1}
step2 = {"A": {"x": 0.3, "y": 0.3, "z": 0.2, "w": 0.2},
         "B": {"q": 0.9, "r": 0.1},
         "C": {"s": 1.0}}
greedy_first = max(step1, key=step1.get)
greedy_path = (greedy_first, max(step2[greedy_first], key=step2[greedy_first].get))
greedy_p = step1[greedy_first] * max(step2[greedy_first].values())

best = max(((a, b, step1[a] * pb) for a in step1 for b, pb in step2[a].items()), key=lambda t: t[2])
print("greedy path", greedy_path, "probability", round(greedy_p, 3))
print("best path   ", best[:2], "probability", round(best[2], 3))
```

<!-- output -->
```text
greedy path ('A', 'x') probability 0.15
best path    ('B', 'q') probability 0.36
```

## 2.9 Why models hallucinate

A language model is trained to produce **plausible continuations**, not to check facts. A few precise reasons:

1. **The objective rewards plausibility.** Next-token loss is lowest for text that looks like the training data. A confident, fluent wrong answer and a right one can have similar likelihood when the model is unsure.
2. **Knowledge is compressed and uneven.** Rare facts are stored weakly or not at all. When the fact is missing, the model still has to emit a next token, and the most plausible-looking one is a name, a date or a policy that sounds right.
3. **No built-in abstention.** Pretraining has no "I don't know" token as a default; refusals are learned later and imperfectly.
4. **Sampling adds randomness.** At temperature above 0, a lower-probability, wrong token is sometimes chosen, and then the model continues consistently with its own mistake (errors compound because each token conditions on the previous ones).
5. **Context failures.** Information missing from the prompt, buried in a long context, or contradicted by it.
6. **Training signals can encourage it.** Preference data that favours confident-sounding answers can reward guessing over saying "I'm not sure". Practice varies by model; treat this as a risk, not a rule.

A toy illustration of points 2 and 4: the model is asked for a fact it knows weakly. How often does a fluent wrong answer appear?

```python
candidates = ["1998", "1999", "2001", "2003"]            # the true answer is "2001"
weak_logits = np.array([1.2, 1.0, 1.1, 0.4])             # the model barely prefers a wrong year
strong_logits = np.array([0.0, 0.0, 4.0, -1.0])

def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0

for name, lg in [("weak knowledge", weak_logits), ("strong knowledge", strong_logits)]:
    for T in (0.0, 0.7, 1.0):
        p = probs_with_temperature(lg, T)
        print(f"{name:16s} T={T}: P(correct)={p[2]:.2f}  entropy={entropy(p):.2f} bits  greedy answer={candidates[int(np.argmax(p))]}")
```

<!-- output -->
```text
weak knowledge   T=0.0: P(correct)=0.00  entropy=0.00 bits  greedy answer=1998
weak knowledge   T=0.7: P(correct)=0.30  entropy=1.90 bits  greedy answer=1998
weak knowledge   T=1.0: P(correct)=0.29  entropy=1.94 bits  greedy answer=1998
strong knowledge T=0.0: P(correct)=1.00  entropy=0.00 bits  greedy answer=2001
strong knowledge T=0.7: P(correct)=0.99  entropy=0.07 bits  greedy answer=2001
strong knowledge T=1.0: P(correct)=0.96  entropy=0.31 bits  greedy answer=2001
```

With weak knowledge the greedy answer (1998) is *wrong* even at T = 0 and the model produces it fluently with no signal of uncertainty in the text; probabilities are only roughly informative about correctness and need to be calibrated before you use them as such. With strong knowledge the correct answer dominates at every temperature. The practical lessons: give the model the facts (retrieval), let it abstain, verify outputs against sources, and never read fluency as correctness.

### Notes

- Mask first, softmax second. Scale by `sqrt(d_k)`.
- Parameter count is about `12 L d^2` plus embeddings; the KV cache is `2 L n_kv d_head T bytes` per sequence.
- Say "preference tuning optimizes recorded human preference, not truth".

## Warnings (Level 2)

### Warning 1: forgetting the causal mask

Without the mask a decoder can read the answer it is supposed to predict.

```python
rng = np.random.default_rng(6)
X = rng.normal(0, 1, (5, 8))
Wq, Wk, Wv = (rng.normal(0, 0.35, (8, 4)) for _ in range(3))

leaky, _ = causal_attention(X, Wq, Wk, Wv, causal=False)
X_future = X.copy(); X_future[-1] += 10.0
leaky2, _ = causal_attention(X_future, Wq, Wk, Wv, causal=False)
print("without the mask, changing the LAST token changes the FIRST output:", not np.allclose(leaky[0], leaky2[0]))
```

<!-- output -->
```text
without the mask, changing the LAST token changes the FIRST output: True
```

During training this lets the model copy the next token from the future, reaching a suspiciously low loss, and then fail at generation time, when the future is not there. Fix: apply the mask before the softmax and test that changing a later token leaves earlier outputs unchanged (as in 2.1).

### Warning 2: forgetting the `sqrt(d_k)` scaling

```python
rng = np.random.default_rng(7)
for dk in (4, 64, 512):
    q = rng.normal(0, 1, (2000, dk))
    k = rng.normal(0, 1, (2000, dk))
    raw = (q * k).sum(1)                              # 2000 random dot products
    scaled = raw / np.sqrt(dk)
    print(f"d_k={dk:>3}: std of raw dot product {raw.std():6.2f}, scaled {scaled.std():5.2f}")

q = rng.normal(0, 1, (1, 512)); keys = rng.normal(0, 1, (10, 512))
print("max attention weight, unscaled:", softmax(q @ keys.T).max().round(3))
print("max attention weight, scaled  :", softmax(q @ keys.T / np.sqrt(512)).max().round(3))
```

<!-- output -->
```text
d_k=  4: std of raw dot product   1.95, scaled  0.97
d_k= 64: std of raw dot product   7.95, scaled  0.99
d_k=512: std of raw dot product  22.64, scaled  1.00
max attention weight, unscaled: 1.0
max attention weight, scaled  : 0.716
```

If entries of q and k have unit variance, their dot product has variance d_k, so scores grow with the dimension. Large scores push the softmax into a near one-hot state, where gradients are almost zero and training stalls. Dividing by `sqrt(d_k)` brings the variance back to about 1. Fix: always scale.

### Warning 3: softmax overflow

```python
big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(big) / np.exp(big).sum()
print("naive softmax :", naive)
print("stable softmax:", softmax(big).round(4))
```

<!-- output -->
```text
naive softmax : [nan nan nan]
stable softmax: [0.09   0.2447 0.6652]
```

`exp(1000)` overflows to infinity, and the ratio is `nan`. Subtracting the maximum does not change the result mathematically (it multiplies numerator and denominator by the same constant) but keeps numbers in range. Fix: always subtract the max (or use the library's log-softmax).

### Warning 4: dividing by a temperature of zero

```python
# raises
import math
math.exp(2.0 / 0.0)
```

<!-- output -->
```text
ZeroDivisionError: float division by zero
```

With plain Python floats the division raises `ZeroDivisionError`. With NumPy arrays you do not even get an exception, only silent infinities and `nan`:

```python
logits_demo = np.array([2.0, 1.0, 0.0])
with np.errstate(divide="ignore", invalid="ignore"):
    print(np.exp(logits_demo / 0.0))
```

<!-- output -->
```text
[inf inf nan]
```

The first two entries become infinity and the last one `nan` (0 divided by 0), so a softmax built on this returns `nan` for every token. Either way `T = 0` is a special case, not a value to plug into the formula. Fix: treat `T = 0` as greedy (argmax), as in `probs_with_temperature`.

### Level 2 self-check

- Can you write the attention formula and give the shape of every intermediate?
- Can you explain what the causal mask does and how you would test it?
- Can you count the parameters of a decoder given L, d, d_ff and V?
- Can you compute the KV cache for a given model and say what grows it?
- Can you explain SFT, RLHF and DPO in two sentences each, and why they do not guarantee truth?
- Can you say what temperature, top-k and top-p each change?

---

# Level 3: Senior / Lead

## 3.1 Prompting, RAG or fine-tuning?

The most common applied question. They are not rivals; they solve different problems.

| Need | Best first tool | Why |
|---|---|---|
| Change tone, format, step-by-step behaviour | **Prompting** (instructions, few-shot examples) | cheapest, instant to iterate |
| Answer from private, changing or large knowledge (policies, product docs) | **RAG** (retrieve passages, put them in the prompt) | knowledge stays outside the weights, so it can be updated and cited; permissions can be enforced per user |
| Teach a stable skill, style or format the prompt cannot reliably achieve; shorten prompts; distil a larger model | **Fine-tuning** (SFT, LoRA) | changes behaviour; can reduce latency and cost per call |
| Facts that change weekly | RAG, not fine-tuning | weights are slow and costly to update; fine-tuning is unreliable at injecting facts |
| Needs actions in other systems | tools / function calling | the model decides, code executes |

A practical order: start with prompting plus evaluation; add retrieval when the model lacks knowledge; consider fine-tuning only when you have measured a gap that prompting and retrieval cannot close and you have good data. The decision rule written as code, which is a useful way to rehearse it:

```python
def recommend(needs_fresh_or_private_facts, needs_style_or_format_change, prompt_gets_target_quality,
              has_labelled_examples, needs_lower_latency_or_cost):
    steps = ["start with prompting + an evaluation set"]
    if needs_fresh_or_private_facts:
        steps.append("add RAG (keeps knowledge updatable, citable and permissioned)")
    if not prompt_gets_target_quality and needs_style_or_format_change and has_labelled_examples:
        steps.append("fine-tune (LoRA / SFT) for behaviour, not for facts")
    if needs_lower_latency_or_cost and has_labelled_examples:
        steps.append("consider distilling into a smaller fine-tuned model")
    return steps

cases = {
    "refund policy bot": dict(needs_fresh_or_private_facts=True, needs_style_or_format_change=False,
                              prompt_gets_target_quality=True, has_labelled_examples=False, needs_lower_latency_or_cost=False),
    "strict JSON classifier at scale": dict(needs_fresh_or_private_facts=False, needs_style_or_format_change=True,
                                            prompt_gets_target_quality=False, has_labelled_examples=True, needs_lower_latency_or_cost=True),
}
for name, kwargs in cases.items():
    print(name, "->", recommend(**kwargs))
```

<!-- output -->
```text
refund policy bot -> ['start with prompting + an evaluation set', 'add RAG (keeps knowledge updatable, citable and permissioned)']
strict JSON classifier at scale -> ['start with prompting + an evaluation set', 'fine-tune (LoRA / SFT) for behaviour, not for facts', 'consider distilling into a smaller fine-tuned model']
```

## 3.2 LoRA and parameter-efficient fine-tuning

Full fine-tuning updates every weight, which needs gradients and optimizer states for all of them (a multiple of the model's memory) and a separate full copy per task. **LoRA** (low-rank adaptation) freezes the pretrained matrix `W` (d x d) and learns a small update `Delta W = (alpha / r) x B A`, where `B` is (d x r), `A` is (r x d) and the rank `r` is small (such as 4 to 64). Only `A` and `B` are trained. `B` starts at zero, so training begins exactly at the pretrained model. The bet is that useful task adaptations lie in a low-dimensional subspace.

A numeric example you can verify by hand: a 6 x 6 matrix with rank `r = 1`.

```python
d, r = 6, 1
W = np.arange(36, dtype=float).reshape(d, d) / 10         # frozen pretrained weight
B0 = np.zeros((d, r))                                     # LoRA starts at zero
A = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, -1.0]])           # (r, d)
print("update at initialization is exactly zero:", np.allclose(B0 @ A, 0))

B = np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [2.0]])  # pretend training produced this
alpha = 2.0
delta = (alpha / r) * (B @ A)
print("Delta W (rank", np.linalg.matrix_rank(delta), "):")
print(delta)
W_adapted = W + delta
x = np.ones(d)
print("adapted output equals W x + (alpha/r) B (A x):", np.allclose(W_adapted @ x, W @ x + (alpha / r) * (B @ (A @ x)).ravel()))
print("trainable params:", B.size + A.size, "vs full matrix", W.size)
```

<!-- output -->
```text
update at initialization is exactly zero: True
Delta W (rank 1 ):
[[ 2.  0.  0.  0.  0. -2.]
 [ 0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.]
 [ 0.  0.  0.  0.  0.  0.]
 [ 4.  0.  0.  0.  0. -4.]]
adapted output equals W x + (alpha/r) B (A x): True
trainable params: 12 vs full matrix 36
```

`Delta W` has rank 1 even though it is 6 x 6, and it can be computed as `B (A x)` without ever forming the big matrix. The savings at realistic size:

```python
d = 4096
for r in (4, 8, 16, 64):
    lora = 2 * d * r
    print(f"r={r:>2}: LoRA params per matrix {lora:>9,} vs full {d*d:,} -> {lora / (d*d) * 100:.2f}%")

L, n_adapted, r = 32, 2, 8                           # adapt the q and v projections in 32 layers
total_lora = L * n_adapted * 2 * d * r
print("LoRA on q and v, r=8, 32 layers:", f"{total_lora:,}", "params =", round(total_lora / 7e9 * 100, 3), "% of a 7B model")
```

<!-- output -->
```text
r= 4: LoRA params per matrix    32,768 vs full 16,777,216 -> 0.20%
r= 8: LoRA params per matrix    65,536 vs full 16,777,216 -> 0.39%
r=16: LoRA params per matrix   131,072 vs full 16,777,216 -> 0.78%
r=64: LoRA params per matrix   524,288 vs full 16,777,216 -> 3.12%
LoRA on q and v, r=8, 32 layers: 4,194,304 params = 0.06 % of a 7B model
```

The number of adapted modules and the rank are choices. Practical advantages: small files per task (swap adapters on one base model), less training memory, and the option to merge `Delta W` into `W` after training so inference has no extra cost. Limits: rank bounds how much can change; it works well for style and task adaptation, and is less suited to injecting large amounts of new knowledge. QLoRA combines LoRA with a quantized frozen base model. To see why a low-rank assumption is plausible, check how well a truncated SVD approximates a matrix that is low rank plus noise:

```python
rng = np.random.default_rng(8)
true_rank = 4
M = rng.normal(0, 1, (64, true_rank)) @ rng.normal(0, 1, (true_rank, 64)) + 0.05 * rng.normal(0, 1, (64, 64))
U, S, Vt = np.linalg.svd(M)
for r in (1, 2, 4, 8):
    approx = (U[:, :r] * S[:r]) @ Vt[:r]
    rel = np.linalg.norm(M - approx) / np.linalg.norm(M)
    print(f"rank {r}: relative error {rel:.3f}")
```

<!-- output -->
```text
rank 1: relative error 0.822
rank 2: relative error 0.624
rank 4: relative error 0.023
rank 8: relative error 0.021
```

The error collapses at the true rank (4) and barely improves beyond it. Whether real fine-tuning updates are that close to low rank is an empirical observation about LoRA, not a theorem; present it that way.

## 3.3 Quantization and distillation

**Quantization** stores weights with fewer bits. The memory for weights alone is parameters x bytes per parameter:

```python
N = 7e9
for name, bits in [("fp32", 32), ("fp16/bf16", 16), ("int8", 8), ("int4", 4)]:
    print(f"{name:10s}: {N * bits / 8 / 1e9:6.1f} GB for weights")
```

<!-- output -->
```text
fp32      :   28.0 GB for weights
fp16/bf16 :   14.0 GB for weights
int8      :    7.0 GB for weights
int4      :    3.5 GB for weights
```

A simple symmetric 8-bit scheme maps a tensor to integers in [-127, 127] with one scale. The cost is rounding error, and a single outlier can ruin it, which is why practical schemes use one scale per row, per channel or per small group of weights:

```python
rng = np.random.default_rng(9)
w = rng.normal(0, 0.02, 4096)

def quant_dequant(w, bits, per_group=None):
    qmax = 2 ** (bits - 1) - 1
    groups = [w] if per_group is None else np.split(w, len(w) // per_group)
    out = []
    for g in groups:
        scale = np.abs(g).max() / qmax
        out.append(np.round(g / scale).clip(-qmax, qmax) * scale)
    return np.concatenate(out)

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

for bits in (8, 4):
    print(f"{bits}-bit per-tensor RMSE: {rmse(w, quant_dequant(w, bits)):.6f}")

w_outlier = w.copy(); w_outlier[7] = 1.0                   # one huge weight
print("4-bit, one outlier, one scale for everything:", f"{rmse(w_outlier, quant_dequant(w_outlier, 4)):.6f}")
print("4-bit, one outlier, groups of 64            :", f"{rmse(w_outlier, quant_dequant(w_outlier, 4, per_group=64)):.6f}")
```

<!-- output -->
```text
8-bit per-tensor RMSE: 0.000163
4-bit per-tensor RMSE: 0.002960
4-bit, one outlier, one scale for everything: 0.020312
4-bit, one outlier, groups of 64            : 0.003325
```

Quantization saves memory and (because decoding is memory-bound, see 3.4) often speeds up generation, at some quality cost that you must measure on your task. 8-bit is usually close to lossless and 4-bit is a trade-off; do not claim exact figures for a specific model without measuring.

**Distillation** trains a small *student* to match a larger *teacher*'s output distribution (soft targets), often with a temperature that softens the teacher's probabilities so the student learns which wrong answers are "nearly right":

```python
teacher_logits = np.array([5.0, 3.0, 1.0, 0.0])
student_logits = np.array([2.0, 2.0, 0.5, 0.0])

def kl(p, q):
    return float(np.sum(p * np.log(p / q)))

for T in (1.0, 3.0):
    p_t, p_s = softmax(teacher_logits / T), softmax(student_logits / T)
    print(f"T={T}: teacher probs {p_t.round(3)}  KL(teacher || student) = {kl(p_t, p_s):.4f}")
```

<!-- output -->
```text
T=1.0: teacher probs [0.862 0.117 0.016 0.006]  KL(teacher || student) = 0.4191
T=3.0: teacher probs [0.509 0.261 0.134 0.096]  KL(teacher || student) = 0.0799
```

At T = 1 the teacher puts 0.86 on its top answer and says little about the rest; at T = 3 its relative preferences among the other options become visible to the student. A distilled model is cheaper per request but is only as good as its teacher on the distribution it was trained on.

## 3.4 Prefill vs decode: a latency and cost model

Generation has two phases with different bottlenecks.

- **Prefill:** process the whole prompt at once. It is a large matrix multiplication and is **compute-bound**. Rough cost: `2 x N x P` FLOPs for `N` parameters and `P` prompt tokens (about two operations per parameter per token).
- **Decode:** produce one token per step. Each step has to read **all the weights** (and the KV cache) from memory to process one token per sequence, so it is **memory-bandwidth-bound** at small batch. Rough time per step: `weight_bytes / memory_bandwidth`.
- **Batching** processes many sequences per weight read, so throughput rises almost linearly with batch size until compute becomes the limit.

With illustrative hardware numbers (an accelerator with an effective 200 teraFLOP/s of usable compute and 2 TB/s memory bandwidth; a 7 billion parameter model in 16-bit; both are assumptions):

```python
N = 7e9
bytes_per_param = 2
F = 200e12            # effective FLOP/s (assumption)
BW = 2.0e12           # bytes/s memory bandwidth (assumption)
weight_bytes = N * bytes_per_param

def prefill_seconds(P):
    return 2 * N * P / F

def decode_step_seconds(batch):
    memory_time = weight_bytes / BW                  # reading all weights once per step
    compute_time = 2 * N * batch / F                 # one token per sequence
    return max(memory_time, compute_time)

print(f"memory time per step: {weight_bytes / BW * 1000:.1f} ms | per-token compute at batch 1: {2 * N / F * 1000:.3f} ms")
print(f"the step becomes compute-bound at batch about {F / BW:.0f}")

rows = []
for P, out_tokens in [(500, 300), (2000, 300), (8000, 300), (8000, 1500)]:
    ttft = prefill_seconds(P)
    gen = out_tokens * decode_step_seconds(1)
    rows.append({"prompt_tokens": P, "output_tokens": out_tokens,
                 "time_to_first_token_s": round(ttft, 3), "decode_s": round(gen, 2), "total_s": round(ttft + gen, 2)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
memory time per step: 7.0 ms | per-token compute at batch 1: 0.070 ms
the step becomes compute-bound at batch about 100
 prompt_tokens  output_tokens  time_to_first_token_s  decode_s  total_s
           500            300                  0.035       2.1     2.14
          2000            300                  0.140       2.1     2.24
          8000            300                  0.560       2.1     2.66
          8000           1500                  0.560      10.5    11.06
```

Decoding one token takes about 7 ms here whatever the prompt length (it is bounded by reading 14 GB of weights at 2 TB/s), so a 300-token answer costs about 2.1 seconds, and prefill for an 8,000-token prompt adds only about 0.56 seconds. Output length dominates latency for most chat use; prompt length dominates *cost per request* for retrieval-heavy workloads because you pay for those tokens. Throughput and cost per token with batching:

```python
price_per_hour = 2.5                       # dollars per accelerator-hour, an illustrative assumption
rows = []
for b in (1, 8, 32, 100, 256):
    step = decode_step_seconds(b)
    tok_per_s = b / step
    cost_per_million = price_per_hour / 3600 / tok_per_s * 1e6
    rows.append({"batch": b, "ms_per_step": round(step * 1000, 2), "tokens_per_s": round(tok_per_s),
                 "usd_per_1M_output_tokens": round(cost_per_million, 2)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
 batch  ms_per_step  tokens_per_s  usd_per_1M_output_tokens
     1         7.00           143                      4.86
     8         7.00          1143                      0.61
    32         7.00          4571                      0.15
   100         7.00         14286                      0.05
   256        17.92         14286                      0.05
```

Throughput climbs almost linearly with batch size up to the memory-to-compute crossover (about 100 here), and then flattens, so cost per token falls by roughly two orders of magnitude between batch 1 and batch 100. This model ignores the KV cache reads (which grow with context and batch), scheduling overhead, multi-accelerator communication and many real optimisations, so use it for orders of magnitude and for the shape of the trade-offs, not for quotes. The levers it exposes: smaller or quantized models (fewer bytes to read), batching (continuous batching in serving systems), shorter outputs, caching of repeated prompt prefixes, and routing easy requests to smaller models.

## 3.5 Attention's quadratic cost and long contexts

Attention compares every token with every other token, so its cost grows with the **square** of the sequence length n: the score matrix and the weighted sum cost about `4 n^2 d` FLOPs per layer, while the linear parts (the Q, K, V, output projections and the MLP) cost about `24 n d^2` per layer with `d_ff = 4d`. They are equal when `n = 6d`.

```python
d = 4096
def layer_flops(n, d):
    attn_quadratic = 4 * n * n * d
    linear = 24 * n * d * d
    return attn_quadratic, linear

rows = []
for n in (1_000, 4_000, 16_000, 24_576, 64_000, 128_000):
    a, l = layer_flops(n, d)
    rows.append({"n_tokens": n, "attention_share_%": round(a / (a + l) * 100, 1),
                 "naive_score_matrix_GB_fp16_per_head": round(n * n * 2 / 1e9, 2)})
print(pd.DataFrame(rows).to_string(index=False))
print("crossover n = 6d =", 6 * d)
```

<!-- output -->
```text
 n_tokens  attention_share_%  naive_score_matrix_GB_fp16_per_head
     1000                3.9                                 0.00
     4000               14.0                                 0.03
    16000               39.4                                 0.51
    24576               50.0                                 1.21
    64000               72.3                                 8.19
   128000               83.9                                32.77
crossover n = 6d = 24576
```

For short contexts the linear layers dominate; past a few tens of thousands of tokens attention dominates. Memory is the other problem: materializing the full n x n score matrix is hopeless at 128k tokens (about 33 GB in 16-bit per head in this naive form), which is why implementations such as FlashAttention compute attention in tiles without storing the full matrix (the arithmetic is the same; the memory traffic is smaller). Separately, the KV cache grows linearly with n (3.4 and 2.6). Approaches to long context include sparse or sliding-window attention, grouped-query attention, cache compression, and retrieving only what is needed rather than stuffing everything in the prompt.

**Lost in the middle.** Even when a model *accepts* a long context, it does not necessarily *use* all of it equally. Studies of retrieval-augmented question answering (Liu et al., 2023, "Lost in the Middle") reported that models tended to use information near the beginning and the end of the context better than information in the middle. Treat the magnitude as model- and task-dependent. The engineering consequences: retrieve fewer, better passages; rerank; put the most important evidence and the question near the ends; and evaluate your own model with the answer placed at different positions. A harness for that test looks like this (the model here is a stub function, so the printed numbers show the harness, not any real model's behaviour):

```python
def build_prompt(needle, filler_sentences, position, total):
    sentences = [filler_sentences[i % len(filler_sentences)] for i in range(total)]
    sentences.insert(position, needle)
    return " ".join(sentences)

def stub_model(prompt, question):
    return "4321" if "code is 4321" in prompt else "unknown"          # a perfect reader, for the harness test only

filler = ["The weather was mild.", "Cards are issued in several colours.", "Support is open on weekdays."]
needle = "The access code is 4321."
results = {}
for pos in (0, 25, 50, 75, 100):
    prompt = build_prompt(needle, filler, pos, total=100)
    results[pos] = stub_model(prompt, "What is the access code?") == "4321"
print(results)
```

<!-- output -->
```text
{0: True, 25: True, 50: True, 75: True, 100: True}
```

To test a real model, replace `stub_model` with a call to it, repeat over many needles and filler texts, and plot accuracy against position and length.

## 3.6 Mixture of experts (outline)

In a **mixture-of-experts (MoE)** transformer, the MLP in each block is replaced by several parallel MLPs ("experts") and a small **router** that sends each token to its top-k experts (commonly 1 or 2). Only the chosen experts run for that token, so **total parameters** can be much larger than **active parameters per token**, which is what determines compute per token. Memory still has to hold all experts.

```python
rng = np.random.default_rng(10)
n_tokens, d, n_experts, top_k = 1000, 16, 8, 2
tokens = rng.normal(0, 1, (n_tokens, d))
router_w = rng.normal(0, d ** -0.5, (d, n_experts))

logits = tokens @ router_w
chosen = np.argsort(logits, axis=1)[:, -top_k:]                       # top-2 experts per token
gate = softmax(np.take_along_axis(logits, chosen, axis=1))           # weights of the chosen experts
print("example token routes to experts", chosen[0].tolist(), "with weights", gate[0].round(3).tolist())
load = np.bincount(chosen.ravel(), minlength=n_experts)
print("tokens handled per expert:", load.tolist(), "| ideal balanced:", n_tokens * top_k // n_experts)

# hypothetical config: 32 layers, d = 4096, d_ff = 4d, 8 experts, top-2
L, d_model, d_ff = 32, 4096, 4 * 4096
attn = 4 * d_model ** 2
expert = 2 * d_model * d_ff
total = L * (attn + 8 * expert)
active = L * (attn + 2 * expert)
print(f"total params {total/1e9:.1f}B, active per token {active/1e9:.1f}B (ignoring embeddings and routers)")
```

<!-- output -->
```text
example token routes to experts [1, 3] with weights [0.434, 0.566]
tokens handled per expert: [249, 247, 264, 184, 218, 290, 255, 293] | ideal balanced: 250
total params 36.5B, active per token 10.7B (ignoring embeddings and routers)
```

The router output also shows the practical problem: some experts get more tokens than others, so training adds a load-balancing loss, and serving must handle imbalance and communication between devices. Benefits: more capacity for the same compute per token. Costs: bigger memory footprint, harder serving, and training complexity. Do not state what any specific commercial model uses unless it has been published.

## 3.7 Benchmark contamination

If a benchmark's questions (or answers) appear in the training data, the model's score reflects memorization, not ability. Large web-scale corpora make this likely for popular public benchmarks. Detection is hard and imperfect: a common check is **n-gram overlap** between test items and the training corpus. A minimal version:

```python
def ngrams(text, n):
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

train_doc = "q: what is the capital of france and why is it famous for the eiffel tower a: paris"
test_item = "what is the capital of france and why is it famous for the eiffel tower"
paraphrase = "which city is the french capital and what landmark is it known for"

for name, item in [("verbatim copy", test_item), ("paraphrase", paraphrase)]:
    overlap = len(ngrams(item, 5) & ngrams(train_doc, 5)) / max(1, len(ngrams(item, 5)))
    print(f"{name:14s}: share of 5-grams found in training doc = {overlap:.2f}")
```

<!-- output -->
```text
verbatim copy : share of 5-grams found in training doc = 1.00
paraphrase    : share of 5-grams found in training doc = 0.00
```

Verbatim leakage is caught; a paraphrase is not, which is one reason overlap checks give a lower bound on contamination. What you can do: prefer held-out, private or freshly written evaluation sets; evaluate on your own task data rather than only on public leaderboards; compare performance on original versus rewritten items; and treat a surprisingly high score on a public benchmark with caution.

## 3.8 Scaling laws (outline)

Empirical studies found that language-model loss falls smoothly, roughly as a power law, as you scale parameters N, data D and compute C. A common functional form is `loss(N, D) = E + A / N^alpha + B / D^beta`, where `E` is an irreducible floor. Two practical rules of thumb:

- Training compute is approximately `C = 6 N D` FLOPs (forward and backward passes).
- For a fixed compute budget there is a best split between model size and training tokens. A well-known study (Hoffmann et al., 2022, often called "Chinchilla") suggested roughly 20 training tokens per parameter for compute-optimal training. The exact ratio depends on assumptions and later work refines it; and models intended for heavy inference use are often trained on far more tokens than the compute-optimal point to get a smaller, cheaper-to-serve model.

```python
for N in (1e9, 7e9, 70e9):
    D = 20 * N
    C = 6 * N * D
    print(f"N={N/1e9:>4.0f}B params -> ~{D/1e9:,.0f}B tokens, training compute ~ {C:.2e} FLOPs")

C_day = 200e12 * 86400 * 0.4               # one accelerator, 40% utilization, one day (illustrative)
print(f"one accelerator-day at 40% utilization: {C_day:.2e} FLOPs")
print("accelerator-days for the 7B case:", round(6 * 7e9 * 140e9 / C_day))
```

<!-- output -->
```text
N=   1B params -> ~20B tokens, training compute ~ 1.20e+20 FLOPs
N=   7B params -> ~140B tokens, training compute ~ 5.88e+21 FLOPs
N=  70B params -> ~1,400B tokens, training compute ~ 5.88e+23 FLOPs
one accelerator-day at 40% utilization: 6.91e+18 FLOPs
accelerator-days for the 7B case: 851
```

Use this for intuition about why training frontier models is expensive and why most teams adapt existing models. A sentence you can say safely: "loss improves predictably with scale, the compute-optimal balance of parameters and tokens was estimated at roughly 20 tokens per parameter, and in practice inference cost often pushes teams to train smaller models on more data."

## Warnings (Level 3)

### Warning 5: temperature 0 is not guaranteed to be bit-for-bit deterministic

Greedy decoding is deterministic *given identical logits*. But logits are floating-point numbers computed with parallel reductions whose order can vary with batch size, hardware, kernel choice or software version. Floating-point addition is not associative:

```python
rng = np.random.default_rng(11)
v = rng.normal(0, 1, 200_000).astype(np.float32)
order_a = v.sum(dtype=np.float32)
order_b = v[::-1].sum(dtype=np.float32)
order_c = v[rng.permutation(v.size)].sum(dtype=np.float32)
print(order_a, order_b, order_c)
print("all identical:", order_a == order_b == order_c)

# two candidate tokens whose true logits are exactly equal (the same sum); the order of the
# additions, which can change with batch size or kernel, decides which one wins by a rounding error
run_1 = {"A": order_a, "B": order_c}
run_2 = {"A": order_c, "B": order_a}
print("run 1 picks:", max(run_1, key=run_1.get))
print("run 2 picks:", max(run_2, key=run_2.get))
```

<!-- output -->
```text
-673.83167 -673.83167 -673.8317
all identical: False
run 1 picks: A
run 2 picks: B
```

When two tokens have almost equal probability, a tiny numerical difference can flip the greedy choice, and the rest of the text then diverges. So "temperature 0" gives *mostly* repeatable output, not a guarantee; hosted services also change models and kernels underneath you. Do not build a system that needs bitwise-identical text (use caching of outputs, structured validation, and tolerance in tests). Some inference stacks offer deterministic modes at a performance cost; check the documentation of the one you use.

### Warning 6: tokenization quirks around numbers and whitespace

The model never sees characters, so anything that depends on character structure is shaky. A toy greedy tokenizer with a vocabulary of 1 to 3-digit chunks and a few words shows how numbers can split inconsistently (real tokenizers differ in detail, but similar effects are well known):

```python
digit_vocab = {str(i) for i in range(1000)} | {"the", " the", " ", "price"}
def toy_digits(text):
    out, i = [], 0
    while i < len(text):
        for j in range(min(len(text), i + 6), i, -1):
            if text[i:j] in digit_vocab:
                out.append(text[i:j]); i = j; break
        else:
            out.append(text[i]); i += 1
    return out

for s in ["1234567", "234567", "1000000", "price", " the", "the"]:
    print(f"{s!r:12} -> {toy_digits(s)}")
```

<!-- output -->
```text
'1234567'    -> ['123', '456', '7']
'234567'     -> ['234', '567']
'1000000'    -> ['100', '0', '0', '0', '0']
'price'      -> ['price']
' the'       -> [' the']
'the'        -> ['the']
```

The same digits "567" are one piece in one number and are glued differently in another ("1234567" splits into 123, 456, 7 while "234567" splits into 234, 567), so place value is not aligned with token boundaries. Likewise `"the"` and `" the"` (with a leading space) are different tokens in many tokenizers. Consequences: arithmetic and digit-counting errors, differences in behaviour when a prompt template adds or removes a space, and token-count surprises for numbers, code, emojis and non-English text. Fix: count tokens with the real tokenizer, keep prompt formatting byte-identical between evaluation and production, and do arithmetic with tools (code) instead of the model.

### Warning 7: context-length claims versus effective use

A model that accepts 100,000 tokens does not necessarily use them well. One reason is attention dilution: softmax spreads probability over all positions. Suppose one relevant token's score exceeds all the others by a margin `delta`; its attention weight is `e^delta / (e^delta + n - 1)`.

```python
delta = 4.0
for n in (100, 1_000, 10_000, 100_000):
    w = np.exp(delta) / (np.exp(delta) + n - 1)
    print(f"n={n:>7,}: weight on the relevant token = {w:.4f}")
```

<!-- output -->
```text
n=    100: weight on the relevant token = 0.3555
n=  1,000: weight on the relevant token = 0.0518
n= 10,000: weight on the relevant token = 0.0054
n=100,000: weight on the relevant token = 0.0005
```

With a fixed score advantage, the share of attention falls from about 0.36 to about 0.0005 as the context grows from a hundred to a hundred thousand tokens. Trained models learn sharper scores than this toy, so it is an intuition for a risk, not a measurement. The practical response: evaluate at the lengths you will really use, put key evidence where the model uses it best, retrieve less, and do not equate "fits in the window" with "is read".

### Warning 8: treating fluent output as correct

Fluency is what the model is trained to produce; correctness is a separate property. In a banking assistant, a smooth but invented fee schedule or card limit is worse than a refusal.

```python
def grounded(answer_numbers, source_text):
    """A cheap guard: every number in the answer must appear in the retrieved source."""
    import re
    src = set(re.findall(r"\d+(?:\.\d+)?", source_text))
    return all(n in src for n in answer_numbers)

source = "Standard cards have a monthly ATM withdrawal limit of 200 EUR. Premium cards: 600 EUR."
print("grounded answer :", grounded(["200"], source))
print("invented number :", grounded(["500"], source))
```

<!-- output -->
```text
grounded answer : True
invented number : False
```

A number-in-source check catches only the crudest invention; real systems combine retrieval grounding, citations, schema validation, an answer-or-abstain policy and an evaluation set with questions whose right answer is "I don't know". The principle is the point: verify against a source, do not trust the style.

### Level 3 self-check

- Can you choose between prompting, RAG and fine-tuning for a concrete case, and justify it?
- Can you compute the LoRA parameter savings and explain why `B` starts at zero?
- Can you build a latency and cost estimate from FLOPs and bandwidth, and name the two regimes?
- Can you explain why long contexts are expensive and why they may still be poorly used?
- Can you explain, with hedging, MoE, benchmark contamination and scaling laws?

---

# Say it out loud (60-90 seconds)

"A decoder-only language model reads tokens and outputs a probability distribution over the next token, and it is trained with cross-entropy to put probability on the true one. Each layer applies self-attention, where every token forms a query, key and value, scores are the query-key dot products divided by the square root of the key dimension, a causal mask hides future tokens, and softmax weights the values; several heads run in parallel. Then an MLP and residual connections with layer norm. Position is injected separately, with sinusoidal, learned or rotary encodings. Parameters are roughly twelve times layers times width squared plus embeddings, and the KV cache is two times layers times KV heads times head dimension times sequence length times bytes. Training goes pretraining, then supervised fine-tuning on good responses, then preference tuning, with RLHF or DPO, which optimizes recorded preferences, not truth. That is why models hallucinate: they produce plausible continuations. So I would start with prompting, add retrieval for private or changing knowledge, and fine-tune, for example with LoRA, only for behaviour I have measured a gap on. For serving, prefill is compute-bound and decode is memory-bound, so batching, quantization and shorter outputs are the main levers."

---

# Practice ladder

Each exercise defines its own data, so solutions run independently.

## Easy 1: bigram next-word probabilities

From the five sentences in `ex1_corpus`, compute `P(next | "pay")` and the greedy next word after "pay". Check that the probabilities sum to 1.

<details><summary>Solution</summary>

```python
from collections import Counter

ex1_corpus = ["pay now", "pay later", "pay now", "pay by card", "send money"]
ex1_counts = Counter()
for s in ex1_corpus:
    w = s.split()
    for a, b in zip(w, w[1:]):
        if a == "pay":
            ex1_counts[b] += 1
total = sum(ex1_counts.values())
ex1_probs = {k: v / total for k, v in ex1_counts.items()}
print(ex1_probs, "greedy:", max(ex1_probs, key=ex1_probs.get))

# verification
assert abs(sum(ex1_probs.values()) - 1) < 1e-12
assert ex1_probs["now"] == 0.5 and ex1_probs["later"] == 0.25
```

<!-- output -->
```text
{'now': 0.5, 'later': 0.25, 'by': 0.25} greedy: now
```

</details>

## Easy 2: count parameters

Compute the total parameters of a decoder with V = 32000, d = 512, L = 6, d_ff = 2048, n_ctx = 512 (learned positions, tied embeddings, with biases), and compare the layer total with `12 L d^2`.

<details><summary>Solution</summary>

```python
ex2_V, ex2_d, ex2_L, ex2_dff, ex2_ctx = 32000, 512, 6, 2048, 512
per_layer = 4 * (ex2_d * ex2_d + ex2_d) + (2 * ex2_d * ex2_dff + ex2_dff + ex2_d) + 4 * ex2_d
total = ex2_L * per_layer + ex2_V * ex2_d + ex2_ctx * ex2_d + 2 * ex2_d
approx = 12 * ex2_L * ex2_d ** 2
print("per layer", per_layer, "layers", ex2_L * per_layer, "total", total, "| 12Ld^2 =", approx)

# verification by hand: attention 4*(262144+512)=1050624; mlp 2*512*2048+2048+512=2099712; norms 2048
assert per_layer == 1050624 + 2099712 + 2048
assert abs(ex2_L * per_layer - approx) / approx < 0.01      # within 1 percent
```

<!-- output -->
```text
per layer 3152384 layers 18914304 total 35561472 | 12Ld^2 = 18874368
```

</details>

## Medium 1: temperature, top-k and top-p from scratch

Implement a function `sample_probs(logits, T, top_k, top_p)` that returns the final distribution after temperature, then top-k, then top-p filtering. Check that the output sums to 1, that `T -> 0` approaches greedy, and that top-p keeps at least one token.

<details><summary>Solution</summary>

```python
import numpy as np

def ex3_softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def ex3_sample_probs(logits, T=1.0, top_k=None, top_p=None):
    logits = np.asarray(logits, dtype=float)
    if T == 0:
        p = np.zeros_like(logits); p[logits.argmax()] = 1.0
        return p
    p = ex3_softmax(logits / T)
    if top_k is not None:
        cutoff = np.sort(p)[::-1][min(top_k, len(p)) - 1]
        p = np.where(p >= cutoff, p, 0.0)
        p /= p.sum()
    if top_p is not None:
        order = np.argsort(p)[::-1]
        cum = np.cumsum(p[order])
        keep = order[: np.searchsorted(cum, top_p) + 1]
        q = np.zeros_like(p); q[keep] = p[keep]
        p = q / q.sum()
    return p

ex3_logits = [3.0, 2.0, 1.0, 0.0, -1.0]
for kwargs in [dict(T=1.0), dict(T=1.0, top_k=2), dict(T=1.0, top_p=0.8), dict(T=0.05), dict(T=0)]:
    p = ex3_sample_probs(ex3_logits, **kwargs)
    print(kwargs, p.round(3))
    assert abs(p.sum() - 1) < 1e-9

# verification
assert ex3_sample_probs(ex3_logits, T=0.05).argmax() == 0 and ex3_sample_probs(ex3_logits, T=0.05)[0] > 0.999
assert (ex3_sample_probs(ex3_logits, T=1.0, top_k=2) > 0).sum() == 2
assert (ex3_sample_probs(ex3_logits, T=1.0, top_p=1e-9) > 0).sum() == 1      # always keeps at least one token
```

<!-- output -->
```text
{'T': 1.0} [0.636 0.234 0.086 0.032 0.012]
{'T': 1.0, 'top_k': 2} [0.731 0.269 0.    0.    0.   ]
{'T': 1.0, 'top_p': 0.8} [0.731 0.269 0.    0.    0.   ]
{'T': 0.05} [1. 0. 0. 0. 0.]
{'T': 0} [1. 0. 0. 0. 0.]
```

</details>

## Medium 2: KV cache budget

An accelerator has 40 GiB. A model with 13e9 parameters in fp16 uses 40 layers, 40 KV heads of dimension 128. What is the maximum batch size at 2,048 tokens of context (fp16 cache)? What if the KV heads are grouped down to 8? Leave 10 percent of memory for activations.

<details><summary>Solution</summary>

```python
GiB = 1024 ** 3
ex4_weights = 13e9 * 2
ex4_budget = 40 * GiB * 0.9 - ex4_weights

def ex4_cache_per_seq(L, kv_heads, hd, seq, bytes_per=2):
    return 2 * L * kv_heads * hd * seq * bytes_per

for kv in (40, 8):
    per_seq = ex4_cache_per_seq(40, kv, 128, 2048)
    max_batch = int(ex4_budget // per_seq)
    print(f"{kv} KV heads: {per_seq / GiB:.2f} GiB per sequence -> max batch {max_batch}")

# verification: hand check the 40-head case: 2*40*40*128*2048*2 = 1,677,721,600 bytes
assert ex4_cache_per_seq(40, 40, 128, 2048) == 1_677_721_600
assert ex4_budget > 0
assert int(ex4_budget // ex4_cache_per_seq(40, 8, 128, 2048)) > 4 * int(ex4_budget // ex4_cache_per_seq(40, 40, 128, 2048)) - 4
```

<!-- output -->
```text
40 KV heads: 1.56 GiB per sequence -> max batch 7
8 KV heads: 0.31 GiB per sequence -> max batch 37
```

</details>

## Senior 1: attention from scratch against a loop implementation

Implement single-head causal attention with a Python loop (one query at a time, only looking at keys up to its position) and check it matches the vectorized masked version. Add the future-change test.

<details><summary>Solution</summary>

```python
import numpy as np

def ex5_softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)

def ex5_vectorized(Q, K, V):
    T, dk = Q.shape
    s = Q @ K.T / np.sqrt(dk)
    s = np.where(np.triu(np.ones((T, T), bool), 1), -np.inf, s)
    return ex5_softmax(s) @ V

def ex5_loop(Q, K, V):
    T, dk = Q.shape
    out = np.zeros_like(V)
    for t in range(T):
        keys = K[: t + 1]                                  # only the past and the present
        w = ex5_softmax(keys @ Q[t] / np.sqrt(dk))
        out[t] = w @ V[: t + 1]
    return out

rng5 = np.random.default_rng(50)
Q5, K5, V5 = (rng5.normal(0, 1, (6, 4)) for _ in range(3))
a, b = ex5_vectorized(Q5, K5, V5), ex5_loop(Q5, K5, V5)
print("max difference:", float(np.abs(a - b).max()))

# verification
assert np.allclose(a, b)
K5b, V5b = K5.copy(), V5.copy(); K5b[-1] += 5; V5b[-1] += 5
assert np.allclose(ex5_vectorized(Q5, K5b, V5b)[:-1], a[:-1])       # earlier positions do not change
assert np.allclose(a[0], V5[0])                                      # position 0 can only see itself
```

<!-- output -->
```text
max difference: 2.220446049250313e-16
```

</details>

## Senior 2: LoRA on a real matrix, and a latency estimate

(a) Take `ex6_W` (64 x 64) and a fine-tuning update `ex6_dW` that is exactly rank 3 plus tiny noise. Show that a rank-3 LoRA-shaped factorization (`B` of 64 x 3, `A` of 3 x 64, obtained from the SVD) reconstructs it almost perfectly, and report the parameter saving. (b) For a 13e9-parameter fp16 model with 1.5 TB/s of bandwidth, estimate decode time per token at batch 1 and tokens per second.

<details><summary>Solution</summary>

```python
import numpy as np

rng6 = np.random.default_rng(60)
ex6_W = rng6.normal(0, 0.1, (64, 64))
ex6_dW = rng6.normal(0, 1, (64, 3)) @ rng6.normal(0, 1, (3, 64)) * 0.01 + 1e-5 * rng6.normal(0, 1, (64, 64))

U, S, Vt = np.linalg.svd(ex6_dW)
r = 3
B = U[:, :r] * np.sqrt(S[:r])
A = np.sqrt(S[:r])[:, None] * Vt[:r]
rel = np.linalg.norm(ex6_dW - B @ A) / np.linalg.norm(ex6_dW)
print("relative reconstruction error at rank 3:", round(float(rel), 5))
print("params: full", ex6_dW.size, "LoRA", B.size + A.size, f"({(B.size + A.size) / ex6_dW.size * 100:.1f}%)")

# (b) memory-bound decode
weights_bytes = 13e9 * 2
bw = 1.5e12
t_step = weights_bytes / bw
print(f"decode step ~ {t_step * 1000:.1f} ms -> ~{1 / t_step:.0f} tokens/s at batch 1")

# verification
assert rel < 1e-2
assert B.size + A.size == 2 * 64 * 3
assert abs(t_step - 26e9 / 1.5e12) < 1e-12
assert np.linalg.matrix_rank(B @ A) == 3
```

<!-- output -->
```text
relative reconstruction error at rank 3: 0.00062
params: full 4096 LoRA 384 (9.4%)
decode step ~ 17.3 ms -> ~58 tokens/s at batch 1
```

</details>

## Explain it to an interviewer

"Our banking assistant must answer questions about card fees that change every month. A colleague proposes fine-tuning the model on the fee documents. What do you recommend, and how would you evaluate it?"

<details><summary>Model answer</summary>

"I would not fine-tune for the fees. Fine-tuning changes behaviour and style well, but injecting specific, changing facts into the weights is unreliable, slow to update, and gives me nothing to cite. I would use retrieval: keep the fee documents in an index, retrieve the relevant passages for each question, and put them in the prompt with an instruction to answer only from them and to say when the answer is not there. That way, a fee change is a document update, and answers can cite the source and respect permissions. I would still consider a small fine-tune later, for tone, the answer format or abstention behaviour, if the evaluation shows a gap. To evaluate: a golden set of real questions with the correct fee and source, including questions whose right answer is 'not in the documents', and metrics for retrieval (is the right passage in the top k), groundedness (does every number in the answer appear in the retrieved text) and correctness, tracked per month after each document update. I would also test with the relevant passage placed in the middle of long contexts, since models can use the middle less well."

</details>

---

# Cheat sheet

- **LM:** predicts a distribution over the next token; loss = cross-entropy; perplexity = exp(loss).
- **Tokens:** subword pieces (BPE-style); about 1.3 tokens per English word as a rough rule; count with the real tokenizer. The context window is a hard budget.
- **Attention:** `softmax(Q K^T / sqrt(d_k) + mask) V`. Shapes: Q, K, V (T, d_k); scores (T, T). Causal mask = minus infinity above the diagonal, applied before softmax. Multi-head: split d into h slices, concatenate, project with Wo.
- **Position:** attention is permutation-equivariant, so add sinusoidal or learned embeddings, or rotate q and k (RoPE).
- **Block (pre-norm):** `x + MHA(LN(x))`, then `x + MLP(LN(x))`; shape (T, d) constant.
- **Families:** encoder-only reads (BERT-style), decoder-only writes (GPT-style), encoder-decoder reads then writes (T5-style).
- **Parameters:** per layer `4d^2 + 2 d d_ff` (plus biases and norms), about `12 L d^2` for `d_ff = 4d`; plus `V d` embeddings.
- **KV cache:** `2 x L x n_kv_heads x head_dim x seq x batch x bytes`; grows with sequence and batch; GQA reduces it.
- **Training:** pretraining (next token) -> SFT (loss on response tokens) -> preference tuning: RLHF (reward model + RL with KL penalty) or DPO (direct loss on pairs with `beta log(pi/ref)`). Optimizes recorded preferences, not truth.
- **Decoding:** greedy; temperature (divide logits; T = 0 is a special case); top-k; top-p; beam. Temperature 0 is not guaranteed bit-for-bit repeatable.
- **Hallucination:** plausibility objective, uneven knowledge, no default abstention, sampling noise, context failures. Fix with retrieval, abstention, verification.
- **Prompting vs RAG vs fine-tuning:** prompt first; RAG for private or changing knowledge; fine-tune (LoRA) for behaviour, format, latency; not for facts that change.
- **LoRA:** `W + (alpha/r) B A`, `B` initialized to 0; trains `2 d r` params per matrix.
- **Quantization/distillation:** fewer bits per weight (memory and bandwidth); small student mimics teacher soft outputs. Measure quality.
- **Serving:** prefill compute-bound (`2 N P` FLOPs), decode memory-bound (`weight bytes / bandwidth` per step at small batch); batching raises throughput until compute-bound at batch about `FLOPs / bandwidth`.
- **Long context:** attention cost `~4 n^2 d` vs linear `~24 n d^2`, equal at `n = 6d`; the KV cache is linear in n; lost in the middle; evaluate at real lengths.
- **Outline topics:** MoE (total vs active parameters, router, load balancing); contamination (n-gram overlap, a lower bound); scaling laws (`C ~ 6 N D`, roughly 20 tokens per parameter as one estimate).
- **Optional PyTorch (not executed in this lesson's environment):** the single-head causal attention above corresponds to `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)`.

```python
# skip
# optional, not executed in this lesson's environment (PyTorch was not available to verify it).
import torch
q = torch.randn(1, 4, 6, 16)   # (batch, heads, tokens, head_dim)
k = torch.randn(1, 4, 6, 16)
v = torch.randn(1, 4, 6, 16)
out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
print(out.shape)               # expected: torch.Size([1, 4, 6, 16])
```
