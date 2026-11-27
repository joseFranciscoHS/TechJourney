# Lesson: deep-learning fundamentals - forward pass, backprop, optimizers, normalization, initialization and debugging

This lesson is self-contained. You do not need any other file to follow it. Everything is written in plain NumPy, and every number shown was produced by running the code in this lesson with fixed seeds. There is no PyTorch in the repository environment, so the neural network, its gradients, SGD, momentum and Adam are all implemented by hand. That is deliberate: if you can write backpropagation yourself and check it numerically, you understand what a framework does for you, and that is what a deep-learning interviewer is probing.

**Who it is for:** you, preparing for a deep-learning / NLP engineering interview. It starts from "what is a neuron" and ends with how a senior person debugs a network that does not learn and estimates its memory and compute.

**Example world:** a tiny **support-ticket category classifier**. Each ticket is a short bag of words, and the network predicts one of three categories: `card_issue`, `transfer_issue`, `account_access`. Real systems use text encoders, but the training mechanics are identical.

## Why this gets asked

Deep-learning interviews rarely ask you to recall a formula. They ask: "your loss is not going down, what do you check?", "why does Adam work better than plain SGD here?", "why do transformers use layer norm and not batch norm?", "what does dropout do at inference time?". A strong answer:

1. Starts from a mechanism ("the gradient is the chain rule applied backward through the layers").
2. Gives a quick diagnostic that settles it ("the initial loss should be about ln(K); overfit one batch").
3. Names a trade-off ("a larger learning rate trains faster until it diverges").
4. Shows you have actually seen the failure ("with sigmoid layers and small init, the gradient reaching the first layer is tiny").

## Glossary (read once, refer back)

- **Neuron:** computes a weighted sum of inputs plus a bias, then applies an activation: `a = f(w . x + b)`.
- **Layer:** a group of neurons that all read the same inputs. With matrices: `A = f(X W + b)`, where `X` has shape (examples, features).
- **Activation function:** a non-linear function (`ReLU`, `tanh`, `sigmoid`) applied after the weighted sum. Without it, stacked layers collapse into one linear layer.
- **Logits:** the raw output scores of the last layer, before softmax.
- **Softmax:** turns logits into probabilities that are positive and sum to 1.
- **Cross-entropy loss:** `-log(probability of the correct class)`, averaged over examples. Low when the model is confident and right.
- **Gradient:** the vector of partial derivatives of the loss with respect to each parameter; it points toward higher loss.
- **Gradient descent:** repeatedly move parameters a small step opposite to the gradient. The step size is the **learning rate**.
- **Backpropagation:** computing all gradients efficiently with the chain rule, from the loss backward through the layers.
- **Epoch / batch / step:** one pass over the training data / the subset of examples used for one update / one parameter update.
- **SGD:** gradient descent on mini-batches. **Momentum:** keep a running average of past gradients to smooth the direction. **Adam:** momentum plus a per-parameter step size based on the gradient's recent size.
- **Weight decay:** shrinks weights a little at each step (L2 regularization).
- **Dropout:** randomly zeroes activations during training to prevent co-adaptation.
- **Batch norm / layer norm:** rescale activations to zero mean and unit variance, across the batch (batch norm) or across the features of one example (layer norm).
- **Initialization:** the random starting weights. The scale matters a great deal.
- **Vanishing / exploding gradients:** gradients that shrink or grow exponentially with depth.
- **Overfitting:** training loss keeps falling while validation loss rises.
- **Residual connection:** `output = input + layer(input)`, giving the gradient a direct path backward.

---

# Level 1: Foundations

Goal: compute a neural-network forward pass by hand, know the common activations, understand the loss, and run gradient descent on a single parameter.

## 1.1 One neuron

A neuron takes inputs `x`, multiplies by weights `w`, adds a bias `b`, and applies an activation `f`. Say a ticket contains the word "card" once and "declined" twice, so `x = [1, 2]`. With weights `w = [0.5, 0.25]` and `b = 0.1`:

```python
import numpy as np

x = np.array([1.0, 2.0])
w = np.array([0.5, 0.25])
b = 0.1
z = float(w @ x + b)
print("weighted sum z:", z)
print("ReLU:", max(z, 0.0), "| tanh:", round(float(np.tanh(z)), 4), "| sigmoid:", round(float(1 / (1 + np.exp(-z))), 4))
```

<!-- output -->
```text
weighted sum z: 1.1
ReLU: 1.1 | tanh: 0.8005 | sigmoid: 0.7503
```

Hand check: `0.5*1 + 0.25*2 + 0.1 = 0.5 + 0.5 + 0.1 = 1.1`. The three activations then squash that number differently: ReLU keeps it, tanh maps it into (-1, 1), sigmoid into (0, 1).

## 1.2 Activations, and why they are needed

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

zs = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
print("z      ", zs)
print("relu   ", np.maximum(zs, 0))
print("tanh   ", np.round(np.tanh(zs), 3))
print("sigmoid", np.round(sigmoid(zs), 3))
print("sigmoid slope at those points (max 0.25):", np.round(sigmoid(zs) * (1 - sigmoid(zs)), 3))
```

<!-- output -->
```text
z       [-4. -1.  0.  1.  4.]
relu    [0. 0. 0. 1. 4.]
tanh    [-0.999 -0.762  0.     0.762  0.999]
sigmoid [0.018 0.269 0.5   0.731 0.982]
sigmoid slope at those points (max 0.25): [0.018 0.197 0.25  0.197 0.018]
```

Two facts to remember. First, the slope of sigmoid is at most 0.25 and nearly zero for large `|z|`; tanh's slope is at most 1; ReLU's slope is exactly 1 for positive inputs. This matters for vanishing gradients (Level 2). Second, **without an activation, depth does nothing**:

```python
rng = np.random.default_rng(0)
W1 = rng.normal(size=(3, 4))
W2 = rng.normal(size=(4, 2))
X_demo = rng.normal(size=(5, 3))
two_linear_layers = (X_demo @ W1) @ W2
one_linear_layer = X_demo @ (W1 @ W2)
print("two stacked linear layers equal one linear layer:", bool(np.allclose(two_linear_layers, one_linear_layer)))
```

<!-- output -->
```text
two stacked linear layers equal one linear layer: True
```

Two linear layers are just one linear layer with weight matrix `W1 @ W2`. The non-linearity between layers is what lets a network represent curved decision boundaries.

## 1.3 A forward pass, by hand

A two-layer network: 2 inputs, 2 hidden neurons with ReLU, 2 output logits, then softmax.

```python
x = np.array([[1.0, 2.0]])                 # shape (1 example, 2 features)
W1 = np.array([[0.5, -0.5], [0.25, 0.75]])
b1 = np.array([0.0, 0.1])
W2 = np.array([[1.0, -1.0], [0.5, 0.5]])
b2 = np.array([0.0, 0.0])

z1 = x @ W1 + b1
a1 = np.maximum(z1, 0)
z2 = a1 @ W2 + b2
e = np.exp(z2 - z2.max())
p = e / e.sum()
print("z1:", z1, "a1:", a1)
print("logits z2:", z2)
print("probabilities:", np.round(p, 4), "sum:", float(p.sum()))
```

<!-- output -->
```text
z1: [[1.  1.1]] a1: [[1.  1.1]]
logits z2: [[ 1.55 -0.45]]
probabilities: [[0.8808 0.1192]] sum: 0.9999999999999999
```

Check by hand. `z1 = [1*0.5 + 2*0.25, 1*(-0.5) + 2*0.75 + 0.1] = [1.0, 1.1]`. Both are positive, so ReLU leaves them. `z2 = [1.0*1 + 1.1*0.5, 1.0*(-1) + 1.1*0.5] = [1.55, -0.45]`. Softmax: `e^1.55 = 4.71`, `e^-0.45 = 0.64`, so the probabilities are `4.71/5.35 = 0.881` and `0.64/5.35 = 0.119`. The network says "class 0, with 88 percent".

Shapes are the main source of bugs: `(1, 2) @ (2, 2) -> (1, 2)`. Always write the shape of every tensor next to it.

## 1.4 The loss

For classification we use **cross-entropy**: minus the log of the probability assigned to the correct class. If the correct class is 0:

```python
p_correct = float(p[0, 0])
print("loss if class 0 is right:", round(-np.log(p_correct), 4))
print("loss if class 1 is right:", round(-np.log(float(p[0, 1])), 4))
print("loss for a coin flip between 2 classes:", round(float(-np.log(0.5)), 4), "= ln(2)")
```

<!-- output -->
```text
loss if class 0 is right: 0.1269
loss if class 1 is right: 2.1269
loss for a coin flip between 2 classes: 0.6931 = ln(2)
```

Confident and right gives a small loss (0.127); confident and wrong gives a big one (2.13). A model that outputs a uniform distribution over K classes has loss `ln(K)`; this number will matter for debugging. Cross-entropy is used rather than accuracy because it is smooth, so gradients tell the model how to improve even before predictions flip.

## 1.5 Gradient descent on one parameter

Training means: move each parameter a small step against its gradient, `w <- w - lr * dL/dw`. The idea is easiest with one parameter. Minimise `L(w) = (w - 3)^2`, whose gradient is `2 (w - 3)` and whose minimum is at `w = 3`.

```python
def descend(lr, steps=8, w=0.0):
    path = [w]
    for _ in range(steps):
        w = w - lr * 2 * (w - 3)
        path.append(round(w, 3))
    return path

print("lr 0.1 (steady)  :", descend(0.1))
print("lr 0.01 (slow)   :", descend(0.01))
print("lr 1.0 (bounces) :", descend(1.0))
print("lr 1.1 (diverges):", descend(1.1))
```

<!-- output -->
```text
lr 0.1 (steady)  : [0.0, 0.6, 1.08, 1.464, 1.771, 2.017, 2.214, 2.371, 2.497]
lr 0.01 (slow)   : [0.0, 0.06, 0.119, 0.176, 0.233, 0.288, 0.342, 0.396, 0.448]
lr 1.0 (bounces) : [0.0, 6.0, 0.0, 6.0, 0.0, 6.0, 0.0, 6.0, 0.0]
lr 1.1 (diverges): [0.0, 6.6, -1.32, 8.184, -3.221, 10.465, -5.958, 13.75, -9.899]
```

The step is `lr * gradient`. With `lr = 0.1` each step removes 20 percent of the remaining distance. With `lr = 0.01` progress is slow. With `lr = 1.0` the update jumps exactly over the minimum and back forever. With `lr = 1.1` each jump overshoots by more than it started, and the iterate explodes. For this quadratic the rule is `lr < 1` for convergence; for a real network the largest stable learning rate depends on the curvature, which you find by experiment.

## Level 1 self-check

- Can you compute `f(w . x + b)` for a small vector and say what each part does?
- Can you explain why a network with no activation functions is just a linear model?
- Can you do a two-layer forward pass on paper and check the shapes?
- Can you say what cross-entropy rewards, and what loss a uniform guess over K classes gives?
- Can you explain, using the one-parameter example, what happens when the learning rate is too small and too big?

---

# Level 2: Working practitioner

Goal: implement a small network and backpropagation, verify it by numerical gradient checking, train with SGD, momentum and Adam, regularize with weight decay and dropout, understand batch norm versus layer norm and initialization, and read loss curves.

## 2.1 The toy ticket data

Each ticket is a vector of word counts over a 10-word vocabulary. Each category prefers some words, and every ticket also contains a little random noise. This is generated, not real data, but it has realistic overlap (the word `pin` appears in two categories; `limit` also).

```python
import pandas as pd

vocab = ["card", "declined", "pin", "transfer", "sent", "pending", "password", "login", "locked", "limit"]
class_words = {
    0: ["card", "declined", "pin", "limit"],          # card_issue
    1: ["transfer", "sent", "pending", "limit"],      # transfer_issue
    2: ["password", "login", "locked", "pin"],        # account_access
}
class_names = ["card_issue", "transfer_issue", "account_access"]

def make_tickets(n, seed):
    g = np.random.default_rng(seed)
    y = g.integers(0, 3, n)
    X = np.zeros((n, len(vocab)))
    for i, c in enumerate(y):
        for _ in range(g.integers(4, 8)):
            w = g.choice(class_words[c]) if g.random() < 0.7 else g.choice(vocab)
            X[i, vocab.index(w)] += 1
    return X, y

X_all, y_all = make_tickets(900, seed=1)
X_train, y_train = X_all[:500], y_all[:500]
X_val, y_val = X_all[500:700], y_all[500:700]
X_test, y_test = X_all[700:], y_all[700:]
print(X_train.shape, np.bincount(y_train), np.bincount(y_val), np.bincount(y_test))
print(pd.DataFrame(X_train[:4].astype(int), columns=vocab).assign(label=[class_names[c] for c in y_train[:4]]).to_string(index=False))
K = 3
print("ln(K) =", round(float(np.log(K)), 4))
```

<!-- output -->
```text
(500, 10) [158 163 179] [71 73 56] [64 74 62]
 card  declined  pin  transfer  sent  pending  password  login  locked  limit          label
    0         1    0         0     2        0         0      0       0      1 transfer_issue
    0         0    2         2     1        0         1      0       0      0 transfer_issue
    0         0    0         0     0        1         2      2       0      1 account_access
    0         0    2         0     0        0         3      2       0      0 account_access
ln(K) = 1.0986
```

## 2.2 Softmax and cross-entropy, done stably

Softmax of a vector `z` is `exp(z_i) / sum_j exp(z_j)`. Big logits overflow `exp`, so we subtract the maximum first; the result is mathematically identical (the maximum cancels in the ratio).

```python
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def ce_loss(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))      # log-softmax
    return float(-logp[np.arange(len(y)), y].mean())

big = np.array([[1000.0, 0.0, -1000.0]])
with np.errstate(all="ignore"):
    naive = np.exp(big) / np.exp(big).sum()
print("naive softmax:", naive)
print("stable softmax:", softmax(big))
print("stable loss for class 0:", abs(ce_loss(big, np.array([0]))))
```

<!-- output -->
```text
naive softmax: [[nan  0.  0.]]
stable softmax: [[1. 0. 0.]]
stable loss for class 0: 0.0
```

The naive version produces `nan` (infinity divided by infinity). Frameworks fuse softmax and cross-entropy into one function for this reason and also because the combined gradient is beautifully simple:

**For softmax followed by cross-entropy, the gradient of the loss with respect to the logits is `probabilities - one_hot(target)`**, divided by the batch size when the loss is a mean. We will use that, and check it numerically.

## 2.3 A two-layer network with hand-written backpropagation

The chain rule says: the gradient at any layer is the gradient from the layer above, multiplied by the local derivative. For `z = a_prev @ W + b`, `a = f(z)`:

- `dL/dW = a_prev.T @ dz`
- `dL/db = dz.sum(axis=0)`
- `dL/da_prev = dz @ W.T`
- `dz = da * f'(z)`

Starting at the top with `dz_logits = (softmax(logits) - one_hot) / n`, we walk backward. The code below supports any number of layers and activation (`tanh`, `relu`, `sigmoid`), optional dropout and weight decay.

```python
ACTS = {
    "tanh": (np.tanh, lambda a: 1 - a**2),                     # derivative written in terms of the output a
    "relu": (lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(float)),
    "sigmoid": (sigmoid, lambda a: a * (1 - a)),
}

def init_mlp(rng, sizes, init="he"):
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        std = {"he": np.sqrt(2 / fan_in), "xavier": np.sqrt(2 / (fan_in + fan_out)), "small": 0.01, "large": 1.0, "zeros": 0.0}[init]
        params.append([rng.normal(0, std, (fan_in, fan_out)) if std > 0 else np.zeros((fan_in, fan_out)), np.zeros(fan_out)])
    return params

def forward(params, X, act="tanh", drop=0.0, rng=None, train=False):
    f, _ = ACTS[act]
    ins, outs, masks = [], [], []
    a = X
    for i, (W, b) in enumerate(params):
        ins.append(a)
        z = a @ W + b
        if i == len(params) - 1:
            logits = z
            break
        a = f(z)
        outs.append(a)
        if train and drop > 0:
            mask = (rng.random(a.shape) >= drop) / (1 - drop)      # "inverted" dropout: rescale so the expected value is unchanged
            a = a * mask
            masks.append(mask)
        else:
            masks.append(None)
    return logits, (ins, outs, masks)

def loss_and_grads(params, X, y, act="tanh", wd=0.0, drop=0.0, rng=None):
    logits, (ins, outs, masks) = forward(params, X, act, drop, rng, train=drop > 0)
    n = len(y)
    P = softmax(logits)
    loss = ce_loss(logits, y) + 0.5 * wd * sum(float((W**2).sum()) for W, _ in params)
    d = P.copy()
    d[np.arange(n), y] -= 1.0
    d /= n                                                          # dL/dlogits
    _, dact = ACTS[act]
    grads = [None] * len(params)
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads[i] = [ins[i].T @ d + wd * W, d.sum(axis=0)]
        if i > 0:
            d = d @ W.T
            if masks[i - 1] is not None:
                d = d * masks[i - 1]
            d = d * dact(outs[i - 1])
    return loss, grads

def predict(params, X, act="tanh"):
    return forward(params, X, act, train=False)[0]

def accuracy(params, X, y, act="tanh"):
    return float((predict(params, X, act).argmax(axis=1) == y).mean())
```

Note that `weight decay` adds `wd * W` to each weight gradient, which is the gradient of `0.5 * wd * sum(W^2)`, and that biases are not decayed. At evaluation time dropout is off (`train=False`), and because we used the "inverted" form (scaling by `1/(1-drop)` during training) no extra scaling is needed at inference.

## 2.4 Verify the gradients numerically

Never trust hand-written backprop until you have **gradient-checked** it. The numerical derivative of the loss with respect to a parameter `theta` is `(L(theta + h) - L(theta - h)) / (2h)` for a tiny `h`. Compare it with the analytic gradient for every parameter of a small network.

```python
def grad_check(params, X, y, act="tanh", wd=0.0, h=1e-5):
    _, grads = loss_and_grads(params, X, y, act, wd)
    worst = 0.0
    for layer, gl in zip(params, grads):
        for arr, g in zip(layer, gl):
            it = np.nditer(arr, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                old = arr[idx]
                arr[idx] = old + h
                lp = loss_and_grads(params, X, y, act, wd)[0]
                arr[idx] = old - h
                lm = loss_and_grads(params, X, y, act, wd)[0]
                arr[idx] = old
                num = (lp - lm) / (2 * h)
                rel = abs(num - g[idx]) / max(abs(num) + abs(g[idx]), 1e-12)
                worst = max(worst, rel)
    return worst

rng = np.random.default_rng(3)
small = init_mlp(rng, [10, 5, 3], init="xavier")
for act in ("tanh", "sigmoid"):
    print(act, "max relative error:", f"{grad_check(small, X_train[:8], y_train[:8], act):.2e}")
print("tanh with weight decay 0.1:", f"{grad_check(small, X_train[:8], y_train[:8], 'tanh', wd=0.1):.2e}")
```

<!-- output -->
```text
tanh max relative error: 6.44e-10
sigmoid max relative error: 9.70e-09
tanh with weight decay 0.1: 1.09e-08
```

A relative error around `1e-7` or smaller means the analytic gradients match the numerical ones. If you get `1e-2`, backprop is wrong somewhere. (ReLU has a kink at zero where the numerical derivative can legitimately disagree at a few points, so check with `tanh` or `sigmoid` first.) Gradient checking is slow, you do it once on a tiny network, not during real training.

## 2.5 Optimizers: SGD, momentum, Adam

All three take the gradient and decide the step.

- **SGD:** `p <- p - lr * g`.
- **Momentum:** keep a velocity `v <- beta * v + g`, then `p <- p - lr * v`. Steps along a consistent direction build up speed; zig-zags cancel.
- **Adam:** keep a running mean of the gradient `m` (like momentum) and of its square `v`. The step is `lr * m_hat / (sqrt(v_hat) + eps)`, where `m_hat` and `v_hat` are corrections for the zero start. Each parameter gets its own effective learning rate: ones with consistently large gradients take smaller steps.

```python
def make_opt(kind, params, lr, beta=0.9, b1=0.9, b2=0.999, eps=1e-8):
    arrays = [a for layer in params for a in layer]
    return {"kind": kind, "lr": lr, "beta": beta, "b1": b1, "b2": b2, "eps": eps, "t": 0, "arrays": arrays,
            "m": [np.zeros_like(a) for a in arrays], "v": [np.zeros_like(a) for a in arrays]}

def opt_step(st, grads):
    st["t"] += 1
    gs = [g for gl in grads for g in gl]
    for a, g, m, v in zip(st["arrays"], gs, st["m"], st["v"]):
        if st["kind"] == "sgd":
            a -= st["lr"] * g
        elif st["kind"] == "momentum":
            m *= st["beta"]
            m += g
            a -= st["lr"] * m
        else:
            m *= st["b1"]
            m += (1 - st["b1"]) * g
            v *= st["b2"]
            v += (1 - st["b2"]) * g * g
            m_hat = m / (1 - st["b1"] ** st["t"])
            v_hat = v / (1 - st["b2"] ** st["t"])
            a -= st["lr"] * m_hat / (np.sqrt(v_hat) + st["eps"])

def train(params, kind, lr, epochs, batch=32, act="tanh", wd=0.0, drop=0.0, seed=0, Xtr=None, ytr=None, Xva=None, yva=None):
    Xtr = X_train if Xtr is None else Xtr
    ytr = y_train if ytr is None else ytr
    Xva = X_val if Xva is None else Xva
    yva = y_val if yva is None else yva
    g = np.random.default_rng(seed)
    st = make_opt(kind, params, lr)
    hist = []
    for ep in range(epochs):
        order = g.permutation(len(ytr))
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            _, grads = loss_and_grads(params, Xtr[idx], ytr[idx], act, wd, drop, g)
            opt_step(st, grads)
        hist.append((ce_loss(predict(params, Xtr, act), ytr), ce_loss(predict(params, Xva, act), yva),
                     accuracy(params, Xtr, ytr, act), accuracy(params, Xva, yva, act)))
    return np.array(hist)

# initial loss check: a freshly initialised net should score about ln(K) = 1.0986
p0 = init_mlp(np.random.default_rng(0), [10, 16, 3], init="xavier")
print("initial train loss:", round(ce_loss(predict(p0, X_train), y_train), 4), "vs ln(3) =", round(float(np.log(3)), 4))

rows = []
for kind, lr in [("sgd", 0.1), ("momentum", 0.1), ("adam", 0.01)]:
    params = init_mlp(np.random.default_rng(0), [10, 16, 3], init="xavier")
    h = train(params, kind, lr, epochs=30)
    rows.append({"optimizer": f"{kind} lr={lr}", "loss@1": h[0, 0], "loss@5": h[4, 0], "loss@15": h[14, 0], "loss@30": h[29, 0], "val_acc@30": h[29, 3]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

<!-- output -->
```text
initial train loss: 1.1284 vs ln(3) = 1.0986
      optimizer  loss@1  loss@5  loss@15  loss@30  val_acc@30
     sgd lr=0.1   0.508   0.220    0.168    0.152       0.915
momentum lr=0.1   0.229   0.162    0.117    0.097       0.910
   adam lr=0.01   0.358   0.167    0.139    0.111       0.910
```

Read it. A fresh network starts near `ln(3) = 1.099` (we print 1.128). After one epoch the training loss is 0.508 for SGD, 0.358 for Adam and 0.229 for momentum. Plain SGD has no memory so it is the slowest here; momentum with the same lr is the fastest, since it is effectively taking steps up to 10 times larger along directions where the gradient is consistent; Adam with a much smaller lr is in between because every parameter is rescaled to a sensible step. By epoch 30 all three have similar validation accuracy (about 0.91). The ranking depends on the problem and on the learning rate: the typical picture is that Adam needs less tuning, while SGD with momentum often generalises as well when tuned carefully. Learning rates are not comparable across optimizers; always tune per optimizer.

**Batch size:** smaller batches give noisier gradients (a regularizing effect, more updates per epoch), larger batches give smoother gradients and better hardware use but usually need a higher learning rate and can generalise slightly worse.

```python
rows = []
for batch in (8, 32, 128, 500):
    params = init_mlp(np.random.default_rng(0), [10, 16, 3], init="xavier")
    h = train(params, "adam", 0.01, epochs=15, batch=batch)
    rows.append({"batch": batch, "updates_per_epoch": int(np.ceil(500 / batch)), "train_loss@15": h[14, 0], "val_loss@15": h[14, 1]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

<!-- output -->
```text
 batch  updates_per_epoch  train_loss@15  val_loss@15
     8                 63          0.118        0.271
    32                 16          0.139        0.238
   128                  4          0.168        0.235
   500                  1          0.333        0.346
```

With the same number of epochs the small batch makes many more updates and reaches the lowest training loss (0.118 at batch 8 against 0.168 at batch 128); the full batch (500) makes just one update per epoch, 15 in total, and is still at 0.333. Note that the lowest *validation* loss belongs to batch 32 and 128 (0.238 and 0.235), not to batch 8 (0.271): more updates fit the training set harder, not necessarily better. "Epochs" is not a fair unit across batch sizes; "updates" is.

## 2.6 Weight decay and dropout

**Weight decay** adds `wd * W` to the gradient, so every step also shrinks the weights toward zero; it is the L2 penalty from classical ML and it discourages large weights that fit noise. With plain SGD, L2 regularization and weight decay are the same thing. With Adam they differ (the L2 term gets divided by Adam's per-parameter scale), which is why decoupled weight decay (AdamW) is used for transformers; here we apply the simple L2 form.

**Dropout** zeroes each hidden activation with probability `p` during training and scales the survivors by `1/(1-p)`. The network cannot rely on any single neuron, so it learns redundant features. At inference all neurons are used and no scaling is needed (inverted dropout).

```python
g = np.random.default_rng(5)
a = np.ones((10000, 1))
mask = (g.random(a.shape) >= 0.5) / (1 - 0.5)
print("fraction kept:", round(float((mask > 0).mean()), 3), "| mean activation after dropout (expected 1.0):", round(float((a * mask).mean()), 3))

# small training set, large network, so overfitting is visible
Xs, ys = X_train[:60], y_train[:60]
rows = []
for label, wd, drop in [("none", 0.0, 0.0), ("weight decay 0.01", 0.01, 0.0), ("dropout 0.3", 0.0, 0.3), ("both", 0.01, 0.3)]:
    params = init_mlp(np.random.default_rng(0), [10, 64, 64, 3], init="he")
    h = train(params, "adam", 0.005, epochs=150, batch=20, act="relu", wd=wd, drop=drop, Xtr=Xs, ytr=ys)
    rows.append({"regularization": label, "train_loss": h[-1, 0], "val_loss": h[-1, 1], "best_val_loss": h[:, 1].min(), "val_acc": h[-1, 3]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

<!-- output -->
```text
fraction kept: 0.498 | mean activation after dropout (expected 1.0): 0.996
   regularization  train_loss  val_loss  best_val_loss  val_acc
             none       0.000     0.571          0.281    0.895
weight decay 0.01       0.021     0.298          0.264    0.885
      dropout 0.3       0.001     0.692          0.290    0.895
             both       0.017     0.366          0.283    0.875
```

On 60 training tickets and a 64x64 network, the unregularized model drives the training loss to 0.000 while its final validation loss (0.571) is about twice its best value earlier in training (0.281): overfitting. Weight decay 0.01 closes most of the gap (final 0.298 against a best of 0.264). Dropout 0.3 on its own did **not** help here: its final validation loss (0.692) is even worse, because after 150 epochs the network still memorizes the 60 tickets (its training loss, measured with dropout off, is 0.001); dropout is not a guarantee. Combined with weight decay the result is in between (0.366). The honest summary: regularizers need tuning, and with so little data early stopping (keep the epoch with the lowest validation loss) and more data matter more.

## 2.7 Batch norm versus layer norm

Both rescale activations to zero mean and unit variance (then usually apply a learned scale and shift). They differ in **what they average over**:

- **Batch norm:** for each feature, across the examples in the batch. Statistics depend on the batch, so the model behaves differently with different batch sizes, and at inference it uses running averages collected during training.
- **Layer norm:** for each example, across its features. No dependence on other examples, no batch statistics, same computation in training and inference.

```python
def batchnorm(x, eps=1e-5):
    return (x - x.mean(axis=0)) / np.sqrt(x.var(axis=0) + eps)

def layernorm(x, eps=1e-5):
    return (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + eps)

g = np.random.default_rng(8)
batch = g.normal(5, 3, size=(4, 6))          # 4 examples, 6 features, not centred
bn, ln = batchnorm(batch), layernorm(batch)
print("after batch norm: per-FEATURE mean", np.round(bn.mean(axis=0), 3), "std", np.round(bn.std(axis=0), 3))
print("after layer norm: per-EXAMPLE mean", np.round(ln.mean(axis=1), 3), "std", np.round(ln.std(axis=1), 3))

one = batch[:1]
print("layer norm of example 0 alone equals its value inside the batch:", bool(np.allclose(layernorm(one), ln[:1])))
print("batch norm of example 0 alone equals its value inside the batch:", bool(np.allclose(batchnorm(one), bn[:1])))
print("batch norm of a single example:", np.round(batchnorm(one), 3))
```

<!-- output -->
```text
after batch norm: per-FEATURE mean [ 0.  0. -0. -0. -0. -0.] std [1. 1. 1. 1. 1. 1.]
after layer norm: per-EXAMPLE mean [ 0.  0. -0.  0.] std [1. 1. 1. 1.]
layer norm of example 0 alone equals its value inside the batch: True
batch norm of example 0 alone equals its value inside the batch: False
batch norm of a single example: [[0. 0. 0. 0. 0. 0.]]
```

Batch norm needs several examples. Its output for example 0 changes depending on which other examples share the batch, and with a batch of one the variance is zero and the output collapses to all zeros. Layer norm gives the same answer for example 0 in every situation. That is why **transformers use layer norm**: sequences have variable length and padding, batches can be small or even one example at inference, and computations must be identical in training and serving. Batch norm remains popular in convolutional networks with large batches.

## 2.8 Initialization

If the starting weights are too small, signals shrink layer by layer; if too large, they blow up or saturate. A rule of thumb that keeps the variance of activations roughly constant is: **Xavier/Glorot** (`var = 2/(fan_in + fan_out)`, for tanh/sigmoid) and **He** (`var = 2/fan_in`, for ReLU, which zeroes half the signals).

```python
def activation_stats(init, act, depth=10, width=100, seed=0):
    g = np.random.default_rng(seed)
    params = init_mlp(g, [width] * (depth + 1), init=init)
    f, _ = ACTS[act]
    a = g.normal(size=(256, width))
    stds = []
    for W, b in params[:-1]:
        a = f(a @ W + b)
        stds.append(round(float(a.std()), 4))
    return stds

print("tanh, small init (0.01):", activation_stats("small", "tanh")[::3], "<- activations collapse toward 0")
print("tanh, large init (1.0) :", activation_stats("large", "tanh")[::3], "<- saturate at +/-1")
print("tanh, Xavier           :", activation_stats("xavier", "tanh")[::3], "<- shrink slowly")
print("relu, Xavier           :", activation_stats("xavier", "relu")[::3], "<- shrink, as ReLU halves the variance")
print("relu, He               :", activation_stats("he", "relu")[::3], "<- stable")
```

<!-- output -->
```text
tanh, small init (0.01): [0.0984, 0.0001, 0.0] <- activations collapse toward 0
tanh, large init (1.0) : [0.9578, 0.9573, 0.956] <- saturate at +/-1
tanh, Xavier           : [0.6252, 0.3587, 0.2638] <- shrink slowly
relu, Xavier           : [0.5839, 0.2172, 0.0742] <- shrink, as ReLU halves the variance
relu, He               : [0.8258, 0.869, 0.8391] <- stable
```

(Each list shows the activation standard deviation at layers 1, 4 and 7.) With small initial weights the activation size collapses to 0.0001 by layer 4, so deep layers see nothing. With weights of size 1, `tanh` units saturate: the standard deviation sits near 0.96, i.e. almost every unit is at +-1 where the slope is nearly zero. Xavier with `tanh` shrinks only slowly (0.63 to 0.26 over seven layers; real networks do better with normalization layers), Xavier with ReLU shrinks faster because ReLU zeroes half the signal, and He with ReLU keeps the size essentially constant (about 0.83 to 0.87). That is why the rule is matched: He for ReLU, Xavier for tanh/sigmoid.

## 2.9 Vanishing and exploding gradients

The gradient reaching an early layer is a product of one factor per layer above it (weights times activation slopes). If the typical factor is below 1 the product vanishes; above 1 it explodes. We measure the gradient size at each layer of a 10-layer network:

```python
def layer_grad_norms(init, act, depth=10, width=50, seed=0):
    g = np.random.default_rng(seed)
    params = init_mlp(g, [10] + [width] * depth + [3], init=init)
    Xb = X_train[:64]
    yb = y_train[:64]
    _, grads = loss_and_grads(params, Xb, yb, act)
    return [float(np.linalg.norm(gl[0])) for gl in grads]

for label, init, act in [("sigmoid + Xavier", "xavier", "sigmoid"), ("tanh + Xavier", "xavier", "tanh"), ("relu + He", "he", "relu"), ("tanh + large init", "large", "tanh")]:
    norms = layer_grad_norms(init, act)
    print(f"{label:<20} grad norm first layer: {norms[0]:.2e} | middle: {norms[len(norms)//2]:.2e} | last: {norms[-1]:.2e}")
```

<!-- output -->
```text
sigmoid + Xavier     grad norm first layer: 6.97e-07 | middle: 6.98e-04 | last: 6.93e-01
tanh + Xavier        grad norm first layer: 5.60e-01 | middle: 6.45e-01 | last: 3.50e-01
relu + He            grad norm first layer: 2.86e-01 | middle: 6.54e-01 | last: 1.22e+00
tanh + large init    grad norm first layer: 1.01e+03 | middle: 3.12e+01 | last: 1.31e+00
```

With sigmoid (slope at most 0.25) the gradient norm shrinks from 0.69 at the last layer to 7e-07 at the first, which means the first layers barely learn: the **vanishing gradient** problem. Tanh with Xavier and ReLU with He keep gradients at comparable sizes across layers (0.3 to 1.2). Large initial weights do the opposite: the first-layer gradient is about 1000 times larger than the last layer's, an **exploding gradient**. The standard remedies: ReLU-like activations, good initialization, normalization layers, residual connections (Level 3), and, for exploding gradients, gradient clipping (Level 3).

## 2.10 Reading loss curves

Always plot (or at least tabulate) train and validation loss per epoch. A model small enough to overfit shows the typical pattern:

```python
params = init_mlp(np.random.default_rng(0), [10, 64, 64, 3], init="he")
h = train(params, "adam", 0.005, epochs=120, batch=20, act="relu", Xtr=X_train[:60], ytr=y_train[:60])
curve = pd.DataFrame({"epoch": range(1, 121), "train_loss": h[:, 0], "val_loss": h[:, 1], "val_acc": h[:, 3]}).iloc[[0, 4, 9, 19, 39, 79, 119]]
print(curve.round(3).to_string(index=False))
print("epoch of best validation loss:", int(h[:, 1].argmin()) + 1)
```

<!-- output -->
```text
 epoch  train_loss  val_loss  val_acc
     1       0.604     0.549    0.805
     5       0.173     0.313    0.890
    10       0.047     0.292    0.885
    20       0.007     0.349    0.890
    40       0.001     0.425    0.900
    80       0.000     0.501    0.900
   120       0.000     0.545    0.895
epoch of best validation loss: 8
```

| What you see | Likely meaning | What to try |
| --- | --- | --- |
| Both losses high and flat | underfitting, learning rate too low, or a bug | larger model, higher lr, check the pipeline |
| Train loss falls, validation loss falls then rises | overfitting after the turning point | early stopping, regularization, more data |
| Train loss noisy or jumping up | learning rate too high or batch too small | lower lr, larger batch, gradient clipping |
| Loss becomes `nan` or inf | divergence, bad input values, `log(0)` | lower lr, check data, clip gradients |
| Train loss falls, validation loss never does | train/validation mismatch or leakage in reverse | check the split and preprocessing |
| Loss starts far above ln(K) | wrong initialization or a bug in the loss | check the initial-loss test |

Early stopping means: keep the weights from the epoch with the lowest validation loss. The validation set is then used for a decision, so you need a separate test set for the final number.

### Warning 1: softmax followed by a loss that already applies softmax

Many frameworks' classification losses take **logits** and apply log-softmax inside. If you pass probabilities, the loss squashes them a second time.

```python
logits = np.array([[8.0, 0.0, -8.0]])
y1 = np.array([0])
once = ce_loss(logits, y1)
probs = softmax(logits)
twice = ce_loss(probs, y1)                # treats probabilities as logits
print("probabilities:", np.round(probs, 5))
print("loss on logits (correct):", round(once, 5))
print("loss on probabilities (double softmax):", round(twice, 4), "<- cannot go below", round(float(-np.log(np.exp(1) / (np.exp(1) + 2))), 4))
```

<!-- output -->
```text
probabilities: [[9.9966e-01 3.4000e-04 0.0000e+00]]
loss on logits (correct): 0.00034
loss on probabilities (double softmax): 0.5517 <- cannot go below 0.5514
```

A confidently right prediction should give a loss near 0 (0.00034 above), but the double-softmax loss is stuck near 0.55 because the probabilities lie between 0 and 1, so their softmax cannot be sharper than `e / (e + 2)`. Training still runs, which is why this bug hides: the model just learns slowly with a weak gradient. **Fix:** pass raw logits to a loss that applies softmax; apply softmax only when you need probabilities for output.

### Warning 2: forgetting to zero the gradients

In frameworks that accumulate gradients (PyTorch adds into `.grad`), forgetting to reset them before each backward pass makes each step use the sum of all previous gradients. The same bug in our one-parameter example:

```python
def run(zero_grad, steps=12, lr=0.1):
    w, acc = 0.0, 0.0
    out = []
    for _ in range(steps):
        grad = 2 * (w - 3)
        acc = grad if zero_grad else acc + grad
        w = w - lr * acc
        out.append(round(w, 2))
    return out

print("grads reset each step     :", run(True))
print("grads accumulate (the bug):", run(False))
```

<!-- output -->
```text
grads reset each step     : [0.6, 1.08, 1.46, 1.77, 2.02, 2.21, 2.37, 2.5, 2.6, 2.68, 2.74, 2.79]
grads accumulate (the bug): [0.6, 1.68, 3.02, 4.36, 5.43, 6.01, 5.99, 5.37, 4.28, 2.93, 1.59, 0.54]
```

The correct version converges smoothly towards 3 (2.79 after 12 steps); the buggy one overshoots to about 6, then swings back, because stale gradients keep pushing. **Fix:** zero (or reassign) the gradients at the start of every step.

### Warning 3: leaving dropout on at evaluation

```python
params = init_mlp(np.random.default_rng(0), [10, 32, 3], init="he")
train(params, "adam", 0.01, epochs=10, act="relu", drop=0.5)
xq = X_val[:1]
g = np.random.default_rng(1)
train_mode = [np.round(softmax(forward(params, xq, "relu", 0.5, g, train=True)[0])[0], 3).tolist() for _ in range(3)]
eval_mode = [np.round(softmax(forward(params, xq, "relu", train=False)[0])[0], 3).tolist() for _ in range(3)]
print("dropout ON  (three calls, same input):", train_mode)
print("dropout OFF (three calls, same input):", eval_mode)
```

<!-- output -->
```text
dropout ON  (three calls, same input): [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.805, 0.005, 0.19]]
dropout OFF (three calls, same input): [[0.999, 0.0, 0.001], [0.999, 0.0, 0.001], [0.999, 0.0, 0.001]]
```

With dropout still active the same ticket gets different predictions on different calls (the third call above is noticeably less confident), which is unacceptable for a service. Always switch to evaluation mode (`model.eval()` in PyTorch) for validation, testing and serving. The same switch controls batch-norm running statistics.

### Warning 4: a learning rate that is too high

```python
for lr in (0.01, 0.3, 3.0, 30.0):
    params = init_mlp(np.random.default_rng(0), [10, 16, 3], init="xavier")
    with np.errstate(all="ignore"):
        h = train(params, "sgd", lr, epochs=10, act="relu")
    print(f"sgd lr={lr:<5} loss by epoch:", np.round(h[[0, 4, 9], 0], 3))
```

<!-- output -->
```text
sgd lr=0.01  loss by epoch: [1.082 0.846 0.648]
sgd lr=0.3   loss by epoch: [0.327 0.183 0.152]
sgd lr=3.0   loss by epoch: [1.131 0.461 0.348]
sgd lr=30.0  loss by epoch: [6.952 2.812 6.768]
```

A small learning rate (0.01) learns slowly (0.648 after 10 epochs), a moderate one (0.3) is fast (0.152), a larger one (3.0) is clearly worse (0.348), and a far too large one (30) leaves the loss around 7 and jumping up and down, much worse than the 1.10 of a uniform guess. When the loss is jumpy, lower the learning rate first. A learning-rate sweep over powers of ten (1e-4 to 1) is the cheapest experiment in deep learning.

### Warning 5: fitting normalization statistics on the test set

```python
shift = np.random.default_rng(2).normal(2.0, 1.0, size=(200, 3)) + np.array([0.0, 5.0, 10.0])
train_part, test_part = shift[:150], shift[150:]
test_part = test_part + 1.0                                      # a slightly shifted test distribution
mu_tr, sd_tr = train_part.mean(axis=0), train_part.std(axis=0)
right = (test_part - mu_tr) / sd_tr
wrong = (test_part - test_part.mean(axis=0)) / test_part.std(axis=0)
print("test mean after scaling with TRAIN statistics:", np.round(right.mean(axis=0), 2), "(shift is visible, as in production)")
print("test mean after scaling with TEST statistics :", np.round(wrong.mean(axis=0), 2), "(shift erased)")
```

<!-- output -->
```text
test mean after scaling with TRAIN statistics: [0.95 1.02 0.82] (shift is visible, as in production)
test mean after scaling with TEST statistics : [ 0.  0. -0.] (shift erased)
```

Standardizing the test set with its own statistics hides exactly the distribution shift you want to measure. Fit the mean and standard deviation on the training data, store them with the model, and apply them to everything else (this is also what a batch-norm layer's running averages do at inference).

## Level 2 self-check

- Can you write the gradient of cross-entropy-with-softmax with respect to the logits, and say how you checked it?
- Can you explain SGD, momentum and Adam each in one sentence?
- Can you say what dropout does at training and at inference, and why "inverted" dropout needs no extra scaling at test time?
- Can you state the difference between batch norm and layer norm, and why transformers use layer norm?
- Can you explain vanishing gradients with sigmoid and how ReLU/He init and residuals help?
- Can you read a loss table and say whether the model is under- or overfitting?

---

# Level 3: Senior / Lead

Goal: understand why transformers use residual connections and layer norm, learning-rate warmup and schedules, gradient clipping, mixed precision, a systematic debugging checklist, memory and compute estimation, and reproducibility.

## 3.1 Residual connections: a path for the gradient

A residual (skip) connection computes `h_next = h + layer(h)` instead of `h_next = layer(h)`. During backprop the gradient has two routes: through the layer and straight through the identity. The identity route contributes a factor of exactly 1 per layer, so the gradient can reach early layers however deep the network is. We measure how much gradient survives from the top to the input of a 50-layer stack:

```python
def input_grad_norm(depth, residual, width=64, seed=0):
    g = np.random.default_rng(seed)
    Ws = [g.normal(0, 0.7 / np.sqrt(width), (width, width)) for _ in range(depth)]
    h = g.normal(size=(1, width))
    hs = [h]
    for W in Ws:
        branch = np.tanh(h @ W)
        h = h + 0.1 * branch if residual else branch
        hs.append(h)
    grad = np.ones((1, width)) / np.sqrt(width)               # gradient with norm 1 arriving at the top
    for W, h_in in zip(reversed(Ws), reversed(hs[:-1])):
        local = (1 - np.tanh(h_in @ W) ** 2)
        branch_grad = (grad * (0.1 if residual else 1.0) * local) @ W.T
        grad = grad + branch_grad if residual else branch_grad
    return float(np.linalg.norm(grad))

for depth in (5, 20, 50):
    print(f"depth {depth:>2}: plain gradient norm at input = {input_grad_norm(depth, False):.2e} | residual = {input_grad_norm(depth, True):.2e}")
```

<!-- output -->
```text
depth  5: plain gradient norm at input = 9.30e-02 | residual = 1.01e+00
depth 20: plain gradient norm at input = 2.81e-04 | residual = 1.01e+00
depth 50: plain gradient norm at input = 1.65e-08 | residual = 1.12e+00
```

(Each case starts with a gradient of norm 1 at the top; weights have standard deviation 0.7/sqrt(width) and the residual branch is scaled by 0.1.) In the plain stack the gradient at the input decays from 9e-02 at depth 5 to 3e-04 at depth 20 and 2e-08 at depth 50. With the identity path it stays at about 1 at every depth. (With a larger branch scale it can grow instead, which is why residual networks still use sensible scales and normalization.) This is the main reason very deep networks became trainable, and why every transformer block is written `x = x + attention(norm(x))` and `x = x + mlp(norm(x))`.

**Transformer norm placement.** The original transformer applied layer norm after the residual addition ("post-norm"); most modern large models apply it before each sub-layer ("pre-norm"), which keeps the identity path clean and trains more stably at depth. If asked, say the trade-off in one line: pre-norm is easier to train deeper, post-norm can reach slightly better results when it trains but needs more careful warmup.

## 3.2 Learning-rate warmup and schedules

Common practice for transformers is **warmup** (start with a tiny learning rate and ramp up linearly over the first few hundred or thousand steps) followed by a **decay** (cosine or linear down towards zero). A typical explanation for warmup: at the beginning, Adam's second-moment estimate is based on very few gradients and the weights are random, so large steps can destabilise training; a ramp gives the estimates time to settle. This is a widely used heuristic rather than a theorem, so describe it as practice.

```python
def lr_at(step, total=1000, warmup=100, peak=1e-3, floor=1e-5):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + 0.5 * (peak - floor) * (1 + np.cos(np.pi * progress))

for s in (0, 49, 99, 100, 300, 550, 800, 999):
    print(f"step {s:>4}: lr = {lr_at(s):.6f}")
```

<!-- output -->
```text
step    0: lr = 0.000010
step   49: lr = 0.000500
step   99: lr = 0.001000
step  100: lr = 0.001000
step  300: lr = 0.000884
step  550: lr = 0.000505
step  800: lr = 0.000126
step  999: lr = 0.000010
```

The schedule rises to the peak at step 99, then follows half a cosine down to the floor. Two cautions: the schedule's length must match the real number of steps (a cosine for 10,000 steps used for 3,000 stops at a high rate), and when you change batch size the peak rate usually needs adjusting.

## 3.3 Gradient clipping

Occasionally a batch produces a huge gradient (a rare long sequence, a bad example). One step with that gradient can wreck the weights. **Clipping by global norm** rescales all gradients together if their combined L2 norm exceeds a limit, preserving direction.

```python
def clip_global_norm(grads, max_norm):
    flat = [g for gl in grads for g in gl]
    total = float(np.sqrt(sum((g**2).sum() for g in flat)))
    scale = min(1.0, max_norm / (total + 1e-12))
    return [[g * scale for g in gl] for gl in grads], total

params = init_mlp(np.random.default_rng(0), [10, 16, 3], init="xavier")
_, grads = loss_and_grads(params, X_train[:32], y_train[:32], "tanh")
spiky = [[g * 1.0 for g in gl] for gl in grads]
spiky[0][0] = spiky[0][0] * 1000.0               # one corrupted batch produces a 1000x gradient in layer 1
clipped, before = clip_global_norm(spiky, 1.0)
after = float(np.sqrt(sum((g**2).sum() for gl in clipped for g in gl)))
print("global grad norm before clipping:", round(before, 2), "| after:", round(after, 4))
```

<!-- output -->
```text
global grad norm before clipping: 747.23 | after: 1.0
```

The direction is kept and the length is capped, so a single bad batch cannot throw the model far away. Typical limits are around 1.0, and it is a good idea to log the pre-clip norm: a norm that spikes regularly is a symptom of a deeper problem (data, learning rate, initialization).

## 3.4 Mixed precision and why loss scaling exists

Training in half precision (float16) halves memory and speeds up arithmetic, but float16 has a narrow range and few significant digits. Gradients can be so small that they become exactly zero (**underflow**). The fix is **loss scaling**: multiply the loss (hence all gradients) by a large constant before backprop, then divide it out in float32 before the update.

```python
tiny_grad = 1e-8
print("float32 holds it:", np.float32(tiny_grad))
print("float16 holds it:", np.float16(tiny_grad), "<- underflow to zero")
scale = 65536.0
scaled = np.float16(tiny_grad * scale)
print("scaled by 65536 in float16:", scaled, "-> unscaled in float32:", np.float32(scaled) / np.float32(scale))
with np.errstate(over="ignore"):
    too_big = np.float16(70000.0)
print("float16 largest finite value:", np.finfo(np.float16).max, "| 70000 becomes:", too_big)
print("float16 near 2048 cannot store +1:", np.float16(2049.0), "| spacing there is", np.float16(2048.0) - np.float16(2047.0), "below, 2 above")
```

<!-- output -->
```text
float32 holds it: 1e-08
float16 holds it: 0.0 <- underflow to zero
scaled by 65536 in float16: 0.000655 -> unscaled in float32: 9.997166e-09
float16 largest finite value: 6.55e+04 | 70000 becomes: inf
float16 near 2048 cannot store +1: 2.048e+03 | spacing there is 1.0 below, 2 above
```

A gradient of 1e-8 vanishes in float16 but survives when scaled. Float16's largest finite value is 65504 (bigger numbers become `inf`), and near 2048 it can no longer store odd integers. bfloat16, common on modern accelerators, keeps float32's range but with even fewer digits, so it usually does not need loss scaling; NumPy has no native bfloat16, so we do not demonstrate it here. Keep the master copy of the weights and the optimizer state in float32 ("mixed" precision), and keep reductions such as softmax and loss sums in float32.

## 3.5 The debugging checklist for a network that does not learn

Work from the cheapest test to the most expensive, and change one thing at a time.

1. **Look at the data.** Print a few inputs and labels. Check ranges, NaNs, class balance, and that each label belongs to its input.
2. **Initial loss equals ln(K).** With a sensible init and balanced classes, the first-batch loss should be near `ln(number of classes)`. Much higher means a bug in the loss, labels, or init; much lower means the labels leak.
3. **Check shapes.** Print every tensor shape; look for accidental broadcasting (a `(32,)` minus a `(32, 1)` silently becomes `(32, 32)`).
4. **Overfit one small batch.** Take 16 examples. A healthy network and optimizer should drive the loss to about zero. If it cannot, the problem is in the model, loss, gradient or optimizer, not the data.
5. **Gradient check** a tiny version, and print gradient norms per layer.
6. **Label alignment / shuffle test.** Train on the full training set with correctly aligned labels and with shuffled labels; the shuffled version must stay at chance on validation. Overfit-one-batch can pass even with misaligned labels because the network just memorizes.
7. **Learning-rate sweep**, regularization off.
8. **Only then** tune architecture, regularization and schedule.

```python
def initial_loss_check(params, X, y, K, act="tanh"):
    return ce_loss(predict(params, X, act), y), float(np.log(K))

def overfit_one_batch(act="tanh", kind="adam", lr=0.01, steps=300, sign=-1.0, seed=0):
    params = init_mlp(np.random.default_rng(seed), [10, 32, 3], init="xavier")
    Xb, yb = X_train[:16], y_train[:16]
    st = make_opt(kind, params, lr)
    for _ in range(steps):
        _, grads = loss_and_grads(params, Xb, yb, act)
        if sign > 0:                                         # a deliberately injected bug: gradient ASCENT
            grads = [[-g for g in gl] for gl in grads]
        opt_step(st, grads)
    return ce_loss(predict(params, Xb, act), yb), accuracy(params, Xb, yb, act)

p = init_mlp(np.random.default_rng(0), [10, 32, 3], init="xavier")
l0, lnk = initial_loss_check(p, X_train, y_train, 3)
print(f"initial loss {l0:.3f} vs ln(K) {lnk:.3f}")
print("overfit one batch, correct code :", tuple(round(v, 3) for v in overfit_one_batch()))
print("overfit one batch, ascent bug   :", tuple(round(v, 3) for v in overfit_one_batch(sign=+1.0)))

# label shuffle sanity check on the full data
majority_rate = np.bincount(y_all[500:]).max() / len(y_all[500:])
print("held-out majority-class rate (constant guess):", round(float(majority_rate), 3))
rng = np.random.default_rng(0)
shuffled_labels = rng.permutation(y_train)
for label, ylab in [("aligned labels ", y_train), ("shuffled labels", shuffled_labels)]:
    params = init_mlp(np.random.default_rng(0), [10, 16, 3], init="xavier")
    h = train(params, "adam", 0.01, epochs=30, ytr=ylab)
    held_out = accuracy(params, X_all[500:], y_all[500:])          # validation + test rows together (400 rows) for a steadier number
    print(f"{label}: train acc {h[-1, 2]:.3f} | held-out acc {held_out:.3f}")
```

<!-- output -->
```text
initial loss 1.350 vs ln(K) 1.099
overfit one batch, correct code : (0.001, 1.0)
overfit one batch, ascent bug   : (194.636, 0.062)
held-out majority-class rate (constant guess): 0.367
aligned labels : train acc 0.952 | held-out acc 0.915
shuffled labels: train acc 0.484 | held-out acc 0.420
```

Read it. The initial loss (1.35) is in the right ballpark of `ln(3) = 1.10`; it is not exact because our inputs are raw counts rather than normalised values, so the random logits have some spread. Values like 5, or 0.1, would signal a bug. The correct code overfits one batch (loss near zero, accuracy 1.0), while the sign-flipped update makes the loss *explode*. The shuffle test shows the other side: with shuffled labels the network memorizes part of the training set (0.484) but held-out accuracy collapses to 0.42, close to the majority-class rate printed above, while aligned labels give 0.915. If your real pipeline's validation accuracy is at chance, test whether labels are aligned with inputs (a classic cause is shuffling X and y separately).

### Warning 6: all-zero (or all-equal) initialization breaks symmetry

```python
params = init_mlp(np.random.default_rng(0), [10, 8, 3], init="zeros")
h = train(params, "adam", 0.01, epochs=20, act="tanh")
print("loss by epoch:", np.round(h[[0, 9, 19], 0], 4), "(ln 3 = 1.0986)")
print("first-layer weight columns identical:", bool(np.allclose(params[0][0], params[0][0][:, :1])))
print("hidden neurons all have the same weights, accuracy:", round(float(h[-1, 3]), 3))
```

<!-- output -->
```text
loss by epoch: [1.0974 1.0972 1.0972] (ln 3 = 1.0986)
first-layer weight columns identical: True
hidden neurons all have the same weights, accuracy: 0.28
```

If every weight starts at zero, every hidden neuron computes the same thing and receives the same gradient, so they stay identical forever: the layer has the capacity of one neuron. (Here the first layer's gradient is exactly zero because the second layer's weights are zero, so only the output biases learn, and the model can only predict class frequencies.) Random initialization **breaks symmetry**. Biases can safely start at zero; weights cannot.

### Warning 7: labels misaligned with inputs

```python
perm = np.random.default_rng(3).permutation(len(y_train))
Xmis, ymis = X_train, y_train[perm]                    # a bug: rows of X and y no longer correspond
params = init_mlp(np.random.default_rng(0), [10, 64, 3], init="he")
h = train(params, "adam", 0.01, epochs=60, act="relu", Xtr=Xmis, ytr=ymis)
print(f"misaligned labels: train acc {h[-1, 2]:.3f} (memorized) | validation acc {h[-1, 3]:.3f} (chance is about 0.33)")
```

<!-- output -->
```text
misaligned labels: train acc 0.714 (memorized) | validation acc 0.370 (chance is about 0.33)
```

The training accuracy climbs because the network is large enough to memorize arbitrary labels, but validation accuracy stays at chance. When "training works but nothing generalizes", suspect the data pipeline before the architecture.

### Warning 8: float16 underflow without loss scaling

Shown in 3.4: the gradient 1e-8 becomes 0.0 in float16. A model trained that way silently ignores part of its gradient signal, and layers with small gradients stop learning without any error message. **Fix:** loss scaling (dynamic in practice) and float32 master weights; monitor for `inf`/`nan` and skipped steps.

## 3.6 Memory and compute estimation

Interviewers like a back-of-the-envelope estimate. Use these rules and say they are approximations:

- **Parameters:** a dense layer has `fan_in * fan_out + fan_out` parameters. A transformer layer has about `12 * d_model^2` parameters (attention plus MLP), plus the embedding table `vocab * d_model`.
- **Training memory per parameter** in float32 with Adam: 4 bytes weights + 4 gradients + 8 Adam state = **16 bytes per parameter**, before activations (which scale with batch size and sequence length).
- **Inference memory:** `params * bytes_per_param` (4 for float32, 2 for float16).
- **Training compute:** about `6 * parameters * tokens` floating-point operations (forward about 2, backward about 4 per parameter per token).

```python
def transformer_params(layers, d_model, vocab):
    return 12 * layers * d_model**2 + vocab * d_model          # approximate

n = transformer_params(layers=12, d_model=768, vocab=30_522)
print(f"approx. parameters: {n/1e6:.0f} M")
print(f"inference weights float32: {n*4/1e9:.2f} GB | float16: {n*2/1e9:.2f} GB")
print(f"training state (weights+grads+Adam, fp32): {n*16/1e9:.2f} GB, before activations")

tokens = 1e9
flops = 6 * n * tokens
sustained = 100e12 * 0.3                                          # assume a 100 TFLOP/s accelerator at 30 percent utilisation
print(f"training on {tokens:.0e} tokens: {flops:.2e} FLOPs -> about {flops/sustained/3600:.1f} hours on one such accelerator")

mlp = [(10, 16), (16, 3)]
print("our ticket classifier parameters:", sum(i * o + o for i, o in mlp))
```

<!-- output -->
```text
approx. parameters: 108 M
inference weights float32: 0.43 GB | float16: 0.22 GB
training state (weights+grads+Adam, fp32): 1.73 GB, before activations
training on 1e+09 tokens: 6.50e+17 FLOPs -> about 6.0 hours on one such accelerator
our ticket classifier parameters: 227
```

The estimate shows that optimizer state, not just weights, drives memory (16 bytes against 4), and that doubling model size or tokens doubles the compute. The exact utilisation figure is an assumption you should state, not a fact. Related levers when memory is short: smaller batch with gradient accumulation, mixed precision, gradient checkpointing (recompute activations instead of storing them), and sharding optimizer state across devices.

## 3.7 Reproducibility: seeds and determinism

Fix the random seeds for data shuffling, weight initialization and dropout, and record library versions. Then the same run must give the same numbers.

```python
def one_run(seed):
    params = init_mlp(np.random.default_rng(seed), [10, 16, 3], init="xavier")
    h = train(params, "adam", 0.01, epochs=5, seed=seed)
    return round(float(h[-1, 1]), 6)

print("seed 0 twice:", one_run(0), one_run(0))
print("seeds 1..4  :", [one_run(s) for s in range(1, 5)])
```

<!-- output -->
```text
seed 0 twice: 0.233089 0.233089
seeds 1..4  : [0.237753, 0.237153, 0.232023, 0.234512]
```

Same seed gives identical numbers; different seeds differ in the third decimal. Consequences: report results over several seeds (mean and spread) and compare models on differences larger than the seed-to-seed spread. On GPUs, some kernels are not deterministic by default (for example, certain atomic accumulations), so bit-for-bit reproducibility may need framework flags and can cost speed; treat "roughly reproducible within seed noise" as the practical goal, and make exact reproducibility an explicit requirement only when you need it (audits, regression tests).

## 3.8 Questions to ask before training

- What is the metric that matters, and what does the baseline (majority class, TF-IDF + logistic regression) score?
- How big is the data, how many classes, how imbalanced? (Initial loss, class weights.)
- What is the split strategy (time, customer, near-duplicates)?
- What are the latency and memory budgets at serving time? (Model size, quantization.)
- Is there a pretrained model to fine-tune instead of training from scratch?

## Level 3 self-check

- Can you explain why a residual connection helps the gradient, using a number or an argument?
- Can you describe warmup plus cosine decay and give a reason, and say it is a heuristic?
- Can you say what clipping by global norm does and what to log alongside it?
- Can you list the debugging checklist in order, with the initial-loss and overfit-one-batch tests?
- Can you estimate training memory and compute for a given model size, and state the assumptions?
- Can you explain why same seeds may still not give identical GPU results?

---

# Say it out loud (60-90 seconds)

"A neural network is a stack of layers, each a matrix multiply plus bias and a non-linearity, ending in logits. Softmax turns logits into probabilities and cross-entropy scores the probability of the right class. Training is gradient descent: backpropagation applies the chain rule from the loss backward, and for softmax with cross-entropy the gradient on the logits is simply probabilities minus the one-hot target. I verify any hand-written backprop with a numerical gradient check. Adam adapts a step per parameter and needs less tuning than SGD; momentum smooths the direction. Weight decay and dropout fight overfitting, and dropout must be off at inference. Transformers use layer norm and residual connections because they do not depend on batch statistics and they give gradients a direct path. If a network does not learn, I check that the initial loss is about ln of the number of classes, try to overfit a single batch, check shapes and label alignment, then sweep the learning rate, and only then touch the architecture. For capacity planning, Adam in float32 costs about sixteen bytes per parameter before activations, and training compute is about six times parameters times tokens."

---

# Practice ladder

## Easy 1: hand forward pass, verified

For `x = [2, -1]`, a hidden layer with weights `[[1, 0], [0, 2]]` and bias `[0, 1]` using ReLU, and an output layer with weights `[[1], [1]]` and bias `[0]`, compute the output by hand and verify with NumPy.

<details>
<summary>Solution</summary>

```python
x_e1 = np.array([2.0, -1.0])
W1_e1 = np.array([[1.0, 0.0], [0.0, 2.0]])
b1_e1 = np.array([0.0, 1.0])
W2_e1 = np.array([[1.0], [1.0]])
b2_e1 = np.array([0.0])

z1_e1 = x_e1 @ W1_e1 + b1_e1          # [2*1 + (-1)*0, 2*0 + (-1)*2 + 1] = [2, -1]
a1_e1 = np.maximum(z1_e1, 0)          # [2, 0]
out_e1 = a1_e1 @ W2_e1 + b2_e1        # 2 + 0 = 2
print(z1_e1, a1_e1, out_e1)
assert np.allclose(z1_e1, [2.0, -1.0])
assert np.allclose(a1_e1, [2.0, 0.0])
assert np.allclose(out_e1, [2.0])
```

<!-- output -->
```text
[ 2. -1.] [2. 0.] [2.]
```

</details>

## Easy 2: the stable learning-rate range of a quadratic

For `L(w) = 5 (w - 1)^2`, find by experiment the largest learning rate that converges, and compare with the theory `lr < 1 / 5`.

<details>
<summary>Solution</summary>

```python
def converges(lr, steps=200):
    w = 10.0
    for _ in range(steps):
        w = w - lr * 10 * (w - 1)             # gradient of 5 (w-1)^2 is 10 (w-1)
        if abs(w) > 1e12:
            return False
    return abs(w - 1) < 1e-6

lrs = np.round(np.arange(0.02, 0.30, 0.02), 2)
results = {float(lr): converges(float(lr)) for lr in lrs}
print(results)
largest_ok = max(lr for lr, ok in results.items() if ok)
print("largest converging lr in the grid:", largest_ok)
assert results[0.18] is True and results[0.2] is False and results[0.22] is False
```

<!-- output -->
```text
{0.02: True, 0.04: True, 0.06: True, 0.08: True, 0.1: True, 0.12: True, 0.14: True, 0.16: True, 0.18: True, 0.2: False, 0.22: False, 0.24: False, 0.26: False, 0.28: False}
largest converging lr in the grid: 0.18
```

The update is `w - 1 <- (1 - 10 lr)(w - 1)`, which shrinks only if `|1 - 10 lr| < 1`, that is `lr < 0.2`. At exactly 0.2 the iterate flips sign forever without shrinking.

</details>

## Medium 1: check the softmax + cross-entropy gradient numerically

Verify with finite differences that the gradient of the mean cross-entropy loss with respect to the logits is `(softmax - one_hot) / n`.

<details>
<summary>Solution</summary>

```python
g_m1 = np.random.default_rng(12)
logits_m1 = g_m1.normal(size=(4, 3))
y_m1 = np.array([0, 2, 1, 2])
analytic = softmax(logits_m1)
analytic[np.arange(4), y_m1] -= 1.0
analytic /= 4

numeric = np.zeros_like(logits_m1)
h_ = 1e-6
for i in range(4):
    for j in range(3):
        up, dn = logits_m1.copy(), logits_m1.copy()
        up[i, j] += h_
        dn[i, j] -= h_
        numeric[i, j] = (ce_loss(up, y_m1) - ce_loss(dn, y_m1)) / (2 * h_)
print("max abs difference:", float(np.abs(analytic - numeric).max()))
assert np.abs(analytic - numeric).max() < 1e-8
```

<!-- output -->
```text
max abs difference: 1.7313997457968355e-10
```

</details>

## Medium 2: momentum versus SGD on a stretched valley

Minimise `f(x, y) = 0.5 * (x^2 + 50 y^2)`. Count the number of steps SGD and momentum (`beta = 0.9`) need to get `f` below 1e-6, using the same stable learning rate.

<details>
<summary>Solution</summary>

```python
def steps_to_converge(beta, lr=0.015, max_steps=5000):
    p = np.array([5.0, 1.0])
    v = np.zeros(2)
    scale = np.array([1.0, 50.0])
    for t in range(1, max_steps + 1):
        grad = scale * p
        v = beta * v + grad
        p = p - lr * v
        if 0.5 * float((scale * p**2).sum()) < 1e-6:
            return t
    return None

sgd_steps = steps_to_converge(beta=0.0)
mom_steps = steps_to_converge(beta=0.9)
print("SGD steps:", sgd_steps, "| momentum steps:", mom_steps)
assert sgd_steps is not None and mom_steps is not None and mom_steps < sgd_steps
```

<!-- output -->
```text
SGD steps: 541 | momentum steps: 152
```

The steep direction forces a small learning rate for stability, which makes SGD crawl along the shallow direction; momentum accumulates speed along it.

</details>

## Senior 1: full-network gradient check with weight decay

For a 10-6-4-3 `tanh` network with weight decay 0.05, show that the analytic and numerical gradients agree to better than 1e-6 relative error for every parameter, and that a deliberately broken backward pass (forgetting the activation derivative in one layer) fails the same check.

<details>
<summary>Solution</summary>

```python
g_s1 = np.random.default_rng(21)
net_s1 = init_mlp(g_s1, [10, 6, 4, 3], init="xavier")
for layer in net_s1:                               # give the biases non-zero values so they are tested too
    layer[1][:] = g_s1.normal(0, 0.1, layer[1].shape)
err_ok = grad_check(net_s1, X_train[:10], y_train[:10], "tanh", wd=0.05)
print("correct backward, max relative error:", f"{err_ok:.2e}")
assert err_ok < 1e-6

# a broken variant: pretend tanh has derivative 1 in the hidden layers
saved = ACTS["tanh"]
ACTS["tanh"] = (np.tanh, lambda a: np.ones_like(a))
try:
    err_bad = grad_check(net_s1, X_train[:10], y_train[:10], "tanh", wd=0.05)
finally:
    ACTS["tanh"] = saved
print("broken backward, max relative error :", f"{err_bad:.2e}")
assert err_bad > 1e-3
```

<!-- output -->
```text
correct backward, max relative error: 5.27e-09
broken backward, max relative error : 1.00e+00
```

</details>

## Senior 2: diagnose two planted bugs with the checklist

Below is a training function with a selectable bug: `"labels"` (labels are shuffled relative to the inputs) or `"lr"` (learning rate 3000x too high). Run the checklist (initial loss versus ln(K), overfit one batch, held-out accuracy) and show which test catches which bug.

<details>
<summary>Solution</summary>

```python
def buggy_pipeline(bug, seed=0):
    g = np.random.default_rng(seed)
    ytr = y_train.copy()
    lr = 0.01
    if bug == "labels":
        ytr = ytr[g.permutation(len(ytr))]
    if bug == "lr":
        lr = 30.0
    # test 1: initial loss
    params = init_mlp(np.random.default_rng(seed), [10, 16, 3], init="xavier")
    init_loss = ce_loss(predict(params, X_train), ytr)
    # test 2: overfit one batch (first 16 rows with the pipeline's own labels)
    p1 = init_mlp(np.random.default_rng(seed), [10, 32, 3], init="xavier")
    st = make_opt("adam", p1, lr)
    for _ in range(300):
        _, grads = loss_and_grads(p1, X_train[:16], ytr[:16], "tanh")
        opt_step(st, grads)
    with np.errstate(all="ignore"):
        one_batch_loss = ce_loss(predict(p1, X_train[:16]), ytr[:16])
    # test 3: validation accuracy after real training
    p2 = init_mlp(np.random.default_rng(seed), [10, 16, 3], init="xavier")
    with np.errstate(all="ignore"):
        h = train(p2, "adam", lr, epochs=30, ytr=ytr)
    return {"bug": bug, "initial_loss": round(init_loss, 3), "overfit_one_batch_loss": round(one_batch_loss, 3), "heldout_acc": round(accuracy(p2, X_all[500:], y_all[500:]), 3), "final_train_loss": round(float(h[-1, 0]), 3)}

report = pd.DataFrame([buggy_pipeline(b) for b in ("none", "labels", "lr")])
print(report.to_string(index=False))
print("ln(3) =", round(float(np.log(3)), 3))
good, lab, hi = report.iloc[0], report.iloc[1], report.iloc[2]
assert good["heldout_acc"] > 0.8                     # healthy pipeline learns
assert lab["heldout_acc"] < 0.55                     # label bug: held-out accuracy collapses
assert hi["heldout_acc"] < good["heldout_acc"] - 0.05  # lr bug: clearly worse than the healthy run
```

<!-- output -->
```text
   bug  initial_loss  overfit_one_batch_loss  heldout_acc  final_train_loss
  none         1.128                   0.001        0.915             0.111
labels         1.143                   0.001        0.420             1.006
    lr         1.128                   4.976        0.613            65.415
ln(3) = 1.099
```

How to read the report: the initial loss is near `ln(3)` in every row (1.13 to 1.14), so that test catches neither planted bug. Overfit-one-batch passes for the label bug (loss 0.001: the network memorizes whatever labels it is given) but fails for the learning-rate bug (loss 4.98 instead of about 0). Held-out accuracy catches the label bug (0.42, near the majority-class rate, against 0.915 for the healthy run) and also shows the learning-rate bug (0.613, with a final training loss of 65, far above `ln(3)`). No single test finds everything; the checklist is a set of complementary probes.

</details>

## Explain it to an interviewer

Prompt: "Your text classifier's training loss is flat at 1.10 and accuracy is 33 percent on a three-class problem. Walk me through what you check." A strong answer: 1.10 is `ln(3)`, so the model is outputting a uniform distribution, which means nothing has been learned. Check the data and label alignment, check shapes, try to overfit 16 examples to separate model/optimizer problems from data problems, check the gradients are non-zero (dead ReLUs, zero init, vanishing gradients, forgotten `optimizer.step()`), sweep the learning rate, and look at whether inputs are normalised. Say what result of each test would point where.

---

# Cheat sheet

- Neuron: `f(w . x + b)`. Layer: `f(X W + b)`, shapes (n, in) @ (in, out). No activation means depth is useless.
- Softmax: subtract the max for stability. Cross-entropy: `-log p(correct)`. Gradient on logits: `(p - onehot) / n`.
- Backprop: `dW = a_prev.T @ dz`, `db = dz.sum(0)`, `da_prev = dz @ W.T`, `dz = da * f'(z)`. Always gradient-check on a tiny net (`~1e-7` relative error).
- Gradient descent: `w <- w - lr * grad`. Too small is slow, too big diverges. Tune lr first (powers of ten).
- SGD < momentum < Adam in ease of tuning; learning rates are not comparable across optimizers. Count updates, not epochs, when comparing batch sizes.
- Weight decay = L2 on weights (decoupled in AdamW). Dropout: train only, inverted scaling, off at eval.
- Batch norm: per feature across the batch, depends on batch and running stats. Layer norm: per example across features, same in train and serve, used in transformers.
- Init: Xavier for tanh/sigmoid, He for ReLU. Never all zeros (symmetry). Biases start at zero.
- Vanishing gradients: sigmoid/tanh stacks, small init. Fixes: ReLU, He, norm layers, residuals. Exploding: clipping by global norm.
- Residual: `x + layer(x)`, identity path for gradients. Warmup then cosine decay is common practice for transformers.
- Mixed precision: fp16 has range 65504 and underflows; use loss scaling and fp32 master weights; bf16 has fp32 range.
- Debug order: data, initial loss = ln(K), shapes, overfit one batch, label alignment/shuffle test, lr sweep, then architecture.
- Estimates: Adam fp32 training = 16 bytes/param + activations; compute about 6 * params * tokens; inference weights = params * bytes.
- Reproducibility: seeds for init, shuffling, dropout; report mean and spread over seeds; GPU determinism is not automatic.

## Optional: the same ideas in PyTorch (not executed in this lesson's environment)

```python
# skip
# Optional, not executed in this lesson's environment: PyTorch is not installed in the repo environment.
import torch
from torch import nn

model = nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 3))   # outputs logits
loss_fn = nn.CrossEntropyLoss()                                           # applies log-softmax itself
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for xb, yb in loader:               # xb: (batch, 10) float tensor, yb: (batch,) int64 class ids
    opt.zero_grad()                 # reset accumulated gradients
    loss = loss_fn(model(xb), yb)   # pass logits, not probabilities
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

model.eval()                        # switches dropout off and batch norm to running statistics
with torch.no_grad():
    preds = model(x_val).argmax(dim=1)
```
