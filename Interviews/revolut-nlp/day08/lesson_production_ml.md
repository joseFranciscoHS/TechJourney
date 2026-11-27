# Lesson: from notebook to production - serving, testing, monitoring, drift, rollback and cost

This lesson is self-contained. Everything that can run does run, with only numpy, pandas and the Python standard library, and every printed output was produced by the code shown. Snippets that need other tools (a web framework, Docker, MLflow, a CI system) are marked `# skip` and are **not executed** in this lesson's environment; they are short sketches meant to show the shape of the thing, not tested recipes.

**Who it is for:** a data scientist who has trained models in notebooks and now faces interview questions like "how would you ship this?", "how do you know it still works in three months?", "what happens if the new model is worse?", "should we call a hosted LLM API or host our own model?". It starts at "what is the difference between a notebook and a service" and ends with training-serving skew, idempotent pipelines, auditability and a build-versus-buy cost model.

**Example world:** a support team of a financial app. Two things get shipped: (1) a **ticket-category model** that reads a customer message and predicts a category (`card`, `transfer`, `account`), and (2) an **LLM reply drafter** that writes a draft answer for an agent to review. All data below is invented for teaching.

## Why this gets asked

The job is not "train a model"; it is "make a model that works for real users, keep it working, and know when it stops". Interviewers listen for:

1. You know the **path**: code in version control, a reproducible environment, tests, a build, a deployment with a way back.
2. You know **what can silently go wrong**: input changes, drift, skew between training and serving, a dependency upgrade.
3. You choose **batch or online** on purpose, with latency and cost reasons.
4. You measure **business behaviour as well as technical health** (latency can be perfect while accuracy collapses).
5. You can explain trade-offs to a Product Owner in terms of risk, cost and time.

A strong answer sounds like: "I would version the code and data, pin the environment, test the feature code, data and model separately, deploy as a canary behind a feature flag, log inputs and predictions with the model version, watch drift and a weekly labelled sample, and keep the previous model one command away."

## Glossary (read once, refer back)

- **Production:** the environment real users and real money depend on. Failures there have consequences.
- **Notebook:** an interactive document mixing code and results; great for exploration, weak for repeatability and review.
- **Batch inference:** run the model on many items at once on a schedule (every night, every hour). Results are stored for later.
- **Online (real-time) inference:** run the model per request, with a latency budget (tens to hundreds of milliseconds).
- **API / endpoint:** a network address a program calls with a request and receives a response from.
- **Latency:** time from request to response. **p50 / p95 / p99:** the value 50% / 95% / 99% of requests are faster than.
- **Throughput:** requests handled per second.
- **Environment:** the Python version plus installed libraries. **Dependency pinning:** fixing exact versions so everyone gets the same ones.
- **Git:** version control. **Commit:** a saved snapshot. **Branch:** a line of work. **Pull request:** a proposal to merge a branch, reviewed by others.
- **Container / Docker image:** a packaged filesystem with your code and its dependencies that runs the same on any machine.
- **CI / CD:** continuous integration (run tests on every change) / continuous delivery (deploy automatically or semi-automatically).
- **Unit test:** checks one small function. **Data test:** checks properties of the data (columns, ranges, nulls). **Model test:** checks behaviour of the model (accuracy floor, invariances).
- **Experiment tracking:** recording each training run's parameters, data version, metrics and artifacts. **Model registry:** a catalog of model versions with stages (staging, production).
- **Reproducibility:** the same code, data and seed produce the same result.
- **Data drift (covariate shift):** the input distribution changes. **Prediction drift:** the output distribution changes. **Concept drift:** the relationship between input and correct label changes.
- **PSI (population stability index):** a number comparing two distributions across bins. **KS statistic:** the largest vertical gap between two empirical cumulative distribution functions.
- **Canary deployment:** send a small share of traffic to the new version first. **Shadow deployment:** run the new version on real traffic but ignore its output.
- **Rollback:** return to the previous version quickly.
- **Training-serving skew:** a feature is computed one way in training and another way in serving.
- **Idempotent job:** rerunning it gives the same final state as running it once.
- **Quantization:** storing model weights with fewer bits (for example 8 instead of 32) to save memory and time, at some accuracy cost.
- **Audit trail:** a record that lets you reconstruct what the system did, with which version, on which input.
- **Build vs buy:** developing and hosting yourself versus paying a vendor (for example a hosted LLM API).

---

# Level 1: Foundations

Goal: understand the difference between a notebook and production, choose batch or online, and know the basic tools: Git, environments, a prediction service and a container.

## 1.1 Notebook versus production

| Aspect | Notebook | Production |
|---|---|---|
| Purpose | Explore, answer a question once | Run repeatedly, for users |
| Code state | Cells run in any order; hidden state | A script or package that runs from top to bottom |
| Data | Whatever you loaded today | Versioned, validated, with a contract |
| Failures | You see them and fix them | Must be handled, logged and alerted |
| Reproducibility | "Works on my machine" | Pinned environment, seeds, recorded data version |
| Review | Rare | Code review, tests, CI |
| Ownership | You | A team, with on-call and SLAs |

The first step of productionising is to move logic out of cells and into **functions** that take inputs and return outputs, with no hidden state. The functions below are the toy model we will use for the entire lesson.

## 1.2 A tiny model and data to ship

A bag-of-words naive Bayes classifier, written in numpy: small enough to read and fast enough to run in this lesson. Do not worry about the method; treat it as "the model".

```python
import re
import json
import hashlib
import io
import logging
import numpy as np
import pandas as pd

tickets = [
    ("my card was declined at the shop", "card"),
    ("card payment failed twice today", "card"),
    ("i lost my card please block it", "card"),
    ("how do i change my card pin", "card"),
    ("the card terminal says declined", "card"),
    ("new card has not arrived yet", "card"),
    ("freeze my card now", "card"),
    ("card limit too low for online payment", "card"),
    ("virtual card number not working", "card"),
    ("replace my damaged card", "card"),
    ("my transfer has not arrived", "transfer"),
    ("transfer to germany still pending", "transfer"),
    ("how long does a transfer take", "transfer"),
    ("i sent money to the wrong person", "transfer"),
    ("transfer limit exceeded message", "transfer"),
    ("cancel my pending transfer", "transfer"),
    ("fee for international transfer", "transfer"),
    ("receiver did not get the money", "transfer"),
    ("scheduled transfer did not run", "transfer"),
    ("send money to a friend abroad", "transfer"),
    ("i cannot log in to my account", "account"),
    ("how do i close my account", "account"),
    ("update the address on my account", "account"),
    ("verify my identity for the account", "account"),
    ("reset my password please", "account"),
    ("account locked after wrong password", "account"),
    ("change the phone number on my account", "account"),
    ("open a joint account", "account"),
    ("my account statement is missing", "account"),
    ("delete my account and data", "account"),
]
df = pd.DataFrame(tickets, columns=["text", "label"])
is_test = (np.arange(len(df)) % 3 == 0)
train, golden = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
print(len(train), len(golden))
print(golden["label"].value_counts().to_dict())

def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())

def train_nb(texts, labels, alpha=1.0, version="0.1.0"):
    classes = sorted(set(labels))
    vocab = sorted({t for x in texts for t in tokenize(x)})
    idx = {t: i for i, t in enumerate(vocab)}
    counts = np.zeros((len(classes), len(vocab)))
    prior = np.zeros(len(classes))
    for x, y in zip(texts, labels):
        c = classes.index(y)
        prior[c] += 1
        for t in tokenize(x):
            counts[c, idx[t]] += 1
    logp = np.log((counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * len(vocab)))
    return {"classes": classes, "idx": idx, "logp": logp, "logprior": np.log(prior / prior.sum()), "version": version}

def predict_proba(model, text):
    score = model["logprior"].copy()
    for t in tokenize(text):
        if t in model["idx"]:
            score += model["logp"][:, model["idx"][t]]
    score -= score.max()
    p = np.exp(score)
    return p / p.sum()

def predict(model, text):
    p = predict_proba(model, text)
    return model["classes"][int(p.argmax())], float(p.max())

model_v1 = train_nb(train["text"], train["label"], version="1.0.0")
acc = np.mean([predict(model_v1, t)[0] == y for t, y in zip(golden["text"], golden["label"])])
print("golden accuracy:", acc)
print(predict(model_v1, "my card payment was declined"))
```

<!-- output -->
```text
20 10
{'card': 4, 'transfer': 3, 'account': 3}
golden accuracy: 1.0
('card', 0.906420978794578)
```

Two properties matter for production: the prediction is a **function** (text in, label and confidence out) and the model is a **plain data object** (versioned, savable).

## 1.3 Batch or online?

Ask: *who needs the answer, and how fast?*

- **Batch** is simpler and cheaper: score all of yesterday's tickets overnight to build a report, or pre-compute a score per customer. No latency pressure; easy to retry; but results are stale until the next run.
- **Online** is needed when a user or an agent is waiting: a draft reply appears as the agent opens the ticket; a fraud score must be available before a payment is approved. It needs a service, a latency budget, autoscaling and monitoring.
- **Mixed** is common: compute heavy features in batch, serve a light model online.

A back-of-envelope check of whether online serving fits, using a latency budget:

```python
budget_ms = 200  # what the product team allows end to end
components = {"network_and_gateway": 30, "feature_lookup": 25, "model_inference": 8, "post_processing": 5, "logging": 2}
total = sum(components.values())
print("sum of components:", total, "ms of", budget_ms, "ms budget; headroom:", budget_ms - total, "ms")

tickets_per_day = 18_000
per_ticket_ms = components["model_inference"]
print("batch time for a day of tickets, one core:", round(tickets_per_day * per_ticket_ms / 1000 / 60, 2), "minutes")
```

<!-- output -->
```text
sum of components: 70 ms of 200 ms budget; headroom: 130 ms
batch time for a day of tickets, one core: 2.4 minutes
```

The tiny model easily fits online. The LLM reply drafter is a different story (seconds, not milliseconds), which is why drafts are usually generated asynchronously when the ticket arrives, and shown when the agent opens it.

## 1.4 What a prediction service looks like

An online service has an endpoint that validates the input, calls the model and returns JSON. Below is a **sketch** using FastAPI, a popular Python web framework. It is **not executed in this lesson** and is simplified; treat it as the shape, not a recipe.

```python
# skip
# Sketch only (NOT executed here). A minimal prediction service.
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
MODEL = load_model("models/ticket_category/1.0.0")   # loaded ONCE at startup, not per request

class TicketIn(BaseModel):
    ticket_id: str
    text: str

@app.post("/predict")
def predict_endpoint(ticket: TicketIn):
    label, confidence = predict(MODEL, ticket.text)
    return {"ticket_id": ticket.ticket_id, "category": label, "confidence": confidence, "model_version": MODEL["version"]}

@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL["version"]}
```

What to notice: the model is loaded once at startup (loading per request would make every call slow); the input has a schema (a validation failure returns an error instead of crashing); the response carries the model version, so every prediction can be traced; a `/health` endpoint lets the platform check the service.

## 1.5 Git basics (what to say you do)

You do not need exotic Git. You need the habit:

```text
# skip
git switch -c feature/confidence-threshold     # work on a branch
git add src/ tests/                            # stage specific files
git commit -m "Add confidence threshold with tests"
git push -u origin feature/confidence-threshold
# open a pull request; a teammate reviews; CI runs the tests; merge when green
git tag model-1.1.0                            # mark what was released
```

Rules: small commits with meaningful messages; never commit secrets (API keys) or large data files; every model release corresponds to a tag or commit hash you can check out later.

## 1.6 Environments and dependency pinning

"It works on my machine" usually means the library versions differ. Fix by pinning exact versions in a file and building from it. This file is an example of the format (illustrative versions, **not** a recommendation):

```text
# skip
# requirements.txt - exact versions, so every machine installs the same libraries
numpy==2.5.0
pandas==3.0.6
```

You can record the versions that produced a result right in the run metadata. This is executed:

```python
import sys
import importlib.metadata as md

def environment_snapshot(packages=("numpy", "pandas")):
    snap = {"python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    for name in packages:
        snap[name] = md.version(name)
    return snap

print(environment_snapshot())
```

<!-- output -->
```text
{'python': '3.12', 'numpy': '2.5.3', 'pandas': '3.0.6'}
```

Store this next to each trained model. When a result cannot be reproduced six months later, the first suspects are the library versions and the data version.

## 1.7 What a Docker image is

A **container image** is a snapshot of a filesystem: an operating system layer, Python, your dependencies and your code. A container is a running instance of it. The benefit: the thing you tested is exactly the thing that runs in production. A Dockerfile is the recipe (illustrative, **not executed**):

```text
# skip
# Dockerfile - illustrative sketch (not built or run in this lesson)
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY models/ticket_category/1.0.0 ./models/ticket_category/1.0.0
CMD ["uvicorn", "src.service:app", "--host", "0.0.0.0", "--port", "8000"]
```

Layers are cached: copying `requirements.txt` first means rebuilding after a code change does not reinstall every dependency. The model files are part of the image (or loaded from a registry at startup); either way the version is explicit.

## Notes

- Functions with inputs and outputs, not hidden notebook state.
- Choose batch unless someone is waiting.
- Version the code, the data, the model and the environment.
- Load the model once; return the model version in every response.

## Level 1 self-check

- Can you give three differences between a notebook and production?
- Can you say when batch is enough and when online is needed?
- Can you explain why we pin dependencies and what a container image is?
- Can you list what a prediction response should contain besides the label?

---

# Level 2: Working practitioner

Goal: package and test the code, track experiments, make runs reproducible, log, monitor (latency, drift, accuracy), and roll out and back safely.

## 2.1 Packaging code

Move from `notebook.ipynb` to a layout like this (tree is illustrative):

```text
# skip
ticket_model/
  pyproject.toml            # name, version, dependencies
  src/ticket_model/
    __init__.py
    features.py             # tokenization, cleaning (shared by training AND serving)
    train.py                # train(df, config) -> model
    predict.py              # predict(model, text) -> label, confidence
    service.py              # the web layer, thin
  tests/
    test_features.py
    test_data.py
    test_model.py
  configs/train.yaml        # hyperparameters, paths, seed
```

The key rule: **one implementation of the feature code**, imported by both training and serving. That is how you avoid training-serving skew (Level 3).

## 2.2 Three kinds of tests, as plain functions

You do not need a test framework to understand tests: a test is a function that raises an `AssertionError` when something is wrong. The `pytest` tool simply discovers functions named `test_*` and runs them. Below, the tests are plain functions, and a tiny runner executes them (so you see exactly what a test runner does).

```python
def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("My CARD, declined!") == ["my", "card", "declined"]

def test_tokenize_empty_text():
    assert tokenize("") == []

def test_predict_proba_sums_to_one():
    p = predict_proba(model_v1, "card declined")
    assert abs(p.sum() - 1.0) < 1e-12 and (p >= 0).all()

def test_data_schema_and_labels():
    assert list(df.columns) == ["text", "label"]
    assert df["text"].notna().all() and (df["text"].str.strip() != "").all()
    assert set(df["label"]) == {"card", "transfer", "account"}

def test_data_no_train_test_text_overlap():
    assert set(train["text"]).isdisjoint(set(golden["text"]))

def test_model_accuracy_floor_on_golden_set():
    acc_ = np.mean([predict(model_v1, t)[0] == y for t, y in zip(golden["text"], golden["label"])])
    assert acc_ >= 0.8, f"accuracy {acc_:.2f} below the floor 0.8"

def test_model_invariance_to_case_and_whitespace():
    for t in golden["text"]:
        assert predict(model_v1, t)[0] == predict(model_v1, "  " + t.upper() + "  ")[0]

def test_model_directional_card_word_helps_card():
    base = predict_proba(model_v1, "my payment failed")
    more = predict_proba(model_v1, "my card payment failed")
    ci = model_v1["classes"].index("card")
    assert more[ci] >= base[ci]

def run_tests(namespace):
    results = []
    for name in sorted(k for k in namespace if k.startswith("test_") and callable(namespace[k])):
        try:
            namespace[name]()
            results.append((name, "pass", ""))
        except AssertionError as e:
            results.append((name, "FAIL", str(e)))
    return results

report = pd.DataFrame(run_tests(globals()), columns=["test", "result", "detail"])
print(report.to_string(index=False))
assert (report["result"] == "pass").all()
```

<!-- output -->
```text
                                           test result detail
           test_data_no_train_test_text_overlap   pass       
                    test_data_schema_and_labels   pass       
        test_model_accuracy_floor_on_golden_set   pass       
    test_model_directional_card_word_helps_card   pass       
   test_model_invariance_to_case_and_whitespace   pass       
                 test_predict_proba_sums_to_one   pass       
                       test_tokenize_empty_text   pass       
test_tokenize_lowercases_and_strips_punctuation   pass
```

What each kind protects:

- **Unit tests** (`test_tokenize_*`, `test_predict_proba_*`) protect functions: fast, many, run on every change.
- **Data tests** (`test_data_*`) protect assumptions about inputs: schema, nulls, label set, and no leakage between train and test. In production the same checks run on every new batch of data before training.
- **Model tests** (`test_model_*`) protect behaviour: an accuracy floor on a fixed golden set, invariance (case and whitespace must not change the answer), and directional expectations (adding "card" should not lower the card probability). They do not prove correctness; they catch regressions.

## 2.3 CI/CD: what runs on every change

**CI** (continuous integration) runs the tests automatically on every pull request, so a broken change cannot be merged. **CD** (continuous delivery) takes a merged, green change through build, deploy to staging, checks and, after approval or automatically, production. A sketch of a CI configuration in the GitHub Actions style (illustrative, **not executed**):

```text
# skip
# .github/workflows/ci.yml - illustrative sketch, not run here
name: ci
on: [pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -r requirements.txt pytest
      - run: pytest -q
```

A good pipeline for a model also trains on a small sample or loads a saved artifact and runs the model tests, checks that the model file loads, and blocks promotion when the accuracy floor is violated.

## 2.4 Experiment tracking and a model registry

Every training run should record: code version (commit hash), data version (a hash), parameters, environment, metrics and the produced artifact. **Experiment tracking** tools do this for you; **MLflow** is a widely used open-source example. Its basic usage looks like the sketch below (**not executed**, written from the commonly documented API; check the documentation of your version):

```python
# skip
# Sketch only (NOT executed here). Typical MLflow tracking usage.
import mlflow

mlflow.set_experiment("ticket-category")
with mlflow.start_run(run_name="nb-alpha-1"):
    mlflow.log_param("alpha", 1.0)
    mlflow.log_metric("golden_accuracy", 0.9)
    mlflow.log_artifact("models/ticket_category/1.0.0/model.json")
# A model registry then lets you name versions and move a version through stages/aliases
# (for example "staging" and "production") so that deploys refer to a name, not a file path.
```

The idea is simple enough to demonstrate without any tool: a run log is a list of records with the information needed to reproduce and compare runs.

```python
run_log = []

def log_run(params, metrics, data_hash, env):
    record = {"run_id": len(run_log) + 1, "params": params, "metrics": metrics, "data_hash": data_hash, "env": env}
    run_log.append(record)
    return record

def hash_dataframe(frame):
    payload = frame.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]

for alpha in (0.1, 1.0, 5.0):
    m = train_nb(train["text"], train["label"], alpha=alpha, version=f"alpha-{alpha}")
    a = float(np.mean([predict(m, t)[0] == y for t, y in zip(golden["text"], golden["label"])]))
    log_run({"alpha": alpha}, {"golden_accuracy": round(a, 3)}, hash_dataframe(train), environment_snapshot())

print(pd.DataFrame([{"run": r["run_id"], **r["params"], **r["metrics"], "data_hash": r["data_hash"]} for r in run_log]).to_string(index=False))
```

<!-- output -->
```text
 run  alpha  golden_accuracy    data_hash
   1    0.1              1.0 0a3075078432
   2    1.0              1.0 0a3075078432
   3    5.0              0.8 0a3075078432
```

Note `data_hash`: all three runs used the same data (same hash), so the differences come from `alpha` alone. If a hash changed between runs, you could not compare them.

## 2.5 Reproducibility: seeds, data versions, pinned dependencies

Reproducible means: same code, same data, same environment and same random seed give the same result. Three demonstrations.

**Seeds.** A random operation without a fixed seed gives a different answer each time:

```python
def noisy_split_sizes(seed=None, n=100):
    rng = np.random.default_rng(seed)
    mask = rng.random(n) < 0.3
    return int(mask.sum())

print("same seed :", noisy_split_sizes(7), noisy_split_sizes(7))
print("fixed seed repeated 3 times:", {noisy_split_sizes(123) for _ in range(3)})
```

<!-- output -->
```text
same seed : 31 31
fixed seed repeated 3 times: {33}
```

With the same seed you get the same number. Record the seed in the run log and use a seeded `Generator`, not hidden global state.

**Data hashing.** To prove two runs saw the same data, compare a hash of the data. `hashlib` produces a fixed-length fingerprint that changes if a single character changes:

```python
base_hash = hash_dataframe(train)
changed = train.copy()
changed.loc[0, "text"] = changed.loc[0, "text"] + " "   # one extra trailing space
print(base_hash, hash_dataframe(train), hash_dataframe(changed))
assert base_hash == hash_dataframe(train) and base_hash != hash_dataframe(changed)
```

<!-- output -->
```text
0a3075078432 0a3075078432 f856237d582b
```

A hash does not say *what* changed, only *that* it changed. Row-level diffs come from keeping the data versioned (a dated snapshot or a table version).

**Pinned dependencies.** Covered in 1.6: pinned versions plus the `environment_snapshot` stored with each model.

## 2.6 Logging: what to record per prediction

For every prediction in production you want to be able to answer later "what did the model see, say, and which version said it?" without storing more private data than needed. Structured (JSON) logs are easy to query. The example writes to an in-memory stream so it can run here:

```python
stream = io.StringIO()
logger = logging.getLogger("predictions")
logger.handlers.clear()
logger.setLevel(logging.INFO)
logger.propagate = False
handler = logging.StreamHandler(stream)
handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(handler)

def serve_and_log(model, ticket_id, text, ts):
    label, conf = predict(model, text)
    logger.info(json.dumps({
        "ts": ts, "ticket_id": ticket_id, "model_version": model["version"],
        "input_hash": hashlib.sha256(text.encode()).hexdigest()[:10], "n_tokens": len(tokenize(text)),
        "prediction": label, "confidence": round(conf, 3),
    }))
    return label

serve_and_log(model_v1, "T-1", "my card was declined", "2026-05-01T09:00:00Z")
serve_and_log(model_v1, "T-2", "where is my transfer", "2026-05-01T09:00:01Z")
print(stream.getvalue().strip())
```

<!-- output -->
```text
{"ts": "2026-05-01T09:00:00Z", "ticket_id": "T-1", "model_version": "1.0.0", "input_hash": "5dce9df195", "n_tokens": 4, "prediction": "card", "confidence": 0.755}
{"ts": "2026-05-01T09:00:01Z", "ticket_id": "T-2", "model_version": "1.0.0", "input_hash": "cc1c7bc438", "n_tokens": 4, "prediction": "account", "confidence": 0.514}
```

Choices worth saying aloud: log a **hash** or a redacted version of the text, not the raw message, if it may contain personal data; log the model version and a request or ticket id; use log levels (info for predictions, warning for odd inputs, error for failures); do not log secrets.

## 2.7 Monitoring: technical health and latency percentiles

Averages hide pain. A service with a fast average can still be slow for one request in a hundred. Always monitor percentiles. Simulate a day of request latencies (lognormal body, 1% slow outliers):

```python
rng = np.random.default_rng(0)
n_req = 50_000
lat = rng.lognormal(mean=np.log(60), sigma=0.45, size=n_req)
slow = rng.random(n_req) < 0.01
lat[slow] *= 12
summary = {
    "mean_ms": lat.mean(),
    "p50_ms": np.percentile(lat, 50),
    "p95_ms": np.percentile(lat, 95),
    "p99_ms": np.percentile(lat, 99),
    "max_ms": lat.max(),
}
print({k: round(float(v), 1) for k, v in summary.items()})
print("share over the 200 ms budget:", round(float((lat > 200).mean()), 4))
```

<!-- output -->
```text
{'mean_ms': 73.5, 'p50_ms': 60.3, 'p95_ms': 131.2, 'p99_ms': 256.1, 'max_ms': 2510.6}
share over the 200 ms budget: 0.0134
```

The mean sits well above the median because of the tail. If an end-to-end user action needs `k` independent calls, the chance that at least one is slow is `1 - (1 - q)^k`:

```python
q = 0.01
for k in (1, 5, 20):
    print(k, "calls ->", round(1 - (1 - q) ** k, 3), "probability at least one is in the slowest 1%")
```

<!-- output -->
```text
1 calls -> 0.01 probability at least one is in the slowest 1%
5 calls -> 0.049 probability at least one is in the slowest 1%
20 calls -> 0.182 probability at least one is in the slowest 1%
```

Also monitor: request rate, error rate (HTTP 5xx, timeouts), saturation (CPU/GPU/memory), and queue length. Alert on a percentile threshold sustained over several minutes, not on a single spike.

## 2.8 Drift: is the world still the world the model learned?

There are three different things, with different detection methods.

- **Data (input) drift:** the distribution of the features changes. Detect by comparing live features with a reference (training) sample.
- **Prediction drift:** the distribution of the outputs changes (the category mix, the score distribution). Cheap to compute because it needs no labels.
- **Concept drift:** the correct answer for the same input changes (a new policy, a new product). Needs labels, so you monitor performance on a labelled sample.

### PSI and KS, implemented

**PSI.** Split the reference values into bins (for instance deciles). Compute the share of reference values and the share of live values in each bin, then

PSI = sum over bins of (live_share - ref_share) x ln(live_share / ref_share).

A common rule of thumb (a convention, not a law): below 0.1 small, 0.1 to 0.25 moderate, above 0.25 large. **KS statistic.** The largest absolute difference between the two empirical cumulative distribution functions; 0 means identical samples, 1 means completely separated.

```python
def psi(reference, live, bins=10, eps=1e-4):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
    live_share = np.histogram(live, bins=edges)[0] / len(live)
    ref_share = np.clip(ref_share, eps, None)
    live_share = np.clip(live_share, eps, None)
    return float(np.sum((live_share - ref_share) * np.log(live_share / ref_share)))

def ks_statistic(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))

rng = np.random.default_rng(1)
reference = rng.normal(40, 12, size=5000)         # e.g. tokens per ticket during training
live_same = rng.normal(40, 12, size=2000)         # fresh sample, same world
live_shift = rng.normal(48, 12, size=2000)        # the mean moved by two thirds of a standard deviation
live_wide = rng.normal(40, 20, size=2000)         # same mean, much wider spread

rows = []
for name, live in [("same", live_same), ("shifted mean", live_shift), ("wider spread", live_wide)]:
    rows.append({"live": name, "psi": round(psi(reference, live), 3), "ks": round(ks_statistic(reference, live), 3)})
print(pd.DataFrame(rows).to_string(index=False))
```

<!-- output -->
```text
        live   psi    ks
        same 0.007 0.033
shifted mean 0.429 0.269
wider spread 0.304 0.132
```

Check the behaviour with simple cases before trusting the functions: identical samples should give 0, disjoint ones should give a KS of 1.

```python
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
print("ks identical:", ks_statistic(x, x), " ks disjoint:", ks_statistic(x, x + 100))
print("psi identical:", round(psi(reference, reference), 6))
assert ks_statistic(x, x) == 0.0 and ks_statistic(x, x + 100) == 1.0
```

<!-- output -->
```text
ks identical: 0.0  ks disjoint: 1.0
psi identical: 0.0
```

Read the table: "same" gives values near zero, "shifted mean" and "wider spread" give much larger values. PSI and KS are both sensitive to different things (PSI to shares in bins, KS to the largest CDF gap), and the thresholds depend on sample size: with very large samples, tiny harmless differences become "significant", which is why you also look at effect size and at whether performance moved.

### Prediction drift

The ticket category mix is a distribution too. A categorical PSI works the same way (each category is a bin):

```python
def psi_categorical(ref_counts, live_counts, eps=1e-4):
    cats = sorted(set(ref_counts) | set(live_counts))
    r = np.array([ref_counts.get(c, 0) for c in cats], dtype=float)
    l = np.array([live_counts.get(c, 0) for c in cats], dtype=float)
    r, l = np.clip(r / r.sum(), eps, None), np.clip(l / l.sum(), eps, None)
    return float(np.sum((l - r) * np.log(l / r)))

train_mix = {"card": 4200, "transfer": 3800, "account": 2000}
week_ok = {"card": 4150, "transfer": 3900, "account": 1950}
week_after_merge = {"card": 4000, "transfer": 3700, "account": 1100, "other": 1200}  # a new "other" label appears
print("normal week :", round(psi_categorical(train_mix, week_ok), 4))
print("odd week    :", round(psi_categorical(train_mix, week_after_merge), 4))
```

<!-- output -->
```text
normal week : 0.0004
odd week    : 0.9051
```

A new category (here `other`) is exactly what an upstream taxonomy change looks like in the prediction mix.

### Concept drift needs labels

Input drift can be tiny while the model gets worse, because the *meaning* changed. Simulate a weekly labelled sample where the true rule changes in week 6 but the inputs look the same:

```python
rng = np.random.default_rng(2)
weeks = np.arange(1, 11)
acc_by_week, psi_by_week = [], []
ref_x = rng.normal(0, 1, size=4000)
for w in weeks:
    x = rng.normal(0, 1, size=1500)
    true_threshold = 0.0 if w < 6 else 0.8        # the right answer for the same x changed at week 6
    y = (x > true_threshold).astype(int)
    pred = (x > 0.0).astype(int)                  # the model still uses the old rule
    acc_by_week.append(float((pred == y).mean()))
    psi_by_week.append(psi(ref_x, x))
print(pd.DataFrame({"week": weeks, "psi_input": np.round(psi_by_week, 3), "accuracy": np.round(acc_by_week, 3)}).to_string(index=False))
```

<!-- output -->
```text
 week  psi_input  accuracy
    1      0.005     1.000
    2      0.012     1.000
    3      0.009     1.000
    4      0.006     1.000
    5      0.007     1.000
    6      0.009     0.721
    7      0.005     0.699
    8      0.005     0.725
    9      0.005     0.703
   10      0.005     0.701
```

The input PSI stays near zero every week while accuracy drops after week 6. This is why **monitoring only drift is not enough**: you need a labelled sample (agents' corrections, audits) to see concept drift.

## 2.9 Canary, shadow and rollback

- **Shadow:** the new model receives a copy of live traffic and its outputs are logged but not used. Safe; shows how it would behave and how often it disagrees with the old one.
- **Canary:** a small percentage of real traffic is served by the new model; metrics are compared with the rest. If healthy, increase the percentage.
- **Rollback:** a fast, rehearsed way back to the previous version.

A canary needs a **deterministic, sticky assignment**: the same user should consistently see the same version. Hash the user id:

```python
def canary_bucket(user_id, salt="ticket-model-2026-05"):
    h = hashlib.sha256((salt + user_id).encode()).hexdigest()
    return int(h[:8], 16) % 100

users = [f"user-{i}" for i in range(10000)]
canary_pct = 5
assigned = np.array([canary_bucket(u) < canary_pct for u in users])
print("share in canary:", assigned.mean())
assert [canary_bucket("user-42") for _ in range(3)] == [canary_bucket("user-42")] * 3
```

<!-- output -->
```text
share in canary: 0.0482
```

The share is close to 5%, and the same user always lands in the same group. Now a shadow comparison of an old and a new model on the same requests:

```python
model_v2 = train_nb(df["text"], df["label"], alpha=0.3, version="2.0.0")   # a "new" model
requests = [
    "card declined at the terminal", "where is my transfer", "reset my password", "send money abroad fee",
    "lost card", "close account", "my payment did not go through", "update address",
]
shadow = pd.DataFrame(
    [{"text": t, "v1": predict(model_v1, t)[0], "v2": predict(model_v2, t)[0]} for t in requests]
)
shadow["agree"] = shadow["v1"] == shadow["v2"]
print(shadow.to_string(index=False))
print("agreement:", shadow["agree"].mean())
```

<!-- output -->
```text
                         text       v1       v2  agree
card declined at the terminal     card     card   True
         where is my transfer  account transfer  False
            reset my password  account  account   True
        send money abroad fee transfer transfer   True
                    lost card     card     card   True
                close account  account  account   True
my payment did not go through     card     card   True
               update address  account  account   True
agreement: 0.875
```

Disagreements are where you look first: label those requests and see which model was right.

A registry makes rollback a pointer change, not a rebuild. Keep the history, never overwrite:

```python
registry = {"versions": {"1.0.0": "models/ticket/1.0.0", "2.0.0": "models/ticket/2.0.0"}, "alias": {"production": "1.0.0"}, "history": []}

def promote(reg, version):
    reg["history"].append(("promote", reg["alias"]["production"], version))
    reg["alias"]["production"] = version

def rollback(reg):
    last = [h for h in reg["history"] if h[0] == "promote"][-1]
    reg["history"].append(("rollback", reg["alias"]["production"], last[1]))
    reg["alias"]["production"] = last[1]

promote(registry, "2.0.0")
print("after promote :", registry["alias"]["production"])
rollback(registry)
print("after rollback:", registry["alias"]["production"], registry["history"])
```

<!-- output -->
```text
after promote : 2.0.0
after rollback: 1.0.0 [('promote', '1.0.0', '2.0.0'), ('rollback', '2.0.0', '1.0.0')]
```

## Warnings at this level

**Warning 1: no rollback path.** Overwriting the model file in place destroys the previous version.

```python
bad_registry = {"production": "model_v1"}
bad_registry["production"] = "model_v2"      # deploy by overwriting
print(bad_registry)
print("can we go back to the previous version?", "model_v1" in bad_registry.values())
```

<!-- output -->
```text
{'production': 'model_v2'}
can we go back to the previous version? False
```

The pointer to `model_v1` is gone; if v2 is bad, someone must find and rebuild v1 under pressure. Fix: keep versions immutable, deploy by moving an alias, keep the history (the `promote` and `rollback` functions above), and rehearse the rollback.

**Warning 2: a silent schema change upstream.** The upstream team renames a column. Code that selects by position or fills missing values silently continues.

```python
upstream_new = pd.DataFrame({"body": ["my card was declined"], "label": ["card"]})   # "text" was renamed to "body"
bad_texts = upstream_new.reindex(columns=["text", "label"])["text"]
print(bad_texts.tolist())
```

<!-- output -->
```text
[nan]
```

`reindex` hides the problem: it returns a missing text (`NaN`) instead of an error, and the model would be fed empty strings or crash later. Fix: a data test that fails loudly:

```python
def validate_schema(frame, required=("text", "label")):
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}; got {list(frame.columns)}")

try:
    validate_schema(upstream_new)
except ValueError as e:
    print("caught:", e)
```

<!-- output -->
```text
caught: missing columns: ['text']; got ['body', 'label']
```

**Warning 3: monitoring only technical metrics.** In the concept-drift simulation, latency and error rate were fine the whole time, yet accuracy dropped. Show a dashboard that looks green:

```python
health = pd.DataFrame({"week": weeks, "p95_latency_ms": 90, "error_rate": 0.001, "accuracy_labelled_sample": np.round(acc_by_week, 3)})
print(health.tail(5).to_string(index=False))
```

<!-- output -->
```text
 week  p95_latency_ms  error_rate  accuracy_labelled_sample
    6              90       0.001                     0.721
    7              90       0.001                     0.699
    8              90       0.001                     0.725
    9              90       0.001                     0.703
   10              90       0.001                     0.701
```

Latency and errors are identical in all weeks and the accuracy falls from 1.0 to about 0.7 after the change. Fix: add business and quality metrics (agent correction rate, accuracy on an audited sample, reopen rate) next to the technical ones.

**Warning 4: forgetting to seed or log the seed.** Two training runs with no seed give two different models and you cannot tell if a metric change is real. Fix: seeds in the config, saved with the run.

## Level 2 self-check

- Can you name unit, data and model tests, with one example of each?
- Can you explain p50 vs p95 vs p99 and why the mean misleads?
- Can you say what PSI and KS measure, and why input drift can be zero while accuracy falls?
- Can you describe canary vs shadow, and why canary assignment must be sticky?
- Can you describe how rollback works with a registry alias?

---

# Level 3: Senior / Lead

Goal: understand what changes when research becomes a product, demonstrate training-serving skew, reason about batching and quantization, build idempotent pipelines, handle compliance, decide build vs buy with a cost model, and explain trade-offs to a Product Owner.

## 3.1 What changes when you productionise research

| Research | Production |
|---|---|
| Best metric on a benchmark | Meets a latency budget, a cost budget and a quality bar |
| Run it once | Run it millions of times, forever |
| Clean data | Missing, late, duplicated, adversarial input |
| Failures are your problem | Failures need handling, alerts, a fallback and a human path |
| One person | Ownership, on-call, documentation, SLAs |
| Data used freely | Privacy, retention limits, access control, consent |
| "It works" | "It works, we can prove it, and we can roll it back" |

Typical design decisions: a **fallback** when the model errors or times out (a rule, a default queue, a human); a **confidence threshold** under which a human decides; an **SLA** (a promise like 99.9% availability and p95 under 200 ms) that shapes the architecture; and **ownership**: who is paged at night, and who decides to roll back.

## 3.2 Training-serving skew, demonstrated

The most common production bug in ML is **the same feature computed two ways**: once in the training pipeline (pandas, offline) and once in the service (Python, online). They look equal in review and diverge on real data. Here, the training code computes `n_tokens` with `str.split()` and the serving code uses the model's tokenizer.

```python
def n_tokens_training(texts):          # training pipeline (pandas)
    return texts.str.split().str.len()

def n_tokens_serving(text):            # online service (shared tokenizer)
    return len(tokenize(text))

messy = pd.Series([
    "my card was declined",
    "can't log in!!",
    "Transfer pending... (2 days)",
    "card-not-working",
    "money sent 25/04, not received",
    "   ",
])
cmp = pd.DataFrame({"text": messy, "train_feature": n_tokens_training(messy), "serve_feature": [n_tokens_serving(t) for t in messy]})
cmp["match"] = cmp["train_feature"] == cmp["serve_feature"]
print(cmp.to_string(index=False))
print("share of mismatches:", 1 - cmp["match"].mean())
```

<!-- output -->
```text
                          text  train_feature  serve_feature  match
          my card was declined              4              4   True
                can't log in!!              3              3   True
  Transfer pending... (2 days)              4              4   True
              card-not-working              1              3  False
money sent 25/04, not received              5              6  False
                                            0              0   True
share of mismatches: 0.33333333333333337
```

The features diverge for the hyphenated word `card-not-working` (the tokenizer splits it into three tokens, `split()` sees one) and for the date `25/04` (tokenized as `25` and `04`). Now see what that does to a decision rule that uses the feature (for example "very short tickets go to a human"):

```python
def route_rule(n_tokens):
    return "human" if n_tokens <= 2 else "model"

cmp["train_route"] = cmp["train_feature"].map(route_rule)
cmp["serve_route"] = cmp["serve_feature"].map(route_rule)
print(cmp[["text", "train_route", "serve_route"]].to_string(index=False))
print("routing disagreement:", (cmp["train_route"] != cmp["serve_route"]).mean())
```

<!-- output -->
```text
                          text train_route serve_route
          my card was declined       model       model
                can't log in!!       model       model
  Transfer pending... (2 days)       model       model
              card-not-working       human       model
money sent 25/04, not received       model       model
                                     human       human
routing disagreement: 0.16666666666666666
```

A model evaluated offline with the training feature behaves differently from the deployed one, without any error message. Fixes, in order of strength: (1) **one shared function** used by both training and serving (the packaging rule of 2.1); (2) a **parity test** that runs both paths on a sample and asserts equality; (3) log the served features and compare their distribution with the training distribution (PSI) to catch what the test missed.

```python
def test_feature_parity(sample):
    train_side = [int(v) for v in sample.map(lambda t: len(tokenize(t)))]
    serve_side = [n_tokens_serving(t) for t in sample]
    assert train_side == serve_side

test_feature_parity(messy)   # passes: both sides call the same function
print("parity test passed because both paths use the shared tokenizer")
```

<!-- output -->
```text
parity test passed because both paths use the shared tokenizer
```

## 3.3 Batching, GPU serving and quantization: the reasoning

**Batching.** A GPU runs many inputs at about the same cost as one, because a single input does not fill the hardware. A simple model: time for a batch = fixed overhead + per-item time x batch size. Throughput is items per second.

```python
def batch_stats(fixed_ms, per_item_ms, sizes):
    rows = []
    for b in sizes:
        t = fixed_ms + per_item_ms * b
        rows.append({"batch": b, "batch_latency_ms": t, "throughput_per_s": round(b / (t / 1000), 1), "latency_per_item_ms": round(t / b, 2)})
    return pd.DataFrame(rows)

print(batch_stats(fixed_ms=40, per_item_ms=2, sizes=[1, 8, 32, 128]).to_string(index=False))
```

<!-- output -->
```text
 batch  batch_latency_ms  throughput_per_s  latency_per_item_ms
     1                42              23.8                42.00
     8                56             142.9                 7.00
    32               104             307.7                 3.25
   128               296             432.4                 2.31
```

Bigger batches raise throughput and lower cost per item, but a single request now waits longer (for the batch to fill and to finish). **Dynamic batching** collects requests for a few milliseconds and runs them together; you tune the wait time against the latency budget. For an interactive reply drafter, a small wait is fine; for a fraud decision inside a payment, it may not be.

**Quantization.** Storing weights with fewer bits cuts memory (and often time), at some accuracy cost that you must measure on your own golden set. Memory is simple arithmetic:

```python
params = 7e9
for name, bytes_per in [("float32", 4), ("float16/bfloat16", 2), ("int8", 1), ("int4", 0.5)]:
    print(f"{name:18s} {params * bytes_per / 1e9:6.1f} GB for weights alone")
```

<!-- output -->
```text
float32              28.0 GB for weights alone
float16/bfloat16     14.0 GB for weights alone
int8                  7.0 GB for weights alone
int4                  3.5 GB for weights alone
```

Weights alone; real serving also needs memory for activations and, for language models, the key-value cache, which grows with the number of tokens in the context and with the batch size. Typical statement for an interview: "I would try 8-bit first, measure quality on our golden set, and only go to 4-bit if memory forces it and quality holds".

## 3.4 Pipeline orchestration and idempotent jobs

A production pipeline is a chain of jobs (ingest, validate, build features, train or score, publish) run on a schedule by an orchestrator (Airflow, Dagster, cron: the concept matters more than the tool). Jobs fail and are retried, so each job must be **idempotent**: running it again must not duplicate or corrupt results.

```python
store_bad = []        # an "append" job
store_good = {}       # a "write the partition" job, keyed by date

def score_day_append(day, texts):
    for t in texts:
        store_bad.append({"day": day, "text": t, "pred": predict(model_v1, t)[0]})

def score_day_overwrite(day, texts):
    store_good[day] = [{"text": t, "pred": predict(model_v1, t)[0]} for t in texts]   # replace the whole partition

batch_texts = ["card declined", "transfer pending", "reset password"]
for _ in range(2):    # the orchestrator retries the job after a timeout
    score_day_append("2026-05-01", batch_texts)
    score_day_overwrite("2026-05-01", batch_texts)

print("append store rows:", len(store_bad), "| overwrite store rows:", len(store_good["2026-05-01"]))
assert len(store_good["2026-05-01"]) == 3
```

<!-- output -->
```text
append store rows: 6 | overwrite store rows: 3
```

The append job double-counts after a retry; downstream totals would be wrong without any error. Ways to make a job idempotent: write by partition key (replace the day), use an upsert on a unique key, write to a temporary location and swap atomically, and make the output a pure function of the inputs and the model version. Also: pass the **logical date** into the job (not "now"), so a backfill reproduces the past.

## 3.5 Compliance and auditability in finance

In a regulated environment you must be able to reconstruct and justify what the system did. Principles (no jurisdiction-specific legal claims here; check with your compliance team):

- **Audit trail:** for each decision record the timestamp, the model version, a fingerprint of the input, the output, the confidence and the thresholds in force, and the human action taken.
- **Data minimization and privacy:** collect and keep only what is needed; redact personal data before logging or sending text to a third party; set retention periods; control who can read logs.
- **Explainability for decisions that affect customers:** prefer simpler models or provide reason codes where required; keep a human path for contested decisions.
- **Change control:** every model change is reviewed, tested, versioned and has a rollback; the record of who approved it is kept.
- **Model risk documentation:** purpose, data, limits, validation results and monitoring plan.

An illustration of an audit record with basic redaction (illustrative patterns only, not complete protection):

```python
def redact(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    text = re.sub(r"\b\d(?:[ -]?\d){11,18}\b", "[NUMBER]", text)
    return text

def audit_record(model, ticket_id, text, ts, threshold=0.7):
    label, conf = predict(model, text)
    decision = "auto" if conf >= threshold else "human_review"
    return {
        "ts": ts, "ticket_id": ticket_id, "model_version": model["version"], "threshold": threshold,
        "input_sha256": hashlib.sha256(text.encode()).hexdigest()[:16], "redacted_input": redact(text),
        "prediction": label, "confidence": round(conf, 3), "decision": decision,
    }

rec = audit_record(model_v1, "T-77", "my card 4111 1111 1111 1111 failed, mail me at ana@example.com", "2026-05-01T10:00:00Z")
print(json.dumps(rec, indent=2))
assert "4111" not in rec["redacted_input"] and "@" not in rec["redacted_input"]
```

<!-- output -->
```text
{
  "ts": "2026-05-01T10:00:00Z",
  "ticket_id": "T-77",
  "model_version": "1.0.0",
  "threshold": 0.7,
  "input_sha256": "1db557fe2abdd040",
  "redacted_input": "my card [NUMBER] failed, mail me at [EMAIL]",
  "prediction": "card",
  "confidence": 0.755,
  "decision": "auto"
}
```

Redaction by pattern misses things (names, addresses). In real systems you combine pattern rules, named-entity detection and strict access control, and you decide with legal and security teams what may be sent to external vendors.

## 3.6 Build versus buy for a hosted LLM API: a cost model

The reply drafter can use a **hosted API** (pay per token, no infrastructure) or a **self-hosted open model** (pay for GPUs and engineers). The right answer depends on volume, quality needs, latency, privacy and team skill. Compute it instead of guessing. **All prices and throughputs below are illustrative placeholders, not real quotes**; replace them with current numbers from vendors and your cloud bill.

```python
assump = {
    "input_tokens_per_ticket": 1200,      # prompt + retrieved context + ticket
    "output_tokens_per_ticket": 200,      # draft reply
    "api_price_per_1m_input": 0.50,       # ILLUSTRATIVE currency units per million input tokens
    "api_price_per_1m_output": 1.50,      # ILLUSTRATIVE per million output tokens
    "gpu_hourly_cost": 2.50,              # ILLUSTRATIVE per GPU-hour
    "gpu_output_tokens_per_s": 1500,      # ILLUSTRATIVE batched generation throughput of one GPU
    "gpu_input_tokens_per_s": 15000,      # ILLUSTRATIVE prefill throughput
    "target_utilization": 0.5,            # realistic average utilization of a provisioned GPU
    "min_gpus": 2,                        # redundancy: never run on one machine
    "eng_cost_per_month": 8000,           # ILLUSTRATIVE share of engineers for MLOps, evals, upgrades
}

def monthly_costs(tickets_per_day, a=assump, days=30):
    t = tickets_per_day * days
    api = t * (a["input_tokens_per_ticket"] * a["api_price_per_1m_input"] + a["output_tokens_per_ticket"] * a["api_price_per_1m_output"]) / 1e6
    gpu_seconds_per_day = tickets_per_day * (a["output_tokens_per_ticket"] / a["gpu_output_tokens_per_s"] + a["input_tokens_per_ticket"] / a["gpu_input_tokens_per_s"])
    gpus_needed = max(a["min_gpus"], int(np.ceil(gpu_seconds_per_day / 86400 / a["target_utilization"])))
    selfhost = gpus_needed * 24 * days * a["gpu_hourly_cost"] + a["eng_cost_per_month"]
    return {"tickets_per_day": tickets_per_day, "api_per_month": round(api), "selfhost_per_month": round(selfhost), "gpus": gpus_needed}

cost_table = pd.DataFrame([monthly_costs(v) for v in (1_000, 5_000, 20_000, 100_000, 1_000_000, 5_000_000)])
cost_table["cheaper"] = np.where(cost_table["api_per_month"] < cost_table["selfhost_per_month"], "api", "self-host")
print(cost_table.to_string(index=False))
```

<!-- output -->
```text
 tickets_per_day  api_per_month  selfhost_per_month  gpus   cheaper
            1000             27               11600     2       api
            5000            135               11600     2       api
           20000            540               11600     2       api
          100000           2700               11600     2       api
         1000000          27000               17000     5 self-host
         5000000         135000               53000    25 self-host
```

Read the table the way you would explain it: at 100,000 tickets a day or fewer the API is far cheaper (for example 2,700 against 11,600 per month at 100,000), and at 1,000,000 a day self-hosting is cheaper (17,000 against 27,000), though only in these placeholder numbers. At low volume the fixed cost of GPUs and engineers dominates, so the API wins; the API cost grows linearly with volume, so past some volume self-hosting becomes cheaper on paper. Find the break-even more precisely with a search:

```python
volumes = np.arange(1000, 5_000_001, 1000)
cheaper_selfhost = [monthly_costs(int(v))["selfhost_per_month"] < monthly_costs(int(v))["api_per_month"] for v in volumes]
first = volumes[int(np.argmax(cheaper_selfhost))] if any(cheaper_selfhost) else None
print("under these assumptions, self-hosting becomes cheaper from about", first, "tickets per day")
```

<!-- output -->
```text
under these assumptions, self-hosting becomes cheaper from about 497000 tickets per day
```

What the model leaves out, and what you must say aloud: **quality** (does an open model match the hosted one on your golden set?), **privacy** (can customer text leave our environment, under which contract?), **latency and availability** (vendor limits and outages), **price changes** (API prices move), **engineering risk** (upgrades, GPU shortages, on-call), **switching cost** (keep a thin interface so the provider can change), and **evaluation** (you need a golden set either way). A sensible recommendation often is: start with the API behind an interface, with redaction, a golden-set evaluation and logging; revisit self-hosting when volume or privacy needs justify it, using the cost model with measured numbers.

Sensitivity check: vary the most uncertain assumption (GPU utilization). The output shows the conclusion at 1,000,000 tickets a day flips: at 20% utilization self-hosting costs more than the API, at 50% and 80% it costs less.

```python
for util in (0.2, 0.5, 0.8):
    a2 = dict(assump, target_utilization=util)
    row = monthly_costs(1_000_000, a=a2)
    print(f"utilization {util}: self-host per month = {row['selfhost_per_month']:,}  (GPUs: {row['gpus']}),  API per month = {row['api_per_month']:,}")
```

<!-- output -->
```text
utilization 0.2: self-host per month = 31,400  (GPUs: 13),  API per month = 27,000
utilization 0.5: self-host per month = 17,000  (GPUs: 5),  API per month = 27,000
utilization 0.8: self-host per month = 15,200  (GPUs: 4),  API per month = 27,000
```

## 3.7 When a JVM or C++ service matters

Python is excellent for research and for orchestrating work. A JVM (Java, Scala) or C++ component matters when: throughput per core or tail latency is critical and a Python process cannot meet it (very high request rates, microsecond budgets); the surrounding platform is JVM-based (large-scale data processing with Spark, streaming with Kafka-based services) and the model must run inside it; or the model runtime itself is written in C++ (many inference engines are, with Python bindings). In practice you often train in Python and export the model to a portable format served by an optimized runtime. In an interview: "I would start in Python for speed of development, measure, and move only the hot path if the numbers show it is needed."

## 3.8 How to explain these trade-offs to a Product Owner

Translate each technical choice into risk, cost, time and a decision they can make.

- **Batch vs online:** "Batch is cheaper and simpler, but drafts would be ready only the next morning. Online gives drafts in seconds and costs about X more to run. How important is same-day speed for agents?"
- **Canary:** "We send 5% of tickets to the new model for a week. If agents correct it more than the old one, it switches back automatically. That slows the launch by a week and protects us from a bad release."
- **Monitoring:** "A dashboard of speed and errors would look green even if the model got worse. I propose also tracking how often agents edit the draft, reviewed weekly."
- **Build vs buy:** "At our current volume the hosted service is cheaper and quicker to start. The break-even point is around the volume in this table; I suggest we revisit when we get close, and that we design the integration so switching is possible."
- **Rollback:** "If something goes wrong, we can return to the previous version in minutes, because we keep it ready."

## Warnings at this level

**Warning 1: model and feature code that differ between training and serving.** Demonstrated in 3.2: 2 of 6 messy examples got different token counts and 1 of 6 routing decisions changed. Fix: one shared function, a parity test, and monitoring of served feature distributions.

**Warning 2: tests that pass because they only see easy or familiar data.** An accuracy check on the training set or on tickets that look like it says little about new, harder messages. Compare the training data with a small set of realistic, harder tickets (a "challenge set" written from real agent feedback):

```python
challenge = [
    ("my payment did not go through", "transfer"),
    ("where is my money", "transfer"),
    ("problem with my profile", "account"),
    ("the shop would not take it", "card"),
    ("i want to stop using the app", "account"),
    ("someone used my details", "account"),
]
train_acc = np.mean([predict(model_v1, t)[0] == y for t, y in zip(train["text"], train["label"])])
golden_acc = np.mean([predict(model_v1, t)[0] == y for t, y in zip(golden["text"], golden["label"])])
challenge_acc = np.mean([predict(model_v1, t)[0] == y for t, y in challenge])
print("train:", round(float(train_acc), 3), " golden:", round(float(golden_acc), 3), " challenge:", round(float(challenge_acc), 3))
```

<!-- output -->
```text
train: 1.0  golden: 1.0  challenge: 0.5
```

The golden set looks perfect because it was written in the same style as the training texts (30 invented tickets in total, which is also too small to trust); the challenge set exposes the gap. Fix: keep a frozen golden set that never entered training, grow it from real traffic, add a harder challenge set from failures, and report each separately.

**Warning 3: a non-idempotent job.** After a retry the append job in 3.4 stored 6 rows instead of 3, and nobody got an error. Fix: partition overwrite or upsert, and a data test that checks row counts per day.

**Warning 4: no fallback when the model or vendor fails.** If the hosted LLM API times out, what does the agent see? A well-designed system returns "no draft available" and the ticket is handled normally.

```python
def draft_with_fallback(call_llm, ticket_text):
    try:
        return {"status": "ok", "draft": call_llm(ticket_text)}
    except TimeoutError:
        return {"status": "no_draft", "draft": None}

def flaky_llm(text):
    raise TimeoutError("vendor timeout")

print(draft_with_fallback(flaky_llm, "my card was declined"))
```

<!-- output -->
```text
{'status': 'no_draft', 'draft': None}
```

Fix: timeouts, retries with limits, a defined empty-state, and an alert on the rate of fallbacks.

## Level 3 self-check

- Can you give a concrete example of training-serving skew and three ways to prevent it?
- Can you explain why batching raises throughput but can hurt latency?
- Can you define idempotent and show a job that is not?
- Can you list what goes into an audit record, and what should not be logged?
- Can you build and defend a build-versus-buy cost table, and list what it ignores?

---

# Say it out loud (60-90 seconds)

"To ship the ticket model I would first turn the notebook into a package with one shared feature function used in training and in serving, pinned dependencies, and a seed in the config. I would write unit tests for the features, data tests for the schema and label set, and model tests: an accuracy floor on a frozen golden set plus invariance checks, all running in CI. Training runs are tracked with the code commit, data hash, parameters and metrics, and the model goes into a registry with an alias for production. I would roll out in shadow, then a sticky 5% canary, comparing agent correction rate and latency percentiles, and keep the previous version one alias change away. In production I monitor p95 and p99 latency and errors, input and prediction drift with PSI and KS, and accuracy on a weekly audited sample, because drift metrics miss concept change. Jobs are idempotent, logs carry the model version and a redacted input, and for the LLM drafter I would start with a hosted API behind an interface and use a cost model to decide when self-hosting pays off."

---

# Practice ladder

Each exercise defines its own data, so every solution runs on its own.

## Easy 1: write a data test

A feed is expected to have columns `ticket_id`, `text`, `created_at`, no duplicated `ticket_id`, and no empty text. Write a function that returns a list of problems and show it finds the issues in the sample.

<details>
<summary>Solution</summary>

```python
feed = pd.DataFrame({"ticket_id": ["a", "b", "b", "c"], "text": ["hi", "", "ok", "x"]})

def check_feed(frame):
    problems = []
    for col in ("ticket_id", "text", "created_at"):
        if col not in frame.columns:
            problems.append(f"missing column {col}")
    if "ticket_id" in frame.columns and frame["ticket_id"].duplicated().any():
        problems.append("duplicate ticket_id")
    if "text" in frame.columns and (frame["text"].str.strip() == "").any():
        problems.append("empty text")
    return problems

found = check_feed(feed)
print(found)
assert found == ["missing column created_at", "duplicate ticket_id", "empty text"]
```

<!-- output -->
```text
['missing column created_at', 'duplicate ticket_id', 'empty text']
```

</details>

## Easy 2: latency percentiles

Given 1,000 latencies where 990 are 50 ms and 10 are 2,000 ms, compute the mean, p50, p95 and p99 and say which numbers describe the user experience.

<details>
<summary>Solution</summary>

```python
lat_ex = np.array([50.0] * 990 + [2000.0] * 10)
vals = {"mean": float(lat_ex.mean()), "p50": float(np.percentile(lat_ex, 50)), "p95": float(np.percentile(lat_ex, 95)),
        "p99": float(np.percentile(lat_ex, 99)), "p99.5": float(np.percentile(lat_ex, 99.5))}
print(vals)
assert vals["p50"] == 50.0 and vals["p95"] == 50.0 and vals["mean"] == 69.5 and vals["p99.5"] == 2000.0
```

<!-- output -->
```text
{'mean': 69.5, 'p50': 50.0, 'p95': 50.0, 'p99': 69.49999999998226, 'p99.5': 2000.0}
```

p50 and p95 are 50 ms, the mean is 69.5, and the p99 is also about 69.5 because exactly 1% of the requests are slow, so the p99 lands on the boundary and is interpolated between 50 and 2,000. The slow requests only show clearly at p99.5 (2,000 ms). The lesson: the percentile you choose must match the share of users you care about. Say: "1 in 100 users waits 2 seconds, and the mean hides it".

</details>

## Medium 1: implement PSI for a categorical feature and test it

Implement a categorical PSI (with a small epsilon for empty categories), show it is 0 for identical distributions, grows with shift, and handles a new category.

<details>
<summary>Solution</summary>

```python
def psi_cat(ref, live, eps=1e-4):
    cats = sorted(set(ref) | set(live))
    r = np.clip(np.array([ref.get(c, 0) for c in cats], float) / sum(ref.values()), eps, None)
    l = np.clip(np.array([live.get(c, 0) for c in cats], float) / sum(live.values()), eps, None)
    return float(np.sum((l - r) * np.log(l / r)))

ref_mix = {"a": 50, "b": 30, "c": 20}
print(psi_cat(ref_mix, ref_mix), psi_cat(ref_mix, {"a": 45, "b": 30, "c": 25}), psi_cat(ref_mix, {"a": 20, "b": 30, "c": 50}), psi_cat(ref_mix, {"a": 50, "b": 30, "c": 10, "d": 10}))
assert psi_cat(ref_mix, ref_mix) == 0.0
assert psi_cat(ref_mix, {"a": 45, "b": 30, "c": 25}) < psi_cat(ref_mix, {"a": 20, "b": 30, "c": 50})
```

<!-- output -->
```text
0.0 0.0164252033486018 0.549774439124493 0.7593994704263101
```

The first is 0 by construction; a small shift gives a small value and a large shift a larger one; the new category `d` gives a clearly non-zero value because its reference share is clipped to epsilon.

</details>

## Medium 2: make a job idempotent and prove it

Write `load_day(store, day, rows)` that replaces the partition and prove that running it twice leaves the same state; then show a version that appends and fails the proof.

<details>
<summary>Solution</summary>

```python
import copy

def load_day(store, day, rows):
    store[day] = list(rows)

def load_day_append(store, day, rows):
    store.setdefault(day, []).extend(rows)

rows_ex = [{"id": 1}, {"id": 2}]
s1, s2 = {}, {}
load_day(s1, "d1", rows_ex)
snapshot = copy.deepcopy(s1)
load_day(s1, "d1", rows_ex)
assert s1 == snapshot

load_day_append(s2, "d1", rows_ex)
snap2 = copy.deepcopy(s2)
load_day_append(s2, "d1", rows_ex)
print(s1 == snapshot, s2 == snap2, len(s2["d1"]))
assert s2 != snap2
```

<!-- output -->
```text
True False 4
```

</details>

## Senior 1: a drift monitor that alerts

Simulate 8 weekly batches of a feature where the mean shifts from week 5. Compute PSI vs the reference each week, raise an alert when PSI exceeds 0.25 for two consecutive weeks, and report the first alert week.

<details>
<summary>Solution</summary>

```python
g = np.random.default_rng(10)
ref_s = g.normal(0, 1, 4000)

def psi_s(reference, live, bins=10, eps=1e-4):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(reference, edges)[0] / len(reference), eps, None)
    l = np.clip(np.histogram(live, edges)[0] / len(live), eps, None)
    return float(np.sum((l - r) * np.log(l / r)))

vals = []
for week in range(1, 9):
    shift = 0.0 if week < 5 else 1.0
    vals.append(psi_s(ref_s, g.normal(shift, 1, 1500)))
alerts = [v > 0.25 for v in vals]
first_alert = next((i + 1 for i in range(1, len(alerts)) if alerts[i] and alerts[i - 1]), None)
print(np.round(vals, 3), "first alert week:", first_alert)
assert first_alert == 6
```

<!-- output -->
```text
[0.011 0.008 0.005 0.006 0.969 1.051 0.904 1.042] first alert week: 6
```

Two consecutive weeks reduce false alarms; the cost is a one-week delay, a trade-off you can state.

</details>

## Senior 2: a parity test that catches skew

Two implementations of a feature "number of digits in the text" are given; write a parity test, show it fails on a counter-example and fix the serving function.

<details>
<summary>Solution</summary>

```python
def digits_train(series):
    return series.str.count(r"\d")

def digits_serve_buggy(text):
    return len([c for c in text.split() if c.isdigit()])   # counts numeric words, not digits

def digits_serve_fixed(text):
    return sum(ch.isdigit() for ch in text)

sample_ex = pd.Series(["pay 100 now", "ref A12", "no digits", "2026-05-01"])

def parity_ok(serve_fn):
    train_side = digits_train(sample_ex).tolist()
    serve_side = [serve_fn(t) for t in sample_ex]
    return train_side == serve_side, train_side, serve_side

print(parity_ok(digits_serve_buggy))
print(parity_ok(digits_serve_fixed))
assert not parity_ok(digits_serve_buggy)[0] and parity_ok(digits_serve_fixed)[0]
```

<!-- output -->
```text
(False, [3, 2, 0, 8], [1, 0, 0, 0])
(True, [3, 2, 0, 8], [3, 2, 0, 8])
```

</details>

## Explain it to an interviewer

Out loud, in under two minutes: "Our new model is 3 points better offline. Why is that not enough to switch everything today, and what do you do instead?" Use the words shadow, canary, golden set, rollback and agent correction rate.

---

# Cheat sheet

- Notebook to production: functions, one shared feature code path, pinned environment, seeds, tests, CI, container, registry, rollback.
- Batch if no one is waiting; online if a user or a payment decision is waiting; mixed is common. Load the model once. Return the model version.
- Tests: unit (functions), data (schema, nulls, labels, no leakage), model (golden-set floor, invariance, directional). A test is a function that raises on failure.
- Track runs: code commit, data hash, params, env, seed, metrics. Compare runs only when the data hash matches.
- Latency: p50, p95, p99, not the mean. Tail amplification: 1 - (1 - q)^k.
- Drift: input (PSI, KS), prediction (class mix), concept (needs labels, weekly audited sample). Rule of thumb PSI 0.1 and 0.25 is a convention. Add business metrics, not only technical ones.
- Rollout: shadow, then sticky canary (hash the user id), compare, widen. Rollback = move an alias; keep history.
- Skew: same feature, two code paths. Fix with one function, a parity test, and served-feature monitoring.
- Batching raises throughput and can raise latency. Quantization saves memory: bytes per weight times parameters; measure quality.
- Idempotent jobs: overwrite the partition or upsert; pass the logical date.
- Finance: audit trail (version, input hash, output, thresholds), redaction, retention, change control, human path.
- Build vs buy: API cost is linear in tokens; self-hosting has fixed GPU and engineering cost; compute the break-even with measured numbers and list what the model ignores.
- JVM or C++ when throughput, tail latency, or the platform demands it; otherwise Python first and measure.
- To a Product Owner: risk, cost, time, and the decision they own.
