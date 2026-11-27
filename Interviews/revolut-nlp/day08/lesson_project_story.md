# Lesson: your project story, the recruiter screen, behavioral answers and stakeholder communication

This lesson is self-contained. It covers everything that is spoken rather than coded: the recruiter/HR screen, the 5-minute project deep dive, the behavioral question about hurdles in data projects, and how to explain models and metrics to a Product Owner or business head. It does **not** invent your project. Where an example is needed, it uses a clearly labelled **fictional** project, and every number in it is computed by Python code in this lesson so that the numbers in the story agree with each other. At the end there is a worksheet you fill in with your own facts.

**Who it is for:** a candidate who is nervous about "tell me about a project you led". The idea is to give you a structure, so that you are choosing facts from your real experience and not inventing sentences on the spot.

**Example world:** a fictional online insurer called "Harbor Mutual" (invented for this lesson; it has nothing to do with any real company). The fictional project is a ticket-routing model for its support desk.

## Why this gets asked

Interviews for senior data roles usually contain three speaking tasks:

1. **A recruiter or HR screen** (about 20-30 minutes): who are you, why this company, what are your expectations. A mismatch here ends the process before any technical round.
2. **A project deep dive** (often 30-45 minutes): you present one project in about 5 minutes and then answer follow-ups for a long time. The interviewer is looking for what *you* decided, what you rejected and why, how you knew it worked, and what broke.
3. **Behavioral and stakeholder questions** (some in every round): "Tell me about a hurdle in a data project", "How would you explain this model to a non-technical manager?"

A strong answer has these properties: it is specific (numbers, names of options, dates), it separates your part from the team's, it admits something went wrong and shows what you learned, and it ends with a clear result. A weak answer is long, generic ("we improved the model significantly"), and collapses at the first "why".

## Glossary (read once, refer back)

- **Story:** a spoken, structured account of one project that you can tell in 3 or 5 minutes and extend with details on demand.
- **Baseline:** the simple thing you compare against (the old rule, a majority-class guess, last month's process). Without a baseline, a metric is just a number.
- **Metric:** the number that says whether the project worked (accuracy, recall at a fixed precision, time saved, cost per ticket).
- **Constraint:** something you could not change (a deadline, latency limit, no labeled data, privacy rule, a fixed team).
- **Rejected option:** an alternative you seriously considered and did not choose, with the reason.
- **"We" versus "I":** "we" for team results and shared context, "I" for your own decisions and work. Interviewers hear who actually did what.
- **Ownership:** the part of the outcome you were responsible for, including the decisions you made without asking permission.
- **Stakeholder:** anyone who depends on or pays for the work: a Product Owner, a business head, an operations lead, a compliance officer.
- **Product Owner (PO):** the person who decides what the product does and in what order the work is done. Not necessarily technical.
- **Trade-off:** a choice where improving one thing worsens another (higher recall costs lower precision).
- **STAR:** Situation, Task, Action, Result. A frame for behavioral answers. We use a slightly extended version with "what I learned".
- **Words per minute (wpm):** the speaking speed. Used to turn a time limit into a word budget.
- **Cohen's kappa:** an agreement score between two labelers that corrects for agreement by chance. 1 is perfect, 0 is chance level.
- **Wilson interval:** a confidence interval for a proportion that behaves well for small samples and for proportions near 0 or 1.
- **Confidence (of a classifier):** the model's own score for its top prediction. Used to decide when a human should take over.
- **Coverage:** the share of items a system handles automatically instead of passing them to a human.
- **Look-ahead / leakage:** using information the model would not have had at prediction time.

---

# Level 1: Foundations

Goal: know what interviewers listen for in a project story, the difference between "we" and "I", and how to handle the recruiter screen.

## 1.1 What interviewers listen for

They are listening for four things, in this order of importance:

1. **Your role.** What did you personally do? Did you pick the approach, write the code, define the metric, talk to stakeholders, review others' work?
2. **A real constraint.** Not "the data was messy" (everyone says that) but "we had 3 weeks and 1,200 labeled examples".
3. **Your decisions.** At least one place where you chose between options, and why you chose.
4. **A result with a number and a comparison.** "Accuracy went from 78% to 87% on a held-out set of 1,200 tickets, compared to the keyword rules" beats "performance improved".

If you only remember one thing: for every claim, be ready for the follow-up "compared to what?" and "how do you know?".

## 1.2 "We" versus "I"

"We" is honest for context ("we were a team of four", "we had 18,000 tickets a month"). It is a problem when you use it for decisions ("we decided to use a transformer") because the interviewer cannot tell whether you decided, advised, or watched. The fix is not to claim everything for yourself. It is to **name your part precisely**:

- "The team built the pipeline. **I** designed the evaluation set and chose the threshold."
- "My manager set the deadline. **I** proposed dropping the neural model and **I** wrote the comparison that convinced the team."

A quick test: for every "we" in your script, ask "which part was mine?". If the answer is "I'm not sure", you either need to remember or to say "I contributed to X" honestly. Interviewers will ask the other team members' parts only rarely; they will ask yours constantly.

Say "I" for: decisions you made, code you wrote, analyses you ran, meetings you led, disagreements you resolved. Say "we" for: team results, shared infrastructure, company context. Say "my teammate" when you are crediting someone: crediting others is a senior signal, not a weakness.

## 1.3 A small tool: count words, numbers and pronouns

You cannot hear your own script from the outside, but you can measure it. This function counts words, the numbers it contains, how many times you say "I" versus "we", and whether you mention a failure.

```python
import re
import math
import numpy as np
import pandas as pd

def story_lint(text, wpm=130):
    words = re.findall(r"[A-Za-z0-9%'.-]+", text)
    numbers = re.findall(r"\d[\d,.]*%?", text)
    lower = [w.lower() for w in words]
    i_count = sum(1 for w in lower if w in {"i", "i'd", "i'll", "i've", "my"})
    we_count = sum(1 for w in lower if w in {"we", "we'd", "our", "us"})
    failure_words = {"broke", "failed", "wrong", "mistake", "regret", "missed", "bug", "dropped", "redo"}
    failure_hits = sorted(set(w for w in lower if w in failure_words))
    return {
        "words": len(words),
        "minutes_at_wpm": round(len(words) / wpm, 2),
        "numbers": len(numbers),
        "I_words": i_count,
        "we_words": we_count,
        "failure_words": failure_hits,
    }

weak = "We worked on a model to improve ticket handling. We made things much better and the team was very happy with it."
print(story_lint(weak))
```

<!-- output -->
```text
{'words': 22, 'minutes_at_wpm': 0.17, 'numbers': 0, 'I_words': 0, 'we_words': 2, 'failure_words': []}
```

The weak text has zero numbers, no "I", no failure and no baseline. The tool does not judge quality; it shows what is missing. We will use it again on full scripts.

## 1.4 The recruiter / HR screen

This is a conversation, not an exam. The recruiter checks: does your experience match the role, are you interested for reasons that make sense, are your expectations compatible (location, notice period, salary), and can you communicate. You are also checking whether you want the job. Prepare three short answers and keep each under 90 seconds.

### Answer 1: a short background pitch ("tell me about yourself")

Structure: **present, past, future**, in 60-90 seconds.

- **Present:** what you do now, in one sentence with the domain and scale ("I'm a data scientist working on text classification for customer support").
- **Past:** one or two experiences that explain how you got here and that match the job (not your whole CV).
- **Future:** why this role is the logical next step.

Template (fill the brackets with true facts):

> "Right now I'm a [role] at [company/team], where I [main responsibility] for [users or domain]. Before that I [one relevant earlier experience], which taught me [skill relevant to this role]. The part I enjoy most is [specific activity: turning an ambiguous question into a measurable one, shipping a model, working with product owners]. I'm looking at this role because [honest, specific reason connected to its scope]."

Do: pick facts that match the job description you read. Do not: recite every job, apologize for gaps, or give a life story.

### Answer 2: "Why this company?"

A good answer has three parts and no flattery:

1. **What you know about the product or the work**, from public sources you actually read (the job description, the company's website or app, a blog post you read, a product you use). Say where you got it from.
2. **What attracts you about the problem**, connected to your skills.
3. **A specific thing you want to learn or contribute.**

Frame for this specific role. The posted description (as summarized in your plan) says the role builds assistants, chatbots and copilots using large language models, working with product owners, engineers, analysts and operations. You can honestly build on those points, for example:

> "From the job description I understand the team builds assistants and copilots on top of language models and works directly with product owners and operations. That fits what I've done: [your real experience with text, models, or stakeholders]. What draws me is [shipping to real users at scale / the combination of NLP and a regulated domain / a fast feedback loop with operations]. I'd like to learn [something true for you]."

Warnings: do not claim knowledge of the company's internal tools, team size, culture or results that you did not read in a public source. Do not say "because it's a unicorn" or "because of the salary". Do not mention anything you cannot back with one more sentence, because the follow-up will be "tell me more about that".

If you use the company's product, one concrete observation is better than praise: "When I [did a real thing in the app], I noticed [specific thing]; it made me wonder how [support/fraud/assistant] works behind it." Only say it if it is true.

### Answer 3: salary expectations

Rules that apply in most cases (check local norms and laws; in some places employers may not ask for your previous salary, so do not assume):

1. **Do research first.** Look up ranges for the role, level and city from several sources, and decide your number *before* the call. Your range should come from the market and the scope, not from your current pay.
2. **Delay if you can, politely.** "I'd like to understand the level and scope of the role first, then I can give you a realistic range."
3. **If pressed, give a range, not a single number,** with the bottom of the range at a figure you would accept.
4. **State what it covers:** gross or net, base or total compensation, which currency, whether bonuses and equity are included.
5. **Stay open:** "I'm flexible depending on the total package and the scope."
6. **Never invent a competing offer** or a number you cannot justify.

Frames:

- If asked early: "I'm still learning about the scope. Could you share the budgeted range for this level? Then I can tell you if we're aligned."
- If they insist: "Based on my research for this level and city, I'm looking at [low] to [high] gross base per year, depending on the full package."
- If asked about your current salary: "I'd rather focus on what this role is worth. My expectation is [range]."

The next block shows how to compute a defensible range from your own numbers. **The inputs below are fictional**; replace them with data you found.

```python
# FICTIONAL inputs for illustration only. Replace with your own research.
market_samples = [58000, 62000, 65000, 67000, 70000, 72000, 75000]
median = float(np.median(market_samples))
q25, q75 = np.percentile(market_samples, [25, 75])
ask_low = round(median / 1000) * 1000
ask_high = round(q75 * 1.05 / 1000) * 1000
print("median:", median, "q25:", q25, "q75:", q75)
print("range to say aloud:", ask_low, "to", ask_high)
```

<!-- output -->
```text
median: 67000.0 q25: 63500.0 q75: 71000.0
range to say aloud: 67000 to 75000
```

Logic: the bottom is at the market median (a number you can defend), the top is a bit above the third quartile. Say the range, say what it includes, and stop talking. Silence after you name a number is normal.

## Notes

- A story is a selection, not a full report. Choose the facts that answer the interviewer's likely questions.
- Numbers need a comparison. A number without a baseline is decoration.
- Credit other people by name. It is a senior habit.
- Never say anything about the company that you cannot trace to a public source.

## Level 1 self-check

- Can you say what your own role was in your chosen project in one sentence starting with "I"?
- Can you give the three parts of a 60-90 second background pitch?
- Can you name one thing you read about the company that you could say in the "why" answer, and where you read it?
- Do you know your salary range, what it includes, and how you will delay the question politely?

---

# Level 2: Working practitioner

Goal: a fixed template, credible metrics and baselines, 3-minute and 5-minute versions, the "hurdles" behavioral answer, and the warnings that most often sink stories.

## 2.1 The fixed template

Use the same eight blocks every time, so you do not have to invent structure under stress.

| Block | What to say | Example sentence stem |
|---|---|---|
| 1. Context and goal | The problem and who cares, with scale | "Support received N tickets a month and X% went to the wrong team." |
| 2. Your role | Exactly what you owned | "I was the only data scientist; I owned the model and the evaluation." |
| 3. Constraints | Two or three real limits | "Three weeks, 1,200 labeled examples, 100 ms latency." |
| 4. Options considered, with the rejected ones | At least two rejected, each with a reason | "I considered a fine-tuned transformer; I rejected it because ..." |
| 5. Decision | What you chose and why | "I chose X because it met the constraint with the least risk." |
| 6. Result with numbers | Baseline, new value, how measured | "From 78% to 87% accuracy on 1,200 held-out tickets." |
| 7. What broke | One real failure and how you found it | "A taxonomy change silently broke the model; monitoring caught it." |
| 8. What you would redo | A concrete change | "I would have written a contract for the label taxonomy." |

The sequence is "problem, constraint, decisions, result, failure, redo". If you only have time for six blocks, drop 2 and 3 into one sentence, never drop 4, 6 or 7.

## 2.2 A fictional worked example: the facts

**Everything below is fictional**: it is an example of the shape of a good story and it is *not* a suggestion for what your project should be, and it contains no real company data. The facts live in one Python dictionary so that every number in the scripts below is computed from the same source.

```python
# FICTIONAL project: ticket routing at "Harbor Mutual" (invented).
F = {
    "tickets_per_month": 18000,
    "eval_n": 1200,                 # held-out tickets, labelled by two agents and adjudicated
    "baseline_correct": 936,        # old keyword rules
    "model_correct": 1044,          # TF-IDF + logistic regression
    "transformer_correct": 1068,    # fine-tuned small transformer (rejected)
    "auto_n": 852,                  # tickets above the confidence threshold
    "auto_correct": 810,            # correct among auto-routed
    "human_review_accuracy": 0.96,  # accuracy of the human agent on the rest
    "review_minutes_per_ticket": 1.5,
    "transformer_latency_ms": 180,
    "model_latency_ms": 8,
}

n = F["eval_n"]
base_acc = F["baseline_correct"] / n
model_acc = F["model_correct"] / n
trans_acc = F["transformer_correct"] / n
coverage = F["auto_n"] / n
auto_acc = F["auto_correct"] / F["auto_n"]
human_n = n - F["auto_n"]
wrong_auto = F["auto_n"] - F["auto_correct"]
wrong_human = round(human_n * (1 - F["human_review_accuracy"]))
end_to_end_error = (wrong_auto + wrong_human) / n
misroutes_before = (1 - base_acc) * F["tickets_per_month"]
misroutes_after = end_to_end_error * F["tickets_per_month"]
review_hours = (1 - coverage) * F["tickets_per_month"] * F["review_minutes_per_ticket"] / 60

summary = pd.Series(
    {
        "baseline accuracy": base_acc,
        "model accuracy": model_acc,
        "transformer accuracy": trans_acc,
        "coverage at threshold": coverage,
        "accuracy on auto-routed": auto_acc,
        "end-to-end error with humans": end_to_end_error,
        "misroutes per month before": misroutes_before,
        "misroutes per month after": misroutes_after,
        "human review hours per month": review_hours,
    }
)
print(summary.round(3))
```

<!-- output -->
```text
baseline accuracy                  0.780
model accuracy                     0.870
transformer accuracy               0.890
coverage at threshold              0.710
accuracy on auto-routed            0.951
end-to-end error with humans       0.047
misroutes per month before      3960.000
misroutes per month after        840.000
human review hours per month     130.500
dtype: float64
```

Read the numbers before using them in a script: the model alone is at 87.0%, a gain of 9 points over the 78.0% baseline. The transformer would add 2 more points (89.0%) but at 180 ms latency and more operating cost. With a confidence threshold, 71% of tickets are routed automatically with 95.1% accuracy, and the rest go to people. These are the facts a story can use.

How credible is "87% on 1,200 tickets"? A proportion measured on 1,200 items has sampling noise. The Wilson interval says how large:

```python
def wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half

for name, k in [("baseline", F["baseline_correct"]), ("model", F["model_correct"]), ("transformer", F["transformer_correct"])]:
    lo, hi = wilson(k, n)
    print(f"{name:12s} {k / n:.3f}  95% interval [{lo:.3f}, {hi:.3f}]")
```

<!-- output -->
```text
baseline     0.780  95% interval [0.756, 0.803]
model        0.870  95% interval [0.850, 0.888]
transformer  0.890  95% interval [0.871, 0.906]
```

The baseline and model intervals do not overlap, so the 9-point improvement is not noise. The model and transformer intervals overlap, so "the transformer is better" is not established on this evaluation set, which supports the rejection. (They were evaluated on the same tickets, so a paired comparison would be sharper; saying so is a senior touch.)

## 2.3 The 5-minute and 3-minute versions

Speaking speed: most people speak comfortably at 120-150 words per minute in an interview. Use 130 for planning. Budget words, not minutes:

```python
for wpm in (110, 130, 150):
    print(f"{wpm} wpm -> 3 min: {3 * wpm} words, 5 min: {5 * wpm} words")
```

<!-- output -->
```text
110 wpm -> 3 min: 330 words, 5 min: 550 words
130 wpm -> 3 min: 390 words, 5 min: 650 words
150 wpm -> 3 min: 450 words, 5 min: 750 words
```

So the 3-minute version is about 390 words and the 5-minute version about 650 (range 330-450 and 550-750). Write the script to the 130 wpm number, then time yourself reading it aloud once. If you take longer, cut whole sentences, never speed up.

Here are the two fictional scripts, built from the facts above so every number matches. The 5-minute script has all eight blocks.

```python
five_min = f"""
Context. Harbor Mutual, a fictional insurer, received about {F['tickets_per_month']:,} support tickets a month. Keyword rules sent {1 - base_acc:.0%} of them to the wrong team. A misrouted ticket waited in the wrong queue, was forwarded by hand, and often came back reopened, so customers felt it as a slow answer. The goal was to cut misrouting without slowing the desk down. Nobody knew exactly how large the problem was, so my first step was to measure it on a sample.

My role. I was the only data scientist on a team of five. I owned the model, the evaluation set and the decision about when the model should be trusted. A backend engineer owned the integration with the ticket system, an operations lead owned the relationship with the agents, and my manager set the deadline. When I say I below, I mean my own decisions and work.

Constraints. We had three weeks, no existing labels, and a latency limit of about 100 milliseconds inside the ticket system. Agents could spare a few minutes a day for relabeling, not more. Customer text also contains personal data, so anything that left our environment needed approval, which I did not want to wait for.

Options. I considered three approaches. First, improving the keyword rules. I rejected that because the rule set already had hundreds of exceptions and each fix broke another, so it could not be extended safely. Second, a fine-tuned transformer. It scored {trans_acc:.1%} against {model_acc:.1%} for a simpler model, but the intervals overlapped on our {n:,}-ticket evaluation set, so I could not show it was better. It also took {F['transformer_latency_ms']} milliseconds against {F['model_latency_ms']}, and it needed a GPU service that did not exist. I rejected it for now and wrote down that I would test it again with more labels. Third, TF-IDF features with logistic regression. That was my choice, because I could ship it within the deadline and explain its mistakes.

Decision. I shipped the simple model with a confidence threshold. Below the threshold, a human routes the ticket. I chose the candidate thresholds by looking at coverage against accuracy on the evaluation set, then wrote the trade-off up as a table for my product owner and asked one question: how many minutes of rework does one misrouted ticket cause? Their answer picked the operating point, not my taste.

Result. On {n:,} held-out tickets, labelled by two agents and adjudicated, accuracy rose from {base_acc:.0%} with the keyword rules to {model_acc:.0%} with the model. With the threshold, {coverage:.0%} of tickets are routed automatically at {auto_acc:.1%} accuracy, and the rest go to people. End to end, misrouting fell from about {misroutes_before:,.0f} tickets a month to about {misroutes_after:,.0f}, at a cost of roughly {review_hours:,.0f} review hours a month. After launch we also watched the reopen rate, which fell as well.

What broke. Six weeks after launch the share of tickets predicted as "other" doubled. The product team had merged two categories upstream and nobody told us. I found it because I had set up a daily check on the prediction mix, and I retrained on the new category list within two days. Until then, some tickets were wrongly handled, and I told the operations lead the same day instead of waiting for the fix.

What I would redo. I would ask for a written contract on the category list from day one, so a change would be announced before it shipped. I would also audit a small weekly sample of automated tickets for true accuracy, because the prediction mix can look healthy while accuracy is falling. That is the summary; I am happy to go deeper on any part.
"""

print(story_lint(five_min))
```

<!-- output -->
```text
{'words': 608, 'minutes_at_wpm': 4.68, 'numbers': 16, 'I_words': 29, 'we_words': 4, 'failure_words': ['broke', 'wrong']}
```

The linter reports 608 words, about 4.7 minutes at 130 wpm: just under the 650-word budget on purpose, because pauses, a sip of water and the interviewer's reactions use the rest. It also reports 16 numbers and a sensible split of first-person words (29) and "we" words (4): the story says "I" for decisions and names the engineer, the operations lead and the manager. The 3-minute version keeps the same blocks with one or two sentences each:

```python
three_min = f"""
Context. A fictional insurer got about {F['tickets_per_month']:,} support tickets a month and its keyword rules sent {1 - base_acc:.0%} of them to the wrong team, so customers waited and tickets were reopened. I was the only data scientist on a team of five. I owned the model and its evaluation; a backend engineer owned the integration and my manager set the deadline.

Constraint. We had three weeks, no labels, and a latency limit of about 100 milliseconds in the ticket system.

Decision. I compared three options: improving the rules, a fine-tuned transformer, and TF-IDF with logistic regression. I rejected the rules because every fix broke another case. I rejected the transformer because it scored {trans_acc:.1%} against {model_acc:.1%} with overlapping intervals on {n:,} tickets, took {F['transformer_latency_ms']} milliseconds against {F['model_latency_ms']}, and needed a GPU service we did not have. I shipped the simple model with a confidence threshold. Below the threshold a person routes the ticket. I gave my product owner a table of automation against accuracy and asked how many minutes a misrouted ticket costs, and their answer chose the operating point.

Result. On {n:,} held-out tickets labelled by two agents, accuracy went from {base_acc:.0%} to {model_acc:.0%}. {coverage:.0%} of tickets are routed automatically at {auto_acc:.1%} accuracy, and misrouting fell from about {misroutes_before:,.0f} to {misroutes_after:,.0f} tickets a month, at roughly {review_hours:,.0f} review hours.

What broke. Six weeks in, an upstream category merge doubled the share of tickets predicted as "other". My daily check on the prediction mix caught it, I told operations the same day, and I retrained within two days.

Redo. I would get a written contract on the category list from day one, and audit a weekly sample of automated tickets for true accuracy, because the prediction mix does not show accuracy. That is the short version; I can go deeper on any part.
"""

print(story_lint(three_min))
```

<!-- output -->
```text
{'words': 307, 'minutes_at_wpm': 2.36, 'numbers': 16, 'I_words': 14, 'we_words': 2, 'failure_words': ['broke', 'wrong']}
```

The 3-minute script is 307 words, about 2.4 minutes at 130 wpm, again under its 390-word budget with room for pauses. Both versions contain the same facts; the longer one adds the reasons. When the interviewer interrupts, you are never lost, because you know which block you are in.

## 2.4 Choosing metrics and baselines so the numbers are credible

A number is credible when the interviewer can check three things: what was measured, on what data, compared to what.

1. **Say what the unit is.** "87% of tickets", not "87%".
2. **Say what the data was.** Held-out, not training. Time-based split if the world changes. How many items. Who labelled them.
3. **Name the baseline.** The old system, a majority class, a simple rule. A model that scores 95% on a dataset where 94% of items belong to one class has not done anything.
4. **Choose the metric from the cost of errors,** and say it: "A missed fraud is worse than a false alarm, so I tracked recall at a fixed precision."
5. **Say how you would know it worked in production,** not only offline: "We watched reopen rate and time to first reply."
6. **Report uncertainty** when the sample is small: "on 300 tickets the interval is about plus or minus four points".

Check the claim in the last point by computing the width of the Wilson interval at different evaluation sizes:

```python
rows = []
for size in (100, 300, 1200, 5000):
    k = round(0.87 * size)
    lo, hi = wilson(k, size)
    rows.append({"eval_size": size, "accuracy": k / size, "ci_low": lo, "ci_high": hi, "half_width": (hi - lo) / 2})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

<!-- output -->
```text
 eval_size  accuracy  ci_low  ci_high  half_width
       100      0.87   0.790    0.922       0.066
       300      0.87   0.827    0.903       0.038
      1200      0.87   0.850    0.888       0.019
      5000      0.87   0.860    0.879       0.009
```

At 300 items the half-width is about four points, at 1,200 about two, so "9 points better" survives at 1,200 and "2 points better" would not.

## 2.5 The behavioral question: "tell me about a hurdle in a data project"

They want to see how you behave when things go wrong: do you detect problems, communicate, take responsibility, and fix the cause? The frame is STAR with a learning at the end:

1. **Situation (1-2 sentences):** project and the hurdle, in plain words.
2. **Task:** what you were responsible for.
3. **Action (the longest part):** 3-4 concrete things *you* did, in order, including how you diagnosed it.
4. **Result:** what changed, with a number if possible.
5. **Learning:** what you do differently now (a habit, not a platitude).

Pick a hurdle that is genuinely about data or modeling (labels, drift, leakage, scope, stakeholder disagreement). Avoid hurdles that are purely "a colleague was difficult" unless you show what you did constructively.

### Worked example (fictional): inconsistent labels

Situation: in the fictional ticket project, the first model plateaued at 80% and we could not tell whether the model or the data was the problem. Task: I owned the model quality. Action: I had two agents independently label the same 200 tickets and measured agreement.

```python
# FICTIONAL labelling study: two agents label 200 tickets as "billing" or "other".
both_yes, a_only, b_only, both_no = 60, 14, 22, 104
total = both_yes + a_only + b_only + both_no
p_observed = (both_yes + both_no) / total
p_a = (both_yes + a_only) / total
p_b = (both_yes + b_only) / total
p_chance = p_a * p_b + (1 - p_a) * (1 - p_b)
kappa = (p_observed - p_chance) / (1 - p_chance)
print({"n": total, "observed_agreement": round(p_observed, 3), "chance_agreement": round(p_chance, 3), "kappa": round(kappa, 3)})
```

<!-- output -->
```text
{'n': 200, 'observed_agreement': 0.82, 'chance_agreement': 0.523, 'kappa': 0.622}
```

Observed agreement is 82%, but agreement expected by chance is 52%, so kappa is 0.62: moderate-to-good agreement, and a sign that the label definitions were ambiguous. The spoken answer:

> "Our first model stalled around 80% and I could not tell whether it was the model or the labels. I owned model quality, so I had two agents label the same 200 tickets independently. They agreed on 82% but kappa was only 0.62, which told me the label definitions themselves were ambiguous, so part of the 20% ceiling was the labels, not the model. I sat with the two agents, found that 'billing' and 'refund' overlapped, and wrote a one-page guideline with three example tickets per category. We relabeled the 36 disputed tickets and re-trained. The ceiling moved from 80 to 87%. What I do now is measure label agreement before I tune a model."

Notice: 1) one concrete diagnosis step, 2) numbers, 3) a habit as the learning. (The "ceiling moved" claim in the script is part of the fictional story and matches the accuracy facts above.)

## 2.6 Warnings with reproductions

Each warning shows the weak text, what the linter reports, why it fails, and the fix.

**Warning 1: vague outcomes.**

```python
vague = "We built a model and the results were really good. The business was impressed and it improved performance a lot."
print(story_lint(vague))
```

<!-- output -->
```text
{'words': 20, 'minutes_at_wpm': 0.15, 'numbers': 0, 'I_words': 0, 'we_words': 1, 'failure_words': []}
```

The lint output has zero numbers: no baseline, no unit, no data size. Why it fails: the first follow-up will be "what was the baseline?" and "how much?". Fix: replace each adjective with "metric, from X to Y, measured on Z".

```python
fixed = "Accuracy went from 78% to 87% on 1,200 held-out tickets, against the old keyword rules."
print(story_lint(fixed))
```

<!-- output -->
```text
{'words': 16, 'minutes_at_wpm': 0.12, 'numbers': 3, 'I_words': 0, 'we_words': 0, 'failure_words': []}
```

**Warning 2: taking credit for a team result without defining your part.**

```python
credit = "I built the platform, I trained the models, I deployed everything and I got a 30% improvement. I did it all."
print(story_lint(credit))
```

<!-- output -->
```text
{'words': 21, 'minutes_at_wpm': 0.16, 'numbers': 1, 'I_words': 5, 'we_words': 0, 'failure_words': []}
```

The first-person count is high and no person other than "I" appears. Why it fails: nobody builds a platform alone; the interviewer will probe, and the first honest "well, the platform team did that" costs you credibility on every other claim. Fix: separate roles explicitly.

```python
credit_fixed = "The platform team built the serving layer. I trained and evaluated the models and I chose the threshold. A backend engineer integrated it and I reviewed the interface."
print(story_lint(credit_fixed))
```

<!-- output -->
```text
{'words': 28, 'minutes_at_wpm': 0.22, 'numbers': 0, 'I_words': 3, 'we_words': 0, 'failure_words': []}
```

**Warning 3: no failure story.**

```python
no_failure = "Everything worked as planned and we launched on time with no issues."
print(story_lint(no_failure))
```

<!-- output -->
```text
{'words': 12, 'minutes_at_wpm': 0.09, 'numbers': 0, 'I_words': 0, 'we_words': 1, 'failure_words': []}
```

The `failure_words` list is empty. Why it fails: senior work involves things breaking. A story with no problems sounds either untrue or low-stakes. Fix: add one real failure, how you detected it, and the permanent fix (as in block 7 of the template). The failure does not have to be dramatic: a wrong assumption about the data is enough.

**Warning 4: the script is too long.** Count the words of your script. 900 words at 130 wpm is about seven minutes: they will interrupt you, and you lose the ending, which is the part with the result.

```python
too_long = "word " * 900
print(story_lint(too_long))
```

<!-- output -->
```text
{'words': 900, 'minutes_at_wpm': 6.92, 'numbers': 0, 'I_words': 0, 'we_words': 0, 'failure_words': []}
```

Fix: write to the word budget (390 for 3 minutes, 650 for 5), and put the extra detail in an appendix you only use when asked.

## Notes

- Use the same template for every project so your delivery is calm.
- One real failure and one real rejected option are worth more than five features.
- Say numbers aloud with units and the comparison.

## Level 2 self-check

- Can you recite the eight blocks of the template?
- Can you give the word budget for 3 and for 5 minutes, and explain how it is computed?
- Can you say what your metric's baseline was and what data it was measured on?
- Can you tell a hurdle story in STAR form in under 90 seconds, ending with a habit?
- Can you spot "we" claims in your own script that hide your role?

---

# Level 3: Senior / Lead

Goal: show seniority signals, handle probing follow-ups, be honest about weak spots, and communicate with stakeholders.

## 3.1 Signals of seniority

A senior or lead candidate's story differs from a junior's in what the *decisions* are about:

- **Scoping:** you changed the question. "They asked for a model; I proposed first measuring how many tickets were actually mis-routed, because that determined the value."
- **Trade-offs, in numbers:** "Moving the threshold from 0.6 to 0.8 cut automation from 85% to 60% and raised accuracy on automated items from 91% to 97%."
- **Stakeholder management:** who you talked to, what they wanted, where they disagreed, how you resolved it.
- **Risk:** what could go wrong in production, and what you built to see or stop it (monitoring, rollback, human fallback).
- **Mentoring and leverage:** "I wrote the evaluation notebook that the other two analysts reused."
- **Decisions under incomplete data:** "We had 200 labels, not 2,000; I chose the simpler model because a complex one would overfit, and I wrote down what result would make me change my mind."
- **Saying no or not yet:** the rejected options.

If your project was small, you can still show the signals: they are about your thinking, not the size.

## 3.2 Handling the probing follow-ups

After your five minutes the interviewer picks at the weakest part. Prepare a one-sentence answer, plus a deeper one, for each:

- **"Why not X?"** State the criterion you used (latency, cost, data size, maintainability), say what you knew at the time, and what evidence would have changed your mind.
- **"What was the baseline?"** Name it and say how it was measured. If there was none, say you created one and what it was.
- **"How did you know it worked?"** Offline metric, then online signal, then an audit of real cases.
- **"What would you do with two more weeks?"** A prioritized list of two items with a reason each, not a wish list.
- **"What was your contribution versus the team's?"** The precise split from the 'We vs I' section.

Technique: **answer in one sentence first**, then stop and offer more: "In short, latency; I can go into the numbers if you like." This keeps control and shows you can summarize.

## 3.3 A bank of 15 probing questions, with what a strong answer contains

| # | Question | A strong answer contains |
|---|---|---|
| 1 | Why did you choose that approach over the alternatives? | The decision criteria (cost, latency, data volume, risk), at least one rejected option with evidence, and what would change your mind |
| 2 | What was your baseline? | A named baseline (old rule, simple model, majority class), how it was measured, the same data as the new method |
| 3 | How did you know it worked? | Offline metric on held-out data, an online signal, an audit of real examples, and the uncertainty |
| 4 | What would you do with two more weeks? | Two prioritized items, with expected impact and risk, not a long list |
| 5 | What exactly did you do versus the team? | A clear split by task, crediting teammates by role |
| 6 | Tell me about a mistake you made on this project. | A real mistake, how it was detected, the fix, the habit you changed |
| 7 | How did you choose your evaluation set? | How it was sampled, time split, who labelled it, how many items, how leakage was avoided |
| 8 | How did you handle class imbalance or rare events? | The cost of each error type, the metric chosen for it, the threshold, not only resampling |
| 9 | What did the stakeholders want, and where did you disagree? | Who, what, the disagreement, how you resolved it with evidence |
| 10 | What went wrong in production, and how did you find out? | A real incident, the monitoring that caught it, the time to detect and fix |
| 11 | How would it behave on data unlike your training set? | Known limits, out-of-distribution checks, fallback to a human |
| 12 | How did you decide it was good enough to ship? | A written bar agreed in advance, the cost of waiting, a staged rollout |
| 13 | What would you do differently if you started again? | A specific change (contract, data, metric), not "more time" |
| 14 | How did you make sure you were not fooling yourself? | Holdout discipline, a pre-agreed metric, comparing with a simple baseline, a second reviewer |
| 15 | How did you communicate the limits of the model to non-technical people? | The actual sentence you used, the number you gave them, the decision it enabled |

For each question write your own two-sentence answer on the worksheet below. The question you least want to be asked is the one to prepare first.

## 3.4 Being honest about weak spots

Interviewers push until they find the edge of your knowledge. What separates seniors is how they behave at that edge:

1. **Say what you know, what you did not do, and what you would do.** "I did not run a significance test between the two models; with the paired data I would use a McNemar-style test or a bootstrap."
2. **Do not bluff.** A wrong confident answer is penalised more than "I did not do that, and here is how I would".
3. **Reframe without excuses.** "That was outside my scope; my teammate owned it. What I know is the interface."
4. **Offer the check, not the claim.** "I think the improvement is real, but at 300 test items the interval is plus or minus four points, so I would want more data before promising it."

Before the interview, list your three weakest spots in the project (no baseline on one metric, small evaluation set, no online measurement) and write the honest one-sentence answer to each.

## 3.5 Stakeholder communication: explaining models and metrics to a Product Owner or business head

The job description for this role describes working with Product Owners, engineers, analysts and operations, and asks for strong communication. Interviewers test it by asking you to explain a model or a metric to a person who does not read code. Principles:

1. **Start from their decision,** not from your method. "You need to decide whether to let the assistant answer without review" comes before "the model has an F1 of 0.84".
2. **Translate metrics into counts and consequences.** "Out of 1,000 tickets, 950 are routed correctly and 50 are not" is clearer than "95% precision".
3. **State the limits in plain words,** with an example of when it fails.
4. **Give options with costs, and a recommendation.** Not "it depends".
5. **Say what you are unsure about** and what would reduce the uncertainty, with cost and time.
6. **Check understanding:** ask "does this match how you think about the risk?".

### Turning a metric into plain counts

The fictional model has 87.0% accuracy. Here is the same information turned into numbers a business head can use, for a month of tickets:

```python
monthly = F["tickets_per_month"]
right = model_acc * monthly
wrong = (1 - model_acc) * monthly
print(f"Out of {monthly:,} tickets a month: about {right:,.0f} routed correctly, about {wrong:,.0f} routed to the wrong team.")
print(f"The old rules misrouted about {misroutes_before:,.0f} a month; the model alone would misroute about {wrong:,.0f}.")
```

<!-- output -->
```text
Out of 18,000 tickets a month: about 15,660 routed correctly, about 2,340 routed to the wrong team.
The old rules misrouted about 3,960 a month; the model alone would misroute about 2,340.
```

### Turning a trade-off into a decision

The confidence threshold is the lever. Higher threshold: fewer automated tickets, but more of them correct and more human work. The right setting is a business decision, so give a table. The data below is a **fictional simulation** with a fixed seed: confidence scores for 1,200 tickets where higher confidence is more likely correct.

```python
rng = np.random.default_rng(0)
conf = np.clip(rng.beta(5, 1.6, size=1200), 0, 1)
correct = rng.random(1200) < (0.55 + 0.45 * conf)  # more confident -> more likely right (simulated)

rows = []
for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
    auto = conf >= thr
    cov = auto.mean()
    acc = correct[auto].mean()
    human_tickets = (~auto).mean() * monthly
    rows.append(
        {
            "threshold": thr,
            "automated_share": round(cov, 3),
            "accuracy_on_automated": round(acc, 3),
            "wrong_auto_per_month": round((auto & ~correct).mean() * monthly),
            "human_hours_per_month": round(human_tickets * F["review_minutes_per_ticket"] / 60),
        }
    )
table = pd.DataFrame(rows)
print(table.to_string(index=False))
```

<!-- output -->
```text
 threshold  automated_share  accuracy_on_automated  wrong_auto_per_month  human_hours_per_month
       0.5            0.925                  0.905                  1575                     34
       0.6            0.827                  0.926                  1095                     78
       0.7            0.678                  0.935                   795                    145
       0.8            0.448                  0.944                   450                    248
       0.9            0.192                  0.957                   150                    364
```

Read this like a PO: each row is a policy. Raising the threshold from 0.5 to 0.9 reduces wrong automated tickets but raises human hours. The recommendation can then be a sentence that depends on one business number. To write a true sentence, compute the total minutes per policy for a few assumed costs of a wrong routing:

```python
def total_minutes(row, cost_per_wrong_min):
    return row["wrong_auto_per_month"] * cost_per_wrong_min + row["human_hours_per_month"] * 60

for cost_wrong in (2, 6, 15):
    costs = table.apply(lambda r: total_minutes(r, cost_wrong), axis=1)
    best = table.loc[costs.idxmin(), "threshold"]
    print(f"if a wrong automated routing costs {cost_wrong:>2} min of rework -> cheapest threshold: {best}")
```

<!-- output -->
```text
if a wrong automated routing costs  2 min of rework -> cheapest threshold: 0.5
if a wrong automated routing costs  6 min of rework -> cheapest threshold: 0.6
if a wrong automated routing costs 15 min of rework -> cheapest threshold: 0.7
```

The cost-per-error assumption is the question you put to the Product Owner: "How many minutes of rework does one misrouted ticket cause?" Their answer picks the row. From the printed output: if one wrong routing costs about 2 minutes of rework, 0.5 is cheapest; at 6 minutes, 0.6; at 15 minutes, 0.7. That is what "turning a trade-off into a decision" means: you reduce a technical choice to one business number that they know and you do not.

### Before and after: rewriting technical answers

**Example A: a metric.**

- Before: "The model has 0.87 accuracy and a macro-F1 of 0.81, with a recall of 0.74 on the minority class."
- After: "On 1,200 tickets it sends 87 in 100 to the right team. The old rules got 78 in 100. It is weakest on rare categories: it finds about three out of four of those, so for them we keep a person in the loop."

**Example B: a limit.**

- Before: "The model is out-of-distribution on code-switched text and the embedding space is not calibrated."
- After: "When customers mix two languages in one message, the model is often wrong and often sure about it. I recommend that those tickets go to a person. It is about 3% of tickets in the sample."

(Say the 3% only if you measured it. In your own answer, replace it with your number or remove the clause.)

**Example C: an LLM assistant's reliability.**

- Before: "Hallucination rate is non-zero and we are using retrieval to reduce it, but there is no guarantee."
- After: "The assistant can state a wrong fee or policy with a confident tone. We reduce this by only letting it answer from our approved help articles and by sending anything it cannot find to an agent. We measure how often agents correct its answers, and I suggest we do not enable it for decisions about money until that number is below a bar we agree today."

**Example D: why it is not ready.**

- Before: "We need more data and further hyperparameter tuning."
- After: "It is not ready because we have only checked it on last quarter's tickets. I propose two weeks in shadow mode, where it makes predictions but does not act, so that we compare it with agents on live tickets. If it matches the agents within the margin we set, we turn it on for 10% of traffic."

**Example E: a trade-off to a decision.**

- Before: "There is a precision-recall trade-off."
- After: "We can catch more problem cases, but every extra catch means more false alarms for the review team. At the current setting we catch 7 of 10 and the team reviews 40 false alarms a day. If you want 8 of 10, the team would review about 90 a day. Which workload is acceptable?"

(Examples E numbers are illustrative of the format, not computed from the fictional project.)

### The communication patterns to remember

- **Answer first, then reasons:** "Short answer: not yet. Two reasons."
- **Three options, with a recommendation:** A (cheap, risky), B (balanced), C (safe, slow). "I recommend B because ...".
- **The one-number question** you ask them to pick the option.
- **No jargon without a gloss:** if you must say "recall", say "recall, meaning how many of the real cases we catch".

## 3.6 A fictional full example, put together

Here is how the pieces combine in a live conversation, for the fictional project. The interviewer asks follow-ups after the five-minute story.

> **Interviewer:** You chose the simpler model. Why not the transformer?
> **You:** In short: latency, cost and evidence. It scored 89.0% against 87.0%, but on 1,200 tickets the intervals overlap, so I could not show it was better. It needed 180 milliseconds against 8 and a GPU service that did not exist. I wrote down that if we got above about 5,000 labeled tickets I would re-test it.
> **Interviewer:** How did you decide on the threshold?
> **You:** I did not, alone. I gave my Product Owner a table of automation share against accuracy and human hours, and asked how many minutes a misrouted ticket costs. Their answer picked the row.
> **Interviewer:** What would you do with two more weeks?
> **You:** Two things. First, a weekly audit of a sample of automated tickets, because the prediction mix does not show accuracy. Second, a paired comparison of the two models on the same tickets, with a bootstrap interval, to see whether the transformer's two points are real.

Observe the habits: one-sentence answer, numbers consistent with the story, a decision criterion, a named role for the stakeholder, and prioritized next steps.

## 3.7 Fill-in worksheet for your own project

This is a worksheet: you write your own facts. **Do not use facts you cannot defend.** Leave a field blank rather than invent it.

```text
PROJECT NAME (internal, for you): ______________________________

1. Context and goal
   Who had the problem? ______________  Scale (users/items per month): ______________
   What did the old process cost (time, money, errors)? ______________

2. My role (start each sentence with "I")
   I owned: ______________________________
   I decided: ____________________________
   Teammates and what they did: __________

3. Constraints (2-3 real ones)
   Time: ______  Data: ______  Latency/cost/privacy: ______

4. Options
   Option A: ________  Rejected? Why? ______________
   Option B: ________  Rejected? Why? ______________
   Chosen option: _____  Because: ______________

5. Result
   Metric: ______  Baseline value: ______  New value: ______
   Measured on (data, size, split, who labelled): ______________
   Online signal after launch: ______________
   Uncertainty (interval or caveat): ______________

6. What broke
   What: ______  How found: ______  How fixed: ______  Time to fix: ______

7. What I would redo
   Specific change 1: ______  Specific change 2: ______

8. Weak spots (honest sentence for each)
   ______________________________
   ______________________________
   ______________________________

9. Stakeholder
   Who: ______  What they wanted: ______  Where we disagreed: ______  How resolved: ______

10. Questions from the bank of 15 I least want to answer: #____, #____, #____
```

When filling it, check each number: where could the interviewer say "how do you know?" and do you have an answer?

## 3.8 Timing practice

1. Write the 5-minute script to a budget of about 650 words and the 3-minute version to about 390 (130 wpm).
2. Record yourself reading each aloud once. Count the time. If you are over, delete sentences.
3. Run the linter on your script: check words, number of numeric facts (aim for at least 6 in the 5-minute version), the balance of I/we, and that failure words are present.
4. Practice the story in three forms: a one-sentence summary (15 seconds), the 3-minute and the 5-minute version. Pick by the interviewer's signals.
5. Practice stopping: end with "that's the summary, happy to go deeper on any part" and stay silent.

```python
def word_budget(minutes, wpm=130):
    return round(minutes * wpm)

for m in (1, 3, 5):
    print(f"{m} min -> {word_budget(m)} words at 130 wpm, range {word_budget(m, 110)}-{word_budget(m, 150)}")
```

<!-- output -->
```text
1 min -> 130 words at 130 wpm, range 110-150
3 min -> 390 words at 130 wpm, range 330-450
5 min -> 650 words at 130 wpm, range 550-750
```

## Warnings at this level

**Warning 1: a rejected option with no reason.** "I rejected the transformer" with nothing after it invites "why?" and sounds like you did not test it.

```python
bad_rej = "I considered a transformer but went with logistic regression."
good_rej = "I rejected the transformer because it scored 89.0% against 87.0% on 1,200 tickets, with overlapping intervals, and took 180 ms against 8."
print(story_lint(bad_rej)["numbers"], story_lint(good_rej)["numbers"])
```

<!-- output -->
```text
0 5
```

The count of numbers is 0 against 5 (89.0%, 87.0%, 1,200, 180 and 8). A reason must have a criterion and, where possible, a number.

**Warning 2: speaking about the model, not the decision.** Telling a business head "F1 improved from 0.78 to 0.83" leaves them unable to act. Fix: "that means about 60 fewer wrong tickets a day", then the question for them.

**Warning 3: hiding a weakness until it is found.** If the interviewer finds it, you look careless. If you state it first ("my evaluation set is only 300 tickets, so treat the improvement as likely but not certain"), you look rigorous. Show it:

```python
lo, hi = wilson(round(0.87 * 300), 300)
print(f"87% on 300 items: 95% interval {lo:.3f} to {hi:.3f}, half width {(hi - lo) / 2:.3f}")
```

<!-- output -->
```text
87% on 300 items: 95% interval 0.827 to 0.903, half width 0.038
```

**Warning 4: inventing details under pressure.** If you do not remember a number, say "roughly" and give a range, or say you would have to check. Invented precise numbers are the first thing interviewers verify with a follow-up question about how you computed them.

## Level 3 self-check

- Can you name two seniority signals present in your own story and one missing?
- Can you answer "why not X?" in one sentence and then in 90 seconds?
- Can you turn a metric you used into counts and consequences for a non-technical person?
- Can you turn one technical trade-off into a question for the Product Owner that has a single business number as the answer?
- Have you written the honest sentence for your three weakest spots?

---

# Say it out loud (60-90 seconds)

"Here is the project in a minute. The problem: [scale and what was wrong]. My role: I owned [model and evaluation] in a team of [N]. The constraint was [time, data, latency]. I compared [A], [B] and [C]; I rejected [B] because [evidence with a number] and chose [C]. The result, on [data and size], was [metric] from [baseline] to [new value]. It broke when [specific event]; I found it through [monitoring] and fixed it in [time]. If I did it again I would [specific change]. Happy to go deeper on any part."

---

# Practice ladder

Each exercise defines its own data, so every solution runs on its own.

## Easy 1: word budget

You have 4 minutes for a project story. At 120, 130 and 150 words per minute, how many words should the script have? Which one do you choose to plan with, and why?

<details>
<summary>Solution</summary>

```python
budget_minutes = 4
budgets = {wpm: budget_minutes * wpm for wpm in (120, 130, 150)}
print(budgets)
assert budgets == {120: 480, 130: 520, 150: 600}
```

<!-- output -->
```text
{120: 480, 130: 520, 150: 600}
```

Plan with the middle value (130, so 520 words): at 120 wpm the story takes about 4.3 minutes, at 150 about 3.5, so you stay near the target. Plan with the slow end if you are nervous, since nerves usually make people either rush or stall.

</details>

## Easy 2: rewrite "we" into a precise "I" statement

Rewrite "We built the model and shipped it" into three sentences that separate your part from your teammates', given: you trained and evaluated the model, a teammate (backend engineer) integrated it, your manager set the deadline. Check that your rewrite has at least two first-person words and mentions both other people.

<details>
<summary>Solution</summary>

```python
rewrite = (
    "I trained and evaluated the model and chose the decision threshold. "
    "A backend engineer on the team integrated it into the ticket system. "
    "My manager set the three-week deadline, and I told her which scope fit."
)
lower = rewrite.lower()
i_words = sum(1 for w in re.findall(r"[a-z']+", lower) if w in {"i", "my"})
print(i_words)
assert i_words >= 2 and "backend engineer" in lower and "manager" in lower
```

<!-- output -->
```text
3
```

</details>

## Medium 1: lint and repair a weak script

The script below is weak. Use `story_lint` to show it, then write a repaired version using the (fictional) facts: accuracy 78% to 87% on 1,200 tickets, one failure and one rejected option. Assert that the repaired version has at least 5 numbers and at least one failure word.

<details>
<summary>Solution</summary>

```python
weak_script = "We improved the system a lot. Everyone was happy and everything went fine."
print(story_lint(weak_script))

repaired = (
    "I improved ticket routing accuracy from 78% to 87% on 1,200 held-out tickets. "
    "I rejected a fine-tuned transformer because the 2-point gain was inside the noise and latency was 180 ms. "
    "One thing broke: an upstream category change doubled the share of 'other', which my daily check caught."
)
report = story_lint(repaired)
print(report)
assert report["numbers"] >= 5 and len(report["failure_words"]) >= 1
```

<!-- output -->
```text
{'words': 13, 'minutes_at_wpm': 0.1, 'numbers': 0, 'I_words': 0, 'we_words': 1, 'failure_words': []}
{'words': 49, 'minutes_at_wpm': 0.38, 'numbers': 5, 'I_words': 3, 'we_words': 0, 'failure_words': ['broke']}
```

</details>

## Medium 2: label agreement as a hurdle

Two annotators labelled 100 items as positive or negative. Both positive 30, A positive and B negative 10, A negative and B positive 12, both negative 48. Compute observed agreement and Cohen's kappa and write one sentence you would say in a "hurdle" answer.

<details>
<summary>Solution</summary>

```python
bp, ab, ba, bn = 30, 10, 12, 48
tot = bp + ab + ba + bn
po = (bp + bn) / tot
pa = (bp + ab) / tot
pb = (bp + ba) / tot
pe = pa * pb + (1 - pa) * (1 - pb)
kap = (po - pe) / (1 - pe)
print(round(po, 3), round(pe, 3), round(kap, 3))
assert tot == 100 and abs(po - 0.78) < 1e-9
assert 0.5 < kap < 0.6
```

<!-- output -->
```text
0.78 0.516 0.545
```

Observed agreement is 78%, chance agreement 51.6%, and kappa is about 0.55. Sentence: "Annotators agreed 78% of the time, but after correcting for chance the agreement is only moderate (kappa about 0.55), so before tuning the model I rewrote the label guidelines."

</details>

## Senior 1: build the decision table for a Product Owner

Simulate (seed 1) 1,000 items with confidence from `beta(4, 1.5)` and correctness probability `0.5 + 0.5 * confidence`. For thresholds 0.6, 0.7, 0.8 compute automated share, accuracy on automated and wrong automated items per 10,000 items. Then, for a cost of 5 minutes per wrong item and 1.5 minutes per human-reviewed item, pick the cheapest threshold and write the question you ask the PO.

<details>
<summary>Solution</summary>

```python
rs = np.random.default_rng(1)
c6 = rs.beta(4, 1.5, size=1000)
ok6 = rs.random(1000) < (0.5 + 0.5 * c6)
out = []
for thr in (0.6, 0.7, 0.8):
    a = c6 >= thr
    wrong_per_10k = (a & ~ok6).mean() * 10000
    human_per_10k = (~a).mean() * 10000
    cost = wrong_per_10k * 5 + human_per_10k * 1.5
    out.append({"thr": thr, "auto_share": a.mean(), "auto_acc": ok6[a].mean(), "wrong_per_10k": wrong_per_10k, "minutes_per_10k": cost})
tab = pd.DataFrame(out)
print(tab.round(3).to_string(index=False))
best = tab.loc[tab["minutes_per_10k"].idxmin(), "thr"]
print("cheapest threshold:", best)
assert tab["auto_share"].is_monotonic_decreasing
assert tab["auto_acc"].iloc[-1] >= tab["auto_acc"].iloc[0]
```

<!-- output -->
```text
 thr  auto_share  auto_acc  wrong_per_10k  minutes_per_10k
 0.6       0.773     0.911          690.0           6855.0
 0.7       0.619     0.945          340.0           7415.0
 0.8       0.422     0.957          180.0           9570.0
cheapest threshold: 0.6
```

The cheapest row at 5 minutes per wrong item is the 0.6 threshold. Question for the PO: "How many minutes of rework does one wrongly handled item cause? If it is more than the value that makes two rows tie, move to the higher threshold." The assertions check the structural facts: a higher threshold automates fewer items and the accuracy on those is not lower.

</details>

## Senior 2: is a 2-point improvement believable?

You claim a model improved accuracy from 85% to 87% on a test set. Using Wilson intervals, decide for test sizes 300 and 5,000 whether the intervals overlap, and write what you would say about each.

<details>
<summary>Solution</summary>

```python
def wil(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

for size in (300, 5000):
    a_lo, a_hi = wil(round(0.85 * size), size)
    b_lo, b_hi = wil(round(0.87 * size), size)
    overlap = b_lo < a_hi
    print(size, (round(a_lo, 3), round(a_hi, 3)), (round(b_lo, 3), round(b_hi, 3)), "overlap:", overlap)

assert wil(round(0.85 * 300), 300)[1] > wil(round(0.87 * 300), 300)[0]
assert wil(round(0.85 * 5000), 5000)[1] < wil(round(0.87 * 5000), 5000)[0]
```

<!-- output -->
```text
300 (0.805, 0.886) (0.827, 0.903) overlap: True
5000 (0.84, 0.86) (0.86, 0.879) overlap: False
```

With 300 items the intervals overlap: "likely better, but I could not rule out noise; I would collect more data or run a paired test." With 5,000 they do not: "the 2-point gain is outside the sampling noise of this test set". (Non-overlap is a conservative rule of thumb, and a paired test on the same items is sharper.)

</details>

## Explain it to an interviewer

Out loud, in under two minutes, to someone who does not code: "Our model is 87% accurate. What does that mean for the business, what are its limits, and what decision do you need from me?" Use counts, a limit with an example, and one question that has a business number as its answer.

---

# Cheat sheet

- Eight blocks: context and goal, role, constraints, options (with rejected), decision, result with numbers, what broke, what I would redo.
- Word budget: 3 min is about 390 words, 5 min about 650, at 130 wpm (range 110-150).
- "We" for context and team results. "I" for decisions and work. Name teammates and what they did.
- Every number needs unit, data, baseline. Add uncertainty when the sample is small.
- Wilson interval half-width: about 4 points at 300 items, 2 at 1,200 (for accuracy near 87%).
- Hurdle answer: situation, task, action (3-4 concrete steps), result, learning as a habit.
- Recruiter screen: pitch = present, past, future in 60-90 s. Why the company = what you read + what attracts you + what you will contribute; no unverifiable claims. Salary = research, delay politely, give a range, say what it includes.
- Stakeholders: start from their decision, use counts, state limits with an example, offer options with a recommendation, ask the one-number question.
- Honest weak spot: what you did, what you did not do, what you would do.
- If you do not remember a number, say roughly or say you would check. Never invent.
