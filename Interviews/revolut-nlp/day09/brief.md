# Day 09 — Derivations and easy-algo buffer

**Time:** Block A ~40 min spoken · Block B ~30 min coding  
**AI:** Closed-book for both. This day is insurance for later rounds, not the email live-coding hour.

Lessons (self-contained, simple to senior; read before the drill):

- [lesson_stats_mle.md](lesson_stats_mle.md): Block A: binomial MLE, intervals, Bayes revisit
- [lesson_ab_testing.md](lesson_ab_testing.md): Block A: A/B design and experiment validity
- [lesson_bot_evaluation.md](lesson_bot_evaluation.md): Block A: offline vs online bot evaluation
- [lesson_algorithms.md](lesson_algorithms.md): Block B: tree DFS and linked-list reversal

## Block A — statistics on paper (in chat / whiteboard)

1. **Binomial MLE.** n independent Bernoulli trials, k successes, parameter p.  
   Write the likelihood, take log, derive the MLE \(\hat{p}\). Define every symbol.
2. **Bayes revisit.** Change the numbers from Day 03 (e.g. base rate 1/10_000, TPR 80%, FPR 1%). Recompute P(event | positive). One sentence on what a “significant” A/B lift does **not** prove.
3. **Bot evaluation (short).** One metric for offline RAG quality and one for online resolution. How they can disagree.

## Block B — easy algorithm (Warsaw / Barcelona style)

Implement in `starter.py` (pick the prompt the interviewer opens with; both are stubbed):

- **Tree:** longest root-to-leaf path length (or depth) via DFS.
- **Linked list:** reverse a singly linked list; discuss empty list and single node.

Speak edge cases and complexity before or while coding.

## After the session

Fill `notes.md`, `../PROGRESS.md`, optionally `../reference/bayes-and-binomial.md`.
