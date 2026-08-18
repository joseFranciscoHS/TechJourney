# LCAE study map

Official exam: [LangChain Certified Agent Engineer](https://academy.langchain.com/pages/certifications-lcae). [Exam guide](https://pub-dffa5f25c09c49488e245c43fcd4d0b5.r2.dev/exam_guide.pdf).

40 questions, 120 minutes, pass 28/40. Four sections, 10 questions each (25% of score). Academy courses listed below are prerequisites, not exam-day reading.

## 1. Build

Designing agents with `create_agent` and deepagents, and shaping the context they operate in.

- **Courses:** LangChain Foundations · Deep Agents Foundations
- **Focus:** Differences between `create_agent` and deepagents; middleware; context engineering for long-running agents; `AGENTS.md` and `SKILL.md`; sandboxing.

## 2. Test

Choosing the right evaluator, running experiments, and reading results without overfitting to noise.

- **Course:** Building Reliable Agents
- **Focus:** Code-based evaluators vs LLM-as-judge; online vs offline evaluators; running and interpreting experiments; evaluator alignment; adding examples to a dataset.

## 3. Deploy

Shipping agents to LangSmith Deployment with the right primitives, isolation, and auth model.

- **Course:** LangSmith Deployment Foundations
- **Focus:** Deployment terminology: graph, deployment, revision, assistant, thread, run; multi-region serving; secret handling; authentication vs authorization; storage durability.

## 4. Monitor

Reading traces, attributing cost, and using Insights / Online Evals / Alerts in production.

- **Course:** Monitoring Production Agents
- **Focus:** Reading traces; grouping traces into threads; tracking costs and user sentiment; Online Evals vs Insights; alerting.
