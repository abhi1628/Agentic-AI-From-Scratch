# Chapter 10: Evaluating agents

"It worked when I tried it" is not evaluation. Agents are non-deterministic, have many steps that
can fail, and cost money per run. You need numbers for three questions: **does it succeed, what does
it cost, and how does it fail?**

```mermaid
flowchart LR
    C[Eval cases: task + check] --> R[Run agent N times]
    R --> T[Traces]
    T --> S[Success rate]
    T --> K[Cost: steps, tool calls, tokens, seconds]
    T --> F[Failure categories]
    S & K & F --> D[Decide: prompt, tools, model]
    D --> C
```

## Eval cases

An `EvalCase` in [`agentcore/evals.py`](../../agentcore/evals.py) is a task, a `check` on the
result, and optionally the tools a correct run must use. Checks should be **programmatic** whenever
possible: contains a number, equals a value, valid JSON, a file was written. Programmatic checks are
cheap, exact and never drift.

When the answer is open-ended (a summary, an explanation), use an **LLM as judge** with a rubric:
"Score 1 to 5 for factual accuracy against this reference...". Calibrate the judge on a few
examples you have graded yourself, and never let a model judge its own outputs without that check.

## Metrics

| Metric | Why it matters |
|---|---|
| success rate (over repeats) | agents vary run to run; one success proves little |
| steps and tool calls per run | efficiency; rising counts often mean confusion |
| tokens and estimated cost | the bill, and the latency |
| failure categories | what to fix next |

`classify_failure` sorts failed runs into: ran out of steps, blocked by a guardrail, bad tool
arguments, called a non-existent tool, skipped a needed tool, or wrong final answer. The demo's
"sloppy agent" shows why the categories matter: it gets two arithmetic cases right by luck, and two
of its three failures are "skipped a needed tool", which points straight at the fix (the tool
description or the system prompt) rather than at the model.

## Evaluating against human judgement

For the CO-PO mapper, the ground truth is a mapping made by faculty. [`copo/compare.py`](../../capstones/copo_mapper/copo/compare.py)
reports:

- **exact agreement**: same strength (blank counts as 0);
- **within one level**: differs by at most 1;
- **presence agreement**: both mapped or both blank;
- **quadratic weighted kappa**: agreement corrected for chance, where a 3-vs-0 disagreement costs
  nine times as much as a 3-vs-2. Above 0.8 is usually read as strong agreement.

Two faculty members mapping the same course independently rarely agree exactly on every cell, so
measure **their** agreement too. That is the realistic ceiling for any automated mapper.

## Practical rules

- Start with 10 to 20 cases from real use, including the ones that failed before.
- Run each case several times (`repeats=3` or more) with a real model.
- Track results over time; rerun the suite after every prompt or model change.
- Keep the suite fast and free in CI with `MockLLM`, and run the real-model suite before releases.

## Run it

```bash
python chapters/10_evaluation/demo.py
AFS_PROVIDER=ollama AFS_MODEL=qwen3:8b python chapters/10_evaluation/demo.py
```

## Exercises

1. Add five eval cases from your own teaching (marks, grades, attendance) and run them on a local model.
2. Write an LLM-judge check for "explain BFS in two sentences" and compare its scores with yours.
3. Compare `mode="native"` and `mode="react"` on the suite with the same model.
4. Ask a colleague to map one course independently, and compute your kappa with each other.
