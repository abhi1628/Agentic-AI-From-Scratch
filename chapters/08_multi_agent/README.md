# Chapter 8: Multi-agent systems

Several agents with narrow roles often beat one agent with a long prompt and many tools: each has a
short, focused context, its own tools, and can use a different model. The cost is more calls and
more places for errors to hide. Use multiple agents when roles are genuinely different.

```mermaid
flowchart TD
    subgraph MW["Manager and workers"]
        U[Task] --> MG[Manager]
        MG -->|delegate| W1[Math worker + calculator]
        MG -->|delegate| W2[Writer]
        W1 -->|result| MG
        W2 -->|result| MG
        MG --> A[Answer]
    end
    subgraph DB["Debate"]
        Q[Question] --> DA[Agent A] & DB2[Agent B]
        DA <-->|read and rebut| DB2
        DA & DB2 --> J[Judge] --> V[Verdict]
    end
    subgraph PL["Pipeline (CO-PO mapper)"]
        R[Reader] --> CW[CO writer] --> MP[Mapper] --> RV[Reviewer]
        RV -->|issues| MP
    end
```

## Manager and workers: agents as tools

The key idea is one line: **a worker agent is just a tool the manager can call.**
`agent_as_tool(agent, name, description)` wraps `agent.run(task)` in a tool with one argument,
`task`. The manager then delegates with ordinary tool calls, and everything from chapters 3 and 4
(tracing, step limits, errors as observations) works unchanged.

Rules that make delegation work:

- Worker descriptions say **what each worker is good at**, because that is how the manager chooses.
- The manager must pass a **complete, self-contained instruction**. Workers do not see the
  manager's conversation.
- The manager checks worker answers before using them.

## Debate

`debate` asks several agents the same question, shows each the others' answers, and lets them revise
for a few rounds before a judge decides. It helps on questions with a checkable right answer where a
single model is often confidently wrong. Using **different models** as debaters helps more than
using the same model twice, because their mistakes differ.

## Pipelines

Not every multi-agent system needs a manager. When the steps are known, a fixed **pipeline** of
specialists passing a shared state is simpler, cheaper and easier to test. `run_pipeline` in
[`agentcore/multi_agent.py`](../../agentcore/multi_agent.py) does this, and the CO-PO mapper is a
pipeline: reader, CO writer, mapper and reviewer, with a feedback loop from the reviewer to the
mapper.

## Choosing a structure

| Structure | Use when | Watch out for |
|---|---|---|
| single agent | one role, under about 10 tools | prompt growing with every feature |
| pipeline | steps are known in advance | rigid; add a loop where review is needed |
| manager and workers | the task decides which specialists are needed | manager passing incomplete instructions |
| debate | answers are checkable and errors are costly | cost grows with agents x rounds |

## Run it

```bash
python chapters/08_multi_agent/demo.py
```

## Exercises

1. Add a third worker, `researcher`, with the RAG tool from chapter 6.
2. Give the manager a step limit of 3 and a task that needs 4 delegations. What happens?
3. Run the debate with two different local models (for example `qwen3:8b` and `llama3.1:8b`).
4. Rewrite the manager example as a fixed pipeline. Compare calls and tokens.
