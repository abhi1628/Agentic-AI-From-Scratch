# Chapter 7: Planning, reflection and self-correction

A plain ReAct loop decides one step at a time. That works for short tasks and drifts on long ones:
the agent forgets the goal, repeats work or stops early. Two patterns fix most of this.

```mermaid
flowchart LR
    subgraph PE["Plan and execute"]
        T[Task] --> P[Planner: numbered steps]
        P --> E1[Execute step 1] --> E2[Execute step 2] --> E3[...]
        E3 --> S[Synthesise answer]
    end
    subgraph RF["Reflection"]
        D[Draft] --> C{Critic: meets criteria?}
        C -->|no, issues| R[Revise] --> C
        C -->|yes| F[Final]
    end
```

## Plan and execute

`plan_and_execute` in [`agentcore/planning.py`](../../agentcore/planning.py):

1. **Plan.** One call returns `{"steps": [...]}` (validated with `ask_json`, chapter 2).
2. **Execute.** Each step goes to a small tool-using agent, together with the overall task and the
   results so far, so every step has the context it needs and nothing more.
3. **Synthesise.** A final call combines the step results into the answer.

Benefits: the plan is visible and checkable before anything runs, each step's context stays short,
and a cheaper model can execute steps that a stronger model planned. Cost: the plan is fixed. A
common extension is **re-planning**: after each step, ask whether the remaining plan still makes sense.

## Reflection (draft, critique, revise)

`reflect` asks for a draft, has a critic check it against **explicit criteria**, and revises using
the critic's issues until the critic approves or a round limit is reached. Two details make it work:

- **Criteria are written down.** "Is this good?" gets vague praise. "Does it start with one
  measurable Bloom's verb?" gets a checkable answer.
- **Code checks come first.** The optional `checker` runs deterministic rules (here `check_co`
  from the CO-PO mapper) before the LLM critic. A rule never hallucinates; an LLM critic can. Use
  the LLM for judgement that rules cannot express.

The CO-PO mapper's reviewer loop is this pattern: the rule-based reviewer finds over-mapping,
Bloom-level violations and generic justifications, and sends them back to the mapper to revise.

## When to use which

| Situation | Pattern |
|---|---|
| short task, few tools | plain ReAct (chapter 3) |
| long task with clear sub-steps | plan and execute |
| output quality matters and criteria are known | reflection |
| both | plan, then reflect on the final output |

Self-correction has limits. A model asked to "check your answer" without new information often
just confirms it. Reflection improves results when the critic has something the drafter did not:
criteria, a rule engine, test results, or retrieved facts.

## Run it

```bash
python chapters/07_planning/demo.py
```

## Exercises

1. Add re-planning: after each step, ask the model whether to continue, change or finish the plan.
2. Use a different (stronger) model as the critic and a small local model as the drafter.
3. Write criteria and a checker for a good tool description, and reflect on one of chapter 4's tools.
4. Count how often a local model's critic approves a draft that `check_co` rejects.
