# Chapter 3: The agent loop

An **agent** is a model in a loop that can act. The model reads the situation, decides on an action,
your code performs it and reports back, and the model decides again, until it can answer.

```mermaid
flowchart TD
    Q[User task] --> M{Model}
    M -->|"tool call(s)"| T[Run tools]
    T -->|observations| M
    M -->|final answer| A[Answer]
    M -.->|step limit reached| S[Stop safely]
```

That diagram is the whole idea. Everything else in agent engineering (memory, planning, multiple
agents, guardrails) changes what goes into the model's context or what the tools may do.

## ReAct in about 100 lines

[`react_in_100_lines.py`](react_in_100_lines.py) is a complete agent with no framework. Read it top
to bottom; it has five numbered steps:

1. **Cut invented observations.** Models sometimes write `Observation: ...` themselves, guessing the
   tool result. Everything after the first `Observation:` is discarded.
2. **Check for a final answer.**
3. **Recover from format errors** by telling the model what was wrong instead of crashing.
4. **Run the tool**, turning exceptions into observation text.
5. **Feed the observation back** as the next message and loop.

Run it with the mock model (the second scripted reply contains a fake `Observation: 999`, which the
loop correctly throws away), then with a real model:

```bash
python chapters/03_agent_loop/react_in_100_lines.py
AFS_PROVIDER=ollama python chapters/03_agent_loop/react_in_100_lines.py "How many words are in 'agents use tools to act'? Multiply by 7."
```

## Why ReAct works

Yao et al. (2022) showed that letting the model write a **Thought** before each **Action** improves
both accuracy and debuggability: the thought makes the model commit to a plan for the next step, and
the observation grounds the following thought in real data rather than in what the model imagines.
Reasoning without acting hallucinates facts; acting without reasoning flails. Together they correct
each other.

## Native tool calling vs. the text format

[`agentcore/agent.py`](../../agentcore/agent.py) supports both:

| | `mode="react"` (text) | `mode="native"` (default) |
|---|---|---|
| Works with | any model, even base models | models trained for tool use (most current ones) |
| Tool call format | parsed from text with regex | structured `tool_calls` from the API |
| Parallel calls | one per step | several per step |
| Failure mode | format drift on long runs | rare malformed arguments |

Use native mode when the model supports it. Keep the text mode in your toolbox for small or old
models, and because building it once teaches you what native mode does for you.

## What makes a loop robust

- **A hard step limit** (`max_steps`). A confused model will otherwise loop forever and spend money.
- **Errors as observations.** A wrong argument should produce a message the model can fix, not a crash.
- **A trace.** `AgentResult.trace()` lists every thought, call and result. When an agent fails, the
  trace almost always shows the exact step where it went wrong (chapter 10 turns this into metrics).
- **Stateless steps.** The loop keeps all state in the message list, so a run can be logged, replayed
  in tests with `MockLLM`, or resumed.

## Testing agents for free

`MockLLM` replays a script of replies, so the loop logic can be tested without a model:

```python
llm = MockLLM([
    Message.assistant("", [ToolCall("calculator", {"expression": "64 - 48"})]),
    lambda msgs: f"{msgs[-1].content} students failed.",   # reply built from the tool result
])
result = Agent(llm, [calculator]).run("How many failed?")
assert result.answer == "16 students failed."
```

Every test in [`tests/`](../../tests) works this way, which is why CI costs nothing.

## Run it

```bash
python chapters/03_agent_loop/demo.py
```

## Exercises

1. Add a `unit_convert` tool to `react_in_100_lines.py` and ask a question that needs both tools.
2. Make the loop stop early if the model calls the same tool with the same input twice in a row.
3. Print the total tokens used per step with a real model. Which step is the most expensive, and why?
4. Run the same question 10 times with a local model in each mode. Which mode fails more often?
