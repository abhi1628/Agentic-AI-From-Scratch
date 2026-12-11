"""Chapter 8 demo: manager and workers, and a two-agent debate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import demo_llm, heading, using_mock  # noqa: E402

from agentcore import Agent, Message, MockLLM, ToolCall  # noqa: E402
from agentcore.builtin_tools import calculator  # noqa: E402
from agentcore.multi_agent import debate, manager_with_workers  # noqa: E402

heading("1. Manager delegates to specialists")
if using_mock():
    math_worker = Agent(MockLLM([Message.assistant("", [ToolCall("calculator", {"expression": "48 / 64 * 100"})]), "75.0% passed."]), [calculator])
    writer = Agent(MockLLM(["Dear parents, 75% of the class passed the CIE. Remedial classes start Monday."]))
    boss = MockLLM([
        Message.assistant("", [ToolCall("math_worker", {"task": "48 of 64 students passed. What percentage passed?"}, id="a")]),
        Message.assistant("", [ToolCall("writer", {"task": "Write a two-sentence notice: 75% passed; remedial classes start Monday."}, id="b")]),
        lambda msgs: "Done. " + msgs[-1].content,
    ])
else:
    llm = demo_llm()
    math_worker, writer, boss = Agent(llm, [calculator]), Agent(llm, system="You write short, clear notices."), llm
manager = manager_with_workers(
    boss,
    {
        "math_worker": (math_worker, "Does exact arithmetic with a calculator."),
        "writer": (writer, "Writes short notices and emails in plain language."),
    },
)
result = manager.run("48 of 64 students passed the CIE. Work out the pass percentage and draft a notice for parents.")
print(result.trace())
print("ANSWER:", result.answer)

heading("2. Debate")
q = "Should the CO 'Explain hashing and design a hash table' be mapped to PO3 (Design) at strength 3?"
a = demo_llm(["Yes, 3: it says design.", "I still say 3, design is explicit."])
b = demo_llm(["At most 2: the main verb set mixes Explain and Design.", "2. Design is present, but half the CO is at Understand level, so it is not the focus."])
judge = demo_llm(["Strength 2. The CO pairs an Understand verb with a Create verb, so design is significant but not the whole CO; splitting it into two COs would be better."])
res = debate(q, {"A": a, "B": b}, judge, rounds=2)
for i, r in enumerate(res.rounds, 1):
    print(f"round {i}: " + " | ".join(f"{k}: {v}" for k, v in r.items()))
print("VERDICT:", res.verdict)
