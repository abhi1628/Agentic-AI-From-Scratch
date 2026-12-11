"""Chapter 7 demo: plan-and-execute, and draft-critique-revise reflection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import demo_llm, heading  # noqa: E402
from copo.bloom import check_co  # noqa: E402

from agentcore.builtin_tools import calculator  # noqa: E402
from agentcore.planning import plan_and_execute, reflect  # noqa: E402

heading("1. Plan and execute")
llm = demo_llm([
    '{"steps": ["Compute the total marks of the three tests", "Compute the percentage of 180", "Map the percentage to a grade"]}',
    "Total = 52 + 61 + 44 = 157.",
    "157 / 180 = 87.2%.",
    "87.2% is grade A+ on a 10-point scale.",
    "The student scored 157/180 (87.2%), which is an A+.",
])
result = plan_and_execute(llm, "A student scored 52, 61 and 44 out of 60 in three tests. What is the percentage and grade?", [calculator])
for i, (step, out) in enumerate(zip(result.plan, result.step_results, strict=True), 1):
    print(f"{i}. {step}\n   -> {out}")
print("ANSWER:", result.answer)

heading("2. Reflection: write a CO, critique it, revise it")
llm = demo_llm([
    "Understand linked lists.",
    '{"approved": false, "issues": ["name the operations and the context"]}',
    "Implement insertion, deletion and traversal on singly and doubly linked lists to manage dynamic data.",
    '{"approved": true, "issues": []}',
])
res = reflect(
    llm,
    "Write one Course Outcome for the linked lists unit of a Data Structures course.",
    criteria=["starts with one measurable Bloom's verb", "names specific content", "is assessable"],
    checker=check_co,  # deterministic rules run before the LLM critic
)
for i, r in enumerate(res.rounds, 1):
    print(f"round {i}: {r['draft']!r}\n   issues: {r['issues'] or 'none'}")
print("FINAL:", res.final, "| approved:", res.approved)
