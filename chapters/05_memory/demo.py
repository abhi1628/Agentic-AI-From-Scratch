"""Chapter 5 demo: buffer, summary and vector memory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import demo_llm, heading  # noqa: E402

from agentcore import Agent  # noqa: E402
from agentcore.memory import BufferMemory, SummaryMemory, VectorMemory  # noqa: E402

heading("1. Buffer memory keeps the last N turns")
buf = BufferMemory(max_turns=4)
for text in ["I teach Data Structures.", "Section A has 64 students.", "CIE1 is on 3 March.", "Section B has 58.", "The target level is 2."]:
    buf.add("user", text)
print(buf.context())
print("(the first turn has been forgotten)")

heading("2. Summary memory folds old turns into a running summary")
llm = demo_llm(responder=lambda msgs: "The user teaches Data Structures to sections A (64 students) and B (58); CIE1 is on 3 March.")
summ = SummaryMemory(llm, keep=2)
for text in ["I teach Data Structures.", "Section A has 64 students.", "CIE1 is on 3 March.", "Section B has 58.", "Target level is 2."]:
    summ.add("user", text)
print(summ.context())

heading("3. Vector memory recalls by similarity")
vm = VectorMemory(k=2)
for fact in [
    "The department's attainment target level for all COs is 2.",
    "Dr. Rao coordinates the NBA file for the CSE department.",
    "CS301 Data Structures CIE1 is scheduled for 3 March.",
    "The college canteen closes at 4 pm.",
    "Course exit surveys are collected in the last week of the semester.",
]:
    vm.remember(fact)
for q in ["When is the data structures internal exam?", "Who handles the NBA documentation?"]:
    print(f"Q: {q}\n{vm.context(q)}\n")

heading("4. An agent that uses memory")
llm = demo_llm(responder=lambda msgs: "Your target attainment level is 2." if any("target" in m.content for m in msgs if m.role == "system") else "I don't know.")
agent = Agent(llm, memory=vm)
print(agent.run("What attainment level should my COs reach?").answer)
