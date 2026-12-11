"""Chapter 3 demo: the same task with the hand-written ReAct loop and with agentcore.Agent (native tools)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import demo_llm, heading  # noqa: E402
from react_in_100_lines import react  # noqa: E402

from agentcore import Agent, Message, ToolCall  # noqa: E402
from agentcore.builtin_tools import calculator  # noqa: E402

QUESTION = "A class has 64 students and 75% passed. How many failed?"

heading("1. ReAct by hand (text format)")
llm = demo_llm([
    'Thought: Passed = 75% of 64.\nAction: calculator\nAction Input: {"expression": "0.75 * 64"}',
    'Thought: Failed = 64 - 48.\nAction: calculator\nAction Input: {"expression": "64 - 48"}',
    "Thought: I know the final answer\nFinal Answer: 16 students failed.",
])
print("ANSWER:", react(llm, QUESTION))

heading("2. agentcore.Agent with native tool calling")
llm = demo_llm([
    Message.assistant("", [ToolCall("calculator", {"expression": "64 - 0.75 * 64"}, id="c1")]),
    lambda msgs: f"{msgs[-1].content} students failed.",
])
agent = Agent(llm, [calculator], on_step=lambda s: print("step:", s.tool_calls or s.final))
result = agent.run(QUESTION)
print("ANSWER:", result.answer)
print("\ntrace:\n" + result.trace())
print(f"\nstopped by: {result.stopped_by}, steps: {len(result.steps)}, tokens: {result.usage.input_tokens + result.usage.output_tokens}")
