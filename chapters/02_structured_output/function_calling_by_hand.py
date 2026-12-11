"""Function calling built by hand, for models that have no native tool support.

The whole trick is a prompt and a parser:
1. Describe the tools in the system prompt and ask for JSON {"tool": ..., "arguments": {...}}.
2. Parse the JSON out of whatever the model wrote.
3. Validate the arguments against the tool's schema, call the function, return the result.

Native function calling (OpenAI, Anthropic, Ollama) does the same thing; the provider
just formats the tool list and parses the reply for you.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agentcore import LLM, Message, extract_json, tool  # noqa: E402
from agentcore.tools import Tool, validate_args  # noqa: E402

PROMPT = """You can call exactly one of these tools:
{tools}

Reply with JSON only, in this shape:
{{"tool": "<tool name>", "arguments": {{...}}}}
If no tool fits, reply {{"tool": "none", "arguments": {{}}}}"""


@tool
def convert_marks(marks: float, out_of: float) -> float:
    """Convert raw marks to a percentage.

    marks: marks obtained
    out_of: maximum marks
    """
    return round(100 * marks / out_of, 2)


@tool
def grade(percentage: float) -> str:
    """Return the letter grade for a percentage on a 10-point scale (O, A+, A, B+, B, C, P, F).

    percentage: score from 0 to 100
    """
    for cut, letter in ((90, "O"), (80, "A+"), (70, "A"), (60, "B+"), (50, "B"), (45, "C"), (40, "P")):
        if percentage >= cut:
            return letter
    return "F"


def call_by_hand(llm: LLM, question: str, tools: list[Tool]) -> str:
    listing = "\n".join(json.dumps(t.spec) for t in tools)
    reply = llm.chat([Message.system(PROMPT.format(tools=listing)), Message.user(question)], json_mode=True).text
    print("model wrote:", reply)
    choice = extract_json(reply)
    name, args = choice.get("tool"), choice.get("arguments", {})
    if name == "none":
        return "(no tool needed)"
    chosen = {t.name: t for t in tools}.get(name)
    if chosen is None:
        return f"model asked for unknown tool {name!r}"
    problem = validate_args(args, chosen.parameters)
    if problem:
        return f"invalid arguments: {problem}"
    return chosen.run(args)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _common import demo_llm

    llm = demo_llm(['Sure! Here you go:\n```json\n{"tool": "convert_marks", "arguments": {"marks": 42, "out_of": 60}}\n```'])
    print("result:", call_by_hand(llm, "I got 42 out of 60. What percentage is that?", [convert_marks, grade]))
