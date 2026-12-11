"""A complete ReAct agent in about 100 lines, depending only on agentcore.llm for the model call.

ReAct (Yao et al., 2022, "ReAct: Synergizing Reasoning and Acting in Language Models")
interleaves reasoning and actions in plain text:

    Thought: I need the percentage first.
    Action: calculator
    Action Input: {"expression": "42 / 60 * 100"}
    Observation: 70.0          <- written by our code, never by the model
    Thought: I know the final answer
    Final Answer: 70%

Run:  python react_in_100_lines.py "What is 15% of 2,400 plus 17 squared?"
"""

from __future__ import annotations

import ast
import json
import operator
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agentcore.llm import LLM, Message  # noqa: E402

# ---------------------------------------------------------------- tools: plain functions in a dict

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression: str) -> str:
    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.BinOp):
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("only arithmetic is allowed")
    return str(ev(ast.parse(expression.replace(",", ""), mode="eval").body))


def word_count(text: str) -> str:
    return str(len(text.split()))


TOOLS = {
    "calculator": (calculator, 'Evaluate arithmetic. Input: {"expression": "2 * (3 + 4)"}'),
    "word_count": (word_count, 'Count words in a text. Input: {"text": "..."}'),
}

SYSTEM = """Answer the question. You can use these tools:
{tools}

Use this format:
Thought: what to do next
Action: one of [{names}]
Action Input: a JSON object
Observation: the result (provided to you)
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I know the final answer
Final Answer: the answer"""

# ---------------------------------------------------------------- the loop


def react(llm: LLM, question: str, max_steps: int = 6, verbose: bool = True) -> str:
    tools = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    messages = [Message.system(SYSTEM.format(tools=tools, names=", ".join(TOOLS))), Message.user(question)]
    for step in range(1, max_steps + 1):
        text = llm.chat(messages).text
        text = text.split("Observation:")[0].strip()  # 1. never trust an observation the model invents
        if verbose:
            print(f"--- step {step}\n{text}")
        if "Final Answer:" in text:  # 2. done?
            return text.split("Final Answer:", 1)[1].strip()
        action = re.search(r"Action:\s*(\w+)", text)
        if not action:  # 3. format broken: say so and let it retry
            messages += [Message.assistant(text), Message.user("Use the format: Action + Action Input, or Final Answer.")]
            continue
        raw = re.search(r"Action Input:\s*(\{.*\})", text, re.S)
        name = action.group(1)
        try:  # 4. run the tool; errors become observations
            fn = TOOLS[name][0]
            args = json.loads(raw.group(1)) if raw else {}
            observation = fn(**args)
        except Exception as exc:  # noqa: BLE001
            observation = f"ERROR: {type(exc).__name__}: {exc}"
        if verbose:
            print(f"Observation: {observation}")
        messages += [Message.assistant(text), Message.user(f"Observation: {observation}")]  # 5. feed back
    return "Stopped: step limit reached."


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _common import demo_llm

    q = sys.argv[1] if len(sys.argv) > 1 else "What is 15% of 2,400 plus 17 squared?"
    llm = demo_llm([
        'Thought: First compute 15% of 2400.\nAction: calculator\nAction Input: {"expression": "0.15 * 2400"}',
        'Thought: Now add 17 squared.\nAction: calculator\nAction Input: {"expression": "360 + 17 ** 2"}\nObservation: 999',
        "Thought: I know the final answer\nFinal Answer: 649",
    ])
    print("\nANSWER:", react(llm, q))
