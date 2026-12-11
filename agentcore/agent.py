"""The agent loop.

An agent is a loop around a model:

    while not done:
        reply = model(conversation, tools)
        if reply asks for tools:  run them, append the results, continue
        else:                     reply is the final answer, stop

Two styles are supported:

- ``mode="native"`` uses the provider's built-in function calling (Ollama, OpenAI,
  Anthropic all support it).
- ``mode="react"`` uses the original ReAct text format (Thought / Action /
  Action Input / Observation), which works with any model, even one that has no
  tool-calling support. Chapter 3 builds this by hand.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .llm import LLM, Message, ToolCall, Usage
from .parsing import ParseError, extract_json
from .tools import Tool, Toolbox

DEFAULT_SYSTEM = (
    "You are a careful assistant that solves tasks step by step. Use the tools when they help. "
    "Never invent tool results. When you have the answer, reply with it directly."
)

REACT_SYSTEM = """You are a careful assistant that solves tasks step by step.

You can use these tools:
{tools}

Use exactly this format:

Thought: what you are thinking about doing next
Action: the tool name, one of [{names}]
Action Input: the tool arguments as a JSON object
Observation: (the tool result is written here for you; never write it yourself)

Repeat Thought/Action/Action Input/Observation as needed. When you know the answer:

Thought: I know the final answer
Final Answer: the answer for the user
"""


@dataclass
class Step:
    """One iteration of the loop, kept for tracing, evaluation and debugging."""

    thought: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    final: str | None = None


@dataclass
class AgentResult:
    answer: str
    steps: list[Step]
    messages: list[Message]
    usage: Usage
    stopped_by: str  # "answer", "max_steps" or "guard"

    @property
    def tool_names(self) -> list[str]:
        return [c.name for s in self.steps for c in s.tool_calls]

    def trace(self) -> str:
        """A readable log of what the agent did."""
        out = []
        for i, s in enumerate(self.steps, 1):
            if s.thought:
                out.append(f"[{i}] thought: {s.thought}")
            for c, obs in zip(s.tool_calls, s.observations, strict=False):
                out.append(f"[{i}] call {c.name}({json.dumps(c.arguments)}) -> {obs[:200]}")
            if s.final is not None:
                out.append(f"[{i}] answer: {s.final}")
        return "\n".join(out)


class Agent:
    """A tool-using agent.

    llm:        any ``agentcore.llm.LLM``
    tools:      list of ``Tool`` (from ``@tool``) or a ``Toolbox``
    system:     the system prompt
    mode:       "native" or "react"
    max_steps:  hard stop, so a confused model cannot loop forever
    memory:     optional memory object with ``context(query) -> str`` and ``add(role, text)``
    guard:      optional ``guard(tool_call) -> str`` returning a reason to block, or ""
    on_step:    optional callback for live printing
    """

    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | Toolbox | None = None,
        system: str = DEFAULT_SYSTEM,
        mode: str = "native",
        max_steps: int = 8,
        memory: Any = None,
        guard: Callable[[ToolCall], str] | None = None,
        on_step: Callable[[Step], None] | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools if isinstance(tools, Toolbox) else Toolbox(tools or [])
        self.system = system
        self.mode = mode
        self.max_steps = max_steps
        self.memory = memory
        self.guard = guard
        self.on_step = on_step

    # ------------------------------------------------------------------ public

    def run(self, task: str) -> AgentResult:
        messages = self._start(task)
        usage_before = Usage(self.llm.usage.input_tokens, self.llm.usage.output_tokens)
        steps: list[Step] = []
        stopped_by = "max_steps"
        answer = ""
        for _ in range(self.max_steps):
            step = self._native_step(messages) if self.mode == "native" else self._react_step(messages)
            steps.append(step)
            if self.on_step:
                self.on_step(step)
            if step.final is not None:
                answer, stopped_by = step.final, "answer"
                break
            if any(o.startswith("BLOCKED") for o in step.observations) and self.guard_stops:
                answer, stopped_by = step.observations[-1], "guard"
                break
        else:
            answer = "I could not finish within the step limit. " + (steps[-1].thought if steps else "")
        if self.memory is not None:
            self.memory.add("user", task)
            self.memory.add("assistant", answer)
        usage = Usage(
            self.llm.usage.input_tokens - usage_before.input_tokens,
            self.llm.usage.output_tokens - usage_before.output_tokens,
        )
        return AgentResult(answer, steps, messages, usage, stopped_by)

    guard_stops = False  # set True to end the run at the first blocked call

    # ------------------------------------------------------------------ internals

    def _start(self, task: str) -> list[Message]:
        if self.mode == "react":
            system = REACT_SYSTEM.format(
                tools=self.tools.describe(), names=", ".join(t.name for t in self.tools)
            )
            if self.system and self.system != DEFAULT_SYSTEM:
                system = self.system + "\n\n" + system
        else:
            system = self.system
        messages = [Message.system(system)]
        if self.memory is not None:
            ctx = self.memory.context(task)
            if ctx:
                messages.append(Message.system("Relevant memory:\n" + ctx))
        messages.append(Message.user(task))
        return messages

    def _execute(self, call: ToolCall) -> str:
        if self.guard is not None:
            reason = self.guard(call)
            if reason:
                return f"BLOCKED: {reason}"
        return self.tools.run(call.name, call.arguments)

    def _native_step(self, messages: list[Message]) -> Step:
        reply = self.llm.chat(messages, tools=self.tools.specs if len(self.tools) else None).message
        messages.append(reply)
        if not reply.tool_calls:
            return Step(final=reply.content)
        step = Step(thought=reply.content, tool_calls=reply.tool_calls)
        for i, call in enumerate(reply.tool_calls):
            if not call.id:
                call.id = f"call_{len(messages)}_{i}"
            result = self._execute(call)
            step.observations.append(result)
            messages.append(Message.tool(result, call))
        return step

    def _react_step(self, messages: list[Message]) -> Step:
        text = self.llm.chat(messages).text
        thought, action, final = parse_react(text)
        if final is not None:
            messages.append(Message.assistant(text))
            return Step(thought=thought, final=final)
        if action is None:
            # The model broke the format. Tell it, and let it try again.
            messages.append(Message.assistant(text))
            messages.append(Message.user("Please follow the format: an Action with Action Input, or a Final Answer."))
            return Step(thought=thought or text.strip())
        # keep only the model's own text up to the action, never a made-up observation
        cut = text.split("Observation:")[0].rstrip()
        messages.append(Message.assistant(cut))
        result = self._execute(action)
        messages.append(Message.user(f"Observation: {result}"))
        return Step(thought=thought, tool_calls=[action], observations=[result])


_THOUGHT = re.compile(r"Thought:\s*(.*?)(?=\n\s*(?:Action|Final Answer)\s*:|\Z)", re.S)
_ACTION = re.compile(r"Action:\s*([\w.-]+)")
_INPUT = re.compile(r"Action Input:\s*(.*?)(?=\n\s*Observation:|\Z)", re.S)
_FINAL = re.compile(r"Final Answer:\s*(.*)", re.S)


def parse_react(text: str) -> tuple[str, ToolCall | None, str | None]:
    """Split a ReAct-format reply into (thought, tool call or None, final answer or None)."""
    thought_m = _THOUGHT.search(text)
    thought = thought_m.group(1).strip() if thought_m else ""
    action_m = _ACTION.search(text)
    final_m = _FINAL.search(text)
    # If both appear, whichever comes first wins (models sometimes ramble past the action)
    if final_m and (not action_m or final_m.start() < action_m.start()):
        return thought, None, final_m.group(1).strip()
    if not action_m:
        return thought, None, None
    raw = _INPUT.search(text)
    raw_args = raw.group(1).strip() if raw else "{}"
    try:
        args = extract_json(raw_args) if raw_args else {}
        if not isinstance(args, dict):
            args = {"input": args}
    except ParseError:
        args = {"input": raw_args}
    return thought, ToolCall(action_m.group(1), args, id="react"), None
