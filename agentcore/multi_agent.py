"""Multi-agent patterns.

- Manager and workers: a manager agent delegates sub-tasks to specialist agents.
  The trick is simple: each worker is wrapped as a tool the manager can call.
- Debate: several agents answer, read each other's answers, and revise; a judge
  picks the final answer.
- Pipeline: fixed hand-offs from one role to the next (used by the CO-PO mapper).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent
from .llm import LLM
from .tools import Tool


def agent_as_tool(agent: Agent, name: str, description: str) -> Tool:
    """Wrap an agent so another agent can call it like any tool."""

    def delegate(task: str) -> str:
        return agent.run(task).answer

    params = {
        "type": "object",
        "properties": {"task": {"type": "string", "description": "a complete, self-contained instruction"}},
        "required": ["task"],
    }
    return Tool(name, description, params, delegate, {"agent"})


def manager_with_workers(llm: LLM, workers: dict[str, tuple[Agent, str]], max_steps: int = 8) -> Agent:
    """Build a manager that can delegate to named workers: {name: (agent, description)}."""
    tools = [agent_as_tool(agent, name, desc) for name, (agent, desc) in workers.items()]
    system = (
        "You are a manager. Split the user's task into parts and delegate each part to the "
        "best worker tool with a complete instruction. Check their answers, then reply to the "
        "user with the combined result."
    )
    return Agent(llm, tools, system=system, max_steps=max_steps)


@dataclass
class DebateResult:
    question: str
    rounds: list[dict[str, str]] = field(default_factory=list)
    verdict: str = ""


def debate(
    question: str,
    debaters: dict[str, LLM],
    judge: LLM,
    rounds: int = 2,
) -> DebateResult:
    result = DebateResult(question)
    answers = {name: llm.complete(f"Answer concisely with reasoning:\n{question}") for name, llm in debaters.items()}
    result.rounds.append(dict(answers))
    for _ in range(rounds - 1):
        new = {}
        for name, llm in debaters.items():
            others = "\n\n".join(f"{n}: {a}" for n, a in answers.items() if n != name)
            new[name] = llm.complete(
                f"Question: {question}\n\nYour answer:\n{answers[name]}\n\nOther answers:\n{others}\n\n"
                "Point out any mistakes, then give your revised answer."
            )
        answers = new
        result.rounds.append(dict(answers))
    final = "\n\n".join(f"{n}: {a}" for n, a in answers.items())
    result.verdict = judge.complete(
        f"Question: {question}\n\nFinal answers from the debaters:\n{final}\n\n"
        "Decide which answer is correct and state the final answer with a one-line reason."
    )
    return result


@dataclass
class Stage:
    name: str
    run: Callable[[dict[str, Any]], dict[str, Any]]


def run_pipeline(stages: list[Stage], state: dict[str, Any], log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Pass a shared state dict through each stage in order."""
    for stage in stages:
        if log:
            log(f"-> {stage.name}")
        state = stage.run(state)
    return state
