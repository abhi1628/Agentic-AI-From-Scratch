"""Planning and self-correction patterns.

- ``plan_and_execute``: write a numbered plan first, run each step with a tool agent,
  then combine the step results. Good for long tasks where a pure ReAct loop drifts.
- ``reflect``: draft, critique against explicit criteria, revise; stop when the critic
  approves. The same pattern drives the CO-PO mapper's reviewer loop.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent
from .llm import LLM
from .parsing import ask_json

PLAN_PROMPT = """Break this task into at most {max_steps} short, concrete steps that can each be done
with the available tools ({tools}). Return JSON: {{"steps": ["step 1", "step 2", ...]}}

Task: {task}"""

SYNTH_PROMPT = """Task: {task}

Results of each step:
{results}

Write the final answer to the task using these results."""


@dataclass
class PlanResult:
    plan: list[str]
    step_results: list[str]
    answer: str


def make_plan(llm: LLM, task: str, tool_names: list[str], max_steps: int = 5) -> list[str]:
    data = ask_json(
        llm,
        PLAN_PROMPT.format(task=task, tools=", ".join(tool_names) or "none", max_steps=max_steps),
        schema={"type": "object", "properties": {"steps": {"type": "array"}}, "required": ["steps"]},
    )
    return [str(s) for s in data["steps"]][:max_steps]


def plan_and_execute(llm: LLM, task: str, tools: list | None = None, max_steps: int = 5) -> PlanResult:
    worker = Agent(llm, tools or [], max_steps=4)
    plan = make_plan(llm, task, [t.name for t in worker.tools], max_steps)
    results: list[str] = []
    for i, step in enumerate(plan, 1):
        done = "\n".join(f"{j}. {p} -> {r}" for j, (p, r) in enumerate(zip(plan, results, strict=False), 1))
        prompt = f"Overall task: {task}\nDone so far:\n{done or '(nothing yet)'}\n\nNow do step {i}: {step}"
        results.append(worker.run(prompt).answer)
    lines = "\n".join(f"{i}. {p}\n   {r}" for i, (p, r) in enumerate(zip(plan, results, strict=True), 1))
    answer = llm.complete(SYNTH_PROMPT.format(task=task, results=lines))
    return PlanResult(plan, results, answer)


CRITIQUE_PROMPT = """You are a strict reviewer. Check the draft against every criterion.

Task: {task}
Criteria:
{criteria}

Draft:
{draft}

Return JSON: {{"approved": true or false, "issues": ["specific problem and how to fix it", ...]}}"""

REVISE_PROMPT = """Task: {task}

Your previous draft:
{draft}

A reviewer found these issues:
{issues}

Write an improved draft that fixes every issue. Return only the new draft."""


@dataclass
class ReflectionResult:
    final: str
    rounds: list[dict[str, Any]] = field(default_factory=list)
    approved: bool = False


def reflect(
    llm: LLM,
    task: str,
    criteria: list[str],
    max_rounds: int = 3,
    critic: LLM | None = None,
    checker: Callable[[str], list[str]] | None = None,
) -> ReflectionResult:
    """Draft, critique, revise.

    checker: optional deterministic check returning a list of issues. Rules found by
    code are more reliable than an LLM critic, so they are merged in first.
    """
    critic = critic or llm
    draft = llm.complete(task)
    result = ReflectionResult(draft)
    for _ in range(max_rounds):
        issues = list(checker(draft)) if checker else []
        review = ask_json(
            critic,
            CRITIQUE_PROMPT.format(task=task, criteria="\n".join(f"- {c}" for c in criteria), draft=draft),
        )
        issues += [str(i) for i in review.get("issues", [])]
        approved = bool(review.get("approved")) and not issues
        result.rounds.append({"draft": draft, "issues": issues, "approved": approved})
        if approved:
            result.approved = True
            break
        draft = llm.complete(REVISE_PROMPT.format(task=task, draft=draft, issues="\n".join(f"- {i}" for i in issues)))
    result.final = draft
    return result
