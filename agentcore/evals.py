"""Measuring agents: did it succeed, how much did it cost, and how did it fail?

An eval case is a task plus a check. ``run_evals`` runs every case, records
pass/fail, steps, tool calls, tokens and time, and sorts failures into buckets
so you can see *why* an agent fails, not only how often.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .agent import Agent, AgentResult


@dataclass
class EvalCase:
    name: str
    task: str
    check: Callable[[AgentResult], bool]
    expected_tools: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalRecord:
    case: str
    passed: bool
    steps: int
    tool_calls: int
    tokens: int
    seconds: float
    failure: str = ""
    answer: str = ""


def contains(*needles: str) -> Callable[[AgentResult], bool]:
    """Check helper: the answer contains every needle (case-insensitive)."""
    return lambda r: all(n.lower() in r.answer.lower() for n in needles)


def classify_failure(case: EvalCase, result: AgentResult) -> str:
    if result.stopped_by == "max_steps":
        return "ran out of steps"
    if result.stopped_by == "guard":
        return "blocked by guardrail"
    if any(o.startswith("ERROR: bad arguments") for s in result.steps for o in s.observations):
        return "bad tool arguments"
    if any("no tool named" in o for s in result.steps for o in s.observations):
        return "called a tool that does not exist"
    missing = [t for t in case.expected_tools if t not in result.tool_names]
    if missing:
        return "skipped a needed tool: " + ", ".join(missing)
    return "wrong final answer"


def run_evals(make_agent: Callable[[], Agent], cases: list[EvalCase], repeats: int = 1) -> list[EvalRecord]:
    records = []
    for case in cases:
        for _ in range(repeats):
            agent = make_agent()
            t0 = time.perf_counter()
            result = agent.run(case.task)
            dt = time.perf_counter() - t0
            try:
                ok = bool(case.check(result))
            except Exception:  # noqa: BLE001
                ok = False
            records.append(
                EvalRecord(
                    case.name,
                    ok,
                    len(result.steps),
                    len(result.tool_names),
                    result.usage.input_tokens + result.usage.output_tokens,
                    dt,
                    "" if ok else classify_failure(case, result),
                    result.answer,
                )
            )
    return records


def summarize(records: list[EvalRecord], price_per_million: float = 0.0) -> dict[str, Any]:
    n = len(records) or 1
    tokens = sum(r.tokens for r in records)
    return {
        "runs": len(records),
        "success_rate": sum(r.passed for r in records) / n,
        "avg_steps": sum(r.steps for r in records) / n,
        "avg_tool_calls": sum(r.tool_calls for r in records) / n,
        "total_tokens": tokens,
        "est_cost_usd": tokens / 1e6 * price_per_million,
        "failures": dict(Counter(r.failure for r in records if not r.passed)),
    }


def report(records: list[EvalRecord]) -> str:
    lines = [f"{'case':<24}{'pass':<6}{'steps':<7}{'tools':<7}{'tokens':<8}failure"]
    for r in records:
        lines.append(f"{r.case:<24}{'yes' if r.passed else 'NO':<6}{r.steps:<7}{r.tool_calls:<7}{r.tokens:<8}{r.failure}")
    s = summarize(records)
    lines.append(f"\nsuccess rate {s['success_rate']:.0%} over {s['runs']} runs, {s['total_tokens']} tokens")
    return "\n".join(lines)
