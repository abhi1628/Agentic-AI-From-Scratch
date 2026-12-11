"""Chapter 10 demo: an eval suite for a tool agent, and agreement metrics for the CO-PO mapper.

With the mock model, two scripted 'agents' are compared: one careful, one sloppy.
With a real model (AFS_PROVIDER=ollama), the same suite measures that model.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import heading, using_mock  # noqa: E402

from agentcore import Agent, Message, MockLLM, ToolCall, get_llm  # noqa: E402
from agentcore.builtin_tools import calculator  # noqa: E402
from agentcore.evals import EvalCase, contains, report, run_evals, summarize  # noqa: E402

CASES = [
    EvalCase("percentage", "48 of 64 students passed. What percent passed?", contains("75"), ["calculator"]),
    EvalCase("average", "Average of 62, 75 and 91?", contains("76"), ["calculator"]),
    EvalCase("compound", "What is 17 squared minus 3 cubed?", contains("262"), ["calculator"]),
    EvalCase("no_tool", "What does CO stand for in outcome-based education?", contains("course outcome")),
    EvalCase("division", "Split 1000 marks equally among 8 questions. Marks per question?", contains("125"), ["calculator"]),
]
EXPR = {"percentage": "48/64*100", "average": "(62+75+91)/3", "compound": "17**2 - 3**3", "division": "1000/8"}


def careful_llm(case):
    if case.name == "no_tool":
        return MockLLM(["CO stands for Course Outcome."])
    return MockLLM([Message.assistant("", [ToolCall("calculator", {"expression": EXPR[case.name]})]), lambda m: f"The answer is {m[-1].content}."])


def sloppy_llm(case):
    guesses = {"percentage": "About 70%.", "average": "76", "compound": "Roughly 250.", "no_tool": "Course Objective.", "division": "125"}
    return MockLLM([guesses[case.name]])  # answers from memory, never uses the tool


def suite(make_llm):
    records = []
    for case in CASES:
        records += run_evals(lambda c=case: Agent(make_llm(c), [calculator]), [case])
    return records


if using_mock():
    for name, maker in (("careful agent", careful_llm), ("sloppy agent", sloppy_llm)):
        heading(name)
        recs = suite(maker)
        print(report(recs))
        print("failures by cause:", summarize(recs)["failures"] or "none")
else:
    heading("real model")
    llm = get_llm()
    recs = run_evals(lambda: Agent(llm, [calculator]), CASES, repeats=3)
    print(report(recs))
    print(summarize(recs, price_per_million=0.0))

heading("Agreement with a faculty CO-PO mapping")
from copo.compare import compare, read_matrix_csv  # noqa: E402
from copo.pipeline import run  # noqa: E402

samples = Path(__file__).resolve().parents[2] / "capstones" / "copo_mapper" / "data" / "samples"
result = run(str(samples / "CS402_software_engineering_syllabus.txt"), verbose=False)
agreement = compare(result.matrix, read_matrix_csv(samples / "CS402_faculty_mapping.csv"))
print(agreement.summary())
print("per-PO exact agreement:", {k: f"{v:.0%}" for k, v in agreement.per_outcome.items() if not re.match(r"PSO", k)})
