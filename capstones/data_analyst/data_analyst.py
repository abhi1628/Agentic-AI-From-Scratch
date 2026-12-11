"""Data analysis agent: ask questions about a CSV in plain English; the agent writes and runs pandas code.

    python capstones/data_analyst/data_analyst.py                         # scripted demo on sample marks
    AFS_PROVIDER=ollama python capstones/data_analyst/data_analyst.py marks.csv "Which question has the lowest average?"
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentcore import LLM, Agent, Message, MockLLM, ToolCall, get_llm, tool  # noqa: E402
from agentcore.builtin_tools import run_python_code  # noqa: E402
from agentcore.safety import redact  # noqa: E402

SAMPLE = ROOT / "capstones" / "copo_mapper" / "data" / "samples" / "CS301_marks.csv"

SYSTEM = """You are a careful data analyst. A pandas DataFrame named df is already loaded from {name}.
Columns: {columns}
Rows: {rows}

Answer questions by calling run_pandas with code that prints the result. Never guess numbers: compute them.
Keep code short. Explain the answer in one or two sentences with the numbers."""


def make_agent(llm: LLM, csv_path: str | Path) -> Agent:
    path = Path(csv_path).resolve()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        columns = next(reader)
        rows = sum(1 for _ in reader)

    @tool
    def run_pandas(code: str) -> str:
        """Run Python code with pandas; df is the loaded CSV. Print what you need.

        code: Python code using df, for example print(df.describe())
        """
        prelude = f"import pandas as pd\npd.set_option('display.width', 120)\ndf = pd.read_csv({str(path)!r}, na_values=['AB'])\n"
        return redact(run_python_code(prelude + code, timeout=30))[:3000]

    system = SYSTEM.format(name=path.name, columns=", ".join(columns), rows=rows)
    return Agent(llm, [run_pandas], system=system, max_steps=6)


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else SAMPLE
    question = sys.argv[2] if len(sys.argv) > 2 else "Which question has the lowest average percentage of maximum marks, and how many students were absent in CIE2?"
    if os.environ.get("AFS_PROVIDER", "mock") == "mock":
        print("(scripted mock model; set AFS_PROVIDER=ollama for a real run)\n")
        code = (
            "mx = {'CIE1_Q1':10,'CIE1_Q2':10,'CIE1_Q3':5,'CIE2_Q1':10,'CIE2_Q2':10,'CIE2_Q3':5,'ASSIGN_1':10,'ASSIGN_2':10,'SEE_TOTAL':100}\n"
            "pct = {c: round(float(100*df[c].mean()/m), 1) for c, m in mx.items()}\n"
            "print(sorted(pct.items(), key=lambda x: x[1])[:3]); print('absent CIE2:', int(df['CIE2_Q1'].isna().sum()))"
        )
        llm = MockLLM([Message.assistant("", [ToolCall("run_pandas", {"code": code}, id="1")]), lambda m: "Lowest average (percent of max marks): " + m[-1].content])
    else:
        llm = get_llm()
    result = make_agent(llm, csv_path).run(question)
    print(result.trace())
    print("\nANSWER:", result.answer)
