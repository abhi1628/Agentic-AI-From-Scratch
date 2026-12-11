"""Code review agent: deterministic static checks first, then an LLM review, then a reflection pass.

    python capstones/code_reviewer/code_reviewer.py                        # reviews the bundled example
    AFS_PROVIDER=ollama python capstones/code_reviewer/code_reviewer.py path/to/file.py
"""

from __future__ import annotations

import ast
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentcore import LLM, MockLLM, ask_json, get_llm  # noqa: E402
from agentcore.parsing import ParseError  # noqa: E402


@dataclass
class Finding:
    line: int
    severity: str  # bug | risk | style
    message: str
    source: str  # static | llm


def static_checks(code: str) -> list[Finding]:
    """Rules a program can check exactly. They never hallucinate."""
    tree = ast.parse(code)
    out: list[Finding] = []
    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for a in node.names:
                imported[(a.asname or a.name).split(".")[0]] = node.lineno
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            out.append(Finding(node.lineno, "risk", "bare 'except:' also catches KeyboardInterrupt and hides bugs", "static"))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for d in node.args.defaults + node.args.kw_defaults:
                if isinstance(d, ast.List | ast.Dict | ast.Set):
                    out.append(Finding(node.lineno, "bug", f"mutable default argument in {node.name}() is shared between calls", "static"))
            if node.end_lineno and node.end_lineno - node.lineno > 60:
                out.append(Finding(node.lineno, "style", f"{node.name}() is {node.end_lineno - node.lineno} lines long; split it", "static"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            out.append(Finding(node.lineno, "risk", f"{node.func.id}() on data can run arbitrary code", "static"))
        elif isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators, strict=False):
                if isinstance(op, ast.Eq | ast.NotEq) and isinstance(right, ast.Constant) and right.value is None:
                    out.append(Finding(node.lineno, "style", "compare with None using 'is' / 'is not'", "static"))
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
        n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
    }
    for name, line in imported.items():
        if name not in used:
            out.append(Finding(line, "style", f"'{name}' is imported but never used", "static"))
    return sorted(out, key=lambda f: f.line)


REVIEW = """Review this Python code for real bugs and risks (wrong logic, edge cases, error handling, security).
Ignore style. Static analysis already found:
{static}

Code (with line numbers):
{code}

Return JSON: {{"findings": [{{"line": 12, "severity": "bug|risk", "message": "what is wrong and how to fix it"}}]}}"""

VERIFY = """For each finding, check it against the code. Keep only findings that are definitely correct.

Code:
{code}

Findings:
{findings}

Return JSON: {{"keep": [indexes of correct findings]}}"""


def review(llm: LLM, code: str) -> list[Finding]:
    static = static_checks(code)
    numbered = "\n".join(f"{i:4} {line}" for i, line in enumerate(code.splitlines(), 1))
    try:
        data = ask_json(llm, REVIEW.format(static="\n".join(f"line {f.line}: {f.message}" for f in static) or "(none)", code=numbered))
        llm_findings = [Finding(int(f.get("line", 0)), str(f.get("severity", "risk")), str(f.get("message", "")), "llm") for f in data.get("findings", [])]
        if llm_findings:  # reflection: a second pass removes findings the model cannot defend
            listed = "\n".join(f"{i}: line {f.line}: {f.message}" for i, f in enumerate(llm_findings))
            keep = ask_json(llm, VERIFY.format(code=numbered, findings=listed)).get("keep", list(range(len(llm_findings))))
            llm_findings = [f for i, f in enumerate(llm_findings) if i in keep]
    except ParseError:
        llm_findings = []
    return sorted(static + llm_findings, key=lambda f: f.line)


EXAMPLE = Path(__file__).with_name("example_grades.py")

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else EXAMPLE
    code = path.read_text(encoding="utf-8")
    if os.environ.get("AFS_PROVIDER", "mock") == "mock":
        print("(scripted mock model; set AFS_PROVIDER=ollama for a real run)\n")
        llm = MockLLM([
            '{"findings": [{"line": 9, "severity": "bug", "message": "average() divides by zero for an empty list; return None or raise ValueError"},'
            ' {"line": 13, "severity": "bug", "message": "a score of exactly 90 gets A+ instead of O; use >= for grade boundaries"},'
            ' {"line": 3, "severity": "risk", "message": "the file handle is never closed"}]}',
            '{"keep": [0, 1]}',
        ])
    else:
        llm = get_llm()
    for f in review(llm, code):
        print(f"{path.name}:{f.line:<4} [{f.severity:<5}] ({f.source}) {f.message}")
