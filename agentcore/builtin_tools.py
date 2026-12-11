"""Ready-made tools used in chapter 4 and the capstones.

Each tool is safe by design: the calculator never calls ``eval``, the code runner
runs in a separate process with a time limit, and the file tools cannot leave
their workspace folder.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from .tools import Tool, tool

# --------------------------------------------------------------------------- #
# Calculator: a tiny expression evaluator over Python's AST
# --------------------------------------------------------------------------- #

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {
    name: getattr(math, name)
    for name in ("sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan", "floor", "ceil", "factorial")
}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    return ev(ast.parse(expression.replace("^", "**"), mode="eval"))


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly. Supports + - * / // % ** and sqrt, log, sin, cos, pi, e.

    expression: for example "(17 * 23) + sqrt(144)"
    """
    value = safe_eval(expression)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return str(value)


@tool
def current_datetime() -> str:
    """Return the current local date and time in ISO format."""
    return datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Web search (Wikipedia's free API: no key, no scraping)
# --------------------------------------------------------------------------- #


@tool
def wikipedia_search(query: str, limit: int = 3) -> str:
    """Search Wikipedia and return the top article titles with short extracts.

    query: what to look up
    limit: number of results, 1 to 5
    """
    limit = max(1, min(int(limit), 5))
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 3,
            "format": "json",
        }
    )
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "agentic-ai-from-scratch/1.0 (learning project)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode())
    pages = sorted((data.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    if not pages:
        return "No results."
    return "\n\n".join(f"{p['title']}: {p.get('extract', '').strip()}" for p in pages)


# --------------------------------------------------------------------------- #
# Code runner: separate process, isolated mode, time limit, temp working dir
# --------------------------------------------------------------------------- #


def run_python_code(code: str, timeout: float = 10.0) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: code timed out after {timeout} seconds"
    out = proc.stdout[-4000:]
    if proc.returncode != 0:
        return f"{out}\nERROR (exit {proc.returncode}):\n{proc.stderr[-2000:]}".strip()
    return out.strip() or "(no output; use print() to show results)"


@tool
def python(code: str) -> str:
    """Run a Python program in a separate sandboxed process and return what it prints.

    code: a complete Python program; print the values you need
    """
    return run_python_code(code)


# --------------------------------------------------------------------------- #
# File tools confined to one folder
# --------------------------------------------------------------------------- #


def file_tools(workspace: str | Path) -> list[Tool]:
    """Make read/write/list tools that can only touch files inside ``workspace``."""
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def inside(rel: str) -> Path:
        p = (root / rel).resolve()
        if p != root and root not in p.parents:
            raise PermissionError(f"{rel!r} is outside the workspace")
        return p

    @tool
    def list_files() -> str:
        """List the files in the workspace."""
        files = [str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_file()]
        return "\n".join(files) or "(empty)"

    @tool
    def read_file(path: str) -> str:
        """Read a text file from the workspace.

        path: path relative to the workspace
        """
        return inside(path).read_text(encoding="utf-8")[:20000]

    @tool
    def write_file(path: str, content: str) -> str:
        """Write a text file in the workspace, replacing it if it exists.

        path: path relative to the workspace
        content: the full file content
        """
        p = inside(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    write_file.tags.add("writes")
    return [list_files, read_file, write_file]
