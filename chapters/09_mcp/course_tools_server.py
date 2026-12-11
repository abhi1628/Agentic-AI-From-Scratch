"""An MCP server, written from scratch, that offers outcome-based-education tools.

Any MCP client can use it: Claude Desktop, Claude Code, VS Code, or agentcore's MCPClient.

    python chapters/09_mcp/course_tools_server.py     # speaks JSON-RPC on stdin/stdout

Tools:
    bloom_level(outcome)            Bloom's level and action verbs of a course outcome
    check_outcome(outcome)          wording problems an NBA reviewer would raise
    po_statement(po, framework)     the official statement of a Programme Outcome
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "capstones" / "copo_mapper")]

from copo.bloom import check_co, classify  # noqa: E402
from copo.frameworks import FRAMEWORKS  # noqa: E402

from agentcore.mcp import MCPServer  # noqa: E402
from agentcore.tools import tool  # noqa: E402


@tool
def bloom_level(outcome: str) -> str:
    """Classify a course outcome by revised Bloom's taxonomy and list its action verbs.

    outcome: the course outcome statement
    """
    r = classify(outcome)
    return f"{r.tag}; main verb: {r.verb or 'none'}; action verbs: {', '.join(r.verbs) or 'none'}"


@tool
def check_outcome(outcome: str) -> str:
    """List wording problems in a course outcome (non-measurable verbs, too many verbs, too short or long).

    outcome: the course outcome statement
    """
    problems = check_co(outcome)
    return "\n".join(f"- {p}" for p in problems) if problems else "No problems found."


@tool
def po_statement(po: str, framework: str = "nba2024") -> str:
    """Return the official NBA statement of a Programme Outcome such as PO3.

    po: the outcome id, PO1 to PO11 (nba2024) or PO1 to PO12 (nba2015)
    framework: nba2024 (11 POs, SAR 2024 onwards) or nba2015 (12 POs)
    """
    fw = FRAMEWORKS[framework]
    o = fw.get(po.strip().upper())
    return f"{o.id} {o.title}: {o.statement}" + (f" ({o.wk})" if o.wk else "")


server = MCPServer("course-tools", "1.0.0", [bloom_level, check_outcome, po_statement])

if __name__ == "__main__":
    server.serve()
