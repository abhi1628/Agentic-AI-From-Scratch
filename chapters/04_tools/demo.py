"""Chapter 4 demo: calculator, sandboxed Python, workspace files and (optionally) Wikipedia search.

    python chapters/04_tools/demo.py            # offline
    AFS_WEB=1 python chapters/04_tools/demo.py  # also query Wikipedia
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import demo_llm, heading  # noqa: E402

from agentcore import Agent, Message, ToolCall  # noqa: E402
from agentcore.builtin_tools import calculator, current_datetime, file_tools, python, wikipedia_search  # noqa: E402

heading("1. Tools are plain functions")
print(calculator(expression="sqrt(2) * 10"))
print(python(code="import statistics\nprint(statistics.mean([62, 75, 81, 90]))"))
print(python.run({"code": "import time\nwhile True: time.sleep(1)"})[:60], "... (the sandbox enforced its time limit)")

heading("2. An agent that analyses marks with the code tool")
workspace = Path(tempfile.mkdtemp())
(workspace / "marks.csv").write_text("roll,marks\n1,62\n2,48\n3,75\n4,91\n5,55\n6,38\n")
list_files, read_file, write_file = file_tools(workspace)
code = (
    "rows = '''roll,marks\\n1,62\\n2,48\\n3,75\\n4,91\\n5,55\\n6,38'''.splitlines()[1:]\n"
    "m = [int(r.split(',')[1]) for r in rows]\n"
    "print(f'mean={sum(m)/len(m):.1f} pass={sum(x >= 40 for x in m)}/{len(m)}')"
)
llm = demo_llm([
    Message.assistant("", [ToolCall("list_files", {}, id="1")]),
    Message.assistant("", [ToolCall("read_file", {"path": "marks.csv"}, id="2")]),
    Message.assistant("", [ToolCall("python", {"code": code}, id="3")]),
    Message.assistant("", [ToolCall("write_file", {"path": "summary.txt", "content": "mean 61.5, 5 of 6 passed"}, id="4")]),
    "The class mean is 61.5 and 5 of 6 students passed (pass mark 40). I saved this to summary.txt.",
])
agent = Agent(llm, [calculator, python, current_datetime, list_files, read_file, write_file], max_steps=8)
result = agent.run("Read marks.csv, compute the mean and the number of students with at least 40, and save a one-line summary.")
print(result.trace())
print("\nANSWER:", result.answer)
print("summary.txt:", (workspace / "summary.txt").read_text() if (workspace / "summary.txt").exists() else "(not written)")
print("escape attempt:", read_file.run({"path": "../../etc/passwd"}))

if os.environ.get("AFS_WEB"):
    heading("3. Wikipedia search")
    print(wikipedia_search(query="National Board of Accreditation India", limit=2)[:600])
