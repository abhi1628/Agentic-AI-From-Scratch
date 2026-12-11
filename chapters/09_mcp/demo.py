"""Chapter 9 demo: start the MCP server as a subprocess, list its tools, call them, and give them to an agent."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import demo_llm, heading  # noqa: E402

from agentcore import Agent, Message, ToolCall  # noqa: E402
from agentcore.mcp import MCPClient  # noqa: E402

server = Path(__file__).with_name("course_tools_server.py")

with MCPClient([sys.executable, str(server)]) as client:
    heading("1. Handshake")
    print("server:", client.server_info["serverInfo"], "protocol:", client.server_info["protocolVersion"])

    heading("2. tools/list")
    for t in client.list_tools():
        print(f"- {t['name']}: {t['description']}")

    heading("3. tools/call")
    print(client.call("bloom_level", {"outcome": "Analyze the performance of hashing techniques"}))
    print(client.call("check_outcome", {"outcome": "Understand trees"}))
    print(client.call("po_statement", {"po": "PO3"}))

    heading("4. An agent using MCP tools")
    llm = demo_llm([
        Message.assistant("", [ToolCall("check_outcome", {"outcome": "Know about graphs"}, id="1")]),
        Message.assistant("", [ToolCall("bloom_level", {"outcome": "Apply BFS and DFS to find connected components of a graph"}, id="2")]),
        "Rewrite it as: 'Apply BFS and DFS to find connected components of a graph' (L3 Apply). 'Know' is not measurable.",
    ])
    agent = Agent(llm, client.tools(), system="You help faculty write good course outcomes. Check before you suggest.")
    result = agent.run("Is 'Know about graphs' a good CO? Suggest a better one.")
    print(result.trace())
