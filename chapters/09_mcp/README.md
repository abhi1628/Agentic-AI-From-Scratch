# Chapter 9: MCP, writing your own tool server

The **Model Context Protocol** (MCP) is an open standard for connecting tools to AI applications.
Write a tool server once, and every MCP client can use it: Claude Desktop, Claude Code, VS Code,
other IDEs, and your own agents. It does for agent tools what USB did for peripherals.

```mermaid
sequenceDiagram
    participant C as Client (agent app)
    participant S as Server (course_tools_server.py)
    C->>S: initialize {protocolVersion, capabilities}
    S-->>C: {serverInfo, capabilities: {tools: {}}}
    C->>S: notifications/initialized
    C->>S: tools/list
    S-->>C: [{name, description, inputSchema}, ...]
    C->>S: tools/call {name: "bloom_level", arguments: {...}}
    S-->>C: {content: [{type: "text", text: "L4 Analyze ..."}], isError: false}
```

## The protocol is small

MCP messages are **JSON-RPC 2.0**. Over the **stdio** transport, the client starts the server as a
subprocess and they exchange one JSON object per line on stdin and stdout. A request has an `id` and
gets a response with the same `id`; a notification has no `id` and gets no response.

For tools, a server needs to answer three methods:

| Method | Returns |
|---|---|
| `initialize` | protocol version, `capabilities: {"tools": {}}`, server name and version |
| `tools/list` | each tool's `name`, `description` and `inputSchema` (JSON schema) |
| `tools/call` | `content`: a list of blocks such as `{"type": "text", "text": "..."}`, and `isError` |

[`agentcore/mcp.py`](../../agentcore/mcp.py) implements the server in about 60 lines and a client in
about 60 more. The full protocol adds resources, prompts, sampling and an HTTP transport; tools over
stdio are what most servers use.

Notice that `inputSchema` is exactly the schema `@tool` already builds (chapter 2). An MCP server is
a thin wrapper around the tools you already have.

## The example server

[`course_tools_server.py`](course_tools_server.py) exposes three tools for faculty, built on the
CO-PO mapper's code:

- `bloom_level(outcome)`: Bloom's level and action verbs of a CO
- `check_outcome(outcome)`: wording problems NBA reviewers commonly raise
- `po_statement(po, framework)`: the official NBA PO statement (2024 or 2015 framework)

## Use it from Claude Desktop

Add this to Claude Desktop's config file (Settings, Developer, Edit Config), with your own path, and
restart Claude Desktop:

```json
{
  "mcpServers": {
    "course-tools": {
      "command": "python",
      "args": ["/absolute/path/to/Agentic-AI-From-Scratch/chapters/09_mcp/course_tools_server.py"]
    }
  }
}
```

Then ask: "Check my COs for Data Structures: ..." and Claude will call your tools.

## Use it from your own agent

```python
with MCPClient([sys.executable, "chapters/09_mcp/course_tools_server.py"]) as client:
    agent = Agent(llm, client.tools())     # MCP tools become ordinary agentcore Tools
    print(agent.run("Is 'Know about graphs' a good CO?").answer)
```

## Security

An MCP server runs with **your** permissions. Only install servers you trust, read what their tools
do, and prefer servers that ask before writing or sending anything. Tool descriptions are read by the
model, so a malicious server can attempt prompt injection through them (chapter 11).

## Run it

```bash
python chapters/09_mcp/demo.py
```

## Exercises

1. Add a `suggest_verbs(level)` tool that returns Bloom's verbs for a level.
2. Write an MCP server that exposes the RAG search tool from chapter 6 over your lecture notes.
3. Connect the server to Claude Desktop and review the COs of one of your courses.
4. Make the server log every call to a file. What arguments does the client actually send?
