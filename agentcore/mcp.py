"""The Model Context Protocol (MCP), implemented from scratch over stdio.

MCP is JSON-RPC 2.0, one JSON message per line, between a client (the agent app)
and a server (a process that offers tools). This file has both halves:

- ``MCPServer``: register ``Tool`` objects and call ``serve()``; any MCP client
  (Claude Desktop, Claude Code, VS Code, or ``MCPClient`` below) can use them.
- ``MCPClient``: start a server process, list its tools and call them. ``tools()``
  turns them into ordinary ``Tool`` objects, so an ``Agent`` can use them directly.

Only the tools part of the protocol is implemented, which is what most servers use.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import IO, Any

from .tools import Tool

PROTOCOL_VERSION = "2025-06-18"


class MCPServer:
    def __init__(self, name: str, version: str = "1.0.0", tools: list[Tool] | None = None) -> None:
        self.name, self.version = name, version
        self.tools: dict[str, Tool] = {t.name: t for t in tools or []}

    def add(self, t: Tool) -> None:
        self.tools[t.name] = t

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Answer one JSON-RPC message. Notifications (no id) get no reply."""
        method, rid = request.get("method"), request.get("id")
        params = request.get("params") or {}
        if rid is None:
            return None
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {
                    "tools": [
                        {"name": t.name, "description": t.description, "inputSchema": t.parameters}
                        for t in self.tools.values()
                    ]
                }
            elif method == "tools/call":
                name = params.get("name")
                if name not in self.tools:
                    return _error(rid, -32602, f"unknown tool {name!r}")
                text = self.tools[name].run(params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": text}], "isError": text.startswith("ERROR")}
            else:
                return _error(rid, -32601, f"method not found: {method}")
        except Exception as exc:  # noqa: BLE001
            return _error(rid, -32603, str(exc))
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def serve(self, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
        stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                reply: dict[str, Any] | None = _error(None, -32700, "parse error")
            else:
                reply = self.handle(request)
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()


def _error(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


class MCPClient:
    """Talk to an MCP server started as a subprocess: ``MCPClient([sys.executable, "server.py"])``."""

    def __init__(self, command: list[str]) -> None:
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        self._next_id = 0
        self.server_info = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "agentcore", "version": "1.0"},
            },
        )
        self.notify("notifications/initialized")

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"MCP server closed the connection. {err[-500:]}")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"MCP error {reply['error']['code']}: {reply['error']['message']}")
        return reply["result"]

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()

    def list_tools(self) -> list[dict[str, Any]]:
        return self.request("tools/list")["tools"]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        return "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")

    def tools(self) -> list[Tool]:
        out = []
        for spec in self.list_tools():
            name = spec["name"]
            out.append(
                Tool(
                    name,
                    spec.get("description", ""),
                    spec.get("inputSchema", {"type": "object", "properties": {}}),
                    lambda _n=name, **kw: self.call(_n, kw),
                    {"mcp"},
                )
            )
        return out

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close() if self.proc.stdin else None
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream:
                stream.close()

    def __enter__(self) -> MCPClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
