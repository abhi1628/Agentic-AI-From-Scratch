"""One small interface over several LLM providers, built on the standard library.

Every agent in this repository talks to a model through ``LLM.chat(messages, tools)``.
The adapters below translate our own ``Message`` format to and from each provider's
HTTP API, so nothing else in the code base needs to know which model is behind it.

Providers
---------
- ``ollama``    free local models (https://ollama.com), e.g. ``qwen3:8b``, ``llama3.1:8b``
- ``openai``    any OpenAI-compatible endpoint: OpenAI, Groq, OpenRouter, Gemini's
                OpenAI endpoint, LM Studio, vLLM, llama.cpp server
- ``anthropic`` the Anthropic Messages API (Claude models)
- ``mock``      a scripted fake model for tests and offline demos (see ``MockLLM``)

Pick one with environment variables (see ``get_llm``)::

    AFS_PROVIDER=ollama AFS_MODEL=qwen3:8b python chapters/03_agent_loop/demo.py
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------- #
# Message format shared by every adapter
# --------------------------------------------------------------------------- #


@dataclass
class ToolCall:
    """A request from the model to run one tool."""

    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass
class Message:
    """One turn of a conversation.

    role is one of ``system``, ``user``, ``assistant`` or ``tool``.
    An assistant message may carry ``tool_calls``; a tool message answers one call
    and carries its ``tool_call_id`` and tool ``name``.
    """

    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    name: str = ""

    @staticmethod
    def system(text: str) -> Message:
        return Message("system", text)

    @staticmethod
    def user(text: str) -> Message:
        return Message("user", text)

    @staticmethod
    def assistant(text: str, tool_calls: list[ToolCall] | None = None) -> Message:
        return Message("assistant", text, tool_calls or [])

    @staticmethod
    def tool(result: str, call: ToolCall) -> Message:
        return Message("tool", result, tool_call_id=call.id, name=call.name)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class LLMResponse:
    message: Message
    usage: Usage = field(default_factory=Usage)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.message.content

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls


class LLMError(RuntimeError):
    """Raised when a provider call fails after retries."""


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #


class LLM:
    """Base class. Subclasses implement ``_chat``; callers use ``chat`` or ``complete``."""

    provider = "base"

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 2048) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.usage = Usage()  # running total across calls
        self.calls = 0

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send a conversation; get the next assistant message back.

        tools: JSON-schema tool specs, as produced by ``agentcore.tools.Tool.spec``.
        json_mode: ask the provider to return a single JSON object, where supported.
        """
        response = self._chat(messages, tools or [], json_mode)
        self.calls += 1
        self.usage.add(response.usage)
        return response

    def complete(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        """Convenience wrapper: one user prompt in, text out."""
        messages = [Message.system(system)] if system else []
        messages.append(Message.user(prompt))
        return self.chat(messages, json_mode=json_mode).text

    def _chat(self, messages: list[Message], tools: list[dict[str, Any]], json_mode: bool) -> LLMResponse:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"


# --------------------------------------------------------------------------- #
# HTTP helper (stdlib only, with retries for rate limits and flaky networks)
# --------------------------------------------------------------------------- #


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
    retries: int = 3,
) -> dict[str, Any]:
    body = json.dumps(payload).encode()
    all_headers = {"Content-Type": "application/json", **(headers or {})}
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, data=body, headers=all_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            last_error = LLMError(f"HTTP {exc.code} from {url}: {detail}")
            if exc.code not in (408, 429, 500, 502, 503, 504, 529):
                raise last_error from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = LLMError(f"Could not reach {url}: {exc}")
        if attempt < retries:
            time.sleep(min(2**attempt, 8))
    raise last_error or LLMError("request failed")


# --------------------------------------------------------------------------- #
# Ollama (free, local)
# --------------------------------------------------------------------------- #


class OllamaLLM(LLM):
    provider = "ollama"

    def __init__(self, model: str = "qwen3:8b", host: str | None = None, **kw: Any) -> None:
        super().__init__(model, **kw)
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host

    def _chat(self, messages, tools, json_mode):
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._to_ollama(m) for m in messages],
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        if json_mode:
            payload["format"] = "json"
        data = post_json(f"{self.host}/api/chat", payload)
        msg = data.get("message", {})
        calls = [
            ToolCall(c["function"]["name"], _as_dict(c["function"].get("arguments")), id=f"call_{i}")
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        usage = Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0))
        return LLMResponse(Message.assistant(_strip_think(msg.get("content", "")), calls), usage, data)

    @staticmethod
    def _to_ollama(m: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls]
        if m.role == "tool" and m.name:
            out["tool_name"] = m.name
        return out


# --------------------------------------------------------------------------- #
# OpenAI-compatible (OpenAI, Groq, OpenRouter, Gemini, LM Studio, vLLM, ...)
# --------------------------------------------------------------------------- #


class OpenAICompatLLM(LLM):
    provider = "openai"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(model, **kw)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def _chat(self, messages, tools, json_mode):
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [self._to_openai(m) for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = post_json(f"{self.base_url}/chat/completions", payload, headers)
        msg = data["choices"][0]["message"]
        calls = [
            ToolCall(c["function"]["name"], _as_dict(c["function"].get("arguments")), id=c.get("id", ""))
            for c in msg.get("tool_calls") or []
        ]
        u = data.get("usage") or {}
        usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        return LLMResponse(Message.assistant(_strip_think(msg.get("content") or ""), calls), usage, data)

    @staticmethod
    def _to_openai(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in m.tool_calls
            ]
        return out


# --------------------------------------------------------------------------- #
# Anthropic Messages API
# --------------------------------------------------------------------------- #


class AnthropicLLM(LLM):
    provider = "anthropic"

    def __init__(self, model: str = "claude-haiku-5-5", api_key: str | None = None, **kw: Any) -> None:
        super().__init__(model, **kw)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")

    def _chat(self, messages, tools, json_mode):
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        if json_mode:
            system += "\n\nRespond with a single JSON object and nothing else."
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": self._to_anthropic([m for m in messages if m.role != "system"]),
        }
        if system.strip():
            payload["system"] = system.strip()
        if tools:
            payload["tools"] = [
                {"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]}
                for t in tools
            ]
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        data = post_json(f"{self.base_url}/v1/messages", payload, headers)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        calls = [
            ToolCall(b["name"], b.get("input") or {}, id=b["id"])
            for b in data.get("content", [])
            if b.get("type") == "tool_use"
        ]
        u = data.get("usage") or {}
        usage = Usage(u.get("input_tokens", 0), u.get("output_tokens", 0))
        return LLMResponse(Message.assistant(text, calls), usage, data)

    @staticmethod
    def _to_anthropic(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # consecutive tool results must share one user turn
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m.role == "assistant" and m.tool_calls:
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.tool_calls]
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m.role, "content": m.content})
        return out


# --------------------------------------------------------------------------- #
# Mock model for tests and offline demos
# --------------------------------------------------------------------------- #

Script = Iterable["str | Message | Callable[[list[Message]], str | Message]"]


class MockLLM(LLM):
    """A fake model that replays a script, so agent logic can be tested for free.

    Each script item is one reply. It can be:
    - a string (the assistant's text),
    - a ``Message`` (for example one carrying ``tool_calls``),
    - a function ``f(messages) -> str | Message`` for replies that depend on the input.

    With ``responder=`` instead of a script, every call is answered by that function.
    When the script runs out, ``default`` is returned.
    """

    provider = "mock"

    def __init__(
        self,
        script: Script | None = None,
        responder: Callable[[list[Message]], str | Message] | None = None,
        default: str = "(mock) I have nothing more to say.",
    ) -> None:
        super().__init__("mock")
        self.script = list(script or [])
        self.responder = responder
        self.default = default
        self.history: list[list[Message]] = []  # every conversation the mock received

    def _chat(self, messages, tools, json_mode):
        self.history.append(list(messages))
        if self.script:
            item = self.script.pop(0)
        elif self.responder is not None:
            item = self.responder
        else:
            item = self.default
        if callable(item) and not isinstance(item, Message):
            item = item(messages)
        msg = item if isinstance(item, Message) else Message.assistant(str(item))
        prompt_chars = sum(len(m.content) for m in messages)
        return LLMResponse(msg, Usage(prompt_chars // 4, len(msg.content) // 4))


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

DEFAULT_MODELS = {
    "ollama": "qwen3:8b",
    "anthropic": "claude-haiku-5-5",
    "openai": "",  # depends on the endpoint; set AFS_MODEL
}


def get_llm(provider: str | None = None, model: str | None = None, **kw: Any) -> LLM:
    """Build an LLM from arguments or environment variables.

    AFS_PROVIDER  ollama | openai | anthropic | mock   (default: mock)
    AFS_MODEL     model name; each provider has a sensible default except openai
    """
    provider = (provider or os.environ.get("AFS_PROVIDER", "mock")).lower()
    model = model or os.environ.get("AFS_MODEL") or DEFAULT_MODELS.get(provider, "")
    if provider == "ollama":
        return OllamaLLM(model, **kw)
    if provider in ("openai", "openai-compatible", "groq", "openrouter", "lmstudio", "gemini"):
        if not model:
            raise LLMError("Set AFS_MODEL for the openai provider, e.g. AFS_MODEL=gpt-4o-mini")
        return OpenAICompatLLM(model, **kw)
    if provider == "anthropic":
        return AnthropicLLM(model, **kw)
    if provider == "mock":
        return MockLLM(**kw)
    raise LLMError(f"Unknown provider {provider!r}. Use ollama, openai, anthropic or mock.")


def is_mock(llm: LLM) -> bool:
    return isinstance(llm, MockLLM)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _as_dict(arguments: Any) -> dict[str, Any]:
    """Tool arguments arrive as a dict (Ollama, Anthropic) or a JSON string (OpenAI)."""
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        value = json.loads(arguments)
        return value if isinstance(value, dict) else {"value": value}
    except json.JSONDecodeError:
        return {"_raw": arguments}


def _strip_think(text: str) -> str:
    """Reasoning models (qwen3, deepseek-r1) may wrap hidden thoughts in <think> tags."""
    while "<think>" in text and "</think>" in text:
        start, end = text.index("<think>"), text.index("</think>") + len("</think>")
        text = text[:start] + text[end:]
    return text.strip()
