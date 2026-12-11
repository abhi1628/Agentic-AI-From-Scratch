"""Turn plain Python functions into tools a model can call.

A tool is three things: a name, a description, and a JSON schema for its arguments.
``@tool`` reads all three from the function itself (name, docstring, type hints),
so writing a tool is just writing a typed, documented function::

    @tool
    def add(a: float, b: float) -> float:
        '''Add two numbers.

        a: first number
        b: second number
        '''
        return a + b

    add.spec      # the JSON schema sent to the model
    add(a=1, b=2) # still a normal function
"""

from __future__ import annotations

import inspect
import json
import re
import traceback
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _schema_for(annotation: Any) -> dict[str, Any]:
    """Map a Python type hint to a JSON-schema fragment."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return {"type": _JSON_TYPES.get(type(args[0]), "string"), "enum": list(args)}
    if origin in (list, tuple, set):
        item = _schema_for(args[0]) if args else {}
        return {"type": "array", "items": item} if item else {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        non_none = [a for a in args if a is not type(None)]
        return _schema_for(non_none[0]) if non_none else {}
    return {"type": _JSON_TYPES.get(annotation, "string")}


def _param_docs(doc: str) -> dict[str, str]:
    """Read 'name: description' lines from a docstring."""
    found = {}
    for line in doc.splitlines():
        m = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)", line)
        if m:
            found[m.group(1)] = m.group(2).strip()
    return found


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]
    tags: set[str] = field(default_factory=set)

    @property
    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def __call__(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)

    def run(self, arguments: dict[str, Any]) -> str:
        """Validate arguments, call the function, and always return a string.

        Errors are returned as text instead of raised, because the model can often
        read the error and fix its own call on the next step.
        """
        arguments = coerce_args(arguments, self.parameters)
        problem = validate_args(arguments, self.parameters)
        if problem:
            return f"ERROR: bad arguments for {self.name}: {problem}"
        try:
            result = self.fn(**arguments)
        except Exception as exc:  # noqa: BLE001 - errors are reported to the model
            last = traceback.format_exception_only(type(exc), exc)[-1].strip()
            return f"ERROR: {self.name} raised {last}"
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, ensure_ascii=False, default=str)
        except TypeError:
            return str(result)


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None, tags: set[str] | None = None):
    """Decorator: build a ``Tool`` from a function's signature and docstring."""

    def wrap(f: Callable[..., Any]) -> Tool:
        doc = inspect.getdoc(f) or ""
        summary = doc.split("\n\n")[0].replace("\n", " ").strip() or f.__name__
        arg_docs = _param_docs(doc)
        hints = typing.get_type_hints(f)
        props: dict[str, Any] = {}
        required = []
        for pname, param in inspect.signature(f).parameters.items():
            schema = _schema_for(hints.get(pname, str))
            if pname in arg_docs:
                schema["description"] = arg_docs[pname]
            props[pname] = schema
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        params = {"type": "object", "properties": props, "required": required}
        return Tool(name or f.__name__, summary, params, f, set(tags or ()))

    return wrap(fn) if fn is not None else wrap


def coerce_args(arguments: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """Small models often send numbers as strings ("42"). Convert those when the schema expects a number."""
    if not isinstance(arguments, dict):
        return arguments
    out = dict(arguments)
    for key, value in arguments.items():
        expected = schema.get("properties", {}).get(key, {}).get("type")
        if isinstance(value, str) and expected in ("number", "integer"):
            try:
                out[key] = int(value) if expected == "integer" else float(value)
            except ValueError:
                pass
    return out


def validate_args(arguments: dict[str, Any], schema: dict[str, Any]) -> str:
    """Tiny JSON-schema check: required keys, unknown keys, basic types and enums."""
    if not isinstance(arguments, dict):
        return "arguments must be a JSON object"
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in arguments:
            return f"missing required argument {key!r}"
    for key, value in arguments.items():
        if key not in props:
            return f"unknown argument {key!r}; expected one of {sorted(props)}"
        expected = props[key].get("type")
        if expected == "number":
            if not isinstance(value, int | float) or isinstance(value, bool):
                return f"argument {key!r} should be number, got {type(value).__name__}"
            continue
        py = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict}.get(expected)
        if py and not isinstance(value, py):
            return f"argument {key!r} should be {expected}, got {type(value).__name__}"
        if "enum" in props[key] and value not in props[key]["enum"]:
            return f"argument {key!r} must be one of {props[key]['enum']}"
    return ""


class Toolbox:
    """A named collection of tools."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, t: Tool) -> None:
        self._tools[t.name] = t

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __getitem__(self, name: str) -> Tool:
        return self._tools[name]

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def specs(self) -> list[dict[str, Any]]:
        return [t.spec for t in self._tools.values()]

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._tools:
            return f"ERROR: no tool named {name!r}. Available: {sorted(self._tools)}"
        return self._tools[name].run(arguments)

    def describe(self) -> str:
        """Plain-text tool list, for models without native tool calling."""
        lines = []
        for t in self._tools.values():
            args = ", ".join(
                f"{k}: {v.get('type', 'any')}" for k, v in t.parameters.get("properties", {}).items()
            )
            lines.append(f"- {t.name}({args}): {t.description}")
        return "\n".join(lines)
