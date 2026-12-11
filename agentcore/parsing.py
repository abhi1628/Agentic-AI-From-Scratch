"""Getting reliable structured output out of a model that only produces text.

Small local models often wrap JSON in prose or code fences, add trailing commas,
or use single quotes. ``extract_json`` recovers the object anyway, and
``ask_json`` adds a validate-and-retry loop on top, feeding the error back to the
model so it can correct itself.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from .llm import LLM, Message
from .tools import validate_args


class ParseError(ValueError):
    pass


def extract_json(text: str) -> Any:
    """Find and parse the first JSON object or array in ``text``."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise ParseError("no JSON object found in the model output")
    candidate = _balanced(text, start)
    for attempt in (candidate, _repair(candidate)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            continue
    raise ParseError(f"could not parse JSON: {candidate[:200]!r}")


def _balanced(text: str, start: int) -> str:
    """Return text[start:] up to the bracket that closes text[start]."""
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth, in_str, escape = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def _repair(s: str) -> str:
    """Fix the most common small-model JSON mistakes."""
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    if '"' not in s:
        s = s.replace("'", '"')  # single quotes only when no double quotes exist
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    return s


def ask_json(
    llm: LLM,
    prompt: str,
    system: str = "",
    schema: dict[str, Any] | None = None,
    check: Callable[[Any], str] | None = None,
    retries: int = 2,
) -> Any:
    """Ask for JSON, validate it, and retry with the error message if it is wrong.

    schema: optional object schema (required keys and types) checked with ``validate_args``.
    check:  optional function returning an error string ("" when fine) for custom rules.
    """
    messages = [Message.system(system)] if system else []
    messages.append(Message.user(prompt))
    last_error = ""
    for _ in range(retries + 1):
        reply = llm.chat(messages, json_mode=True).text
        try:
            value = extract_json(reply)
            problem = ""
            if schema is not None:
                problem = _check_schema(value, schema)
            if not problem and check is not None:
                problem = check(value)
            if not problem:
                return value
            last_error = problem
        except ParseError as exc:
            last_error = str(exc)
        messages += [
            Message.assistant(reply),
            Message.user(f"That output was invalid: {last_error}. Reply again with corrected JSON only."),
        ]
    raise ParseError(f"model never produced valid JSON: {last_error}")


def _check_schema(value: Any, schema: dict[str, Any]) -> str:
    if schema.get("type") == "object":
        if not isinstance(value, dict):
            return "expected a JSON object"
        loose = {**schema, "properties": {**schema.get("properties", {}), **{k: {} for k in value}}}
        loose["properties"].update(schema.get("properties", {}))
        return validate_args(value, loose)
    if schema.get("type") == "array" and not isinstance(value, list):
        return "expected a JSON array"
    return ""
