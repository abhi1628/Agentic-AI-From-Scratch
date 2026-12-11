"""Shared helper for the chapter demos.

Every demo runs in two ways:

    python chapters/03_agent_loop/demo.py                       # scripted mock model, free and offline
    AFS_PROVIDER=ollama AFS_MODEL=qwen3:8b python chapters/03_agent_loop/demo.py   # a real model

With the mock, you see exactly what the code does with a model's replies. With a
real model, you see what a model actually decides to do.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "capstones" / "copo_mapper"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agentcore.llm import LLM, MockLLM, get_llm  # noqa: E402


def demo_llm(script=None, responder=None) -> LLM:
    """A real model if AFS_PROVIDER is set to one, otherwise a mock that replays ``script``."""
    provider = os.environ.get("AFS_PROVIDER", "mock").lower()
    if provider == "mock":
        print("(using a scripted mock model; set AFS_PROVIDER=ollama to use a real one)\n")
        return MockLLM(script, responder=responder)
    llm = get_llm()
    print(f"(using {llm.provider} model {llm.model})\n")
    return llm


def using_mock() -> bool:
    return os.environ.get("AFS_PROVIDER", "mock").lower() == "mock"


def heading(text: str) -> None:
    print(f"\n=== {text} " + "=" * max(0, 60 - len(text)))
