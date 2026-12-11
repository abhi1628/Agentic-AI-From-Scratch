"""Three kinds of agent memory, from simplest to most capable.

All of them share one tiny interface used by ``Agent``:

    memory.add(role, text)      remember something
    memory.context(query) -> str   what to show the model for this query

1. ``BufferMemory``      the last N messages (short-term memory)
2. ``SummaryMemory``     old messages are folded into a running summary by the LLM
3. ``VectorMemory``      every message is embedded; recall the most similar ones
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import LLM
from .retrieval import VectorStore


@dataclass
class Turn:
    role: str
    text: str


class BufferMemory:
    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self.turns: list[Turn] = []

    def add(self, role: str, text: str) -> None:
        self.turns.append(Turn(role, text))
        self.turns = self.turns[-self.max_turns :]

    def context(self, query: str = "") -> str:
        return "\n".join(f"{t.role}: {t.text}" for t in self.turns)


SUMMARY_PROMPT = """Update the running summary of a conversation.

Current summary:
{summary}

New lines:
{lines}

Write the new summary in at most {words} words. Keep names, numbers, decisions and
user preferences. Drop small talk."""


class SummaryMemory:
    """Keeps the last ``keep`` turns verbatim and summarises everything older."""

    def __init__(self, llm: LLM, keep: int = 4, summary_words: int = 120) -> None:
        self.llm, self.keep, self.summary_words = llm, keep, summary_words
        self.summary = ""
        self.recent: list[Turn] = []

    def add(self, role: str, text: str) -> None:
        self.recent.append(Turn(role, text))
        if len(self.recent) > self.keep * 2:
            old, self.recent = self.recent[: -self.keep], self.recent[-self.keep :]
            lines = "\n".join(f"{t.role}: {t.text}" for t in old)
            self.summary = self.llm.complete(
                SUMMARY_PROMPT.format(summary=self.summary or "(none)", lines=lines, words=self.summary_words)
            ).strip()

    def context(self, query: str = "") -> str:
        parts = [f"Summary of earlier conversation: {self.summary}"] if self.summary else []
        parts += [f"{t.role}: {t.text}" for t in self.recent]
        return "\n".join(parts)


class VectorMemory:
    """Long-term memory: recall the stored lines most similar to the query."""

    def __init__(self, store: VectorStore | None = None, k: int = 3, min_score: float = 0.15) -> None:
        self.store = store or VectorStore()
        self.k, self.min_score = k, min_score

    def add(self, role: str, text: str) -> None:
        self.store.add([text], [{"role": role}])

    def remember(self, fact: str) -> None:
        self.add("fact", fact)

    def context(self, query: str = "") -> str:
        hits = [h for h in self.store.search(query, k=self.k) if h.score >= self.min_score]
        return "\n".join(f"- ({h.meta.get('role', '?')}) {h.text}" for h in hits)
