"""Retrieval-augmented generation, and RAG exposed as a tool an agent can call.

Plain RAG always retrieves before answering. Agentic RAG lets the agent decide
when to search, what to search for, and whether to search again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .llm import LLM
from .retrieval import Hit, VectorStore, chunk_text, hybrid_search
from .tools import Tool, tool

ANSWER_PROMPT = """Answer the question using only the numbered sources below.
Cite sources like [1] or [2]. If the sources do not contain the answer, say you do not know.

Sources:
{sources}

Question: {question}"""


class KnowledgeBase:
    def __init__(self, store: VectorStore | None = None, chunk_size: int = 800) -> None:
        self.store = store or VectorStore()
        self.chunk_size = chunk_size

    def add_text(self, text: str, source: str = "text") -> int:
        chunks = chunk_text(text, size=self.chunk_size)
        self.store.add(chunks, [{"source": source, "chunk": i} for i in range(len(chunks))])
        return len(chunks)

    def add_folder(self, folder: str | Path, pattern: str = "*.md") -> int:
        n = 0
        for path in sorted(Path(folder).glob(pattern)):
            n += self.add_text(path.read_text(encoding="utf-8"), source=path.name)
        return n

    def retrieve(self, query: str, k: int = 4) -> list[Hit]:
        return hybrid_search(query, self.store, k=k)

    def answer(self, llm: LLM, question: str, k: int = 4) -> dict[str, Any]:
        hits = self.retrieve(question, k=k)
        sources = "\n\n".join(f"[{i}] ({h.meta.get('source')}) {h.text}" for i, h in enumerate(hits, 1))
        text = llm.complete(ANSWER_PROMPT.format(sources=sources, question=question))
        return {"answer": text, "sources": [h.meta.get("source") for h in hits], "hits": hits}

    def as_tool(self, name: str = "search_docs", k: int = 4) -> Tool:
        kb = self

        @tool(name=name)
        def search_docs(query: str) -> str:
            """Search the document collection and return the most relevant passages with their sources.

            query: a focused search query, not a full question
            """
            hits = kb.retrieve(query, k=k)
            if not hits:
                return "No matching passages."
            return "\n\n".join(f"[{h.meta.get('source')}#{h.meta.get('chunk')}] {h.text}" for h in hits)

        return search_docs
