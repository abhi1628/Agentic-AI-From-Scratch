"""Chapter 6 demo: plain RAG and agentic RAG over this repository's own chapter notes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import demo_llm, heading, using_mock  # noqa: E402

from agentcore import Agent, Message, ToolCall  # noqa: E402
from agentcore.rag import KnowledgeBase  # noqa: E402
from agentcore.retrieval import BM25  # noqa: E402

chapters = Path(__file__).resolve().parents[1]
kb = KnowledgeBase(chunk_size=600)
n = sum(kb.add_text(p.read_text(encoding="utf-8"), source=p.parent.name) for p in sorted(chapters.glob("0[1-5]_*/README.md")))
print(f"indexed {n} chunks from chapters 1-5")

heading("1. Retrieval only")
for q in ["What does it mean that the model is stateless?", "How does the code runner stay safe?"]:
    hits = kb.retrieve(q, k=2)
    print(f"Q: {q}")
    for h in hits:
        print(f"   [{h.meta['source']}] {h.text[:110].replace(chr(10), ' ')}...")

heading("2. BM25 scores by hand")
docs = ["stack push pop", "queue enqueue dequeue", "stack overflow in recursion"]
print({d: round(s, 3) for d, s in zip(docs, BM25(docs).scores("stack recursion"), strict=True)})

heading("3. Plain RAG: retrieve, then answer with citations")
llm = demo_llm(["The model remembers nothing between calls; a conversation is the whole message list sent again each time [1]."])
out = kb.answer(llm, "What does it mean that the model is stateless?")
print(out["answer"], "\nsources:", out["sources"])

heading("4. Agentic RAG: the agent decides what to search")
search = kb.as_tool()
llm = demo_llm([
    Message.assistant("", [ToolCall("search_docs", {"query": "sandbox code runner time limit"}, id="1")]),
    Message.assistant("", [ToolCall("search_docs", {"query": "file tools workspace outside"}, id="2")]),
    "The code runner uses a separate process in isolated mode with a time limit, and file tools refuse paths outside the workspace [04_tools].",
])
result = Agent(llm, [search], system="Answer from the documents only. Search as many times as you need and cite sources.").run(
    "How do the built-in tools protect the computer they run on?"
)
print(result.trace() if using_mock() else "")
print("ANSWER:", result.answer)
