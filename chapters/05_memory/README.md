# Chapter 5: Memory

Models are stateless. Every call starts from nothing, and all the model "remembers" is what you put
in the message list. Memory is therefore a **selection problem**: of everything that has happened,
what should this call see?

```mermaid
flowchart LR
    H[(Everything so far)] --> B["Buffer<br/>last N turns"]
    H --> S["Summary<br/>LLM-compressed history"]
    H --> V["Vector<br/>most similar past items"]
    B --> C[Context for this call]
    S --> C
    V --> C
    C --> M[Model]
```

All three share one interface, used by `Agent(memory=...)`:

```python
memory.add(role, text)          # remember
memory.context(query) -> str    # what to show the model now
```

## 1. Buffer memory (short-term)

Keep the last *N* messages. Simple, exact and cheap, and it forgets everything older. Most chat apps
start here.

## 2. Summary memory

When the buffer overflows, ask the model to merge the oldest turns into a running summary. You keep
recent turns verbatim and the gist of everything before them. The prompt in
[`agentcore/memory.py`](../../agentcore/memory.py) tells the model to keep names, numbers, decisions
and preferences, because those are what later turns depend on. The cost is an extra LLM call each
time the buffer overflows, and summaries can drop details, so keep critical facts elsewhere.

## 3. Vector memory (long-term)

Store every item as an **embedding**, a vector whose direction captures what the text is about.
To recall, embed the query and return the stored items with the highest **cosine similarity**:

$$\cos(a, b) = \frac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}$$

[`agentcore/retrieval.py`](../../agentcore/retrieval.py) builds this from scratch:

- `HashingEmbedder`: an offline embedder using feature hashing of words, word pairs and character
  trigrams into a 512-dimensional vector. It has no understanding of meaning, but it is deterministic
  and needs no downloads, which makes it perfect for learning and tests.
- `OllamaEmbedder`: real neural embeddings from a local model such as `nomic-embed-text`, a drop-in
  replacement once you want semantic matches ("internal exam" matching "CIE1").
- `VectorStore`: a list of vectors with brute-force cosine search. Fine up to tens of thousands of
  items; beyond that you would use an approximate index (HNSW, as in FAISS or pgvector).

## Which memory when

| Need | Use |
|---|---|
| a short chat | buffer |
| a long chat where early details matter loosely | summary + buffer |
| facts to recall across sessions | vector |
| exact records (marks, dates, IDs) | a database or file tool, not memory |

The last row matters. Memory is fuzzy by design. When the answer must be exact, give the agent a tool
that looks it up.

## Run it

```bash
python chapters/05_memory/demo.py
```

## Exercises

1. Replace `HashingEmbedder` with `OllamaEmbedder` and compare recall for "internal exam" vs "CIE1".
2. Save a `VectorMemory` to JSON and load it in a new session.
3. Add a `min_score` sweep: at which threshold does the canteen fact stop appearing for exam questions?
4. Build a `CombinedMemory` that returns the summary plus the top-3 vector hits.
