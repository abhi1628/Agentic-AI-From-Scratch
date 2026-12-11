# Chapter 6: RAG as a tool for agents

Retrieval-augmented generation (RAG) answers questions from **your** documents: find the passages
that matter, put them in the prompt, and ask the model to answer from them with citations. It is the
standard way to ground a model in facts it was never trained on, such as your syllabus, your
department's policies, or NBA's PO statements.

```mermaid
flowchart LR
    subgraph Index["Indexing (once)"]
        D[Documents] --> CH[Chunk] --> E[Embed + BM25 index]
    end
    subgraph Query["Answering (every question)"]
        Q[Question] --> R[Hybrid search]
        E --> R
        R --> P["Prompt: sources + question"]
        P --> M[Model] --> A[Answer with citations]
    end
```

## The pieces, all in [`agentcore/retrieval.py`](../../agentcore/retrieval.py)

**Chunking.** Documents are split into overlapping chunks of about 800 characters, preferring
paragraph and sentence boundaries. Chunks that are too large dilute relevance; too small and they
lose context. The overlap keeps a sentence that straddles a boundary findable from both sides.

**BM25** is the classic keyword ranking function (used by Elasticsearch and Lucene). For a query
term *t* in document *d*:

$$\text{score} = \text{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1-b+b\,\frac{|d|}{\text{avgdl}}\right)}$$

Rare terms (high IDF) count more, repeated terms count with diminishing returns ($k_1$), and long
documents are penalised ($b$). It is excellent at exact terms like "COCOMO" or "PO7".

**Vector search** (chapter 5) is good at paraphrases. **Hybrid search** runs both and merges the two
rankings with reciprocal rank fusion, $\sum 1/(60 + \text{rank})$, which needs no score calibration.

## Plain RAG vs. agentic RAG

| | Plain RAG (`KnowledgeBase.answer`) | Agentic RAG (`KnowledgeBase.as_tool`) |
|---|---|---|
| When it searches | always, once, with the user's question | when the agent decides to |
| Query | the question as typed | queries the agent writes, refined after each result |
| Multi-part questions | one retrieval for everything | one search per part |
| Cost | one LLM call | several |

Agentic RAG is simply RAG wrapped as a tool and given to the agent from chapter 3. The agent can
search, read the results, notice something missing, and search again.

## Where RAG is used in the CO-PO mapper

The mapper indexes the PO statements, a mapping rubric per outcome, and general mapping rules
([`capstones/copo_mapper/copo/guidance.py`](../../capstones/copo_mapper/copo/guidance.py)). For each CO it
retrieves the rubric passages most relevant to that CO and puts them in the mapping prompt, so the
model judges strength by stated criteria rather than by impression.

## Grounding rules that reduce hallucination

- Tell the model to answer **only** from the sources, and to say "I do not know" otherwise.
- Number the sources and require citations, so answers can be checked.
- Retrieve a few good chunks (3 to 6), not many mediocre ones.
- Evaluate retrieval separately from generation: if the right chunk is not retrieved, no prompt will fix the answer.

## Run it

```bash
python chapters/06_rag/demo.py
```

## Exercises

1. Index a folder of your own lecture notes and ask questions about them.
2. Measure recall@3: for 10 questions with known source chunks, how often is the right chunk in the top 3?
3. Compare BM25 only, vector only and hybrid on those 10 questions.
4. Change `chunk_size` to 300 and 1500. How do the answers change?
