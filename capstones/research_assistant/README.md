# Capstone: research assistant

Plans sub-questions, researches each with a tool-using agent (Wikipedia, plus your own notes folder
via RAG), and writes a brief with a citation after every claim.

```bash
python capstones/research_assistant/research_assistant.py                     # scripted, offline
AFS_PROVIDER=ollama python capstones/research_assistant/research_assistant.py "spectral graph theory" --notes ~/lecture-notes
```

Chapters used: plan and execute (7), tools (4), agentic RAG (6), untrusted content handling (11).
