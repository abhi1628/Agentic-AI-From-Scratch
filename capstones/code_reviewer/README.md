# Capstone: code review agent

Reviews a Python file in three passes:

1. **Static checks** with Python's `ast` module: bare `except`, mutable default arguments, `eval`,
   `== None`, unused imports, very long functions. Exact and free.
2. **LLM review** for logic bugs and risks that rules cannot see, given the static findings so it
   does not repeat them.
3. **Reflection**: the model re-checks its own findings against the code and keeps only those it can
   defend, which removes many false positives.

```bash
python capstones/code_reviewer/code_reviewer.py
AFS_PROVIDER=ollama python capstones/code_reviewer/code_reviewer.py your_script.py
```
