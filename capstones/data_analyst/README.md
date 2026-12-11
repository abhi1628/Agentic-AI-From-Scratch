# Capstone: data analysis agent

Ask questions about any CSV in plain English. The agent sees the column names, writes pandas code,
runs it in the sandboxed code runner (chapter 4), reads the printed result and explains it. Output is
passed through `redact` (chapter 11) so phone numbers and emails in the data do not leak into answers.

```bash
python capstones/data_analyst/data_analyst.py
AFS_PROVIDER=ollama python capstones/data_analyst/data_analyst.py marks.csv "Which students scored below 40% in SEE?"
```

Needs `pandas` installed for the code it runs.
