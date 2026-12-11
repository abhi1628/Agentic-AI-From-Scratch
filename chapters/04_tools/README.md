# Chapter 4: Tools

Tools are how an agent touches the world: computing exactly, running code, reading files, searching.
A model alone guesses; a model with tools can check.

```mermaid
flowchart LR
    A[Agent] --> C[calculator<br/>exact arithmetic, no eval]
    A --> P[python<br/>separate process, time limit]
    A --> F[files<br/>confined to one folder]
    A --> W[wikipedia_search<br/>free API, no key]
    A --> D[current_datetime]
```

All of them live in [`agentcore/builtin_tools.py`](../../agentcore/builtin_tools.py).

## The four tools, and the safety idea in each

**Calculator.** `eval("2+2")` would work, and would also run `__import__('os').system(...)`. The
calculator instead parses the expression into Python's syntax tree and evaluates only numbers,
arithmetic operators and a whitelist of `math` functions. Anything else raises an error, which the
model sees as an observation. It also limits huge exponents.

**Python code runner.** Writing code is often the best way for a model to analyse data. The runner
writes the code to a temporary folder and runs it in a **separate process** with `python -I`
(isolated mode: no user site-packages, no environment variables), a minimal environment and a
**time limit**. It returns what the program prints. This is a sandbox for mistakes, not for
attackers; chapter 11 discusses containers for untrusted code.

**File tools.** `file_tools(workspace)` returns `list_files`, `read_file` and `write_file` that
resolve every path and refuse anything outside the workspace folder, so `../../etc/passwd` fails.
`write_file` is tagged `writes`, which chapter 11 uses to require human approval.

**Web search.** `wikipedia_search` uses Wikipedia's public API, which needs no key and no scraping.
Swap in any search API with the same signature.

## Writing good tools

- **One clear job per tool**, named with a verb: `read_file`, not `file_manager`.
- **Describe when to use it** in the docstring; that text is the model's only guide.
- **Return compact text.** Tool results go into the context window. Truncate long outputs and say so.
- **Return errors as text** (`"ERROR: ..."`). The model can usually fix its own call.
- **Prefer code for data.** For anything numeric over more than a few values, a `python` call beats
  asking the model to compute in its head.

## How the agent chooses

With native tool calling the model sees every tool's JSON schema on every step and decides whether to
answer or call one or more tools. You can watch its choices in `result.trace()`:

```text
[1] call list_files({}) -> marks.csv
[2] call read_file({"path": "marks.csv"}) -> roll,marks ...
[3] call python({"code": "..."}) -> mean=61.5 pass=5/6
[4] call write_file({"path": "summary.txt", ...}) -> wrote 24 characters to summary.txt
[5] answer: The class mean is 61.5 and 5 of 6 students passed ...
```

## Run it

```bash
python chapters/04_tools/demo.py
AFS_WEB=1 AFS_PROVIDER=ollama python chapters/04_tools/demo.py
```

## Exercises

1. Write a `unit_converter` tool with a `Literal` argument for units and test it with a local model.
2. Make `python` return an error if the output exceeds 4,000 characters, telling the model to print less.
3. Add a `search_syllabus(keyword)` tool over a folder of syllabus text files.
4. Give an agent only the calculator and ask a question that needs code. What does it do?
