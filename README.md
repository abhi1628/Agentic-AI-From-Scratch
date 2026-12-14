# Agentic AI From Scratch

[![tests](https://github.com/abhi1628/Agentic-AI-From-Scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/abhi1628/Agentic-AI-From-Scratch/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20to%203.13-1F3A5F)
![dependencies](https://img.shields.io/badge/core%20dependencies-none-1B7837)

Build AI agents from first principles in plain Python: no LangChain, no LlamaIndex, no agent
framework. Twelve chapters take you from a raw HTTP call to a language model up to multi-agent
systems, MCP servers, evaluation and guardrails. Each chapter has theory notes, a diagram, runnable
code and tests.

Everything you build ends up in a small library, [`agentcore`](agentcore), which the capstones use.
The main capstone is a real tool for Indian engineering faculty: an **agentic CO-PO mapper for NBA
accreditation** that reads a syllabus, checks Course Outcomes against Bloom's taxonomy, maps them to
Programme Outcomes with a justification for every cell, reviews its own work, computes attainment
from marks, and exports the Excel and PDF tables an NBA file needs.

**For teachers: [open the CO-PO Mapper in your browser](https://abhi1628.github.io/Agentic-AI-From-Scratch/)**. Nothing to install, no
account, and your files never leave your computer. On Windows you can also
[run it locally with a double-click](#windows-quick-start).

![CO-PO mapper](docs/images/copo_mapping.png)

## Why this repository

- **Nothing is hidden.** The agent loop is about 100 lines you can read in ten minutes. Tool
  calling, memory, vector search, BM25, MCP and evaluation are each built by hand.
- **Free to run.** Every chapter works with local models through [Ollama](https://ollama.com).
  OpenAI-compatible APIs (OpenAI, Groq, OpenRouter, Gemini, LM Studio, vLLM) and Anthropic work through
  the same interface.
- **Free to test.** A scripted `MockLLM` replays model replies, so all of the 162 tests run offline in CI
  without an API key.
- **Standard library only** for the core. The capstone adds `openpyxl`, `reportlab` and `streamlit`.
- **It ends in something useful**, not a toy: the CO-PO mapper solves a problem every NBA-accredited
  department has.

## Quick start

```bash
git clone https://github.com/abhi1628/Agentic-AI-From-Scratch.git
cd Agentic-AI-From-Scratch
python -m pip install -r requirements.txt

python chapters/03_agent_loop/react_in_100_lines.py      # runs with the scripted mock model
python -m pytest                                          # about 90 tests, offline
```

To use a real model for free, install Ollama and pull a model that supports tool calling:

```bash
ollama pull qwen3:8b
AFS_PROVIDER=ollama AFS_MODEL=qwen3:8b python chapters/03_agent_loop/react_in_100_lines.py "What is 15% of 2,400 plus 17 squared?"
```

Or an API:

```bash
export AFS_PROVIDER=openai OPENAI_API_KEY=... AFS_MODEL=gpt-4o-mini       # any OpenAI-compatible endpoint
export AFS_PROVIDER=openai OPENAI_BASE_URL=https://api.groq.com/openai/v1 OPENAI_API_KEY=... AFS_MODEL=...
export AFS_PROVIDER=anthropic ANTHROPIC_API_KEY=... AFS_MODEL=claude-haiku-5-5
```

## Chapters

| # | Chapter | You build | Key file |
|---|---|---|---|
| 1 | [LLM basics](chapters/01_llm_basics) | a BPE tokenizer, sampling with temperature/top-k/top-p, raw HTTP calls to three providers | [`llm.py`](agentcore/llm.py) |
| 2 | [Structured output and function calling](chapters/02_structured_output) | JSON extraction and repair, validate-and-retry, function calling by hand, tool schemas from type hints | [`parsing.py`](agentcore/parsing.py), [`tools.py`](agentcore/tools.py) |
| 3 | [The agent loop](chapters/03_agent_loop) | ReAct in about 100 lines; native tool-calling agent with traces and step limits | [`agent.py`](agentcore/agent.py) |
| 4 | [Tools](chapters/04_tools) | a safe calculator (no `eval`), a sandboxed code runner, workspace-confined file tools, Wikipedia search | [`builtin_tools.py`](agentcore/builtin_tools.py) |
| 5 | [Memory](chapters/05_memory) | buffer, summary and vector memory; hashing embeddings and cosine search | [`memory.py`](agentcore/memory.py) |
| 6 | [RAG as a tool](chapters/06_rag) | chunking, BM25, hybrid search with rank fusion, cited answers, agentic RAG | [`retrieval.py`](agentcore/retrieval.py), [`rag.py`](agentcore/rag.py) |
| 7 | [Planning and reflection](chapters/07_planning) | plan-and-execute; draft, critique, revise with rule-based checkers | [`planning.py`](agentcore/planning.py) |
| 8 | [Multi-agent systems](chapters/08_multi_agent) | agents as tools, manager and workers, debate, pipelines | [`multi_agent.py`](agentcore/multi_agent.py) |
| 9 | [MCP](chapters/09_mcp) | a Model Context Protocol server and client over stdio; use your tools from Claude Desktop | [`mcp.py`](agentcore/mcp.py) |
| 10 | [Evaluation](chapters/10_evaluation) | eval suites, failure categories, cost tracking, weighted kappa against human labels | [`evals.py`](agentcore/evals.py) |
| 11 | [Safety](chapters/11_safety) | prompt-injection detection, tool policies with human approval, redaction | [`safety.py`](agentcore/safety.py) |
| 12 | [Capstones](chapters/12_capstones) | four applications that combine the chapters | [`capstones/`](capstones) |

Each chapter folder has a `README.md` (theory and diagram), a `demo.py` that runs with the mock model
or a real one, and exercises.

## The agent loop in one picture

```mermaid
flowchart TD
    Q[Task] --> M{Model}
    M -->|tool calls| T[Run tools<br/>sandboxed, policy-checked]
    T -->|observations| M
    M -->|final answer| A[Answer + trace]
    M -.->|step limit| S[Stop safely]
```

```python
from agentcore import Agent, get_llm, tool

@tool
def attainment_level(percent_students: float) -> int:
    """NBA-style attainment level from the % of students who reached the target.

    percent_students: 0 to 100
    """
    return 3 if percent_students >= 70 else 2 if percent_students >= 60 else 1 if percent_students >= 50 else 0

agent = Agent(get_llm("ollama", "qwen3:8b"), [attainment_level])
result = agent.run("68% of students scored above 60% in CO3. What level is that?")
print(result.answer)
print(result.trace())
```

## Capstone: CO-PO mapper for NBA accreditation

### Use it without installing anything

Open **https://abhi1628.github.io/Agentic-AI-From-Scratch/** in Chrome, Edge or Firefox. The first visit takes about a minute while the browser
downloads Python (it runs inside the tab, compiled to WebAssembly); later visits open in seconds.
Syllabi, course files and marks are read in the browser and never uploaded. The web version uses the
offline rule engine; install the app (below) to add a language model.

### Windows quick start

1. On the repository page, click the green **Code** button, then **Download ZIP**, and unzip it
   (right-click the file, **Extract All**).
2. Open the unzipped folder and double-click **`run_mapper.bat`**.
   - If Windows shows "Windows protected your PC", click **More info**, then **Run anyway**.
   - If Python is not installed, the script opens the Python download page. Install it, ticking
     **"Add python.exe to PATH"** on the first screen, then double-click `run_mapper.bat` again.
3. The first run sets everything up (2 to 3 minutes, needs internet). The mapper then opens in your
   browser at `http://localhost:8501`. Keep the black window open while you work; close it to stop.

### For developers

```bash
cd capstones/copo_mapper
python -m pip install -r requirements.txt
streamlit run app.py                                # web app, works offline in "Rules only" mode
```

or from the command line:

```text
$ python -m copo map data/samples/CS301_data_structures_syllabus.txt --psos data/samples/psos_cse.json \
      --marks data/samples/CS301_marks.csv --qmap data/samples/CS301_question_map.csv \
      --compare data/samples/CS301_faculty_mapping.csv

                     PO1   PO2   PO3   PO4   PO5   PO6   PO7   PO8   PO9  PO10  PO11  PSO1  PSO2
CO1  L2 Understand     H     -     -     -     -     -     -     -     -     -     -     -     -
CO2  L3 Apply          H     L     -     -     -     -     -     -     -     -     -     L     L
CO3  L3 Apply          H     L     L     -     L     -     -     -     -     -     -     L     L
CO4  L3 Apply          H     L     -     -     -     -     -     -     -     -     -     H     L
CO5  L4 Analyze        -     H     -     L     -     -     -     -     -     -     -     L     -
CO6  L6 Create         L     L     H     -     H     -     -     -     -     -     -     H     L
Avg                 2.80  2.20  2.50  2.00  2.50     -     -     -     -     -     -  2.40  2.00

H = High (3), L = Low (2), - = not mapped. POs per CO: 2.5; PO cells filled: 23%; columns mapped by every CO: none

Agreement with faculty mapping:
exact agreement:       91%  (same H, L or blank)
mapped vs blank agree: 94%
weighted kappa:        0.88
```

High/Low is the default; `--scale 123` gives NBA's 3/2/1. The department tools work on your own files:

```bash
python -m copo audit course_files/*.docx            # NBA-style audit of the CO-PO section, across files
python -m copo remap course_files/DBMS.docx         # re-map a course file from its own COs
python -m copo rgpv All_Scheme_and_Syllabus.txt --code CD304   # pick a course from the syllabus book
```

What it does:

- **Syllabus in, course file out**: one CO per unit with Bloom levels rising through the course (or
  paste your own COs and get each verb checked), the CO-PO matrix that updates as you edit, and a
  unit-wise lecture plan (54 lectures by default, each with its CO and Bloom level).
- **Question papers from the same syllabus**: Mid Term 1 (Units 1 and 2), Mid Term 2 / PUT (Q1a to
  Q8b), three assignment questions per unit, and 10 MCQs per unit with answers, every question tagged with its
  CO and Bloom level, numerical where the topic is examined with numbers and a coding task where it is programming, with the Bloom's spread and
  marks per CO. Copy-ready text, including a Google Forms layout for the MCQs.
- **Both NBA PO frameworks**: the 11 POs of the SAR format from August 2024 (aligned with GAPC 2021,
  with knowledge-profile references) and the 12 POs of earlier SARs, plus your programme's PSOs.
- **Bloom's taxonomy checks** on every CO: level, action verbs, and the wording problems NBA
  evaluators raise (for example "understand" is not measurable).
- **Explainable mapping**: a transparent rule engine proposes every strength with its evidence; an
  optional LLM reviews it with retrieved PO statements and a mapping rubric. Strengths the CO's Bloom
  level cannot support are capped in code, whatever the model says.
- **A reviewer agent** flags over-mapping, unsupported professional-outcome mappings and vague
  justifications, and sends them back for correction.
- **Attainment** from a marks CSV (internal and external, direct and indirect), with configurable
  thresholds, levels and weights, PO attainment, and an action plan for COs below target.
- **Export** to an Excel workbook (drop-downs, colour coding and live average formulas) and a PDF report.
- **Agreement metrics** against an existing faculty mapping.
- **High/Low mapping with a sparsity policy**: no PO mapped by every CO, a cap on POs and PSOs per CO.
- **Course files and syllabus books** (command line): reads department course files (.docx) and audits their CO-PO
  section (missing rows, phantom COs, Bloom mismatches, one matrix copied into several courses), and
  splits a university scheme-and-syllabus book into courses you pick by code.

See the [capstone README](capstones/copo_mapper) for the method and a user guide.

## Repository layout

```text
agentcore/              the library you build, chapter by chapter (standard library only)
chapters/01..12/        theory notes, diagrams, demos and exercises
capstones/
  copo_mapper/          CO-PO mapper: copo/ package, Streamlit app, CLI, sample data
  research_assistant/   plan, search, write a cited brief
  data_analyst/         questions about a CSV answered with generated pandas code
  code_reviewer/        static checks, LLM review and a reflection pass
tests/                  offline tests for the library, every demo and the capstones
web/                    browser build of the CO-PO mapper (GitHub Pages)
run_mapper.bat          double-click launcher for Windows
```

### Publishing the web version (once)

The workflow `.github/workflows/pages.yml` builds and publishes the browser version on every push to
`main`. To switch it on: open the repository's **Settings**, click **Pages** in the left menu, and
under **Build and deployment** set **Source** to **GitHub Actions**. Then open the **Actions** tab,
click **web app**, and **Run workflow** (or push any change). After about a minute the site is live at
`https://<your-user>.github.io/<repository>/`.

**AI key for MCQs (optional).** MCQs and the "Improve the wording" button use an AI model; the rest
works without one. Get a free key at [console.groq.com](https://console.groq.com) (API Keys > Create
API Key). Then either open `https://<your-user>.github.io/<repository>/mask.html`, mask the key there
and paste the masked text into `MASKED_KEY` in `capstones/copo_mapper/copo/ai_config.py`, or add it
as a repository secret named `AI_API_KEY` (Settings > Secrets and variables > Actions), which is
masked into the published site only. Masking keeps the key out of plain sight, but anyone who
inspects the web app can recover it, so use a free key with no billing attached.

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
ruff check .
```

Tested on Python 3.10 to 3.13. CI runs the full suite on every push.

## License

MIT. See [LICENSE](LICENSE).

## Author

Prof. Abhishek Singh, Department of Computer Science and Engineering, Baderia Global Institute of
Engineering and Management. Email: abhisheksingh.cs@global.org.in

The CO-PO Mapper's COs, mappings and lecture plans are a starting point, not a final answer. Please
read them, adapt them to how you teach the course, and make them your own before they go into a
course file.
