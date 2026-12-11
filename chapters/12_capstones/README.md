# Chapter 12: Capstones

The capstones combine every chapter into working applications. They live in
[`capstones/`](../../capstones):

| Capstone | What it does | Chapters it uses |
|---|---|---|
| [CO-PO Mapper](../../capstones/copo_mapper) (main) | Reads a syllabus, writes or cleans COs with Bloom's levels, maps them to NBA POs and PSOs with justifications, reviews the matrix, computes CO and PO attainment from marks, exports Excel and PDF, and has a web app | all twelve |
| [Research assistant](../../capstones/research_assistant) | Plans sub-questions, searches Wikipedia and local notes, writes a cited brief | 3, 4, 6, 7 |
| [Data analysis agent](../../capstones/data_analyst) | Answers questions about a CSV by writing and running pandas code | 3, 4, 11 |
| [Code review agent](../../capstones/code_reviewer) | Reviews a Python file with static checks plus an LLM, with a reflection pass | 2, 4, 7 |

## How the CO-PO mapper maps to the chapters

```mermaid
flowchart LR
    S[Syllabus PDF/DOCX] --> R["Reader agent<br/>ch2 structured output"]
    R --> W["CO writer<br/>ch7 reflection, Bloom's"]
    W --> M["Mapper agent<br/>ch6 RAG over PO statements + rubric"]
    M --> V["Reviewer agent<br/>ch7 critique, ch8 pipeline loop"]
    V -->|issues| M
    V --> A["Attainment tool<br/>ch4 tools"]
    A --> X["Excel + PDF"]
    M -.-> E["Evaluation vs faculty<br/>ch10"]
    T["MCP server<br/>ch9"] -.-> W
```

Run the main capstone:

```bash
cd capstones/copo_mapper
python -m copo map data/samples/CS301_data_structures_syllabus.txt --psos data/samples/psos_cse.json \
    --marks data/samples/CS301_marks.csv --qmap data/samples/CS301_question_map.csv
streamlit run app.py
```
