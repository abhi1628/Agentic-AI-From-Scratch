# CO-PO Mapper

An agentic assistant for outcome-based education files in Indian engineering colleges. Upload a
syllabus and it writes one Course Outcome per unit with Bloom's levels that rise through the course,
maps the COs to POs and PSOs with a reason for every cell, builds a unit-wise lecture plan, writes question papers, and gives
you the Excel and PDF tables for the NBA Self Assessment Report. Prefer your own COs? Paste them: each
is checked for a measurable verb and mapped at once. Attainment from your marks is an optional extra.

It runs **fully offline with no model** (a transparent rule engine), and gets better judgement on
unusual COs and PSOs with a free local model (Ollama) or an API.

Built around how departments actually work:

- **One simple flow for teachers**: upload the syllabus (PDF, Word, text, a scanned PDF or phone
  photos of the pages, read inside the browser) or paste it, read the COs (edit any of them in
  place; the mapping updates as you type), check the lecture plan, download. No other files needed.
- **COs written unit by unit**: Unit 1 at Understand (L2), the middle units at Apply and Analyze, the
  last unit at Evaluate (L5) or Create (L6) for lab and project courses. The verb suits the content
  ("Implement" for algorithms, "Solve" for mathematical units) and each CO names the unit's main
  topics. All COs are shown together; to make Units 1 and 2 a single CO, write `1-2` in its Units
  column. Units are found whether the syllabus writes "Unit I", "UNIT-1", "Unit – II", "Module 1",
  "1." / "1)" / "I." numbered blocks, or has no headings at all.
- **Unit-wise lecture plan**: 54 lectures by default, shared out by the hours in the syllabus (or the
  number of topics), every topic in order, each lecture tagged with its CO and Bloom level. Change the
  total or any unit's count; the plan goes into the Excel and PDF.
- **Question papers**: Mid Term 1 (Q1-Q3 from Unit 1 at L2, L3, L3; Q4-Q6 from Unit 2 at L2, L3, L4;
  5 marks each, attempt any four), Mid Term 2 / PUT in the RGPV pattern (Q1a to Q8b, 7 marks each,
  Q1-Q5 one unit each, Q6-Q8 mixed, attempt any five), three assignment questions per unit (L2, L3,
  L4; L5 in the last unit), and 10 MCQs with answers per unit (50 for five units). Each question carries its CO and
  Bloom level. Topics usually examined with numbers (sorting, hashing, trees, shortest paths,
  scheduling, page replacement, K-maps, normalization, subnetting, CRC, COCOMO, regression...) get a
  numerical question with data; programming topics (classes, inheritance, exceptions, threads, linked
  lists...) get a coding task in the course's language; other topics get theory questions. "New set of questions" picks other
  topics and data. Every paper shows its Bloom's spread and marks per CO, copies as plain text, and
  goes into the Excel and PDF; the MCQs also copy in a Google Forms layout.
- **AI help (optional)**: correcting misread words in photographed syllabi, rewording the COs, writing
  the lecture topics, MCQs and "Improve the wording" use any OpenAI-compatible model (Groq by
  default, `openai/gpt-oss-120b`; retired models are swapped automatically) through a shared key kept masked in `copo/ai_config.py` or a GitHub secret, or a teacher's
  own key in Settings. If the key is missing, busy or refused, the offline questions stay.
- **High / Low mapping** by default (or NBA's 3/2/1). The engine reasons on 1 to 3, keeps 3 as High
  and 2 as Low, and drops slight links instead of writing them down.
- **Sparse by design**: no PO is mapped by every CO, at most 4 POs and 2 PSOs per CO, and every CO
  keeps at least one PO. The weakest links go first, and each removal is noted.
- **Reads your course files** (.docx): COs, PSOs, lab experiments and the existing matrix. It
  re-maps the course from its own COs and **audits** the CO-PO section the way an NBA evaluator
  would, across many files at once (it catches one matrix copied into several courses).
- **A Unit-to-CO table that fits how each teacher writes COs**: one CO per unit, one CO across
  several units (Units 1 and 2 -> CO1), or one unit feeding several COs. Tick it in the app, type
  `CO1: 1-2; CO2: 3`, or let the tool suggest it; course files supply it from their test tables.
- **Reads the university's scheme-and-syllabus book** (for example RGPV's, converted to text) and
  lets you pick a course by its code.

| Syllabus to COs and mapping in one page | Unit-wise lecture plan |
|---|---|
| ![Flow](../../docs/images/copo_flow.png) | ![Lecture plan](../../docs/images/copo_lecture_plan.png) |

| CO-PO matrix on the High/Low scale | Audit of course files (command line) |
|---|---|
| ![Mapping](../../docs/images/copo_mapping.png) | ![Audit](../../docs/images/copo_audit.png) |

| Course outcomes and Bloom's check | Attainment |
|---|---|
| ![COs](../../docs/images/copo_outcomes.png) | ![Attainment](../../docs/images/copo_attainment.png) |

| Agreement with a faculty mapping | PDF report |
|---|---|
| ![Compare](../../docs/images/copo_compare.png) | ![PDF](../../docs/images/copo_pdf_report.png) |

## Install and run

**No installation:** open the web version at https://abhi1628.github.io/Agentic-AI-From-Scratch/. It runs in the browser (stlite: Streamlit on
Pyodide), so files stay on your computer; it offers the rule engine only. **Windows:** double-click
[`run_mapper.bat`](../../run_mapper.bat) in the repository root (see the
[Windows quick start](../../README.md#windows-quick-start)).

From a terminal:

```bash
cd capstones/copo_mapper
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. Upload a syllabus (PDF, Word, text, a scanned PDF, or photos of the
pages), paste it, or press "Try an example". Photos and scans are read inside the browser; the app
then asks you to check the units for misread words. The first tab shows the units it found (correct them there if the file was read wrongly),
all the COs together and the CO-PO matrix; "Prefer your own COs?" below them takes your own. The other tabs
are Mapping details (the reason for each cell, checks, hand edits, comparison with an older mapping),
Lecture plan, Download and the optional Attainment. "Settings" at the top sets the PO version (11 or
12 POs), the High/Low or 3/2/1 scale and how selective the mapping is. The app maps to the POs only
until you paste your department's PSOs in "Add your department's PSOs" above the matrix; it then maps
every CO to them the same way.

Course-file audit, the university syllabus book and the other department tools stay on the command
line below; the web app is kept to what a teacher needs for one course.

Command line:

```bash
python -m copo map syllabus.pdf --psos psos.txt                                     # rules only
python -m copo map syllabus.pdf --psos psos.txt --provider ollama --model qwen3:8b  # with a local model
python -m copo map syllabus.pdf --marks marks.csv --qmap question_map.csv --survey survey.csv
python -m copo map syllabus.pdf --framework nba2015                                 # 12-PO framework
python -m copo bloom "Design and develop a hash table for a spell checker"
python -m copo explain outputs/CS301_mapping.json CO6 PO3                           # why is this cell High?
python -m copo map syllabus.pdf --scale 123 --dense                                 # NBA 3/2/1, no thinning
python -m copo map syllabus.pdf --lectures 45                                       # lecture plan of 45 (default 54)
python -m copo papers syllabus.pdf                                                  # question papers as text
python -m copo papers syllabus.pdf --ai --seed 2                                    # AI wording + 10 MCQs per unit
python -m copo mask-key                                                             # mask an AI key for ai_config.py

# department course files (.docx) and the university syllabus book
python -m copo audit course_files/*.docx              # audit one or many files
python -m copo remap course_files/DBMS.docx           # map the file's own COs; compare with its matrix
python -m copo rgpv All_Scheme_and_Syllabus.txt --list
python -m copo rgpv All_Scheme_and_Syllabus.txt --code "CD 603 (A)" --psos psos.txt
```

Mapping options for `map`, `remap` and `rgpv`: `--scale HL|123` (default HL), `--low 2|1` (the number
written for Low), `--max-pos 4`, `--max-psos 2`, `--dense` (turn thinning off), `--framework
nba2024|nba2015` (`remap` and `rgpv` default to the 12-PO framework that course files still use).

Outputs go to `outputs/`: `<code>_CO_PO.xlsx`, `<code>_CO_PO_report.pdf` and `<code>_mapping.json`.

## How it works

```mermaid
flowchart LR
    S[Syllabus] --> R[Reader agent]
    R -->|units, existing COs| W[CO writer agent]
    W -->|COs + Bloom levels| M[Mapper agent]
    K[(PO statements<br/>+ mapping rubric)] -->|retrieved per CO| M
    M -->|matrix + justifications| V[Reviewer agent]
    V -->|issues| M
    V --> A[Attainment tool]
    MK[marks.csv] --> A
    A --> X[Excel + PDF]
```

| Agent | Without a model | With a model |
|---|---|---|
| Reader | parses "UNIT I", "Module 2" layouts, course code, title, credits, course type, existing COs | extracts structure from unusual layouts |
| CO writer | cleans COs ("Students will be able to" removed), detects Bloom level, flags wording; drafts template COs from units | drafts COs from units, rewrites non-measurable COs, validated by the same checks |
| Mapper | rule engine: evidence from Bloom level, verbs, keywords and course type | reviews the rule mapping with PO statements and rubric passages retrieved for the CO |
| Reviewer | rule checks (below) with automatic fixes | adds an LLM critique; issues go back to the mapper |

### The mapping rules

For each CO and outcome, the engine collects evidence and each piece proposes a strength. The cell
gets the strongest proposal, capped by the CO's Bloom level, and the justification names the
evidence. Highlights (full rubric in [`copo/guidance.py`](copo/guidance.py), rules in
[`copo/rules.py`](copo/rules.py)):

| Outcome theme | 3 (substantial) | 2 (moderate) | 1 (slight) |
|---|---|---|---|
| Engineering knowledge (PO1) | Apply-level COs using fundamentals | Understand-level, or knowledge supporting analysis/design | Remember-level |
| Problem analysis (PO2) | Analyze-level verbs | Apply to defined problems; Evaluate; Create | analysis implied |
| Design (PO3) | Create-level design/develop verbs | implement/construct, or design verbs below Create | design choices touched |
| Investigation (PO4) | experiments, measurement, simulation at Analyze+ | performance comparison, testing; lab courses | data mentioned |
| Tools (PO5) | named tools, languages, simulators | implement/program/simulate; lab courses | tools mentioned |
| Society, environment, ethics | explicit mention at Analyze+ | explicit mention | |
| Team work, communication, project management, life-long learning | explicit team/presentation/cost-schedule work; project courses | documentation, emerging topics | lab batches, "project" alone, open-ended Create COs |

**Bloom caps**: Remember or Understand COs map at most 1 to problem analysis, design and
investigation; Remember COs never map to design or investigation. These caps are enforced in code
after the LLM step too.

**Bloom verbs**: the level comes from the verbs in action position. A leading adverb is skipped
("Skilfully demonstrate" is Apply), and participles after the main verb are not actions ("Demonstrate
OOP principles by designing classes, creating instances" is Apply, not Create).

**False friends**: phrases that contain an outcome's keyword but not its meaning are masked first:
"data management" or "concurrency management" is not project management, "social network graphs"
are not about society, "database integrity" is not professional ethics, "static members" are not
team members.

**Lab experiments**: in a theory+lab course, an experiment that shares content words with a CO adds
evidence for investigation and modern tools for that CO only, so a lab does not inflate every row.

**PSOs**: a PSO's short title ("Proficiency in Computer Systems: ...") decides which competency it
stands for (systems, software, mathematics, data, career); the CO's content must then hit that
competency's vocabulary.

### The Unit-to-CO table

Teachers organise COs differently, so the links between syllabus units and COs are many-to-many
and editable:

![Unit-to-CO table](../../docs/images/copo_units.png)

- **App**: the Course Outcomes tab has a Unit x CO tick table, a *Suggest links* button and a box
  for typed links (`CO1: 1-2; CO2: 3; CO3: 3,4`; Roman numerals and "I and II" work too).
- **CLI**: `--units "CO1: 1-2; CO2: 3"` or `--unit-map units.csv` (columns `Unit, Title, CO1, CO2, ...`
  with `x` where linked) on `map`, `remap` and `rgpv`. Links you do not give are suggested.
- **Course files**: `remap` reads the links from the unit and CO columns of the class-test and
  assignment tables ("Unit I and II" -> CO1, CO2). A paper spanning more than three units, such as the
  end-semester paper, is ignored because it does not say which unit builds which CO.
- **Suggestions** compare each CO with each unit's content, weighting words by how few units contain
  them (in a Deep Learning course "deep learning" appears in every unit and decides nothing). A CO
  gets every unit with at least half the overlap of its best unit, then every unit still uncovered
  goes to the CO it overlaps most.
- **Evidence**: the mapper reads the content of each CO's units. A unit can add evidence for modern
  tools (Apply and above), investigation (Analyze and above), and society, environment or ethics,
  at Low strength; for PSOs it only strengthens a link the CO itself points to. Units say what is
  taught, not what the student does, so they never decide a High on their own. On the five real
  course files this kept accuracy unchanged while adding unit-based justifications.
- **Checks**: the reviewer and the audit flag units no CO covers ("taught but never assessed through
  a CO"), COs linked to no unit, and links to units the syllabus does not have.
- **Exports**: a *Unit-CO map* sheet in Excel (with a units-per-CO count) and a table in the PDF.

### High/Low scale and sparsity

| Internal strength | 3/2/1 scale | High/Low scale |
|---|---|---|
| 3 substantial | 3 | High (3) |
| 2 moderate | 2 | Low (2, or 1 with `--low 1`) |
| 1 slight | 1 | not mapped |

Then the sparsity policy thins the matrix, in this order: a CO keeps its 4 strongest POs and 2
strongest PSOs (strength first, then how much independent evidence supports the link); a PO or PSO
column mapped by every CO loses its weakest link; no removal leaves a CO without a PO. Every removal
is recorded in the cell's evidence and in the matrix notes, and `explain` shows it.

### Reviewer checks

- CO wording: non-measurable verbs, missing action verb, several verbs at different levels, length
- strengths above the Bloom cap (auto-fixed)
- professional outcomes mapped at 2 or more in a theory course with no supporting words (auto-fixed)
- over-mapping (a CO mapped to more than 60% of POs), unmapped COs
- missing or generic justifications ("related to PO3")
- all cells 3, all COs at Remember/Understand, no CO mapped to PO1, duplicate COs
- a PO or PSO mapped by every CO; values that are not on the matrix's scale (for example a 1 on High/Low)

### Course-file audit

`python -m copo audit` reads the CO-PO section of each course file and reports:

| Check | Severity |
|---|---|
| a mapping row missing for a CO, or a row for a CO that does not exist | error |
| the file refers to a CO that is not defined (for example CO5 in a four-CO course) | error |
| the same CO-PO matrix in different courses | error |
| a CO with no PO | error |
| the Bloom level the file states differs from the level its verbs show | warning |
| CO wording: non-measurable verbs, several levels, length | warning |
| symbols outside the department's scale (M or 1 on a High/Low policy) | warning |
| a CO mapped to more than half the POs; a PO or PSO mapped by every CO | warning |
| High on problem analysis, design or investigation for a Remember/Understand CO | warning |
| a unit no CO covers, or a CO no unit teaches (from the test and assignment tables) | warning |
| PSOs listed but not mapped; 12 POs listed (NBA's SAR format from August 2024 has 11) | note |

The reader expects the common layout: a header table (subject, code, semester), "Program Outcomes"
and "PSO n:" lines, "Course Outcome" with `CO1 - ...` lines, the syllabus, a lab table with an
"Experiment" column, the "Mapping of Course Outcomes and Program Outcomes" table (numbers or
H/M/L) and an optional transposed PSO table and Bloom table.

### Attainment method

| Step | Default | Configurable |
|---|---|---|
| A student attains a CO with this share of the CO's marks | 60% | yes |
| Level 3 / 2 / 1 when this share of students attains it | 70% / 60% / 50% | yes |
| Direct attainment | 0.4 internal + 0.6 external (SEE) | yes |
| Final attainment | 0.8 direct + 0.2 course exit survey | yes |
| Target | level 2 | yes |
| PO attainment from the course | sum(mapping x CO attainment) / sum(mapping) | |

These defaults are common practice, not NBA rules; NBA lets each programme define its method. Set
them to your department's policy in the app or with `AttainmentConfig`.

## Input formats

**Marks** (`marks.csv`): one row per student, one column per question. Blank, `AB`, `-` or `NA` means
absent, and that student is left out of that CO's count.

```csv
student_id,CIE1_Q1,CIE1_Q2,CIE2_Q1,ASSIGN_1,SEE_TOTAL
22CS001,8,7.5,AB,9,64
```

**Question map** (`question_map.csv`): which CO each question assesses. Use `CO1;CO2` for a question
on two COs and `ALL` for an exam reported only as a total. Components whose name contains SEE, ESE,
external or university count as external; everything else is internal.

```csv
question,co,max_marks,component
CIE1_Q1,CO1,10,CIE1
SEE_TOTAL,ALL,100,SEE
```

**Course exit survey** (optional, `survey.csv`): `co,rating` with average ratings on a 1 to 5 scale.

**PSOs**: one per line in the app, or a text/JSON file for the CLI.

**Faculty mapping** (for comparison): `CO,PO1,...,PSO1,...` with `-` for blanks. The Export tab has templates.

## Accuracy: what to expect

**Measured on real course files.** Five real course files from one engineering department (12 POs, 4
PSOs, 23 COs, 368 cells) were mapped by the engine on the High/Low scale. Their own matrices could
not be used as ground truth: one matrix had been copied unchanged into four different courses, and
the other two mapped PO1, PO5 and PO12 from every CO. So a blind reference was written from the PO
statements and CO text alone, and frozen before any rule was tuned. Against it, after tuning with
general rules (false friends, participles, PSO titles; nothing course-specific):

| Measure | Result |
|---|---|
| cells where both agree on mapped vs not mapped | 90% |
| cells with the same value (High, Low or blank) | 88% |
| precision / recall of mapped links | 73% / 81% (F1 0.77) |
| POs per CO | 2.0 to 3.0 per course (the two dense faculty files: 5.0 and 6.2) |

Against the two dense faculty matrices, 85 to 86% of the links the engine makes are also in the
faculty's matrix; the faculty matrices have 1.6 to 2.4 times as many links. A reference written by one
person is still one opinion: the real test is a mapping your department agrees on, and the
Compare tab measures that.

**Robustness.** All 186 courses of a university scheme-and-syllabus book (every semester and branch in it)
were parsed and mapped without an error: 53 with the syllabus's own COs and 133 with drafted COs.
Every CO maps to at least one PO, with 2.4 POs per CO on average.

- On the two sample courses, the rule engine agrees with the example faculty mappings on 82 to 91%
  of cells on the High/Low scale (weighted kappa 0.82 to 0.88). Those faculty mappings were written
  for this repository, so treat the numbers as a demonstration of the
  method, not as validation. Run the Compare tab on your own department's mappings to measure it
  properly.
- The rules are weakest on **PSOs**, which are programme-specific prose: word overlap misses
  synonyms ("sorting" vs "algorithms"). This is where an LLM helps most.
- The PO statements are transcribed from the NBA SAR formats; check them against the SAR version
  your institution is assessed under.
- The tool drafts; faculty decide. Every cell can be edited in the app or in the Excel file, and
  edited cells are marked "faculty".

## Privacy

The web version runs entirely in the browser tab: the page and Python are downloaded from GitHub
Pages and a public CDN, and your files are read locally and never sent anywhere.

The two AI buttons on the Question papers tab are the exception: they send the course title, unit
topics and draft questions (never marks or names) to the AI service.

In Rules only and Ollama modes nothing leaves your computer. With an API provider, the COs and
syllabus are sent to that provider; marks are never sent to any model, because attainment is
computed in plain Python.

## Package layout

```text
copo/
  frameworks.py   NBA 2024 (11 POs) and 2015 (12 POs) statements, WK profile, PSO loading
  bloom.py        revised Bloom's taxonomy: verb levels, classifier, CO wording checks
  syllabus.py     PDF/DOCX/TXT reading and syllabus parsing
  model.py        CourseOutcome, Cell, CoPoMatrix (JSON save/load)
  guidance.py     the mapping rubric and its retrieval index (RAG)
  rules.py        the explainable rule engine and Bloom caps
  agents.py       reader, CO writer, mapper and reviewer agents; the review loop
  unitcos.py      one CO per unit (or group of units) with rising Bloom levels; checks pasted COs
  ocr.py          reads photos and scanned PDFs in the browser (Tesseract.js, pdf.js)
  lecture_plan.py unit-wise lecture plan (lectures per unit, topic, CO and Bloom level per lecture)
  papers.py       Mid Term 1, Mid Term 2 / PUT, assignments and MCQ blueprint; Bloom spread, text
  ai.py           OpenAI-compatible client for MCQs and question wording, with offline fallback
  ai_config.py    the shared AI key (masked), base URL and model
  keymask.py      masking for the shared key (same as web/mask.html)
  review.py       reviewer checks and automatic fixes
  attainment.py   CO and PO attainment
  compare.py      agreement with a faculty mapping (exact, presence, precision/recall, kappa)
  scale.py        High/Low and 3/2/1 scales
  sparsity.py     the sparsity policy (no full columns, POs/PSOs per CO)
  coursefile.py   course-file (.docx) reader and NBA-style audit
  rgpv.py         scheme-and-syllabus book reader (one syllabus per course code)
  units.py        the Unit-to-CO table: parsing, suggestion, checks, CSV
../../web/        build of the browser version (GitHub Pages); ../../run_mapper.bat for Windows
  export_excel.py, export_pdf.py
  pipeline.py     one-call workflow
  __main__.py     command line
app.py            Streamlit web app
data/samples/     two syllabi, PSOs, faculty mappings, synthetic marks
```
