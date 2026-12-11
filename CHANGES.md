# Changes

## 1.2.0 (2026-12-11)

- **Unit-to-CO table** (`copo/units.py`): many-to-many links between syllabus units and COs, so one CO
  can cover several units and one unit can feed several COs. Edit it as a tick table in the app, type
  `CO1: 1-2; CO2: 3`, pass `--units` or `--unit-map units.csv` on the CLI, or let the tool suggest it
  (content overlap weighted by how rare a word is across units).
- Course files: unit-to-CO links are read from the unit and CO columns of class-test and assignment
  tables; syllabi written as "Unit-I" headings followed by paragraphs are now read.
- The mapper uses each CO's unit content as supporting evidence (tools, investigation, society,
  environment, ethics; PSO links the CO points to). Units never decide a High on their own.
- Reviewer and audit: units no CO covers, COs no unit teaches, links to units that do not exist.
- Exports: a Unit-CO map sheet in Excel and a table in the PDF.
- Fix: the syllabus reader no longer lets the last unit run into the Course Outcomes list.
- 5 new tests (108 in total).

## 1.1.0 (2026-12-11)

The CO-PO mapper, calibrated on real department course files.

- **High/Low scale** (`copo/scale.py`), the new default. The engine still reasons on 1 to 3; 3 becomes
  High, 2 becomes Low (written as 2, or 1 with `--low 1`), and slight links are dropped. `--scale 123`
  keeps NBA's 3/2/1.
- **Sparsity policy** (`copo/sparsity.py`), on by default: at most 4 POs and 2 PSOs per CO, no PO or PSO
  mapped by every CO, every CO keeps at least one PO. Each removal is recorded and explained.
- **Course-file reader and audit** (`copo/coursefile.py`): reads department course files (.docx), and
  audits the CO-PO section: missing or extra mapping rows, references to COs that do not exist,
  stated vs detected Bloom levels, symbols outside the scale, over-mapping, full columns, High on
  analysis/design for Understand-level COs, and one matrix copied into several courses.
- **Syllabus-book reader** (`copo/rgpv.py`): splits a university scheme-and-syllabus text (RGPV layout)
  into one syllabus per course, with units, COs and lab experiments; find a course by code.
- **CLI**: `audit`, `remap`, `rgpv`; `--scale`, `--low`, `--max-pos`, `--max-psos`, `--dense` on `map`.
- **App**: start from a course file or the syllabus book, scale and sparsity settings in the sidebar,
  density metrics on the Mapping tab, precision and recall on the Compare tab, a new Audit tab.
- **Rules**:
  - Bloom: a leading adverb is skipped ("Skilfully demonstrate"), and participles after the main verb
    are not counted as actions.
  - "False friends" are masked before keyword matching: data/concurrency management, social network,
    database integrity, static members, and similar.
  - Understand-level COs map High to engineering knowledge; Evaluate-level COs map High to problem
    analysis; performance parameters and hyperparameters count as investigation.
  - Lab experiments add evidence only for the COs they match (new course type `theory+lab`).
  - PSOs are matched by the competency their title names (systems, software, mathematics, data, career).
- **Reviewer**: flags PO/PSO columns mapped by every CO and values that are not on the matrix's scale.
- **Exports**: Excel drop-downs and legend follow the scale; the PDF shows H and L.
- **Compare**: precision and recall of mapped links; a 3/2/1 faculty sheet is collapsed before it is
  compared with a High/Low matrix.
- 14 new tests (103 in total).

## 1.0.0 (2026-12-09)

First release: `agentcore` library, 12 chapters, four capstones including the CO-PO mapper.
