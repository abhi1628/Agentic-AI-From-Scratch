# Changes

## 1.7.1 (2026-12-14)

- **Lecture titles say what is taught**: a syllabus line with a list in it is no longer cut into
  one-word lectures such as "Wind", "Water" or "Soil pollution". Each lecture keeps the line's
  context: "Soil pollution and Marine pollution: definition, causes, effects and control measures",
  "Remedies & alternatives for fossil fuels: wave, tidal and hydrogen", "Forest ecosystem:
  introduction, types, structure and function". A one-word item stays with the topic before it,
  and "its problems and concerns" joins the topic it belongs to.
- When a unit has spare lectures, a long list is first split into lectures of its own (each with
  its context) before practice lectures are added.
- The units table shows the topics as written (commas and semicolons kept), and the AI lecture
  writer gets them the same way and is told never to give a bare one-word title.
- 1 new test (163 in total).

## 1.7.0 (2026-12-14)

- **Photos and screenshots read properly**: small pictures are enlarged before reading (a 318-pixel
  wide screenshot went from random letters to readable text), transparent PNGs get a white
  background, and the reader's confidence is passed back. Misread headings such as "Moduie 1",
  "Modwie 3" or "Module2" are still recognised, and bullets that OCR turns into "=", "+" or "«" are
  removed.
- **Junk text never reaches the COs, plan or papers**: a readability check (share of real-looking
  words) rejects a picture that came out as random letters, with a plain message, and drops
  unreadable topics from a picture that is mostly fine.
- **AI as a backup** (with the shared or the teacher's own key): misread words in a photographed
  syllabus are corrected automatically (and the course code and title recovered); new buttons
  "Improve the CO wording with AI" (keeps each CO's units and Bloom level) and "Write the lecture
  topics with AI" (keeps each unit's number of lectures, one request per unit, with progress).
- **Better lecture plans without AI**: no more "(contd.)" copies or a pile of revision lectures. A
  unit opens with an introduction when there is room, every topic gets its lecture, spare lectures
  become practice that suits the topic (solved numerical problems, programs and worked examples,
  examples and applications, case study), and the unit ends with one revision lecture. A unit with
  only a title still gets a sensible sequence. Lectures are shared by the square root of each unit's
  topic count, so a unit listing many short items does not take twice the time.
- Coding questions only for programming courses (an environment course that mentions "function" no
  longer gets one); single-word list items ("Wind", "Solar") are not used as exam topics when the
  unit has better ones; a unit is "algorithmic" only with two different programming words.
- 3 new tests (162 in total).

## 1.6.4 (2026-12-14)

- **"etc." is no longer a topic**: the syllabus reader drops "etc.", "and so on", "e.g." and similar
  filler between commas, and trims it off the end of a topic, so the lecture plan, COs and question
  papers no longer show "Etc" as a lecture or question topic.
- 1 new test (159 in total).

## 1.6.3 (2026-12-13)

- **Exactly 10 MCQs per unit**: when the AI's answer for an item is unusable (a repeated option, a
  missing answer), that item is asked for again, up to two more times, and the new questions must
  differ from the ones already written. An answer given as the option's text instead of its letter is
  now understood. If a unit still ends short, the message names the unit and the count.

## 1.6.2 (2026-12-13)

- **10 MCQs per unit** (50 for a five-unit course), as the department asked: three at L1, four at L2
  and three at L3 in each unit, 1 mark each. They are written one unit at a time, with a progress bar,
  so each request stays inside the free tier's limits; when the service asks to wait a few seconds the
  app waits and tries again, and if a unit still fails the others are kept and the message names the
  unit to try again. The button shows the total ("Write 50 MCQs with AI"); the Google Forms text,
  Excel sheet and PDF carry all of them.

## 1.6.1 (2026-12-13)

- **MCQ button "error 404" fixed**: Groq shut down `llama-3.3-70b-versatile` and `llama-3.1-8b-instant`
  on 16 August 2026. A retired model name is replaced by its successor (`openai/gpt-oss-120b`), and if
  Groq still reports a missing model the next one in the list is tried. A Groq key (`gsk_...`) always
  goes to Groq. Error messages now include the service's reason. Wording requests go one paper at a
  time to stay inside the free tier's per-minute limit.
- **Coding questions** for programming subjects: topics such as classes and objects, constructors,
  inheritance, overloading and overriding, virtual and friend functions, interfaces, exceptions,
  strings, files, threads, collections, linked lists, stacks and queues get a "Write a program" task
  (in the course's language: C++, Java, Python, C, or "C++ or Java" for OOP courses), on the
  Apply-or-higher slots, each task once per paper. Type is now Theory, Numerical or Coding.
- **Long questions wrap**: each paper is shown as a readable table; editing moved to "Edit the
  questions, COs, levels or marks" below it (with taller rows).
- Quote marks around topics are removed ("'is a' relationship" becomes "is-a relationship").
- 3 new tests (158 in total).

## 1.6.0 (2026-12-13)

- **Question papers from the syllabus** (`copo/papers.py`, new "Question papers" tab):
  Mid Term 1 (three questions each from Units 1 and 2 at L2, L3, L3 / L2, L3, L4; 5 marks, attempt
  any four), Mid Term 2 / PUT (Q1a to Q8b, 7 marks each, Q1-Q5 one per unit, Q6-Q8 mixed, attempt any
  five), three assignment questions per unit, and 10 MCQs with answers. Every question carries its
  unit, CO and Bloom level. Topics usually examined with numbers get a numerical question with data
  (about 30 kinds: sorting, hashing, tree inserts, shortest paths, spanning trees, infix to postfix,
  recurrences, CPU scheduling, page replacement, Banker's algorithm, K-maps, sparse matrices,
  eigenvalues, Bayes, statistics, regression, confusion matrix, k-means, normalization, SQL,
  subnetting, CRC, Hamming code, COCOMO, function points, circuits); other numerical-looking topics get
  a numerical question with a note to add the values; the rest get theory questions with verbs that
  match the level. "New set of questions" picks other topics and data.
- Each paper shows its Bloom's spread and marks per CO, is editable in the app, copies as plain text,
  and is added to the Excel workbook (one sheet per paper) and the PDF. MCQs also copy in a Google
  Forms layout. `python -m copo papers` prints them; `map` writes `*_question_papers.txt`.
- **AI help, optional** (`copo/ai.py`): "Write 10 MCQs with AI" and "Improve the wording with AI" use
  any OpenAI-compatible service (Groq by default). Replies are checked (four distinct options, a valid
  answer, data kept in numericals) and anything unusable falls back to the offline question. A limit
  or refused key gives a plain message.
- **Shared key, masked**: paste a masked key into `copo/ai_config.py` (make it with
  `python -m copo mask-key` or the site's `mask.html`), or set the repository secret `AI_API_KEY`,
  which the Pages build masks into the published site only. Teachers can also enter their own key in
  Settings. Masking deters casual copying; it does not hide the key from someone who inspects the app.
- 13 new tests (155 in total).

## 1.5.1 (2026-12-11)

- **PSOs are the department's own**: the app starts with the POs only. "Add your department's PSOs",
  just above the mapping, takes PSO statements pasted one per line ("PSO1:" labels are removed;
  a theme heading such as "Proficiency in Computer Systems:" is kept for the mapper). Each CO is then
  mapped to them like the POs, and they appear in the matrix, Excel and PDF. No sample PSOs are filled in.
- 1 new test (142 in total).

## 1.5.0 (2026-12-11)

- **Syllabus from photos and scanned PDFs** (`copo/ocr.py`): upload one or more photos of the
  syllabus pages (JPG, PNG, WebP, BMP; select several at once, in page order) or a scanned PDF. The
  text is read inside the browser with Tesseract.js (pdf.js renders scanned PDF pages), with a
  progress bar; the picture is never uploaded anywhere. The libraries and the English model (about
  6 MB) download once from jsDelivr and are then cached. The text goes through the same syllabus
  reader, and the app asks the teacher to check the units table for misread words.
- Text PDFs are read as before; a PDF with almost no text is treated as a scan.
- Needs Streamlit 1.51 or newer for the desktop app (the web version already has it).
- 2 new tests (141 in total).

## 1.4.1 (2026-12-11)

- **All COs in one place**: the app lists every CO together with its Bloom level; an edit table and
  the "Prefer your own COs?" option sit below the list. The "write them for me / my own" switch and
  the "Units for each CO" box are gone; write `1-2` in a CO's Units column to cover two units.
- **Syllabus reader**: units numbered "1.", "1)" or "I." without the word Unit (as in RGPV syllabi),
  "Unit – II" with a dash, paragraphs with no headings, and a "CS305 Course Name" header line.
  Numbered objectives, references and experiment lists are not mistaken for units. A theory syllabus
  that also lists experiments is read as theory with lab.
- No CO is written for a unit with no content ("Apply unit 1 techniques..."); the app asks the
  teacher to check the units instead, and warns when only one unit was found.
- Generic unit titles ("Introduction") borrow their first real topic for the CO wording.
- "Read the pasted text" and "Use my COs" no longer stay greyed out right after a paste.
- 6 new tests (139 in total).

## 1.4.0 (2026-12-11)

A simpler app for teachers: upload the syllabus, and everything else follows.

- **One flow** on one page: upload or paste the syllabus -> one Course Outcome per unit -> the CO-PO
  matrix, which updates as soon as a CO is edited -> lecture plan -> download. The course-file,
  syllabus-book and sample sources are gone from the app (a "Try an example" button remains), and
  the Audit tab moved to the command line only. Settings sit in one panel at the top, so the app
  works on a phone.
- **Unit-wise COs** (`copo/unitcos.py`): Bloom levels rise from L2 Understand in Unit 1 to L5
  Evaluate in the last unit (L6 Create for lab and project courses or a design-led last unit). The
  verb suits the unit's content and each CO names its main topics. `1-2, 3, 4, 5` makes Units 1 and 2
  one CO. Run-on unit paragraphs, bracketed examples and "etc." lists are cleaned up.
- **Your own COs**: paste them one per line (numbering and "Students will be able to" are removed).
  Each gets its Bloom level, a plain suggestion when the verb is not measurable or too weak for its
  place in the course, and suggested units.
- **Lecture plan** (`copo/lecture_plan.py`): 54 lectures by default, shared out by the syllabus hours
  (or topic counts), every topic in order, longer topics get a second lecture and each unit ends with
  revision when there is time. Each lecture carries its CO and Bloom level. Change the total, any
  unit's count, a topic or a CO. A Lecture Plan sheet in Excel, a table in the PDF, a CSV download,
  and `--lectures N` on the CLI.
- The units table can be corrected in the app when a file was read wrongly.
- Authorship: a footer with the author's name, department, institution and email in the app, the
  loading screen and every PDF page (`copo/credits.py`); the LICENSE names the author.
- A short, friendly note under the title (and on the Download tab) asks teachers to read and adapt
  the generated COs, mappings and lecture plans rather than copy them as they are.
- The web version's loading screen shows a progress bar and "Preparing the mapper" instead of the
  loader's technical messages.
- 23 new tests (133 in total), including a run of the whole app flow.

## 1.3.0 (2026-12-11)

For teachers who are not programmers:

- **Web version** at https://abhi1628.github.io/Agentic-AI-From-Scratch/: the same app running in the browser with stlite (Streamlit on
  Pyodide). Nothing to install; files never leave the computer; rule engine only.
  `web/build_site.py` builds it and `.github/workflows/pages.yml` publishes it on every push.
- **`run_mapper.bat`**: double-click on Windows to set up (first run) and start the app locally; it
  guides the user to install Python if needed.
- README: an "open in your browser" link, a Windows quick start, and the steps to enable Pages.
- The app suggests the Unit-to-CO table when mapping if nobody filled it in.
- CI uses actions/checkout@v5 and actions/setup-python@v6 (Node 24).
- 2 new tests (110 in total).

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
