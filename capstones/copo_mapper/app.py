"""CO-PO Mapper web app.

    pip install -r requirements.txt
    streamlit run app.py

One flow for teachers: upload or paste the syllabus -> one CO per unit is written with rising Bloom
levels (or paste your own) -> the CO-PO mapping updates as you edit -> a unit-wise lecture plan ->
download Excel and PDF. Works fully offline with the rule engine; a model is optional.
"""

from __future__ import annotations

import html
import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from copo import ai  # noqa: E402
from copo import papers as qp  # noqa: E402
from copo.agents import MapperAgent, ReaderAgent, ReviewerAgent, explain_cell, review_loop  # noqa: E402
from copo.attainment import AttainmentConfig, compute, read_marks, read_question_map, read_survey  # noqa: E402
from copo.compare import compare, read_matrix_csv  # noqa: E402
from copo.credits import AFFILIATION, AUTHOR, CAUTION, EMAIL, YEAR  # noqa: E402
from copo.export_excel import write_excel  # noqa: E402
from copo.export_pdf import write_pdf  # noqa: E402
from copo.frameworks import FRAMEWORKS, get_framework, parse_psos  # noqa: E402
from copo.lecture_plan import (  # noqa: E402
    DEFAULT_TOTAL,
    Lecture,
    allocate,
    make_plan,
    plan_from_titles,
    to_csv,
    unit_summary,
)
from copo.model import CoPoMatrix, Course, CourseOutcome  # noqa: E402
from copo.ocr import IMAGE_TYPES, make_job, needs_ocr, readable, tidy  # noqa: E402
from copo.ocr import reader as ocr_reader  # noqa: E402
from copo.review import review  # noqa: E402
from copo.scale import Scale  # noqa: E402
from copo.sparsity import SparsityPolicy, density  # noqa: E402
from copo.syllabus import Syllabus, Unit, _split_topics, read_text  # noqa: E402
from copo.unitcos import (  # noqa: E402
    advice,
    rising_levels,
    split_statements,
    top_level,
    unit_cos,
)
from copo.units import parse_unit_list, suggest  # noqa: E402

from agentcore.llm import AnthropicLLM, OllamaLLM, OpenAICompatLLM  # noqa: E402

SAMPLES = HERE / "data" / "samples"
EXAMPLE = SAMPLES / "CS301_data_structures_syllabus.txt"
# In the browser version (stlite on GitHub Pages) Python runs in the tab itself: no installation, files
# stay on the teacher's computer, and only the offline rule engine is offered.
IN_BROWSER = sys.platform == "emscripten"
CELL_COLORS = {3: ("#1B7837", "white"), 2: ("#7FBF7B", "black"), 1: ("#D9F0D3", "black")}
LABEL_COLORS = {"H": CELL_COLORS[3], "L": CELL_COLORS[2], "3": CELL_COLORS[3], "2": CELL_COLORS[2], "1": CELL_COLORS[1]}
TYPES = ["theory", "theory+lab", "lab", "project"]
TYPE_NAMES = {"theory": "Theory", "theory+lab": "Theory with lab", "lab": "Lab only", "project": "Project"}

st.set_page_config(page_title="CO-PO Mapper", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; max-width: 1400px;}
      h1 {color: #1F3A5F; margin-bottom: 0;}
      .subtitle {color: #555; margin-top: 0; margin-bottom: 0.8rem;}
      table.paper {width: 100%; border-collapse: collapse; font-size: 0.93rem; margin-bottom: 0.8rem;}
      table.paper th {background: #F2F5F9; color: #1F3A5F; text-align: left; padding: 6px 8px;
                      border-bottom: 2px solid #c9d3df;}
      table.paper td {padding: 6px 8px; border-bottom: 1px solid #e3e8ef; vertical-align: top;
                      white-space: normal; word-break: break-word;}
      table.paper td.q {width: 70%;}
      .caution {background: #F2F5F9; border-left: 4px solid #1F3A5F; padding: 0.55rem 0.9rem; color: #33404F;
                font-size: 0.93rem; border-radius: 4px; margin-bottom: 0.8rem;}
      .footer {text-align: center; color: #6B7480; font-size: 0.85rem; margin-top: 2.5rem; padding-top: 0.8rem;
               border-top: 1px solid #E3E8EF; line-height: 1.5;}
      .footer a {color: #1F3A5F;}
      .step {color: #1F3A5F; font-weight: 700; font-size: 1.15rem; margin: 0.6rem 0 0.2rem 0;}
      div[data-testid="stMetricValue"] {color: #1F3A5F;}
    </style>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state
for key, value in {"syllabus": None, "cos": [], "matrix": None, "matrix_sig": None, "issues": [], "attainment": None,
                   "log": [], "editor_v": 0, "upload_id": None, "lectures": [], "lec_sig": None,
                   "papers": [], "pap_sig": None, "lec_v": 0, "lec_note": "", "co_note": "", "pap_seed": 0, "pap_v": 0, "mcqs": [], "ai_note": ""}.items():
    ss.setdefault(key, value)


def log(msg: str) -> None:
    ss.log.append(msg)


def step(text: str) -> None:
    st.markdown(f'<p class="step">{text}</p>', unsafe_allow_html=True)


st.title("CO-PO Mapper")
st.markdown(
    '<p class="subtitle">Upload your syllabus. Course Outcomes with Bloom\'s levels, the CO-PO mapping, a '
    "lecture plan and question papers (Mid Term 1, Mid Term 2 / PUT, assignments, MCQs) are ready in seconds, "
    "and you can change anything.</p>",
    unsafe_allow_html=True,
)
st.markdown(f'<div class="caution">{CAUTION}</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- settings

with st.expander("Settings: PO version and mapping scale (the defaults suit most NBA files)"):
    a, b = st.columns(2)
    with a:
        fw_key = st.radio(
            "Programme Outcomes",
            list(FRAMEWORKS),
            format_func=lambda k: {"nba2024": "NBA 2024 onwards (11 POs)", "nba2015": "NBA up to 2023 (12 POs)"}[k],
            help="NBA's SAR format from August 2024 uses 11 POs. Older files use 12.",
        )
        scale_kind = st.radio("Mapping scale", ["HL", "123"],
                              format_func=lambda k: {"HL": "High / Low", "123": "3 / 2 / 1"}[k], horizontal=True)
        low_value = 2
        if scale_kind == "HL":
            low_value = st.radio("Number written for Low", [2, 1], horizontal=True,
                                 help="Used in averages and attainment. Most High/Low files write Low as 2.")
        sparse = st.checkbox("Keep the mapping selective", value=True,
                             help="No PO is mapped by every CO, and each CO maps only its strongest POs.")
        policy = None
        if sparse:
            c1, c2 = st.columns(2)
            policy = SparsityPolicy(max_pos=c1.number_input("Most POs per CO", 1, 12, 4),
                                    max_psos=c2.number_input("Most PSOs per CO", 0, 4, 2))
    with b:
        providers = ["Rules only (offline, free)", "Ollama (local, free)", "OpenAI-compatible API", "Anthropic API"]
        provider = providers[0]
        llm = None
        if not IN_BROWSER:
            provider = st.selectbox("Model (optional)", providers,
                                    help="Rules only needs nothing else and gives the same answer every time.")
            if provider.startswith("Ollama"):
                llm = OllamaLLM(st.text_input("Ollama model", "qwen3:8b"), host=st.text_input("Ollama host", "http://localhost:11434"))
            elif provider.startswith("OpenAI"):
                base, model = st.text_input("Base URL", "https://api.openai.com/v1"), st.text_input("Model name", "")
                key = st.text_input("API key", type="password")
                llm = OpenAICompatLLM(model, base_url=base, api_key=key) if model else None
            elif provider.startswith("Anthropic"):
                model, key = st.text_input("Model name", "claude-haiku-5-5"), st.text_input("API key", type="password")
                llm = AnthropicLLM(model, api_key=key) if key else None
        st.text_input("Your own AI key for MCQs (optional)", type="password", key="own_ai_key",
                      help="Only needed if the shared key is busy or missing. A free Groq key works "
                           "(console.groq.com > API Keys). It stays in this browser tab.")
    st.caption("Everything runs in your browser: your files never leave this computer. Only the AI buttons on the "
               "Question papers tab send the syllabus topics to the AI service." if IN_BROWSER
               else "In Rules only or Ollama mode nothing leaves this computer.")

psos = parse_psos(ss.get("psos_text", ""))  # the box is drawn just above the mapping
scale = Scale(scale_kind, low_value)
framework = get_framework(fw_key, psos)


# --------------------------------------------------------------------------- state helpers


def unit_numbers() -> list[int]:
    return [u.number for u in ss.syllabus.units] if ss.syllabus else []


def unit_texts() -> dict[int, str]:
    return {u.number: u.text for u in ss.syllabus.units} if ss.syllabus else {}


def write_cos() -> None:
    """One CO per unit, rising Bloom levels."""
    ss.cos = unit_cos(ss.syllabus)
    ss.co_source = "auto"
    ss.editor_v += 1


def use_own(statements: list[str]) -> None:
    cos = [CourseOutcome.make(f"CO{i}", t) for i, t in enumerate(statements, 1)]
    links = suggest(cos, unit_texts()) if unit_texts() else {}
    for c in cos:
        c.units = list(links.get(c.id, []))
    ss.cos = cos
    ss.co_source = "own"
    ss.editor_v += 1


def load(s: Syllabus) -> None:
    ss.syllabus = s
    ss.attainment, ss.lectures, ss.lec_sig = None, [], None
    ss.co_note, ss.lec_note = "", ""
    for k in [k for k in ss if str(k).startswith(("lec_units", "lec_table", "units_editor"))]:
        del ss[k]
    write_cos()


def unit_rows(df: pd.DataFrame) -> list[tuple]:
    """The units table in a form that ignores dtype changes (8 vs 8.0, None vs NaN)."""
    def clean(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip()

    return [tuple(clean(r[c]) for c in ("Unit", "Title", "Topics", "Hours")) for _, r in df.iterrows()]


def read_upload_text(up) -> str:
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
        f.write(up.getvalue())
    return read_text(f.name)


# --------------------------------------------------------------------------- tabs

tabs = st.tabs(["1. Syllabus and COs", "2. Mapping details", "3. Lecture plan", "4. Question papers", "5. Download",
               "6. Attainment (optional)"])

with tabs[0]:
    step("Step 1. Your syllabus")
    up_col, paste_col = st.columns([1, 1])
    with up_col:
        ups = st.file_uploader(
            "Upload the syllabus: PDF, Word, text, or photos of the pages", key="syl_up", accept_multiple_files=True,
            type=["pdf", "docx", "txt", "md"] + IMAGE_TYPES,
            help="Photos and scanned PDFs are read inside your browser. For several photos, select them all at "
                 "once, in page order.")
        if ups and ss.upload_id != tuple((u.name, u.size) for u in ups):
            ss.upload_id = tuple((u.name, u.size) for u in ups)
            ss.ocr_job = None
            images = [u for u in ups if u.name.rsplit(".", 1)[-1].lower() in IMAGE_TYPES]
            try:
                if images:
                    ss.ocr_job = make_job([(u.name, u.getvalue()) for u in images])
                else:
                    text = read_upload_text(ups[0])
                    if needs_ocr(ups[0].name, text):  # a scanned PDF has pictures of text, not text
                        ss.ocr_job = make_job([(ups[0].name, ups[0].getvalue())])
                    else:
                        load(ReaderAgent(llm, log).read(text, is_text=True))
            except Exception as exc:  # noqa: BLE001 - tell the teacher in plain words
                st.error(f"Could not read this file ({exc}). Copy the syllabus text and paste it on the right instead.")
        job = ss.get("ocr_job")
        if job:
            result = ocr_reader()(data=job, key="ocr_reader", on_text_change=lambda: None)
            got = result.text if result is not None else None
            if isinstance(got, dict) and got.get("id") == job["id"]:
                ss.ocr_job = None
                if got.get("error"):
                    st.error("The text could not be read from the picture. Try a sharper, straight photo in good light, "
                             "or paste the text instead.")
                else:
                    text, conf = tidy(got.get("text", "")), int(got.get("confidence") or 0)
                    ss.ocr_note = "read"
                    cfg_ocr = ai.get_config(ss.get("own_ai_key", ""))
                    if cfg_ocr and (conf < 88 or readable(text) < 0.92):  # AI corrects the misread words
                        try:
                            with st.spinner("Correcting misread words with AI..."):
                                text = ai.clean_ocr(cfg_ocr, text)
                            ss.ocr_note = "ai"
                        except Exception as exc:  # noqa: BLE001 - the text as read is still usable
                            log(f"AI correction skipped: {exc}")
                    if readable(text) < 0.6:  # junk: never let it reach the COs, plan or papers
                        ss.ocr_note = False
                        st.error("This picture could not be read clearly (the text came out as random letters). "
                                 "Please upload a sharper photo or a PDF/Word copy, or paste the syllabus text "
                                 "on the right." + ("" if cfg_ocr else " With an AI key in Settings, misread "
                                                                       "words are also corrected."))
                    else:
                        s_ocr = ReaderAgent(llm, log).read(text, is_text=True)
                        for u in s_ocr.units:
                            u.topics = [t for t in u.topics if readable(t) >= 0.5]
                        load(s_ocr)
                        st.rerun()
        if ss.get("ocr_note") and ss.syllabus:
            st.info(("This syllabus was read from a picture and misread words were corrected with AI. "
                     if ss.ocr_note == "ai" else "This syllabus was read from a picture. ")
                    + "Open \"Units found\" below and check the units and topics; fix any misread words there.")
        if st.button("No syllabus at hand? Try an example", key="example"):
            ss.upload_id, ss.ocr_job, ss.ocr_note = None, None, False
            load(ReaderAgent(llm, log).read(EXAMPLE.read_text(encoding="utf-8"), is_text=True))
    with paste_col:
        pasted = st.text_area("...or paste the syllabus text", height=110, key="paste",
                              placeholder="UNIT I  Introduction: ...\nUNIT II  ...")
        if st.button("Read the pasted text", key="read_paste"):  # not disabled: a paste commits only on blur
            if pasted.strip():
                ss.ocr_note = False
                load(ReaderAgent(llm, log).read(pasted, is_text=True))
            else:
                st.warning("Paste the syllabus into the box first.")

    s: Syllabus | None = ss.syllabus
    if not s:
        st.info("Upload or paste a syllabus to begin. The app finds the units (Unit I, Unit 2, Module 3...) and "
                "writes one Course Outcome for each.")
    else:
        c1, c2, c3 = st.columns([1, 2, 1])
        s.code = c1.text_input("Course code", s.code)
        s.title = c2.text_input("Course name", s.title)
        s.course_type = c3.selectbox("Course type", TYPES, TYPES.index(s.course_type) if s.course_type in TYPES else 0,
                                     format_func=TYPE_NAMES.get,
                                     help="Lab and project courses may also map to investigation, tools and teamwork.")
        ss.course = Course(s.code, s.title, s.course_type, "", "", "")

        with st.expander(f"Units found: {len(s.units)} (open to check or correct them)",
                         expanded=len(s.units) <= 1):
            st.caption("Fix a title or topic here if the file was read wrongly. Separate topics with commas or semicolons. "
                       "Add a row for a missing unit.")
            udf = pd.DataFrame([{"Unit": u.number, "Title": u.title, "Topics": u.body or "; ".join(u.topics),
                                 "Hours": u.hours}
                                for u in s.units])
            edited_units = st.data_editor(
                udf, hide_index=True, width="stretch", num_rows="dynamic", key=f"units_editor_{ss.editor_v}",
                column_config={"Unit": st.column_config.NumberColumn(width=60, min_value=1, step=1),
                               "Title": st.column_config.TextColumn(width=260),
                               "Topics": st.column_config.TextColumn(width=700),
                               "Hours": st.column_config.NumberColumn(width=70, min_value=0, step=1)},
            )
            new_units = []
            unchanged = unit_rows(edited_units) == unit_rows(udf)
            for _, r in ([] if unchanged else edited_units.iterrows()):
                if pd.isna(r["Unit"]) and not str(r["Title"] or "").strip():
                    continue
                n = int(r["Unit"]) if not pd.isna(r["Unit"]) else len(new_units) + 1
                written = str(r["Topics"] or "").strip()
                written = "" if written == "nan" else written
                topics = _split_topics(written)
                hours = int(r["Hours"]) if not pd.isna(r["Hours"]) and r["Hours"] else None
                new_units.append(Unit(n, str(r["Title"] or f"Unit {n}"), topics, hours, written))
            if not unchanged and new_units:
                s.units = new_units
                if ss.get("co_source", "auto") == "auto":
                    write_cos()
                st.rerun()

        step("Step 2. Course Outcomes")
        if not ss.cos:
            st.warning("No units with content were found, so no COs could be written. Open \"Units found\" above and "
                       "type the units (one row each, with a title and topics), or paste the syllabus with each unit "
                       "starting on a new line as Unit 1, Unit II or 1.")
        else:
            if len(s.units) == 1:
                st.warning("Only one unit was found. If the syllabus has more, start each unit on a new line with "
                           "Unit 1, Unit II or 1., or add the units in \"Units found\" above.")
            own_cos = ss.get("co_source") == "own"
            expected = rising_levels(len(ss.cos), top_level(s, s.units[-1:]))
            notes = [advice(c.statement, expected[i] if own_cos else None) for i, c in enumerate(ss.cos)]
            st.caption(("Your COs" if own_cos else "One CO for each unit, with Bloom's levels rising through the "
                        "course. Read them: they are good drafts, not final wording.")
                       + " The mapping below updates whenever a CO changes.")
            with st.container(border=True):
                st.markdown("\n".join(
                    f"- **{c.id}** ({c.bloom_tag}; Unit {', '.join(map(str, c.units)) or '?'}): {c.statement}"
                    + (f"  \n  :orange[Suggestion: {n}]" if n else "")
                    for c, n in zip(ss.cos, notes, strict=False)))
            cfg_co = ai.get_config(ss.get("own_ai_key", ""))
            if cfg_co and not own_cos:
                if st.button("Improve the CO wording with AI", key="co_ai",
                             help="Keeps each CO's units and Bloom level; rewrites the sentence in exam-ready terms."):
                    try:
                        with st.spinner("Asking the AI model..."):
                            ss.cos = ai.write_cos(cfg_co, s, ss.cos)
                        ss.co_source, ss.co_note = "ai", "The COs were reworded with AI. Read them before use."
                        ss.editor_v += 1
                    except Exception as exc:  # noqa: BLE001 - the offline COs stay
                        ss.co_note = f"warn:{exc}"
                    st.rerun()
            if ss.co_note:
                (st.warning if ss.co_note.startswith("warn:") else st.success)(ss.co_note.removeprefix("warn:"))
            covered = {n for c in ss.cos for n in c.units}
            missing = [n for n in unit_numbers() if n not in covered]
            if missing:
                st.warning(f"Unit {', '.join(map(str, missing))} is not covered by any CO. Add it in a CO's Units "
                           "column below.")

            with st.expander("Edit a CO: change its wording or the units it covers"):
                st.caption("Click a cell to edit it. To cover two units with one CO, write 1-2 in its Units column "
                           "and delete the other row (tick it, then press the bin icon). Change the first verb to "
                           "change the Bloom level.")
                rows = [{"CO": c.id, "Units": ", ".join(map(str, c.units)), "Course Outcome": c.statement,
                         "Bloom level": c.bloom_tag} for c in ss.cos]
                edited = st.data_editor(
                    pd.DataFrame(rows), hide_index=True, width="stretch", num_rows="dynamic",
                    key=f"co_editor_{ss.editor_v}",
                    column_config={
                        "CO": st.column_config.TextColumn(width=55, disabled=True),
                        "Units": st.column_config.TextColumn(width=70, help="Units this CO covers, e.g. 1-2"),
                        "Course Outcome": st.column_config.TextColumn(width=760, help="Start with one action verb."),
                        "Bloom level": st.column_config.TextColumn(width=120, disabled=True),
                    },
                )
                new = []
                for _, r in edited.iterrows():
                    text = str(r["Course Outcome"] or "").strip()
                    if text and text != "nan" and text != "None":
                        new.append(CourseOutcome.make(f"CO{len(new) + 1}", text, parse_unit_list(str(r["Units"] or ""))))
                if [(c.statement, c.units) for c in new] != [(c.statement, c.units) for c in ss.cos]:
                    ss.cos = new
                    ss.editor_v += 1
                    st.rerun()
                if own_cos and st.button("Go back to one CO per unit", key="rewrite"):
                    write_cos()
                    st.rerun()

        own_label = "Prefer your own COs? Write or paste them here"
        if s.outcomes:
            own_label += f" (the syllabus lists {len(s.outcomes)} COs; they are filled in)"
        with st.expander(own_label):
            prefill = "\n".join(s.outcomes) if s.outcomes else ""
            own = st.text_area("One CO per line. Numbering such as \"CO1:\" and \"Students will be able to\" is removed.",
                               prefill, height=150, key="own_text", placeholder="Explain the ...\nApply ...\nDesign ...")
            if st.button("Use my COs", type="primary", key="use_own"):
                if split_statements(own):
                    use_own(split_statements(own))
                    st.rerun()
                st.warning("Type or paste at least one CO first.")
            st.caption("Each CO gets its Bloom level, a suggestion when its verb is not measurable or is weak for "
                       "its place in the course, and the units it most likely covers.")


# --------------------------------------------------------------------------- mapping (always up to date)


def signature() -> str:
    c = ss.get("course")
    return repr((fw_key, tuple(psos), scale_kind, low_value, policy and (policy.max_pos, policy.max_psos),
                 c and (c.code, c.title, c.course_type), [(x.id, x.statement, tuple(x.units)) for x in ss.cos],
                 sorted(unit_texts().items()), provider, llm is not None))


def run_mapping() -> None:
    ss.log = []
    labs = list(getattr(ss.syllabus, "experiments", []) or [])
    course = ss.get("course") or Course("", "")
    mapper = MapperAgent(framework, llm, log, scale=scale, lab_experiments=labs, unit_texts=unit_texts())
    m = mapper.map(course, ss.cos)
    ss.issues = review_loop(m, mapper, ReviewerAgent(llm, log), rounds=2, log=log, sparsity=policy)
    ss.matrix, ss.matrix_sig, ss.attainment = m, signature(), None


def styled_matrix(m: CoPoMatrix) -> pd.io.formats.style.Styler:
    df = pd.DataFrame({o.id: [m.label(c.id, o.id) for c in m.cos] for o in m.outcomes}, index=[c.id for c in m.cos])
    avgs = m.averages()
    df.loc["Average"] = [f"{avgs[o.id]:.2f}" if avgs[o.id] is not None else "-" for o in m.outcomes]

    def color(v):
        if v in LABEL_COLORS:
            bg, fg = LABEL_COLORS[v]
            return f"background-color: {bg}; color: {fg}; font-weight: 600; text-align: center"
        return "text-align: center"

    return df.style.map(color)


if ss.cos and ss.matrix_sig != signature():
    if llm is None:
        with st.spinner("Mapping..."):
            run_mapping()
    else:
        ss.matrix = None  # a model costs time and money: map only when asked
m: CoPoMatrix | None = ss.matrix

with tabs[0]:
    if ss.cos:
        step("Step 3. CO-PO mapping")
        with st.expander(f"Your department's PSOs: {len(psos)} added" if psos else
                         "Add your department's PSOs (optional)"):
            st.text_area("Paste your PSO statements, one per line. Labels such as \"PSO1:\" are removed.",
                         key="psos_text", height=130,
                         placeholder="PSO1: Apply the knowledge of ... to design ...\nPSO2: Develop ...")
            st.caption("PSOs differ from one programme to another, so none are filled in. Once added, each CO is "
                       "mapped to them the same way as to the POs (High/Low, only the strongest links), and they "
                       "appear in the matrix, the Excel and the PDF. Leave this empty to map POs only.")
        if llm is not None and st.button("Map with the model", type="primary", key="map"):
            with st.spinner("Mapping and reviewing with the model..."):
                run_mapping()
            st.rerun()
        if m:
            st.dataframe(styled_matrix(m), width="stretch")
            d = density(m)
            full = ", ".join(d["full_columns"])
            st.caption(f"{m.scale.legend}. Each CO maps {d['avg_pos_per_co']:.1f} POs on average. "
                       + (f"Mapped by every CO: {full}. " if full else "No PO is mapped by every CO. ")
                       + "The mapping updates whenever you change a CO. See why each cell is mapped on the "
                       "Mapping details tab, then make the lecture plan and download.")

with tabs[1]:
    if not m:
        st.info("The mapping appears here once there are COs on the first tab.")
    else:
        st.dataframe(styled_matrix(m), width="stretch")
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Why each cell is mapped")
            for co in m.cos:
                with st.expander(f"{co.id} ({co.bloom_tag}): {co.statement}"):
                    rows = [{"PO/PSO": o.id, "Level": m.label(co.id, o.id), "Reason": m.cell(co.id, o.id).justification}
                            for o in m.outcomes if m.level(co.id, o.id)]
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            a, b = st.columns(2)
            pick_co = a.selectbox("Explain one cell: CO", [c.id for c in m.cos])
            pick_o = b.selectbox("PO or PSO", [o.id for o in m.outcomes])
            st.code(explain_cell(m, pick_co, pick_o), language=None)
        with right:
            st.subheader("Checks")
            if not ss.issues:
                st.success("No problems found.")
            for i in ss.issues:
                where = f"{i.co}/{i.outcome}".strip("/") or "Course"
                (st.error if i.severity == "error" else st.warning if i.severity == "warning" else st.info)(f"**{where}**: {i.message}")

        with st.expander("Change a cell by hand"):
            st.caption("Changes are kept until you edit the COs again, which re-maps the course.")
            grid = pd.DataFrame({o.id: [m.label(c.id, o.id) for c in m.cos] for o in m.outcomes}, index=[c.id for c in m.cos])
            opts = ["-", "L", "H"] if m.scale.kind == "HL" else ["-", "1", "2", "3"]
            cfg = {o.id: st.column_config.SelectboxColumn(o.id, options=opts, width="small") for o in m.outcomes}
            new = st.data_editor(grid, column_config=cfg, width="stretch", key="matrix_editor")
            if st.button("Save my changes"):
                changed = 0
                for co in m.cos:
                    for o in m.outcomes:
                        lvl = m.scale.parse(new.loc[co.id, o.id])
                        if lvl != m.level(co.id, o.id):
                            cell = m.cell(co.id, o.id)
                            cell.level, cell.source = lvl, "faculty"
                            cell.justification = cell.justification or "Set by the teacher."
                            changed += 1
                ss.issues = review(m)
                st.success(f"Changed {changed} cells.")
                st.rerun()

        with st.expander("Compare with an existing mapping (optional)"):
            st.caption("Upload a CSV with columns CO, PO1, PO2, ..., PSO1, ... and H/L, 3/2/1 or - in the cells.")
            fac_up = st.file_uploader("Existing mapping (CSV)", type=["csv"], key="fac")
            if fac_up:
                fac = read_matrix_csv(io.StringIO(fac_up.getvalue().decode("utf-8-sig")))
                if m.scale.kind == "HL":
                    fac = {co: {o: m.scale.collapse(v) for o, v in row.items()} for co, row in fac.items()}
                agree = compare(m, fac)
                k = st.columns(3)
                k[0].metric("Cells that agree", f"{agree.exact:.0%}")
                k[1].metric("Mapped or blank agree", f"{agree.presence:.0%}")
                k[2].metric("Agreement beyond chance (kappa)", f"{agree.kappa:.2f}")
                lab = m.scale.label
                diff = pd.DataFrame({o.id: [f"{lab(m.level(c.id, o.id))} / {lab(fac.get(c.id, {}).get(o.id, 0))}"
                                            for c in m.cos] for o in m.outcomes}, index=[c.id for c in m.cos])
                st.dataframe(diff.style.map(lambda v: "" if v.split(" / ")[0] == v.split(" / ")[1] else
                                            "background-color: #FCE8B2"), width="stretch")
                st.caption("Each cell shows this app / your file. Yellow cells differ.")
        if ss.log:
            with st.expander("Technical log"):
                st.code("\n".join(ss.log), language=None)

# --------------------------------------------------------------------------- lecture plan

with tabs[2]:
    if not (ss.syllabus and ss.cos):
        st.info("The lecture plan appears here once the syllabus and COs are ready.")
    else:
        units = ss.syllabus.units
        total = int(st.columns([1, 3])[0].number_input("Total lectures", 5, 200, DEFAULT_TOTAL, key="lec_total",
                                    help="54 is common for a 4-credit theory course. Change it to suit yours."))
        auto = allocate(units, total)
        basis = "the hours in the syllabus" if all(u.hours for u in units) else "the number of topics in each unit"
        st.caption(f"Lectures are shared out by {basis}. Change any unit's count in the table.")
        ukey = "lec_units_" + str(abs(hash((total, tuple((u.number, u.title, len(u.topics)) for u in units)))))
        per = st.data_editor(
            pd.DataFrame([{"Unit": u.number, "Title": u.title, "Lectures": auto[u.number]} for u in units]),
            hide_index=True, key=ukey,
            column_config={"Unit": st.column_config.NumberColumn(disabled=True, width=60),
                           "Title": st.column_config.TextColumn(disabled=True, width=380),
                           "Lectures": st.column_config.NumberColumn(min_value=0, max_value=100, step=1, width=90)},
        )
        counts = {int(r["Unit"]): int(r["Lectures"] or 0) for _, r in per.iterrows()}
        if sum(counts.values()) != total:
            st.info(f"The units add up to {sum(counts.values())} lectures, not {total}. The plan uses your numbers.")
        sig = repr((counts, [(u.number, u.topics) for u in units], [(c.id, tuple(c.units), c.bloom_level, c.statement) for c in ss.cos]))
        if ss.lec_sig != sig:
            ss.lectures, ss.lec_sig, ss.lec_note = make_plan(units, ss.cos, total, counts), sig, ""
        cfg_lec = ai.get_config(ss.get("own_ai_key", ""))
        if cfg_lec and st.button("Write the lecture topics with AI", key="lec_ai",
                                 help="Keeps the number of lectures in each unit; the AI writes a specific title "
                                      "for every lecture, in teaching order."):
            bar = st.progress(0.0, text="Writing the lecture plan...")

            def show(done, n, unit):
                bar.progress(done / n, text=f"Unit {unit} ({done} of {n} units done)..." if unit else "Done")

            try:
                titles = ai.lecture_titles(cfg_lec, ss.syllabus, counts, show)
                ss.lectures = plan_from_titles(units, ss.cos, titles, make_plan(units, ss.cos, total, counts))
                missing = [u.number for u in units if counts.get(u.number) and u.number not in titles]
                ss.lec_note = ("warn:" + f"Units {', '.join(map(str, missing))} kept their earlier topics (the AI "
                               "could not do them this time)." if missing else
                               "Lecture topics written with AI. Read them and change any you like.")
            except Exception as exc:  # noqa: BLE001 - the offline plan stays
                ss.lec_note = f"warn:{exc}"
            ss.lec_v += 1
            st.rerun()
        if ss.lec_note:
            (st.warning if ss.lec_note.startswith("warn:") else st.success)(ss.lec_note.removeprefix("warn:"))
        st.subheader(f"Lecture plan: {len(ss.lectures)} lectures")
        st.caption("Each lecture shows the CO it builds and that CO's Bloom level. You can edit a topic or CO here.")
        table = st.data_editor(
            pd.DataFrame([{"Lecture": x.number, "Unit": x.unit, "Topic": x.topic, "CO": x.co, "Bloom level": x.bloom_tag}
                          for x in ss.lectures]),
            hide_index=True, width="stretch", key=f"lec_table_{abs(hash(sig))}_{ss.lec_v}",
            column_config={"Lecture": st.column_config.NumberColumn(disabled=True, width=70),
                           "Unit": st.column_config.NumberColumn(disabled=True, width=55),
                           "Topic": st.column_config.TextColumn(width=620),
                           "CO": st.column_config.SelectboxColumn(options=[c.id for c in ss.cos], width=70),
                           "Bloom level": st.column_config.TextColumn(disabled=True, width=120)},
        )
        levels = {c.id: c.bloom_level for c in ss.cos}
        ss.lectures = [Lecture(int(r["Lecture"]), int(r["Unit"]), str(r["Topic"]), str(r["CO"] or ""),
                               levels.get(str(r["CO"] or ""), 0)) for _, r in table.iterrows()]
        with st.expander("Summary by unit"):
            st.dataframe(pd.DataFrame(unit_summary(ss.lectures, units)), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- question papers


def paper_editor(p: qp.Paper, key: str) -> qp.Paper:
    """Editable table of one paper; returns the paper as edited (the stored paper is left as it was)."""
    rows = [{"Q.No.": q.number, "Question": q.text, "Unit": q.unit, "CO": q.co, "Bloom level": q.bloom,
             "Marks": q.marks, "Type": q.kind} for q in p.questions]
    df = st.data_editor(
        pd.DataFrame(rows), hide_index=True, width="stretch", key=key, row_height=70,
        column_config={"Q.No.": st.column_config.TextColumn(disabled=True, width=60),
                       "Question": st.column_config.TextColumn(width=640),
                       "Unit": st.column_config.NumberColumn(disabled=True, width=50),
                       "CO": st.column_config.SelectboxColumn(options=[c.id for c in ss.cos], width=70),
                       "Bloom level": st.column_config.NumberColumn(min_value=1, max_value=6, step=1, width=90),
                       "Marks": st.column_config.NumberColumn(min_value=1, max_value=20, step=1, width=65),
                       "Type": st.column_config.SelectboxColumn(options=["Theory", "Numerical", "Coding"],
                                                                width=100)},
    )
    qs = []
    for q, (_, r) in zip(p.questions, df.iterrows(), strict=False):
        qs.append(qp.Question(q.paper, q.number, str(r["Question"] or ""), q.unit, str(r["CO"] or ""),
                              int(r["Bloom level"] or q.bloom), int(r["Marks"] or q.marks), str(r["Type"] or q.kind),
                              q.topic, source=q.source))
    return qp.Paper(p.key, p.title, p.instructions, qs, p.max_marks)


def paper_table(p: qp.Paper) -> None:
    """The paper as a readable table: long questions wrap onto several lines."""
    head = "".join(f"<th>{h}</th>" for h in ("Q.No.", "Question", "CO", "BL", "Marks", "Type"))
    body = []
    for q in p.questions:
        text = html.escape(q.text)
        if q.options:
            text += "<br>" + "<br>".join(f"({'ABCD'[i]}) {html.escape(o)}" for i, o in enumerate(q.options))
            text += f"<br><b>Answer: {q.answer}</b>"
        body.append(f"<tr><td>{q.number}</td><td class='q'>{text}</td><td>{q.co}</td><td>{q.bloom}</td>"
                    f"<td>{q.marks}</td><td>{'MCQ' if q.options else q.kind}</td></tr>")
    st.markdown(f'<table class="paper"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>',
                unsafe_allow_html=True)


def paper_summary(p: qp.Paper) -> None:
    total = len(p.questions) or 1
    a, b = st.columns(2)
    a.dataframe(pd.DataFrame([{"Bloom level": f"L{k} {qp.LEVEL_NAMES.get(k, '')}", "Questions": v,
                               "Share": f"{round(100 * v / total)}%"} for k, v in p.bloom_spread().items()]),
                hide_index=True, width="stretch")
    b.dataframe(pd.DataFrame([{"CO": k, "Marks": v} for k, v in p.marks_by_co().items()]), hide_index=True,
                width="stretch")


def current_papers() -> list[qp.Paper]:
    out = list(ss.get("papers_edited") or ss.papers)
    if ss.mcqs:
        out.append(ai.mcq_paper(ss.mcqs))
    return out


with tabs[3]:
    if not (ss.syllabus and ss.cos):
        st.info("Question papers appear here once the syllabus and COs are ready.")
    else:
        sig = repr(([(u.number, u.topics) for u in ss.syllabus.units],
                    [(c.id, tuple(c.units), c.statement) for c in ss.cos], ss.pap_seed))
        if ss.pap_sig != sig:
            ss.papers, ss.pap_sig, ss.mcqs, ss.ai_note = qp.all_papers(ss.syllabus, ss.cos, ss.pap_seed), sig, [], ""
            ss.papers_edited = None
            ss.pap_v += 1
        cfg = ai.get_config(ss.get("own_ai_key", ""))
        st.caption("Each question shows its CO and Bloom's level. A topic usually examined with numbers gets a "
                   "numerical question with data to work on, and programming topics get a coding question; the "
                   "rest get theory questions. Change anything under \"Edit the questions\" before you copy or "
                   "download.")
        c1, c2, c3 = st.columns(3)
        if c1.button("New set of questions", key="pap_new", help="Picks other topics and other data."):
            ss.pap_seed += 1
            st.rerun()
        n_units = len(qp._units(ss.syllabus))
        ask_mcq = c2.button(f"Write {qp.MCQ_PER_UNIT * n_units} MCQs with AI", key="pap_mcq", type="primary",
                            disabled=cfg is None, help=f"{qp.MCQ_PER_UNIT} from each unit, one unit at a time.")
        ask_word = c3.button("Improve the wording with AI", key="pap_ai", disabled=cfg is None,
                             help="Rewrites every question in exam style; numericals keep their data.")
        if cfg is None:
            st.info("MCQs are written by an AI model, and no AI key is set up yet. Everything else on this tab "
                    "works without one. To add a key, open Settings at the top.")
        if ask_mcq or ask_word:
            try:
                if ask_mcq:
                    bar = st.progress(0.0, text="Writing MCQs...")

                    def show(done, total, unit):
                        bar.progress(done / total, text=f"Writing MCQs for Unit {unit} ({done} of {total} units "
                                                        "done)..." if unit else "MCQs ready")

                    bp = qp.mcq_blueprint(ss.syllabus, ss.cos, ss.pap_seed)
                    mcqs, failed, short = ai.make_mcqs_by_unit(cfg, ss.syllabus, bp, show)
                    ss.mcqs = ai.shuffle_answers(mcqs, ss.pap_seed)
                    ss.ai_note = f"{len(ss.mcqs)} MCQs written. Check each answer before use."
                    if short and not failed:
                        ss.ai_note = (f"warn:{len(ss.mcqs)} MCQs written. " + "; ".join(
                            f"Unit {u} has {g} of {w}" for u, g, w in short) + " (the AI's other answers were "
                            "not usable). Press the button again for a full set, or add the rest by hand.")
                    if failed:
                        ss.ai_note = (f"warn:{len(ss.mcqs)} MCQs written. Units {', '.join(map(str, failed))} could "
                                      "not be done this time (the free AI limit may be busy); press the button again "
                                      "in a minute.")
                with st.spinner("Asking the AI model (about 10-30 seconds)..."):
                    if ask_word:
                        ss.papers, n = ai.reword(cfg, ss.syllabus, ss.papers)
                        ss.papers_edited = None
                        ss.ai_note = f"{n} questions reworded. Read them before use."
                ss.pap_v += 1
            except ai.AIError as e:
                ss.ai_note = f"warn:{e}"
            except Exception as e:  # noqa: BLE001 - any other failure keeps the offline questions
                ss.ai_note = f"warn:The AI step did not work ({type(e).__name__}). The offline questions are kept."
            st.rerun()
        if ss.ai_note:
            (st.warning if ss.ai_note.startswith("warn:") else st.success)(ss.ai_note.removeprefix("warn:"))

        course = f"{ss.syllabus.code} {ss.syllabus.title}".strip()
        sub = st.tabs([p.title for p in ss.papers] + ["MCQs"])
        edited = []
        for p, t in zip(ss.papers, sub, strict=False):
            with t:
                st.markdown(f"**{p.instructions}**" + (f" Maximum marks: {p.max_marks}." if p.max_marks else ""))
                box = st.container()
                with st.expander("Edit the questions, COs, levels or marks"):
                    st.caption("Double-click a cell to change it. The table above and the downloads follow your edits.")
                    e = paper_editor(p, f"pap_{p.key}_{ss.pap_v}")
                with box:
                    paper_table(e)
                edited.append(e)
                paper_summary(e)
                with st.expander("Copy as text (Word, Google Docs, WhatsApp)"):
                    st.code(qp.as_text(e, course), language=None, wrap_lines=True)
        ss.papers_edited = edited
        with sub[-1]:
            if not ss.mcqs:
                st.info(f"Press \"Write {qp.MCQ_PER_UNIT * n_units} MCQs with AI\" above: {qp.MCQ_PER_UNIT} "
                        "questions from each unit, each with four options, the correct answer, its CO and Bloom's "
                        "level. It takes about 10-20 seconds per unit.")
            else:
                mp = ai.mcq_paper(ss.mcqs)
                paper_table(mp)
                paper_summary(mp)
                with st.expander("Copy for Google Forms", expanded=True):
                    st.caption("In Google Forms, turn on Settings > Make this a quiz. Add a Multiple choice question, "
                               "paste the question, then paste the four options (several lines pasted into an "
                               "option fill several options), and mark the correct one under Answer key.")
                    st.code(qp.google_forms_text(ss.mcqs), language=None, wrap_lines=True)
                with st.expander("Copy as text"):
                    st.code(qp.as_text(mp, course), language=None, wrap_lines=True)
        st.markdown(f'<div class="caution">{CAUTION}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- download

with tabs[4]:
    if not m:
        st.info("Downloads appear here once the mapping is ready.")
    else:
        stem = (m.course.code or "course").replace(" ", "_")
        lectures = ss.lectures or (make_plan(ss.syllabus.units, ss.cos) if ss.syllabus else [])
        with tempfile.TemporaryDirectory() as tmp:
            papers = current_papers() if ss.papers else qp.all_papers(ss.syllabus, ss.cos) if ss.syllabus else []
            x = write_excel(m, Path(tmp) / f"{stem}_CO_PO.xlsx", ss.issues, ss.attainment, lectures=lectures,
                            papers=papers)
            p = write_pdf(m, Path(tmp) / f"{stem}_CO_PO_report.pdf", ss.issues, ss.attainment, lectures=lectures,
                          papers=papers)
            xb, pb = x.read_bytes(), p.read_bytes()
        c1, c2, c3 = st.columns(3)
        c1.download_button("Excel workbook", xb, f"{stem}_CO_PO.xlsx", type="primary")
        c2.download_button("PDF report", pb, f"{stem}_CO_PO_report.pdf", type="primary")
        c3.download_button("Lecture plan (CSV)", to_csv(lectures), f"{stem}_lecture_plan.csv")
        st.download_button("Question papers (text)", "\n\n\n".join(qp.as_text(q, m.course.code) for q in papers),
                           f"{stem}_question_papers.txt")
        st.markdown(f'<div class="caution">{CAUTION}</div>', unsafe_allow_html=True)
        st.markdown("The **Excel workbook** has the CO-PO matrix (with drop-downs and averages that update if you change "
                    "a cell), the COs with Bloom's levels, the units each CO covers, the lecture plan, the reasons for "
                    "each mapping, the question papers with Bloom's spread and marks per CO, and the PO statements. The **PDF** is a ready-to-print report of the same.")
        with st.expander("For developers"):
            st.download_button("Mapping as JSON", json.dumps(m.to_dict(), indent=2), f"{stem}_mapping.json")

# --------------------------------------------------------------------------- attainment (optional)

with tabs[5]:
    if not m:
        st.info("Make the mapping first.")
    else:
        st.markdown(
            "After the exams, upload the **marks** (one row per student, one column per question) and a "
            "**question map** (`question, co, max_marks, component`) to see how far each CO and PO was attained. "
            "Use `ALL` as the CO for an exam reported only as a total, and name the university exam `SEE`."
        )
        t1, t2 = st.columns(2)
        t1.download_button("Marks template", (SAMPLES / "CS301_marks.csv").read_bytes(), "marks_template.csv")
        t2.download_button("Question map template", (SAMPLES / "CS301_question_map.csv").read_bytes(), "question_map_template.csv")
        c1, c2, c3 = st.columns(3)
        marks_up = c1.file_uploader("Marks CSV", type=["csv"])
        qmap_up = c2.file_uploader("Question map CSV", type=["csv"])
        survey_up = c3.file_uploader("Course exit survey CSV (optional)", type=["csv"])
        with st.expander("Attainment settings"):
            a1, a2, a3 = st.columns(3)
            threshold = a1.number_input("Pass mark for a question (%)", 0.0, 100.0, 60.0, 5.0)
            target = a1.number_input("Target level", 0.0, 3.0, 2.0, 0.1)
            l1 = a2.number_input("Level 1 when this % of students pass", 0.0, 100.0, 50.0, 5.0)
            l2 = a2.number_input("Level 2 when this % of students pass", 0.0, 100.0, 60.0, 5.0)
            l3 = a2.number_input("Level 3 when this % of students pass", 0.0, 100.0, 70.0, 5.0)
            w_int = a3.slider("Weight of internal exams", 0.0, 1.0, 0.4, 0.05)
            w_dir = a3.slider("Weight of marks (vs. survey)", 0.0, 1.0, 0.8, 0.05)
        if st.button("Work out attainment", type="primary", key="attain", disabled=not (marks_up and qmap_up)):
            try:
                marks = read_marks(io.StringIO(marks_up.getvalue().decode("utf-8-sig")))
                qmap = read_question_map(io.StringIO(qmap_up.getvalue().decode("utf-8-sig")))
                survey = read_survey(io.StringIO(survey_up.getvalue().decode("utf-8-sig"))) if survey_up else None
                cfg = AttainmentConfig(threshold, (l1, l2, l3), w_int, 1 - w_int, w_dir, 1 - w_dir, target)
                ss.attainment = compute(m, marks, qmap, cfg, survey)
            except Exception as exc:  # noqa: BLE001 - show the reason to the teacher
                st.error(f"Could not work out attainment: {exc}")
        r = ss.attainment
        if r:
            k1, k2, k3 = st.columns(3)
            k1.metric("Students", r.n_students)
            k2.metric("COs at or above target", f"{sum(c.attained for c in r.cos)} / {len(r.cos)}")
            k3.metric("Average CO attainment", f"{sum(c.final for c in r.cos) / len(r.cos):.2f}")
            st.dataframe(pd.DataFrame([
                {"CO": c.co, "Internal level": c.levels.get("internal"), "University exam level": c.levels.get("external"),
                 "Direct": c.direct, "Survey": c.indirect, "Final": c.final, "Attained": "Yes" if c.attained else "No"}
                for c in r.cos
            ]), hide_index=True, width="stretch")
            for g in r.gaps():
                st.warning(g)
            st.subheader("PO and PSO attainment from this course")
            st.bar_chart(pd.DataFrame({"Attainment": {k: v for k, v in r.pos.items() if v is not None}}), color="#2C7FB8")
            st.caption("The attainment is also added to the Excel and PDF downloads.")

# --------------------------------------------------------------------------- footer

st.markdown(
    f'<div class="footer">&copy; {YEAR} {AUTHOR}, {AFFILIATION}<br>'
    f'<a href="mailto:{EMAIL}">{EMAIL}</a> &middot; Free to use under the MIT licence</div>',
    unsafe_allow_html=True,
)
