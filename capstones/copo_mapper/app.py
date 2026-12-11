"""CO-PO Mapper web app.

    pip install -r requirements.txt
    streamlit run app.py

Works fully offline in "Rules only" mode. Choose Ollama for a free local model, or an API provider.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from copo.agents import COWriterAgent, MapperAgent, ReaderAgent, ReviewerAgent, explain_cell, review_loop  # noqa: E402
from copo.attainment import AttainmentConfig, compute, read_marks, read_question_map, read_survey  # noqa: E402
from copo.bloom import LEVEL_NAMES, check_co, classify  # noqa: E402
from copo.compare import compare, read_matrix_csv  # noqa: E402
from copo.coursefile import audit_many, faculty_matrix, read_course_file  # noqa: E402
from copo.export_excel import write_excel  # noqa: E402
from copo.export_pdf import write_pdf  # noqa: E402
from copo.frameworks import FRAMEWORKS, get_framework, load_psos  # noqa: E402
from copo.model import CoPoMatrix, Course, CourseOutcome  # noqa: E402
from copo.review import review  # noqa: E402
from copo.rgpv import parse_library  # noqa: E402
from copo.scale import Scale  # noqa: E402
from copo.sparsity import SparsityPolicy, density  # noqa: E402
from copo.syllabus import Syllabus, Unit, read_text  # noqa: E402
from copo.units import check as check_units  # noqa: E402
from copo.units import parse_links, suggest  # noqa: E402

from agentcore.llm import AnthropicLLM, OllamaLLM, OpenAICompatLLM  # noqa: E402

SAMPLES = HERE / "data" / "samples"
# In the browser version (stlite on GitHub Pages) Python runs in the tab itself: no installation, files
# stay on the teacher's computer, and only the offline rule engine is offered.
IN_BROWSER = sys.platform == "emscripten"
SAMPLE_COURSES = {
    "CS301 Data Structures": "CS301_data_structures_syllabus.txt",
    "CS402 Software Engineering": "CS402_software_engineering_syllabus.txt",
}
CELL_COLORS = {3: ("#1B7837", "white"), 2: ("#7FBF7B", "black"), 1: ("#D9F0D3", "black")}
LABEL_COLORS = {"H": CELL_COLORS[3], "L": CELL_COLORS[2], "3": CELL_COLORS[3], "2": CELL_COLORS[2], "1": CELL_COLORS[1]}
TYPES = ["theory", "theory+lab", "lab", "project"]

st.set_page_config(page_title="CO-PO Mapper", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1400px;}
      h1 {color: #1F3A5F; margin-bottom: 0;}
      .subtitle {color: #555; margin-top: 0; margin-bottom: 1rem;}
      div[data-testid="stMetricValue"] {color: #1F3A5F;}
    </style>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state
ss.setdefault("syllabus", None)
ss.setdefault("cos", [])
ss.setdefault("matrix", None)
ss.setdefault("issues", [])
ss.setdefault("attainment", None)
ss.setdefault("log", [])
ss.setdefault("coursefile", None)  # a department course file (.docx), when one was loaded
ss.setdefault("library", None)
ss.setdefault("unit_links", {})  # CO id -> unit numbers (the Unit-to-CO table)  # courses parsed from a university scheme-and-syllabus book


def log(msg: str) -> None:
    ss.log.append(msg)


# --------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Settings")
    fw_key = st.radio(
        "Programme Outcomes",
        list(FRAMEWORKS),
        format_func=lambda k: {"nba2024": "NBA 2024+ (11 POs)", "nba2015": "NBA up to 2023 (12 POs)"}[k],
        help="NBA's SAR format from August 2024 uses 11 POs aligned with GAPC 2021. Older SARs use 12.",
    )
    default_psos = "\n".join(st.session_state.get("psos_from_file") or load_psos(SAMPLES / "psos_cse.json"))
    psos_text = st.text_area("Programme Specific Outcomes (one per line)", default_psos, height=150)
    psos = [p.strip() for p in psos_text.splitlines() if p.strip()]

    st.divider()
    scale_kind = st.radio(
        "Mapping scale", ["HL", "123"],
        format_func=lambda k: {"HL": "High / Low", "123": "3 / 2 / 1 (NBA SAR)"}[k],
        help="High/Low forces a clear decision on every cell. The engine still reasons on 1-3 and drops slight links.",
    )
    low_value = 2
    if scale_kind == "HL":
        low_value = st.radio("Number written for Low", [2, 1], horizontal=True,
                             help="Used in averages and attainment. Most two-level course files write Low as 2.")
    scale = Scale(scale_kind, low_value)
    sparse = st.checkbox("Keep the matrix sparse", value=True,
                         help="No PO mapped by every CO, and a cap on POs and PSOs per CO; the weakest links go first.")
    policy = None
    if sparse:
        c1, c2 = st.columns(2)
        policy = SparsityPolicy(max_pos=c1.number_input("Max POs per CO", 1, 12, 4),
                                max_psos=c2.number_input("Max PSOs per CO", 0, 4, 2))

    st.divider()
    providers = ["Rules only (offline, free)", "Ollama (local, free)", "OpenAI-compatible API", "Anthropic API"]
    provider = st.selectbox(
        "Model",
        providers[:1] if IN_BROWSER else providers,
        help="Rules only needs no model and is fully reproducible. A model adds judgement for unusual COs and PSOs."
        + (" The browser version offers rules only; install the app to use a model." if IN_BROWSER else ""),
    )
    llm = None
    if provider.startswith("Ollama"):
        model = st.text_input("Ollama model", "qwen3:8b")
        host = st.text_input("Ollama host", "http://localhost:11434")
        llm = OllamaLLM(model, host=host)
    elif provider.startswith("OpenAI"):
        base = st.text_input("Base URL", "https://api.openai.com/v1")
        model = st.text_input("Model name", "")
        key = st.text_input("API key", type="password")
        llm = OpenAICompatLLM(model, base_url=base, api_key=key) if model else None
    elif provider.startswith("Anthropic"):
        model = st.text_input("Model name", "claude-haiku-5-5")
        key = st.text_input("API key", type="password")
        llm = AnthropicLLM(model, api_key=key) if key else None
    if provider != "Rules only (offline, free)" and llm is None:
        st.warning("Fill in the model details to use it. Until then the app uses rules only.")
    review_rounds = st.slider("Reviewer rounds", 0, 3, 2)
    st.caption("Running in your browser: files and marks never leave this computer." if IN_BROWSER
               else "Student marks never leave this computer in Rules only or Ollama mode.")

framework = get_framework(fw_key, psos)

st.title("CO-PO Mapper")
st.markdown(
    '<p class="subtitle">Course Outcomes to Programme Outcomes for NBA files: Bloom-checked COs, '
    "justified mappings, reviewer checks, attainment, and Excel/PDF export.</p>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["1. Syllabus", "2. Course Outcomes", "3. Mapping", "4. Attainment", "5. Compare", "6. Audit", "7. Export"])

# --------------------------------------------------------------------------- 1 syllabus

with tabs[0]:
    left, right = st.columns([1, 1])
    with left:
        source = st.radio(
            "Start from", ["Syllabus file", "Department course file (.docx)", "University syllabus book", "Sample"],
            horizontal=True, key="source",
            help="A course file brings its own COs, PSOs, lab experiments and existing mapping. A syllabus book is the "
                 "university's scheme-and-syllabus PDF as text; pick a course by its code.",
        )
        text, chosen = "", None
        if source == "Syllabus file":
            up = st.file_uploader("Upload a syllabus", type=["pdf", "docx", "txt", "md"])
        elif source == "Department course file (.docx)":
            up = st.file_uploader("Upload a course file", type=["docx"], key="cf_up")
        elif source == "University syllabus book":
            up = st.file_uploader("Scheme and syllabus as text (.txt)", type=["txt"], key="lib_up",
                                  help="Convert the PDF with `pdftotext -layout`, or save it as text.")
            if up is not None and (ss.library is None or ss.library[0] != up.name):
                ss.library = (up.name, parse_library(up.getvalue().decode("utf-8", "replace")))
            if ss.library:
                courses = ss.library[1]
                st.caption(f"{len(courses)} courses found.")
                chosen = st.selectbox("Course", range(len(courses)), format_func=lambda i: courses[i].key, key="lib_pick")
        else:
            up = None
            sample = st.selectbox("Sample", list(SAMPLE_COURSES), key="sample")
        if st.button("Read", type="primary", key="read"):
            ss.coursefile = None
            if source == "Department course file (.docx)" and up is not None:
                with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
                    f.write(up.getvalue())
                cf = read_course_file(f.name)
                ss.coursefile = cf
                units = [Unit(i, u[:60], [u]) for i, u in enumerate(cf.units, 1)]
                ss.syllabus = Syllabus(cf.code, cf.subject, "", "theory+lab" if cf.experiments else "theory", units,
                                       list(cf.cos), experiments=list(cf.experiments))
                if cf.psos:
                    st.session_state["psos_from_file"] = cf.psos
                st.success(f"Read {len(cf.cos)} COs, {len(cf.psos)} PSOs, {len(cf.experiments)} lab experiments and "
                           f"{len(cf.po_map)} rows of the existing mapping. Set the PO framework to 12 POs if the file uses them.")
            elif source == "University syllabus book" and chosen is not None:
                ss.syllabus = ss.library[1][chosen].syllabus
                st.success(f"Loaded {ss.syllabus.code} with {len(ss.syllabus.units)} units"
                           + (f" and {len(ss.syllabus.outcomes)} COs." if ss.syllabus.outcomes else "; draft COs on the next tab."))
            else:
                if source == "Syllabus file" and up is not None:
                    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
                        f.write(up.getvalue())
                    text = read_text(f.name)
                elif source == "Sample":
                    text = (SAMPLES / SAMPLE_COURSES[sample]).read_text(encoding="utf-8")
                if text:
                    ss.syllabus = ReaderAgent(llm, log).read(text, is_text=True)
                    st.success(f"Read {len(ss.syllabus.units)} units and {len(ss.syllabus.outcomes)} course outcomes.")
                else:
                    st.error("Upload a file or choose a sample.")
            if ss.syllabus:
                ss.cos = [CourseOutcome.make(f"CO{i}", t) for i, t in enumerate(ss.syllabus.outcomes, 1)]
                ss.unit_links = {co: sorted(u) for co, u in ss.coursefile.unit_links.items()} if ss.coursefile else {}
                ss.pop("unit_editor", None)
                ss.matrix, ss.attainment = None, None
    s = ss.syllabus
    with right:
        if s:
            s.code = st.text_input("Course code", s.code)
            s.title = st.text_input("Course title", s.title)
            s.course_type = st.selectbox(
                "Course type", TYPES, TYPES.index(s.course_type) if s.course_type in TYPES else 0,
                help="Lab and project courses legitimately map to investigation, tools, teamwork and communication. "
                     "theory+lab uses only the lab experiments that match a CO.",
            )
            program = st.text_input("Programme (optional)", "B.Tech. Computer Science and Engineering")
            year = st.text_input("Academic year (optional)", "")
            ss.course = Course(s.code, s.title, s.course_type, program, "", year)
    if s and s.units:
        st.subheader("Units")
        st.dataframe(
            pd.DataFrame([{"Unit": u.number, "Title": u.title, "Hours": u.hours or "", "Topics": "; ".join(u.topics)} for u in s.units]),
            hide_index=True,
            width="stretch",
        )

# --------------------------------------------------------------------------- 2 COs

with tabs[1]:
    if not ss.syllabus:
        st.info("Read a syllabus first, or type your COs below.")
    c1, c2, c3 = st.columns(3)
    if c1.button("Draft COs from the units", disabled=not (ss.syllabus and ss.syllabus.units)):
        ss.cos = COWriterAgent(llm, log).draft(ss.syllabus)
        ss.unit_links = {c.id: list(c.units) for c in ss.cos if c.units}
        ss.pop("unit_editor", None)
        st.toast("Drafted COs" + (" with the model" if llm else " from templates; edit them"))
    if c2.button("Improve wording with the model", disabled=llm is None or not ss.cos):
        ss.cos = COWriterAgent(llm, log).from_statements([c.statement for c in ss.cos], improve=True)
    if c3.button("Add an empty CO"):
        ss.cos = ss.cos + [CourseOutcome(f"CO{len(ss.cos) + 1}", "")]

    rows = [{"CO": c.id, "Statement": c.statement, "Bloom level": c.bloom_level} for c in ss.cos] or [
        {"CO": "CO1", "Statement": "", "Bloom level": 0}
    ]
    edited = st.data_editor(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        num_rows="dynamic",
        column_config={
            "CO": st.column_config.TextColumn(width=70),
            "Statement": st.column_config.TextColumn(width=760),
            "Bloom level": st.column_config.SelectboxColumn(
                width=110, options=[0, 1, 2, 3, 4, 5, 6], help="Detected from the verbs; change it if you disagree. 0 = detect again."
            ),
        },
        key="co_editor",
    )
    new_cos = []
    for _, r in edited.iterrows():
        text = str(r["Statement"] or "").strip()
        if text:
            lvl = int(r["Bloom level"] or 0)
            auto = classify(text)
            new_cos.append(CourseOutcome(str(r["CO"]).strip() or f"CO{len(new_cos) + 1}", text, lvl or auto.level, auto.verb))
    for c in new_cos:
        c.units = list(ss.unit_links.get(c.id, []))
    ss.cos = new_cos

    unit_texts = {u.number: u.text for u in ss.syllabus.units} if ss.syllabus else {}
    if ss.cos and unit_texts:
        st.subheader("Units covered by each CO")
        st.caption("Tick every unit that teaches a CO. One CO can cover several units (Units 1 and 2 -> CO1), and one "
                   "unit can feed several COs. The mapper reads the content of each CO's units as evidence, and the "
                   "reviewer flags units no CO covers.")
        b1, b2, b3 = st.columns([1, 1, 3])
        if b1.button("Suggest links", key="suggest_units", help="Compare each CO with each unit's content."):
            for c in ss.cos:
                c.units = []
            ss.unit_links = suggest(ss.cos, unit_texts, keep_existing=False)
            ss.pop("unit_editor", None)
            st.rerun()
        if b2.button("Clear", key="clear_units"):
            ss.unit_links = {}
            ss.pop("unit_editor", None)
            st.rerun()
        typed = b3.text_input("...or type them", "", placeholder="CO1: 1-2; CO2: 3; CO3: 3,4", key="units_text")
        if typed and st.button("Apply typed links", key="apply_units"):
            ss.unit_links.update(parse_links(typed))
            ss.pop("unit_editor", None)
            st.rerun()
        grid = pd.DataFrame([
            {"Unit": n, "Content": unit_texts[n][:90], **{c.id: n in c.units for c in ss.cos}} for n in sorted(unit_texts)
        ])
        cfg = {"Unit": st.column_config.NumberColumn(width=60, disabled=True),
               "Content": st.column_config.TextColumn(width=520, disabled=True)}
        cfg.update({c.id: st.column_config.CheckboxColumn(c.id, width=60) for c in ss.cos})
        edited_units = st.data_editor(grid, hide_index=True, width="stretch", column_config=cfg, key="unit_editor")
        ss.unit_links = {c.id: [int(r["Unit"]) for _, r in edited_units.iterrows() if bool(r.get(c.id))] for c in ss.cos}
        for c in ss.cos:
            c.units = list(ss.unit_links.get(c.id, []))
        for sev, where, msg in check_units(ss.cos, sorted(unit_texts)):
            (st.warning if sev != "info" else st.info)(f"**{where}** {msg}".strip())

    if ss.cos:
        st.subheader("Bloom's level and wording check")
        checks = [
            {"CO": co.id, "Bloom level": f"L{co.bloom_level} {LEVEL_NAMES.get(co.bloom_level, '?')}",
             "Action verbs": ", ".join(classify(co.statement).verbs) or "-",
             "Wording": "; ".join(check_co(co.statement)) or "OK"}
            for co in ss.cos
        ]
        bad = sum(c["Wording"] != "OK" for c in checks)
        (st.warning if bad else st.success)(f"{bad} of {len(checks)} COs need rewording." if bad else "All COs pass the wording checks.")
        st.dataframe(
            pd.DataFrame(checks).style.map(lambda v: "" if v == "OK" else "color: #9C2B23", subset=["Wording"]),
            hide_index=True, width="stretch",
        )

# --------------------------------------------------------------------------- 3 mapping


def styled_matrix(m: CoPoMatrix) -> pd.io.formats.style.Styler:
    data = {o.id: [m.label(c.id, o.id) for c in m.cos] for o in m.outcomes}
    df = pd.DataFrame(data, index=[c.id for c in m.cos])
    avgs = m.averages()
    df.loc["Avg"] = [f"{avgs[o.id]:.2f}" if avgs[o.id] is not None else "-" for o in m.outcomes]

    def color(v):
        if v in LABEL_COLORS:
            bg, fg = LABEL_COLORS[v]
            return f"background-color: {bg}; color: {fg}; font-weight: 600; text-align: center"
        return "text-align: center"

    return df.style.map(color)


with tabs[2]:
    if not ss.cos:
        st.info("Add course outcomes first.")
    else:
        course = ss.get("course") or Course(getattr(ss.syllabus, "code", ""), getattr(ss.syllabus, "title", ""))
        if st.button("Map COs to POs and PSOs", type="primary", key="map"):
            ss.log = []
            with st.spinner("Mapping and reviewing..."):
                labs = list(getattr(ss.syllabus, "experiments", []) or [])
                uts = {u.number: u.text for u in ss.syllabus.units} if ss.syllabus else {}
                if uts and not any(c.units for c in ss.cos):  # nobody filled the Unit-to-CO table: suggest it
                    ss.unit_links = suggest(ss.cos, uts)
                    for c in ss.cos:
                        c.units = list(ss.unit_links.get(c.id, []))
                    ss.pop("unit_editor", None)
                    st.toast("Suggested which units each CO covers; check them on the Course Outcomes tab.")
                mapper = MapperAgent(framework, llm, log, scale=scale, lab_experiments=labs, unit_texts=uts)
                m = mapper.map(course, ss.cos)
                ss.issues = review_loop(m, mapper, ReviewerAgent(llm, log), rounds=review_rounds, log=log, sparsity=policy)
                ss.matrix, ss.attainment = m, None
            if llm is not None:
                st.caption(f"Model calls: {llm.calls}, tokens in/out: {llm.usage.input_tokens}/{llm.usage.output_tokens}")
        m: CoPoMatrix | None = ss.matrix
        if m:
            st.subheader(f"{m.course.code} {m.course.title}: CO-PO / PSO matrix")
            st.dataframe(styled_matrix(m), width="stretch")
            d = density(m)
            k = st.columns(3)
            k[0].metric("POs per CO", f"{d['avg_pos_per_co']:.1f}")
            k[1].metric("PO cells mapped", f"{d['po_fill']:.0%}")
            k[2].metric("Columns mapped by every CO", ", ".join(d["full_columns"]) or "none")
            st.caption(f"{m.scale.legend}. Average is over mapped cells." + (" " + " ".join(m.notes) if m.notes else ""))

            with st.expander("Edit strengths by hand"):
                grid = pd.DataFrame({o.id: [m.label(c.id, o.id) for c in m.cos] for o in m.outcomes}, index=[c.id for c in m.cos])
                opts = ["-", "L", "H"] if m.scale.kind == "HL" else ["-", "1", "2", "3"]
                cfg = {o.id: st.column_config.SelectboxColumn(o.id, options=opts, width="small") for o in m.outcomes}
                new = st.data_editor(grid, column_config=cfg, width="stretch", key="matrix_editor")
                if st.button("Apply my changes"):
                    changed = 0
                    for co in m.cos:
                        for o in m.outcomes:
                            v = new.loc[co.id, o.id]
                            lvl = m.scale.parse(v)
                            if lvl != m.level(co.id, o.id):
                                cell = m.cell(co.id, o.id)
                                cell.level, cell.source = lvl, "faculty"
                                cell.justification = cell.justification or "Set by faculty."
                                changed += 1
                    ss.issues = review(m)
                    st.success(f"Updated {changed} cells and re-ran the reviewer.")
                    st.rerun()

            left, right = st.columns([3, 2])
            with left:
                st.subheader("Justifications")
                for co in m.cos:
                    with st.expander(f"{co.id} ({co.bloom_tag}): {co.statement}"):
                        rows = [
                            {"Outcome": o.id, "Strength": m.label(co.id, o.id), "Justification": m.cell(co.id, o.id).justification, "Source": m.cell(co.id, o.id).source}
                            for o in m.outcomes
                            if m.level(co.id, o.id)
                        ]
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.subheader("Why does a cell have its strength?")
                a, b = st.columns(2)
                pick_co = a.selectbox("CO", [c.id for c in m.cos])
                pick_o = b.selectbox("Outcome", [o.id for o in m.outcomes])
                st.code(explain_cell(m, pick_co, pick_o), language=None)
            with right:
                st.subheader("Reviewer findings")
                if not ss.issues:
                    st.success("No open findings.")
                for i in ss.issues:
                    where = f"{i.co}/{i.outcome}".strip("/") or "course"
                    (st.error if i.severity == "error" else st.warning if i.severity == "warning" else st.info)(f"**{where}**: {i.message}")
                if ss.log:
                    with st.expander("Agent log"):
                        st.code("\n".join(ss.log), language=None)

# --------------------------------------------------------------------------- 4 attainment

with tabs[3]:
    m = ss.matrix
    if not m:
        st.info("Create the mapping first.")
    else:
        st.markdown(
            "Upload a **marks** file (one row per student, one column per question) and a **question map** "
            "(`question, co, max_marks, component`). Use `ALL` as the CO for an exam reported only as a total, "
            "and name external exams `SEE`. Templates are on the Export tab."
        )
        c1, c2, c3 = st.columns(3)
        marks_up = c1.file_uploader("Marks CSV", type=["csv"])
        qmap_up = c2.file_uploader("Question map CSV", type=["csv"])
        survey_up = c3.file_uploader("Course exit survey CSV (optional)", type=["csv"])
        use_sample = st.checkbox("Use the CS301 sample marks (60 synthetic students)", value=marks_up is None)
        with st.expander("Attainment settings", expanded=False):
            a1, a2, a3 = st.columns(3)
            threshold = a1.number_input("Marks threshold (%)", 0.0, 100.0, 60.0, 5.0)
            l1 = a2.number_input("Level 1 at % students", 0.0, 100.0, 50.0, 5.0)
            l2 = a2.number_input("Level 2 at % students", 0.0, 100.0, 60.0, 5.0)
            l3 = a2.number_input("Level 3 at % students", 0.0, 100.0, 70.0, 5.0)
            w_int = a3.slider("Internal weight in direct attainment", 0.0, 1.0, 0.4, 0.05)
            w_dir = a3.slider("Direct weight in final attainment", 0.0, 1.0, 0.8, 0.05)
            target = a1.number_input("Target level", 0.0, 3.0, 2.0, 0.1)
        if st.button("Compute attainment", type="primary", key="attain"):
            try:
                if use_sample and marks_up is None:
                    marks = read_marks(SAMPLES / "CS301_marks.csv")
                    qmap = read_question_map(SAMPLES / "CS301_question_map.csv")
                    survey = read_survey(SAMPLES / "CS301_course_exit_survey.csv")
                else:
                    marks = read_marks(io.StringIO(marks_up.getvalue().decode("utf-8-sig")))
                    qmap = read_question_map(io.StringIO(qmap_up.getvalue().decode("utf-8-sig")))
                    survey = read_survey(io.StringIO(survey_up.getvalue().decode("utf-8-sig"))) if survey_up else None
                cfg = AttainmentConfig(threshold, (l1, l2, l3), w_int, 1 - w_int, w_dir, 1 - w_dir, target)
                ss.attainment = compute(m, marks, qmap, cfg, survey)
            except Exception as exc:  # noqa: BLE001 - show the reason to the user
                st.error(f"Could not compute attainment: {exc}")
        r = ss.attainment
        if r:
            k1, k2, k3 = st.columns(3)
            k1.metric("Students", r.n_students)
            k2.metric("COs at or above target", f"{sum(c.attained for c in r.cos)} / {len(r.cos)}")
            k3.metric("Mean CO attainment", f"{sum(c.final for c in r.cos) / len(r.cos):.2f}")
            df = pd.DataFrame([
                {
                    "CO": c.co,
                    "Internal % students": c.pct_attained.get("internal"),
                    "Internal level": c.levels.get("internal"),
                    "External % students": c.pct_attained.get("external"),
                    "External level": c.levels.get("external"),
                    "Direct": c.direct,
                    "Indirect": c.indirect,
                    "Final": c.final,
                    "Attained": "Yes" if c.attained else "No",
                }
                for c in r.cos
            ])
            st.dataframe(df, hide_index=True, width="stretch")
            for g in r.gaps():
                st.warning(g)
            st.subheader("PO / PSO attainment from this course")
            po = pd.DataFrame({"Attainment": {k: v for k, v in r.pos.items() if v is not None}})
            st.bar_chart(po, color="#2C7FB8", horizontal=False)
            st.caption("PO attainment = sum(mapping x CO attainment) / sum(mapping).")

# --------------------------------------------------------------------------- 5 compare

with tabs[4]:
    m = ss.matrix
    if not m:
        st.info("Create the mapping first.")
    else:
        st.markdown("Compare with an existing faculty mapping: the matrix in the course file you loaded, or a CSV "
                    "(columns `CO, PO1, ..., PSO1, ...`, with `-` for blanks; 3/2/1 or H/M/L).")
        fac_up = st.file_uploader("Faculty mapping CSV", type=["csv"], key="fac")
        sample_name = f"{m.course.code}_faculty_mapping.csv"
        has_sample = (SAMPLES / sample_name).exists()
        cf = ss.coursefile
        fac = None
        if fac_up:
            fac = read_matrix_csv(io.StringIO(fac_up.getvalue().decode("utf-8-sig")))
        elif cf is not None and cf.po_map:
            fac = faculty_matrix(cf, m.scale)
            st.caption("Using the mapping already in the course file.")
        elif has_sample:
            fac = read_matrix_csv(SAMPLES / sample_name)
            st.caption(f"Using the sample faculty mapping for {m.course.code}.")
        if fac is not None:
            if m.scale.kind == "HL":  # show the faculty sheet on the same scale that compare() uses
                fac = {co: {o: m.scale.collapse(v) for o, v in row.items()} for co, row in fac.items()}
            a = compare(m, fac)
            c = st.columns(5)
            c[0].metric("Exact agreement", f"{a.exact:.0%}")
            c[1].metric("Mapped vs blank", f"{a.presence:.0%}")
            c[2].metric("Precision", f"{a.precision:.0%}", help="Of the links the tool makes, the share the faculty also made.")
            c[3].metric("Recall", f"{a.recall:.0%}", help="Of the faculty's links, the share the tool also makes.")
            c[4].metric("Weighted kappa", f"{a.kappa:.2f}")
            lab = m.scale.label
            diff = pd.DataFrame(
                {o.id: [f"{lab(m.level(co.id, o.id))} / {lab(fac.get(co.id, {}).get(o.id, 0))}" for co in m.cos] for o in m.outcomes},
                index=[co.id for co in m.cos],
            )

            def mark(v):
                g, f = v.split(" / ")
                if g == f:
                    return ""
                return "background-color: #F4CCCC" if "-" in (g, f) else "background-color: #FCE8B2"

            st.dataframe(diff.style.map(mark), width="stretch")
            st.caption("Each cell shows generated / faculty. Yellow: both map it at different strengths. "
                       "Red: only one of them maps it.")

# --------------------------------------------------------------------------- 6 audit

with tabs[5]:
    st.markdown(
        "Upload one or more **course files** (.docx). The audit checks the CO-PO section the way an NBA evaluator "
        "would: mapping rows against the COs, references to COs that do not exist, stated against detected Bloom "
        "levels, wording, levels outside the department's scale, over-mapping, POs mapped by every CO, and the same "
        "matrix copied into different courses."
    )
    files = st.file_uploader("Course files", type=["docx"], accept_multiple_files=True, key="audit_up")
    audit_scale = st.radio("Department scale", ["HL", "123"], horizontal=True, key="audit_scale",
                           format_func=lambda k: {"HL": "High / Low", "123": "3 / 2 / 1"}[k])
    if files and st.button("Audit", type="primary", key="audit"):
        parsed = []
        for up in files:
            with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
                f.write(up.getvalue())
            cf = read_course_file(f.name)
            cf.path = up.name
            parsed.append(cf)
        findings = audit_many(parsed, audit_scale)
        k = st.columns(4)
        k[0].metric("Course files", len(parsed))
        k[1].metric("Errors", sum(f.severity == "error" for f in findings))
        k[2].metric("Warnings", sum(f.severity == "warning" for f in findings))
        k[3].metric("Notes", sum(f.severity == "info" for f in findings))
        st.dataframe(pd.DataFrame([{"File": cf.path, "Course": cf.label, "COs": len(cf.cos), "Mapping rows": len(cf.po_map),
                                    "Lab experiments": len(cf.experiments)} for cf in parsed]), hide_index=True, width="stretch")
        order = {"error": 0, "warning": 1, "info": 2}
        for f in sorted(findings, key=lambda f: (order[f.severity], f.course)):
            (st.error if f.severity == "error" else st.warning if f.severity == "warning" else st.info)(
                f"**{f.course} {f.where}**: {f.message}")

# --------------------------------------------------------------------------- 7 export

with tabs[6]:
    m = ss.matrix
    if m:
        stem = m.course.code or "course"
        with tempfile.TemporaryDirectory() as tmp:
            x = write_excel(m, Path(tmp) / f"{stem}_CO_PO.xlsx", ss.issues, ss.attainment)
            p = write_pdf(m, Path(tmp) / f"{stem}_CO_PO_report.pdf", ss.issues, ss.attainment)
            xb, pb = x.read_bytes(), p.read_bytes()
        c1, c2, c3 = st.columns(3)
        c1.download_button("Excel workbook", xb, f"{stem}_CO_PO.xlsx", type="primary")
        c2.download_button("PDF report", pb, f"{stem}_CO_PO_report.pdf")
        c3.download_button("Mapping (JSON)", json.dumps(m.to_dict(), indent=2), f"{stem}_mapping.json")
        st.caption("The Excel matrix keeps drop-downs, colours and live averages, so you can adjust it later.")
    else:
        st.info("Create the mapping first.")
    st.subheader("Templates")
    t1, t2, t3 = st.columns(3)
    t1.download_button("Marks template", (SAMPLES / "CS301_marks.csv").read_bytes(), "marks_template.csv")
    t2.download_button("Question map template", (SAMPLES / "CS301_question_map.csv").read_bytes(), "question_map_template.csv")
    t3.download_button("Faculty mapping template", (SAMPLES / "CS301_faculty_mapping.csv").read_bytes(), "faculty_mapping_template.csv")
