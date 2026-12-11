"""Tests for the CO-PO mapper capstone."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest
from copo.agents import COWriterAgent, MapperAgent, ReaderAgent, ReviewerAgent, explain_cell, review_loop
from copo.attainment import AttainmentConfig, compute, compute_from_files, read_marks, read_question_map
from copo.bloom import check_co, classify, strip_preamble
from copo.compare import compare, read_matrix_csv, weighted_kappa
from copo.export_excel import write_excel
from copo.export_pdf import write_pdf
from copo.frameworks import NBA_2015, NBA_2024, get_framework, load_psos
from copo.model import CoPoMatrix, Course, CourseOutcome
from copo.pipeline import run
from copo.review import review
from copo.rules import cap_for, rule_map
from copo.syllabus import parse_syllabus
from openpyxl import load_workbook

from agentcore import MockLLM

SAMPLES = Path(__file__).resolve().parents[1] / "capstones" / "copo_mapper" / "data" / "samples"
DS = SAMPLES / "CS301_data_structures_syllabus.txt"
SE = SAMPLES / "CS402_software_engineering_syllabus.txt"
PSOS = load_psos(SAMPLES / "psos_cse.json")


# ----------------------------------------------------------------- frameworks


def test_frameworks_have_expected_outcomes():
    assert [o.id for o in NBA_2024.pos] == [f"PO{i}" for i in range(1, 12)]
    assert [o.id for o in NBA_2015.pos] == [f"PO{i}" for i in range(1, 13)]
    assert NBA_2024.get("PO6").themes == ("society", "environment")
    assert NBA_2015.get("PO12").title == "Life-long learning"
    fw = get_framework("nba2024", PSOS)
    assert fw.ids[-2:] == ["PSO1", "PSO2"] and len(fw.outcomes) == 13


# ----------------------------------------------------------------- Bloom


@pytest.mark.parametrize(
    "co, level",
    [
        ("List the types of graphs", 1),
        ("Explain the working of a stack", 2),
        ("Apply hashing to implement a symbol table", 3),
        ("Analyze the time complexity of quick sort", 4),
        ("Evaluate and justify the choice of a process model", 5),
        ("Design and develop a library management system", 6),
        ("Apply testing techniques to verify and validate software", 3),  # 'to verify' is a purpose clause
        ("CO3: Students will be able to compare sorting algorithms", 4),
    ],
)
def test_bloom_levels(co, level):
    assert classify(co).level == level


def test_co_quality_checks():
    assert any("not measurable" in p for p in check_co("Understand the basics of linked lists and trees"))
    assert check_co("Apply stacks and queues to evaluate arithmetic expressions in compilers") == []
    assert strip_preamble("On successful completion of the course, students will be able to design circuits") == "Design circuits"


# ----------------------------------------------------------------- syllabus


def test_parse_sample_syllabus():
    s = parse_syllabus(DS.read_text())
    assert (s.code, s.title, s.course_type) == ("CS301", "Data Structures", "theory")
    assert [u.number for u in s.units] == [1, 2, 3, 4, 5]
    assert s.units[2].title == "Trees" and s.units[2].hours == 9
    assert "asymptotic notations (Big-O, Omega, Theta)" in s.units[0].topics
    assert len(s.outcomes) == 6 and s.outcomes[4].startswith("Analyze and compare")


def test_parse_module_layout_and_lab_detection():
    text = "Subject Code: EC251\nSubject Name: Digital Electronics Lab\nList of Experiments\nModule-1: Logic gates - 6 hrs\nVerify truth tables\nModule-2: Adders\nHalf adder, full adder"
    s = parse_syllabus(text)
    assert s.code == "EC251" and s.course_type == "lab"
    assert [u.title for u in s.units] == ["Logic gates", "Adders"]


# ----------------------------------------------------------------- rules and review


def _cos(path=DS):
    return COWriterAgent().from_statements(parse_syllabus(path.read_text()).outcomes)


def test_rule_map_respects_bloom_caps():
    m = rule_map(Course("CS301", "DS"), get_framework("nba2024", PSOS), _cos())
    for co in m.cos:
        for o in m.outcomes:
            assert m.level(co.id, o.id) <= cap_for(o, co.bloom_level)
    assert m.level("CO6", "PO3") == 3  # design and develop
    assert m.level("CO5", "PO2") == 3  # analyze
    assert m.level("CO1", "PO3") == 0  # explain cannot be design
    assert all(m.level(c.id, "PO7") == 0 for c in m.cos)  # nothing about ethics in this course


def test_rule_map_finds_professional_outcomes():
    m = rule_map(Course("CS402", "SE"), get_framework("nba2024"), _cos(SE))
    assert m.level("CO6", "PO8") == 3  # team
    assert m.level("CO6", "PO7") == 3  # ethics
    assert m.level("CO5", "PO10") == 3  # cost, effort, schedule
    assert m.level("CO2", "PO9") >= 2  # document an SRS


def test_rules_agree_with_sample_faculty_mapping():
    for path, code in ((DS, "CS301"), (SE, "CS402")):
        m = rule_map(Course(code, ""), get_framework("nba2024", PSOS), _cos(path))
        a = compare(m, read_matrix_csv(SAMPLES / f"{code}_faculty_mapping.csv"))
        assert a.within_one >= 0.95 and a.kappa >= 0.8, a.summary()


def test_reviewer_flags_and_fixes_bad_cells():
    fw = get_framework("nba2024")
    co = CourseOutcome.make("CO1", "Explain the concepts of arrays and linked lists")
    m = CoPoMatrix(Course("X", "Y"), fw, [co])
    m.set("CO1", "PO1", 2, "Explaining arrays and linked lists builds core knowledge.")
    m.set("CO1", "PO3", 3, "related to PO3")
    m.set("CO1", "PO8", 2, "Students learn about arrays in this course unit.")
    issues = review(m)
    msgs = " ".join(str(i) for i in issues)
    assert "exceeds what a L2 Understand CO supports" in msgs
    assert "too generic" in msgs
    assert "never mentions it" in msgs
    remaining = review_loop(m, MapperAgent(fw), ReviewerAgent())
    assert m.level("CO1", "PO3") == 1 and m.level("CO1", "PO8") == 0
    assert not [i for i in remaining if i.severity == "error"]


# ----------------------------------------------------------------- LLM mode with a mock model


def _mock_mapper_llm():
    """A fake model that maps every CO the same way, including one over-strong cell."""

    def respond(messages):
        prompt = messages[-1].content
        ids = re.findall(r"^(PO\d+|PSO\d+) \(", prompt, re.M)
        out = []
        for oid in ids:
            level = {"PO1": 3, "PO2": 2, "PO3": 3}.get(oid, 0)
            out.append({"outcome": oid, "level": level, "justification": "The CO's verb and content develop this outcome directly." if level else ""})
        return json.dumps({"mappings": out})

    return MockLLM(responder=respond)


def test_llm_mapper_validates_and_caps():
    fw = get_framework("nba2024", PSOS)
    llm = _mock_mapper_llm()
    m = MapperAgent(fw, llm).map(Course("CS301", "DS"), _cos())
    assert llm.calls == 6
    assert m.cell("CO1", "PO1").source == "llm"
    assert m.level("CO1", "PO3") == 1  # model said 3, Bloom cap for L2 is 1
    assert "capped" in m.cell("CO1", "PO3").justification
    assert m.level("CO6", "PO3") == 3
    prompt = llm.history[0][-1].content
    assert "Reference mapping from a transparent rules engine" in prompt and "Rubric for" in prompt


def test_llm_mapper_falls_back_to_rules_on_garbage():
    fw = get_framework("nba2024")
    m = MapperAgent(fw, MockLLM(default="I refuse to output JSON")).map(Course("CS301", "DS"), _cos())
    assert m.cell("CO6", "PO3").source == "rules" and m.level("CO6", "PO3") == 3


def test_co_writer_drafts_with_and_without_model():
    s = parse_syllabus(DS.read_text())
    drafts = COWriterAgent().draft(s)
    assert len(drafts) == 5 and drafts[0].statement.startswith("Explain")
    assert [c.bloom_level for c in drafts] == [2, 3, 4, 4, 5] and [c.units for c in drafts] == [[1], [2], [3], [4], [5]]
    reply = json.dumps({"cos": [{"statement": f"Apply {u.title.lower()} concepts to solve programming problems", "units": [u.number]} for u in s.units]})
    llm_drafts = COWriterAgent(MockLLM([reply])).draft(s)
    assert [c.bloom_level for c in llm_drafts] == [3] * 5 and llm_drafts[2].units == [3]


def test_co_writer_rewrites_non_measurable():
    llm = MockLLM(['{"statement": "Explain the operations of singly and doubly linked lists"}'])
    cos = COWriterAgent(llm).from_statements(["Understand linked lists"], improve=True)
    assert cos[0].statement.startswith("Explain") and cos[0].bloom_level == 2


def test_reader_uses_llm_for_unusual_layout():
    reply = json.dumps({"code": "MA101", "title": "Calculus", "course_type": "theory",
                        "units": [{"number": 1, "title": "Limits", "topics": ["limits"]}, {"number": 2, "title": "Derivatives", "topics": ["rules"]}]})
    s = ReaderAgent(MockLLM([reply])).read("Calculus\nWeek 1 limits\nWeek 2 derivatives", is_text=True)
    assert s.title == "Calculus" and [u.title for u in s.units] == ["Limits", "Derivatives"]


# ----------------------------------------------------------------- attainment


def test_attainment_by_hand():
    fw = get_framework("nba2024")
    cos = [CourseOutcome.make("CO1", "Apply stacks to evaluate expressions"), CourseOutcome.make("CO2", "Analyze sorting algorithms")]
    m = CoPoMatrix(Course(), fw, cos)
    m.set("CO1", "PO1", 3)
    m.set("CO2", "PO1", 1)
    m.set("CO2", "PO2", 3)
    marks = read_marks(io.StringIO("student_id,Q1,Q2,SEE\nA,8,3,70\nB,9,4,40\nC,5,9,65\nD,7,AB,80\n"))
    qs = read_question_map(io.StringIO("question,co,max_marks,component\nQ1,CO1,10,CIE\nQ2,CO2,10,CIE\nSEE,ALL,100,SEE\n"))
    r = compute(m, marks, qs, AttainmentConfig())
    co1, co2 = r.co("CO1"), r.co("CO2")
    assert co1.pct_attained == {"internal": 75.0, "external": 75.0} and co1.final == 3.0
    assert co2.students["internal"] == 3  # D was absent
    assert co2.pct_attained["internal"] == pytest.approx(33.3) and co2.levels["internal"] == 0
    assert co2.final == pytest.approx(0.4 * 0 + 0.6 * 3)
    assert r.pos["PO1"] == pytest.approx((3 * 3.0 + 1 * 1.8) / 4, abs=0.01)
    assert r.pos["PO2"] == pytest.approx(1.8) and r.pos["PO3"] is None
    assert not co2.attained and "CO2" in r.gaps()[0]


def test_attainment_rejects_unknown_columns():
    m = CoPoMatrix(Course(), get_framework(), [CourseOutcome.make("CO1", "Apply x to y problems")])
    with pytest.raises(ValueError, match="not in the marks file"):
        compute(m, read_marks(io.StringIO("id,Q1\nA,5\n")), read_question_map(io.StringIO("question,co,max_marks\nQ9,CO1,10\n")))


# ----------------------------------------------------------------- comparison


def test_weighted_kappa():
    assert weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3]) == 1.0
    assert weighted_kappa([0, 0, 3, 3], [3, 3, 0, 0]) < 0


# ----------------------------------------------------------------- end to end and exports


def test_pipeline_end_to_end_with_exports(tmp_path):
    result = run(
        str(DS),
        psos=PSOS,
        marks_csv=str(SAMPLES / "CS301_marks.csv"),
        question_map_csv=str(SAMPLES / "CS301_question_map.csv"),
        survey_csv=str(SAMPLES / "CS301_course_exit_survey.csv"),
        verbose=False,
    )
    m, att = result.matrix, result.attainment
    assert att is not None and att.n_students == 60 and len(att.cos) == 6
    xlsx = write_excel(m, tmp_path / "out.xlsx", result.issues, att)
    pdf = write_pdf(m, tmp_path / "out.pdf", result.issues, att)
    wb = load_workbook(xlsx)
    assert wb.sheetnames[:5] == ["CO-PO Matrix", "Justifications", "Unit-CO map", "Course Outcomes", "PO & PSO Statements"]
    ws = wb["CO-PO Matrix"]
    assert ws["D5"].value == "PO1" and ws["D11"].value == 2  # CO6 / PO1
    assert ws["D12"].value.startswith("=IFERROR(ROUND(AVERAGE(D6:D11)")
    assert pdf.read_bytes()[:4] == b"%PDF" and pdf.stat().st_size > 5000
    m.save(tmp_path / "m.json")
    again = CoPoMatrix.load(tmp_path / "m.json")
    assert again.row("CO6") == m.row("CO6") and again.framework.ids == m.framework.ids
    assert "Rule engine strength 3" in explain_cell(again, "CO6", "PO3")


def test_compute_from_files_matches_pipeline():
    m = rule_map(Course("CS301", "DS"), get_framework("nba2015"), _cos())
    r = compute_from_files(m, SAMPLES / "CS301_marks.csv", SAMPLES / "CS301_question_map.csv")
    assert set(r.pos) == {f"PO{i}" for i in range(1, 13)}
    assert all(c.indirect is None for c in r.cos)


@pytest.mark.parametrize("component, external", [("SEE", True), ("ESE", True), ("End-Sem", True), ("SEE_2024", True),
                                                  ("Presentation", False), ("CIE1", False), ("Seed quiz", False)])
def test_external_component_detection(component, external):
    from copo.attainment import Question

    assert Question("q", ["CO1"], 10, component).external is external
