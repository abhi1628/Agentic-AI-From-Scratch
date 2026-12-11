"""Tests for the High/Low scale, sparsity, course-file audit and syllabus-book reader (v1.1)."""

from __future__ import annotations

from pathlib import Path

import docx
import pytest
from copo.__main__ import main as cli
from copo.agents import MapperAgent, ReviewerAgent, review_loop
from copo.bloom import classify
from copo.compare import compare
from copo.coursefile import audit, audit_many, faculty_matrix, read_course_file
from copo.frameworks import get_framework, load_psos
from copo.model import Course, CourseOutcome
from copo.review import review
from copo.rgpv import find, normalise_code, parse_library
from copo.rules import map_cell, mask_false_friends, pso_profiles, rule_map
from copo.scale import HIGH_LOW, THREE_LEVEL, Scale
from copo.sparsity import SparsityPolicy, density, enforce

SAMPLES = Path(__file__).resolve().parents[1] / "capstones" / "copo_mapper" / "data" / "samples"
PSOS = load_psos(SAMPLES / "psos_cse.json")
FW12 = get_framework("nba2015", PSOS)

DBMS_COS = [
    "Explain the fundamental concepts of databases, data models and DBMS architecture.",
    "Apply relational algebra and SQL commands to query and manage relational databases.",
    "Analyze relational schemas using functional dependencies and normalization.",
    "Evaluate transaction processing and concurrency control techniques to ensure database integrity.",
    "Design efficient database storage and indexing structures using hashing techniques.",
]


def cos_of(statements):
    return [CourseOutcome.make(f"CO{i}", s) for i, s in enumerate(statements, 1)]


# ----------------------------------------------------------------- scale


def test_scale_collapse_label_and_parse():
    hl = Scale("HL", 2)
    assert [hl.collapse(v) for v in (0, 1, 2, 3)] == [0, 0, 2, 3]
    assert [hl.label(v) for v in (0, 2, 3)] == ["-", "L", "H"]
    assert [hl.parse(t) for t in ("H", "M", "L", "3", "2", "1", "-", "", "High", "Low")] == [3, 2, 2, 3, 2, 2, 0, 0, 3, 2]
    assert Scale("HL", 1).collapse(2) == 1
    assert THREE_LEVEL.parse("M") == 2 and THREE_LEVEL.parse("L") == 1
    with pytest.raises(ValueError):
        Scale("HML")


def test_high_low_matrix_uses_only_high_and_low():
    m = rule_map(Course("CD304", "DBMS"), FW12, cos_of(DBMS_COS), HIGH_LOW)
    values = {m.level(c.id, o.id) for c in m.cos for o in m.outcomes}
    assert values <= {0, 2, 3}
    assert all(m.mapped(c.id, pos_only=True) for c in m.cos), "every CO keeps at least one PO"
    assert m.label("CO1", "PO1") == "H"  # explaining fundamentals is engineering knowledge


# ----------------------------------------------------------------- sparsity


def test_sparsity_removes_full_columns_and_caps_rows():
    m = rule_map(Course("X", "Dense", "project"), FW12, cos_of(DBMS_COS), HIGH_LOW)
    for c in m.cos:  # make it dense on purpose
        for o in ("PO1", "PO5", "PO9", "PO10", "PO11", "PO12"):
            m.set(c.id, o, 2, "forced", score=2.0)
    changes = enforce(m, SparsityPolicy(max_pos=4, max_psos=2))
    d = density(m)
    assert changes and d["full_columns"] == []
    assert all(len([o for o in m.mapped(c.id) if o.startswith("PO")]) <= 4 for c in m.cos)
    assert all(m.mapped(c.id, pos_only=True) for c in m.cos)
    assert any("Sparsity policy" in n for n in m.notes)


def test_review_loop_applies_sparsity_and_reviewer_flags_full_columns():
    m = rule_map(Course("X", "T"), FW12, cos_of(DBMS_COS), HIGH_LOW)
    for c in m.cos:
        m.set(c.id, "PO12", 2, "Every CO maps to life-long learning in this test.")
    assert any(i.outcome == "PO12" and "every CO" in i.message for i in review(m))
    mapper = MapperAgent(FW12, None, scale=HIGH_LOW)
    m2 = mapper.map(Course("X", "T"), cos_of(DBMS_COS))
    for c in m2.cos:
        m2.set(c.id, "PO12", 2, "Every CO maps to life-long learning in this test.")
    review_loop(m2, mapper, ReviewerAgent(None), rounds=1, sparsity=SparsityPolicy())
    assert "PO12" not in density(m2)["full_columns"]


def test_reviewer_flags_values_outside_the_scale():
    m = rule_map(Course("X", "T"), FW12, cos_of(DBMS_COS), HIGH_LOW)
    m.set("CO2", "PO5", 1, "Students use SQL tools to query databases.")
    assert any("not on this matrix's scale" in i.message for i in review(m))


# ----------------------------------------------------------------- rules


def test_bloom_skips_adverbs_and_participles():
    assert classify("Skilfully demonstrate polymorphism by implementing method overriding").level == 3
    r = classify("Demonstrate OOP principles by designing classes, using access modifiers, creating instances")
    assert r.level == 3 and r.verb == "demonstrate"


def test_false_friends_do_not_trigger_professional_outcomes():
    assert "management" not in mask_false_friends("effective data management and concurrency management")
    co = CourseOutcome.make("CO1", "Design and develop an ATM system with effective data management and static members.")
    course = Course("X", "OOP")
    assert map_cell(FW12.get("PO11"), co, course)[0] == 0
    assert map_cell(FW12.get("PO9"), co, course)[0] == 0
    co2 = CourseOutcome.make("CO2", "Analyze social network graphs to derive meaningful insights.")
    assert map_cell(FW12.get("PO6"), co2, course)[0] == 0


def test_pso_title_decides_its_profile():
    from copo.frameworks import Outcome

    systems = Outcome("PSO1", "", "Proficiency in Computer Systems: develop programs for system software and networking.", ("pso",))
    assert pso_profiles(systems) == ["systems"]


def test_lab_experiments_add_evidence_for_tools():
    co = CourseOutcome.make("CO1", "Apply SQL commands to query relational databases.")
    labs = ["Write SQL queries to create and query relational database tables using MySQL."]
    level, _, lines, _ = map_cell(FW12.get("PO5"), co, Course("X", "DBMS", "theory+lab"), labs)
    assert level == 3 and any("lab experiment 1" in ln for ln in lines)


# ----------------------------------------------------------------- course files


def make_course_file(path: Path, subject: str, code: str, cos: list[str], matrix: dict[str, dict[str, str]],
                     extra_refs: str = "", psos=None, pso_rows=None) -> Path:
    d = docx.Document()
    t = d.add_table(rows=3, cols=2)
    for r, (k, v) in enumerate((("Name of Subject", subject), ("Subject Code", code), ("Semester", "3rd"))):
        t.cell(r, 0).text, t.cell(r, 1).text = k, v
    d.add_paragraph("1. Program Outcomes")
    for i in range(1, 13):
        d.add_paragraph(f"PO{i}: Engineering outcome number {i} described in one full sentence for the test.")
    for i, p in enumerate(psos or [], 1):
        d.add_paragraph(f"PSO {i}: {p}")
    d.add_paragraph("3. Course Outcome")
    for i, c in enumerate(cos, 1):
        d.add_paragraph(f"CO{i} - {c}")
    d.add_paragraph("6. Syllabus")
    d.add_paragraph("Unit I: Introduction to the subject with a long enough description of topics and subtopics here.")
    d.add_paragraph("11. Laboratory")
    lab = d.add_table(rows=3, cols=2)
    lab.cell(0, 0).text, lab.cell(0, 1).text = "Sr. No", "Name of Experiment"
    lab.cell(1, 0).text, lab.cell(1, 1).text = "1", "Write SQL queries to create relational database tables"
    lab.cell(2, 0).text, lab.cell(2, 1).text = "2", "Normalize a relational schema using functional dependencies"
    d.add_paragraph("12. Mapping of Course Outcomes and Program Outcomes")
    rows = sorted(matrix, key=lambda x: int(x[2:]))
    mt = d.add_table(rows=2 + len(rows), cols=13)
    mt.cell(0, 0).text, mt.cell(0, 1).text = "Course Outcomes", "Program Outcomes"
    mt.cell(1, 0).text = "Course Outcomes"
    for j in range(1, 13):
        mt.cell(1, j).text = str(j)
    for r, co in enumerate(rows, 2):
        mt.cell(r, 0).text = co
        for j in range(1, 13):
            mt.cell(r, j).text = matrix[co].get(f"PO{j}", "")
    if pso_rows:
        d.add_paragraph("Mapping of Course Outcomes and Program Specific Outcomes")
        pt = d.add_table(rows=1 + len(pso_rows), cols=1 + len(cos))
        pt.cell(0, 0).text = "Program Specific Outcomes"
        for j in range(1, len(cos) + 1):
            pt.cell(0, j).text = str(j)
        for r, (pso, vals) in enumerate(pso_rows.items(), 1):
            pt.cell(r, 0).text = pso
            for j, v in enumerate(vals, 1):
                pt.cell(r, j).text = v
    if extra_refs:
        d.add_paragraph(extra_refs)
    d.save(path)
    return path


COPIED = {"CO1": {"PO2": "3", "PO4": "2", "PO12": "3"}, "CO2": {"PO1": "3", "PO3": "2"},
          "CO3": {"PO3": "3", "PO5": "2"}, "CO4": {"PO2": "3", "PO11": "2"}}


def test_read_course_file(tmp_path):
    p = make_course_file(tmp_path / "dbms.docx", "Database Management System", "CD 304", DBMS_COS, COPIED,
                         psos=["Proficiency in Computer Systems: build efficient systems.",
                               "Proficiency in Software Development: build software."],
                         pso_rows={"PSO1": ["H", "M", "H", "H", "M"], "PSO2": ["M", "H", "H", "H", "H"]})
    cf = read_course_file(p)
    assert (cf.code, cf.subject, cf.semester) == ("CD 304", "Database Management System", "3rd")
    assert len(cf.cos) == 5 and cf.cos[0].startswith("Explain")
    assert cf.po_count == 12 and len(cf.psos) == 2
    assert len(cf.experiments) == 2
    assert cf.po_map["CO1"]["PO12"] == "3" and "CO5" not in cf.po_map
    assert cf.pso_map["CO2"]["PSO1"] == "M"
    fac = faculty_matrix(cf, HIGH_LOW)
    assert fac["CO1"]["PO12"] == 3 and fac["CO1"]["PO4"] == 2 and fac["CO2"]["PSO1"] == 2


def test_audit_finds_the_classic_problems(tmp_path):
    dl_matrix = dict(COPIED, CO5={"PO6": "3", "PO10": "2", "PO12": "3"})
    dbms = read_course_file(make_course_file(tmp_path / "a.docx", "Database Management System", "CD304", DBMS_COS, COPIED))
    ml = read_course_file(make_course_file(
        tmp_path / "b.docx", "Machine Learning", "CD502",
        ["Describe the theories and algorithms in machine learning.", "Find the optimal hyper parameters of algorithms.",
         "Examine a problem and determine whether machine learning can solve it.", "Solve real world problems using machine learning."],
        COPIED))
    dl = read_course_file(make_course_file(
        tmp_path / "c.docx", "Deep Learning", "CD601",
        ["Describe the fundamentals and techniques of deep learning.", "Identify the on-going research in computer vision.",
         "Evaluate deep networks using performance parameters.", "Design and validate deep neural networks as per requirements."],
        dl_matrix, extra_refs="Students will be capable of CO5 tasks."))
    dense = read_course_file(make_course_file(
        tmp_path / "d.docx", "OOPM", "CS305", DBMS_COS,
        {f"CO{i}": {"PO1": "H", "PO2": "H", "PO5": "H", "PO10": "M"} for i in range(1, 6)}))
    text = "\n".join(str(f) for f in audit_many([dbms, ml, dl, dense], "HL"))
    assert "no mapping row for CO5" in text
    assert "refers to CO5, but only CO1 to CO4 are defined" in text
    assert "mapping rows for CO5, which are not defined" in text
    assert "the same CO-PO matrix appears in 3 different courses" in text
    assert "PO1: mapped by every CO" in text
    assert "uses M; the department policy is High and Low only" in text
    assert "High on problem analysis for an L2 Understand CO" in text
    assert "11 POs" in text
    assert not [f for f in audit(dbms) if "wording" in f.message]


# ----------------------------------------------------------------- syllabus book

BOOK = """RAJIV GANDHI PROUDYOGIKI VISHWAVIDYALAYA, BHOPAL
New Scheme Based On AICTE Flexible Curricula
CSE-Data Science, III-Semester
CD304 Database Management Systems
1. Basic Concepts of Data and Information, Overview of Information Systems, File
organization and access methods; Introduction to DBMS.
2. Relational Data Model: Domains, Tuples, Attributes, Relations, keys, Relational Algebra, SQL.
3. Normalization Theory: Functional Dependencies, Normal forms 1NF, 2NF, 3NF and BCNF.
4. Transaction Processing: Concurrency and Recovery, Serializability, Locks.
5. Storage structure: Hashing techniques, Indexing techniques.
Text Books
1. Korth, Database Systems.

RAJIV GANDHI PROUDYOGIKI VISHWAVIDYALAYA, BHOPAL
New Scheme Based On AICTE Flexible Curricula
CSE-Data Science/Data Science, VI semester
Departmental Elective CD 603 (A) Big Data Analytics
COURSE OUTCOMES:
After completing the course, student should be able to:
1. Explain the concept and challenges of Big Data.
2. Develop Big Data solutions using the Hadoop ecosystem.
Unit-I
Introduction to Big data, Big data characteristics, Types of data.
Unit-II
Introduction to Hadoop: Core Hadoop components, HDFS, MapReduce.
List of Experiments:
1. Install and configure a Hadoop cluster in pseudo distributed mode.
2. Write a MapReduce program to count words in a large file.
References
1. Big Data book.
"""


def test_parse_syllabus_book():
    lib = parse_library(BOOK)
    assert [c.code for c in lib] == ["CD304", "CD603 (A)"]
    dbms, bda = lib
    assert dbms.semester == "3" and dbms.branch == "CSE-Data Science"
    assert len(dbms.syllabus.units) == 5 and dbms.syllabus.units[1].title == "Relational Data Model"
    assert bda.semester == "6" and len(bda.syllabus.units) == 2
    assert bda.syllabus.outcomes[1].startswith("Develop Big Data solutions")
    assert len(bda.syllabus.experiments) == 2 and bda.syllabus.course_type == "theory+lab"
    assert normalise_code("CD 603 (A)") == normalise_code("cd603a") == "CD603A"
    assert find(lib, "cd 603(a)")[0].title == "Big Data Analytics"


def test_cli_audit_remap_and_rgpv(tmp_path, capsys):
    p = make_course_file(tmp_path / "dbms.docx", "Database Management System", "CD 304", DBMS_COS, COPIED)
    assert cli(["audit", str(p)]) == 0
    assert "no mapping row for CO5" in capsys.readouterr().out
    assert cli(["remap", str(p), "--out-dir", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "H = High (3), L = Low (2)" in out and "precision / recall" in out
    assert (tmp_path / "out" / "CD304_remap_CO_PO.xlsx").exists()
    book = tmp_path / "book.txt"
    book.write_text(BOOK, encoding="utf-8")
    assert cli(["rgpv", str(book), "--list"]) == 0
    assert "2 courses" in capsys.readouterr().out
    assert cli(["rgpv", str(book), "--code", "CD603A", "--out-dir", str(tmp_path / "out")]) == 0
    assert "COs from the syllabus" in capsys.readouterr().out


def test_compare_reports_precision_and_recall():
    m = rule_map(Course("CD304", "DBMS"), FW12, cos_of(DBMS_COS), HIGH_LOW)
    fac = {c.id: {o.id: m.level(c.id, o.id) for o in m.outcomes} for c in m.cos}
    a = compare(m, fac)
    assert a.precision == a.recall == a.exact == 1.0 and a.two_level


# ----------------------------------------------------------------- Unit-to-CO table (v1.2)

from copo.units import check as check_units  # noqa: E402
from copo.units import parse_links, parse_unit_list, read_csv, suggest, write_csv  # noqa: E402

DBMS_UNITS = {
    1: "Basic concepts: data models, schemas, DBMS architecture, ER model, data independence",
    2: "Relational data model: relational algebra, SQL queries, joins, nested queries, PL/SQL",
    3: "Normalization: functional dependencies, normal forms 1NF 2NF 3NF BCNF, query optimization",
    4: "Transaction processing: concurrency control, locks, serializability, recovery",
    5: "Storage structure: file organization, hashing techniques, indexing, B-trees",
}


def test_parse_unit_lists_and_links():
    assert parse_unit_list("I and II") == [1, 2]
    assert parse_unit_list("Unit 1 & 3") == [1, 3]
    assert parse_unit_list("III to V") == [3, 4, 5]
    assert parse_unit_list("1-3, 5") == [1, 2, 3, 5]
    assert parse_links("CO1: 1-2; CO2: 3\nCO 3 = 3,4") == {"CO1": [1, 2], "CO2": [3], "CO3": [3, 4]}


def test_suggest_is_many_to_many_and_covers_every_unit():
    cos = cos_of(DBMS_COS)
    links = suggest(cos, DBMS_UNITS)
    assert 1 in links["CO1"] and 2 in links["CO2"] and 3 in links["CO3"] and 4 in links["CO4"] and 5 in links["CO5"]
    covered = {u for v in links.values() for u in v}
    assert covered == set(DBMS_UNITS)
    cos[0].units = [1, 2]  # a teacher's own link is kept
    assert suggest(cos, DBMS_UNITS)["CO1"] == [1, 2]


def test_unit_checks_and_csv_round_trip(tmp_path):
    cos = cos_of(DBMS_COS)
    cos[0].units, cos[1].units, cos[2].units = [1, 2], [2], [3, 7]
    found = check_units(cos, list(DBMS_UNITS))
    text = " ".join(f"{w} {m}" for _, w, m in found)
    assert "CO4 is not linked" in text and "Unit 4 is not covered" in text and "unit 7" in text
    p = tmp_path / "units.csv"
    write_csv(cos, {n: t[:20] for n, t in DBMS_UNITS.items()}, p)
    assert read_csv(p) == {"CO1": [1, 2], "CO2": [2], "CO3": [3]}


def test_units_feed_mapping_evidence_and_exports(tmp_path):
    co = CourseOutcome.make("CO1", "Apply query techniques to manage relational databases.", units=[2])
    units = {2: "Relational model: SQL queries with MySQL, joins, PL/SQL"}
    m = rule_map(Course("X", "DBMS"), FW12, [co], HIGH_LOW, unit_texts=units)
    assert m.level("CO1", "PO5") == 3 or any("unit 2" in e for e in m.cell("CO1", "PO5").evidence)
    from copo.export_excel import write_excel
    from copo.export_pdf import write_pdf
    from openpyxl import load_workbook

    x = write_excel(m, tmp_path / "u.xlsx")
    assert "Unit-CO map" in load_workbook(x).sheetnames
    assert write_pdf(m, tmp_path / "u.pdf").stat().st_size > 1000
    m2 = type(m).from_dict(m.to_dict())
    assert m2.unit_texts == units and m2.cos[0].units == [2]


def test_course_file_unit_links_from_test_tables(tmp_path):
    p = make_course_file(tmp_path / "dbms.docx", "Database Management System", "CD304", DBMS_COS, COPIED)
    d = docx.Document(p)
    t = d.add_table(rows=4, cols=3)
    for r, vals in enumerate([("Assignment Test I", "Qs. No.", "CO"), ("Unit I and II", "1", "1"),
                              ("Unit I and II", "2", "2"), ("Unit III", "3", "3")]):
        for j, v in enumerate(vals):
            t.cell(r, j).text = v
    d.save(p)
    cf = read_course_file(p)
    assert cf.unit_links == {"CO1": {1, 2}, "CO2": {1, 2}, "CO3": {3}}
    assert cli(["remap", str(p), "--out-dir", str(tmp_path / "o")]) == 0
