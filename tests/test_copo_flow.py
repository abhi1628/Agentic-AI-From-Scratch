"""v1.4: one CO per unit with rising Bloom levels, teachers' own COs, and the unit-wise lecture plan."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from copo.bloom import check_co, classify
from copo.export_excel import write_excel
from copo.export_pdf import write_pdf
from copo.lecture_plan import allocate, make_plan, merge_fragments, to_csv, unit_summary
from copo.pipeline import map_course
from copo.syllabus import Syllabus, Unit, parse_syllabus
from copo.unitcos import (
    advice,
    even_groups,
    format_groups,
    parse_groups,
    rising_levels,
    split_statements,
    unit_cos,
    write_co,
)

SAMPLES = Path(__file__).resolve().parents[1] / "capstones" / "copo_mapper" / "data" / "samples"
DS = parse_syllabus((SAMPLES / "CS301_data_structures_syllabus.txt").read_text(encoding="utf-8"))
SE = parse_syllabus((SAMPLES / "CS402_software_engineering_syllabus.txt").read_text(encoding="utf-8"))


# ----------------------------------------------------------------- unit-wise COs


@pytest.mark.parametrize(("n", "top", "expected"), [
    (1, 5, [3]), (2, 5, [2, 5]), (4, 5, [2, 3, 4, 5]), (5, 5, [2, 3, 4, 4, 5]), (5, 6, [2, 3, 4, 5, 6]),
    (6, 5, [2, 3, 3, 4, 4, 5]),
])
def test_levels_rise_through_the_course(n, top, expected):
    assert rising_levels(n, top) == expected


@pytest.mark.parametrize("s", [DS, SE], ids=["data-structures", "software-engineering"])
def test_one_measurable_co_per_unit(s):
    cos = unit_cos(s)
    assert [c.units for c in cos] == [[u.number] for u in s.units]
    levels = [c.bloom_level for c in cos]
    assert levels == sorted(levels) and levels[0] == 2 and levels[-1] >= 5
    for c in cos:
        assert check_co(c.statement) == [], c.statement  # measurable verb, sensible length
        assert classify(c.statement).level == c.bloom_level
        assert "(" not in c.statement and ")" not in c.statement


def test_co_text_names_the_unit_content():
    cos = unit_cos(DS)
    assert "stack" in cos[1].statement.lower() and "trees" in cos[2].statement.lower()
    assert cos[1].statement.startswith("Implement")  # algorithmic unit -> Implement, not a vague Apply


def test_verb_follows_the_content():
    maths = [Unit(1, "Laplace Transform", ["Laplace transform of standard functions", "inverse transforms"])]
    general = [Unit(1, "Communication Skills", ["Group discussion", "Report writing"])]
    assert write_co(3, maths).startswith("Solve")
    assert write_co(3, general).startswith("Apply")
    assert write_co(6, general, "project").startswith("Design and develop")


def test_lab_courses_end_at_create():
    s = Syllabus("CS1L", "Lab", "", "theory+lab", [Unit(i, f"Topic {i}", ["alpha beta", "gamma delta"]) for i in (1, 2, 3)])
    assert [c.bloom_level for c in unit_cos(s)] == [2, 4, 6]


def test_merged_units_give_one_co():
    groups = parse_groups("1-2, 3, 4, 5", [1, 2, 3, 4, 5])
    assert groups == [[1, 2], [3], [4], [5]] and format_groups(groups) == "1-2, 3, 4, 5"
    cos = unit_cos(DS, groups)
    assert [c.units for c in cos] == [[1, 2], [3], [4], [5]] and [c.bloom_level for c in cos] == [2, 3, 4, 5]
    assert parse_groups("2, 4", [1, 2, 3, 4]) == [[1], [2], [3], [4]]  # units not named get their own CO
    assert even_groups([1, 2, 3, 4, 5, 6], 4) == [[1, 2], [3, 4], [5], [6]]


def test_pasted_cos_are_cleaned_and_checked():
    text = "CO1: Students will be able to understand trees\n2. Apply hashing to search problems\n\n• Design a planner"
    assert split_statements(text) == ["Understand trees", "Apply hashing to search problems", "Design a planner"]
    assert "cannot be measured" in advice("Understand trees and graphs in detail")
    assert advice("Explain hashing and collision resolution methods") == ""
    assert "stronger verb" in advice("Explain hashing and collision resolution methods", expected=5)
    assert "Too short" in advice("Apply hashing")


def test_unit_cos_map_sparsely():
    cos = unit_cos(DS)
    from copo.model import Course

    m, _ = map_course(Course("CS301", "Data Structures"), cos, unit_texts={u.number: u.text for u in DS.units})
    assert all(any(m.level(c.id, f"PO{i}") for i in range(1, 12)) for c in cos)  # every CO keeps a PO
    assert sum(1 for c in cos for i in range(1, 12) if m.level(c.id, f"PO{i}")) / len(cos) <= 4


# ----------------------------------------------------------------- lecture plan


def test_lectures_follow_hours_and_add_up():
    counts = allocate(DS.units, 54)
    assert sum(counts.values()) == 54 and counts == {1: 10, 2: 10, 3: 12, 4: 10, 5: 12}
    no_hours = [Unit(1, "A", ["a b", "c d", "e f", "g h"]), Unit(2, "B", ["i j", "k l"])]
    assert allocate(no_hours, 9) == {1: 5, 2: 4}  # more topics, more lectures (by the square root of the count)
    assert sum(allocate(DS.units, 3).values()) == 5  # never fewer than one lecture per unit


def test_plan_covers_every_topic_in_order():
    cos = unit_cos(DS)
    plan = make_plan(DS.units, cos)
    assert len(plan) == 54 and [x.number for x in plan] == list(range(1, 55))
    for u in DS.units:
        rows = [x for x in plan if x.unit == u.number]
        assert {x.co for x in rows} == {f"CO{u.number}"} and rows[0].bloom_level == cos[u.number - 1].bloom_level
        taught = " ".join(x.topic.lower() for x in rows)
        for t in merge_fragments(u.topics):
            assert all(w in taught for w in re.findall(r"[a-z][a-z-]{3,}", t.lower())), t
    assert plan[9].topic == "Unit 1 revision, problem solving and doubt clearing"  # spare time ends in revision
    assert not any("(contd.)" in x.topic for x in plan) and sum("revision" in x.topic for x in plan) >= 4
    assert any(x.topic.endswith("solved numerical problems") for x in plan)  # practice suited to the topic
    bare = make_plan([Unit(1, "Ecosystems", [])], [], 5)
    assert [x.topic for x in bare][0].startswith("Ecosystems") and "revision" in bare[-1].topic
    short = make_plan(DS.units, cos, 10)
    assert len(short) == 10 and all(x.topic for x in short)  # few lectures: neighbouring topics grouped
    assert "; " in short[0].topic


def test_teacher_can_change_unit_counts():
    plan = make_plan(DS.units, unit_cos(DS), 54, {1: 4, 5: 20})
    summary = unit_summary(plan, DS.units)
    assert [r["Lectures"] for r in summary] == [4, 10, 12, 10, 20] and summary[1]["From"] == 5


def test_merged_cos_tag_each_lecture_with_the_closest_co():
    cos = unit_cos(DS, [[1, 2], [3], [4], [5]])
    plan = make_plan(DS.units, cos)
    assert {x.co for x in plan if x.unit in (1, 2)} == {"CO1"}


def test_fragments_rejoined():
    assert merge_fragments(["Insertion", "selection", "merge and quick sort", "Hashing"]) == [
        "Insertion, selection, merge and quick sort", "Hashing"]


def test_plan_in_excel_pdf_and_csv(tmp_path):
    from openpyxl import load_workbook
    from pypdf import PdfReader

    cos = unit_cos(DS)
    from copo.model import Course

    m, issues = map_course(Course("CS301", "Data Structures"), cos)
    plan = make_plan(DS.units, cos)
    x = write_excel(m, tmp_path / "a.xlsx", issues, lectures=plan)
    ws = load_workbook(x)["Lecture Plan"]
    assert ws.cell(5, 3).value == "Topic" and ws.cell(6, 3).value == plan[0].topic and ws.cell(6, 5).value == "L2 Understand"
    p = write_pdf(m, tmp_path / "a.pdf", issues, lectures=plan)
    text = "".join(pg.extract_text() for pg in PdfReader(p).pages)
    assert "Unit-wise Lecture Plan (54 lectures)" in text
    csv_text = to_csv(plan)
    assert csv_text.splitlines()[0].startswith("Lecture,Unit,Topic,CO") and len(csv_text.splitlines()) == 55


def test_run_on_unit_text_still_gives_a_short_clean_co():
    """Some syllabi give each unit as one long comma-separated paragraph with no title."""
    u = Unit(1, "Introduction to Cloud Computing, cloud service models, deployment models, virtualization basics, "
                "Study of hypervisors, Case study like AWS etc, challenges in cloud adoption", [])
    co = write_co(2, [u])
    assert co.startswith("Explain the concepts of cloud computing, including") and len(co.split()) < 30
    assert "etc" not in co and "Study" not in co and check_co(co) == []


OOPM = """RAJIV GANDHI PROUDYOGIKI VISHWAVIDYALAYA, BHOPAL
Computer Science and Engineering, III-Semester
CS305 Object Oriented Programming & Methodology
Course Objectives:
1. To understand the concepts of object oriented programming and its applications
2. To learn to design programs using classes, objects and inheritance
1. Introduction: Object oriented thinking & Object Oriented programming: Comparison with
procedural programming, features of object oriented paradigm; Object model; Elements of OOPS, IO processing.
2. Encapsulation and Data Abstraction- Concept of Objects: State, Behavior & Identity of an
object; Classes, Access modifiers, Static members of a Class, Instances, Message passing.
3. Relationships - Inheritance: purpose and its types, 'is a' relationship; Association,
Aggregation. Concept of interfaces and Abstract classes.
4. Polymorphism: Introduction, Method Overriding & Overloading, static and run
time Polymorphism. Virtual function, friend function, Static function, friend class.
5. Strings, Exceptional handling, Introduction of Multi-threading and Data
collections. Case study like: ATM, Library management system.
References:
1. Timothy Budd, An Introduction to Object-Oriented Programming, Addison-Wesley, 3rd Edition.
2. Cay S. Horstmann and Gary Cornell, Core Java Volume I, Pearson.
List of Experiments:
1. Write a program to find the largest of three numbers.
2. Write a program to demonstrate method overloading.
"""


def test_numbered_units_without_the_word_unit():
    s = parse_syllabus(OOPM)
    assert s.code == "CS305" and s.title == "Object Oriented Programming & Methodology"
    assert [u.title for u in s.units] == ["Introduction", "Encapsulation and Data Abstraction", "Relationships",
                                          "Polymorphism", "Strings and Exceptional handling"]
    assert s.course_type == "theory+lab"
    cos = unit_cos(s)
    assert len(cos) == 5 and cos[0].statement.startswith("Explain the concepts of object oriented thinking")
    for c in cos:
        assert check_co(c.statement) == [] and "unit" not in c.statement.lower()


@pytest.mark.parametrize(("text", "titles"), [
    ("UNIT-I Sets: union, intersection\nUNIT-II Relations: equivalence, partial orders", ["Sets", "Relations"]),
    ("Unit \u2013 I Networks: OSI model, TCP/IP\nUnit \u2013 II Data link: framing, error control", ["Networks", "Data link"]),
    ("1) Thermodynamics: laws, entropy, engines\n2) Heat transfer: conduction, convection", ["Thermodynamics", "Heat transfer"]),
    ("I. Matrices: rank, eigen values, Cayley Hamilton theorem\nII. Calculus: Taylor series, maxima and minima",
     ["Matrices", "Calculus"]),
])
def test_common_unit_heading_styles(text, titles):
    assert [u.title for u in parse_syllabus(text).units] == titles


def test_no_co_without_content():
    assert unit_cos(Syllabus("X", "Y", units=[Unit(1, "Unit 1", [])])) == []
    blob = parse_syllabus("Cloud computing, service models, deployment models, virtualization and hypervisors")
    assert len(blob.units) == 1 and "cloud computing" in unit_cos(blob)[0].statement.lower()


# ----------------------------------------------------------------- photos and scanned PDFs


def test_photo_and_scan_jobs():
    from copo.ocr import LIBS, make_job, needs_ocr, tidy

    assert needs_ocr("syllabus.JPG") and needs_ocr("scan.pdf", "") and not needs_ocr("text.pdf", "word " * 40)
    assert not needs_ocr("syllabus.docx")
    job = make_job([("p1.jpg", b"\xff\xd8one"), ("p2.png", b"\x89PNGtwo")])
    assert job["kind"] == "image" and [i["mime"] for i in job["images"]] == ["image/jpeg", "image/png"]
    assert job["id"] == make_job([("a.jpg", b"\xff\xd8one"), ("b.png", b"\x89PNGtwo")])["id"]  # same bytes, same job
    assert make_job([("s.pdf", b"%PDF-1.4")])["kind"] == "pdf"
    # pinned library versions that match each other (tesseract.js 7 needs tesseract.js-core 7)
    assert "tesseract.js@7" in LIBS["tesseract"] and "tesseract.js-core@7" in LIBS["core"]
    assert tidy("Encapsu-\nlation\n• Objects") == "Encapsulation\nObjects"


def test_ocr_text_goes_through_the_same_reader():
    """Typical OCR output of a photographed RGPV page: numbered units, stray spacing."""
    from copo.ocr import tidy

    ocr = ("CS305  Object Oriented Programming & Methodology\n\n"
           "1. Introduction: Object oriented thinking, features of object oriented para-\ndigm, object model\n"
           "2. Encapsulation and Data Abstraction- objects, classes, access modifiers\n"
           "3. Relationships - Inheritance: types, association, aggregation\n")
    s = parse_syllabus(tidy(ocr))
    assert s.code == "CS305" and len(s.units) == 3 and "paradigm" in " ".join(s.units[0].topics)


def test_pos_only_exports(tmp_path):
    from copo.frameworks import parse_psos
    from copo.model import Course

    assert parse_psos("PSO1: Proficiency in Systems: build programs\n2) Develop software for real problems\nok") == [
        "Proficiency in Systems: build programs", "Develop software for real problems"]
    m, issues = map_course(Course("CS301", "Data Structures"), unit_cos(DS), psos=[])
    assert [o.id for o in m.outcomes][-1] == "PO11"
    assert write_excel(m, tmp_path / "x.xlsx", issues).exists() and write_pdf(m, tmp_path / "x.pdf", issues).exists()


def test_etc_is_not_a_topic():
    from copo.lecture_plan import make_plan
    from copo.syllabus import _split_topics, parse_syllabus

    assert _split_topics("Singly linked list, Doubly linked list, etc. Application of linked list etc.") == [
        "Singly linked list", "Doubly linked list", "Application of linked list"]
    assert _split_topics("Arrays, structures and so on; e.g. queues") == ["Arrays", "structures", "queues"]
    s = parse_syllabus("CS301 Data Structures\nUnit I Linked list\nSingly linked list, Circular linked list, Doubly "
                       "linked list, etc. Application of linked list, etc.\nUnit II Stacks\nStacks as ADT, multiple "
                       "stacks, etc.\n")
    plan = make_plan(s.units, unit_cos(s), 20)
    assert not any(x.topic.strip(" .").lower() in ("etc", "etc.") for x in plan)


def test_photo_text_misreads_and_bullets():
    from copo.ocr import tidy
    from copo.papers import unit_topics

    text = tidy("ES301 Energy and Environment\nModuie 1: Introduction to Energy Science:\nIntroduction to energy "
                "systems; Fossil fuels\nModwie2: Ecosystems\n= Concept of an ecosystem; Food chains\n"
                "Module 3: Biodiversity\n« Definition: genetic diversity; os ma Clete ey YS sow Sr oR\n")
    s = parse_syllabus(text)
    assert [u.title for u in s.units] == ["Introduction to Energy Science", "Ecosystems", "Biodiversity"]
    assert s.units[1].topics[0] == "Concept of an ecosystem"
    assert all("Clete" not in t for u in s.units for t in unit_topics(u))  # junk never reaches the papers
    assert all("Clete" not in x.topic for x in make_plan(s.units, unit_cos(s), 12))


def test_lecture_titles_keep_their_context():
    """A list inside a syllabus line ("... of Air pollution, Water pollution, Soil pollution") never turns into
    lectures called just "Soil pollution" or "Wind": every lecture still says what it is about."""
    from copo.syllabus import parse_syllabus

    text = ("Unit 1: Energy resources\nRemedies and alternatives for fossil fuels - biomass, wind, solar, nuclear, "
            "wave, tidal and hydrogen; Energy storage\n"
            "Unit 2: Environmental Pollution\nDefinition, causes, effects and control measures of Air pollution, "
            "Water pollution, Soil pollution, Noise pollution; Disaster management: floods, earthquake, cyclone\n"
            "Unit 3: Ecosystems\nIntroduction, types and features of the following ecosystems (a) Forest ecosystem "
            "(b) Desert ecosystem (c) Aquatic ecosystem; Resettlement of people; its problems and concerns\n")
    s = parse_syllabus(text)
    for units in (s.units, [Unit(u.number, u.title, u.topics) for u in s.units]):  # as read, and topics only
        titles = [x.topic for x in make_plan(units, [], 24)]
        assert not any(t.lower() in {"wind", "solar", "soil pollution", "water pollution", "its problems and concerns"}
                       for t in titles), titles
        assert any(t.startswith("Remedies and alternatives for fossil fuels:") and "wind" in t for t in titles)
        assert any("Soil pollution" in t and t.endswith("causes, effects and control measures") for t in titles)
        assert any(t.startswith("Forest ecosystem") and "introduction, types and features" in t for t in titles)
        assert "Resettlement of people: its problems and concerns" in titles
