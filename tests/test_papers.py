"""Question papers (offline writer), the masked AI key, and the AI helper against a fake service."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from copo import ai, papers
from copo.keymask import mask, unmask
from copo.syllabus import load_syllabus
from copo.unitcos import unit_cos

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "capstones" / "copo_mapper" / "data" / "samples"


@pytest.fixture(scope="module")
def ds():
    s = load_syllabus(SAMPLES / "CS301_data_structures_syllabus.txt")
    return s, unit_cos(s)


@pytest.fixture(scope="module")
def se():
    s = load_syllabus(SAMPLES / "CS402_software_engineering_syllabus.txt")
    return s, unit_cos(s)


def test_mid_term_1_pattern(ds):
    s, cos = ds
    p = papers.mid_term_1(s, cos)
    assert [q.number for q in p.questions] == [f"Q{i}" for i in range(1, 7)]
    assert [q.unit for q in p.questions] == [1, 1, 1, 2, 2, 2]
    assert [q.bloom for q in p.questions] == [2, 3, 3, 2, 3, 4]
    assert all(q.marks == 5 for q in p.questions) and p.max_marks == 20
    assert {q.co for q in p.questions} == {"CO1", "CO2"}
    assert len({q.topic for q in p.questions}) == 6  # no topic asked twice


def test_mid_term_2_put_pattern(ds):
    s, cos = ds
    p = papers.mid_term_2(s, cos)
    assert [q.number for q in p.questions] == [f"Q{i}{x}" for i in range(1, 9) for x in "ab"]
    assert {q.unit for q in p.questions} == {1, 2, 3, 4, 5}
    assert [q.unit for q in p.questions[:10]] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert all(2 <= q.bloom <= 3 for q in p.questions[::2]) and all(3 <= q.bloom <= 5 for q in p.questions[1::2])
    assert p.max_marks == 70 and sum(p.marks_by_co().values()) == 16 * 7


def test_assignments_three_per_unit(ds):
    s, cos = ds
    p = papers.assignments(s, cos)
    assert len(p.questions) == 15
    assert [q.bloom for q in p.questions[-3:]] == [2, 3, 5]
    assert [q.number for q in p.questions[:3]] == ["A1.1", "A1.2", "A1.3"]


def test_numerical_only_where_the_topic_has_numbers(ds, se):
    s, cos = ds
    put = papers.mid_term_2(s, cos)
    nums = [q for q in put.questions if q.kind == "Numerical"]
    assert len(nums) >= 4 and all(re.search(r"\d|A-B|infix", q.text) for q in nums)
    assert papers.is_numerical("Hashing: hash functions, collision resolution")
    assert papers.is_numerical("Dijkstra's shortest path")
    assert papers.is_numerical("COCOMO model")
    assert not papers.is_numerical("unit, integration and system testing")
    assert not papers.is_numerical("binary trees")
    assert "binary search tree" in papers._tree_q(__import__("random").Random(1), "binary search trees")
    s2, cos2 = se
    for p in papers.all_papers(s2, cos2):
        for q in p.questions:
            if q.kind == "Numerical":
                assert papers.is_numerical(q.topic)


def test_new_set_differs_and_same_seed_repeats(ds):
    s, cos = ds
    a, b, c = (papers.mid_term_2(s, cos, seed) for seed in (0, 0, 1))
    assert [q.text for q in a.questions] == [q.text for q in b.questions]
    assert [q.text for q in a.questions] != [q.text for q in c.questions]


def test_spread_and_text(ds):
    s, cos = ds
    p = papers.mid_term_1(s, cos)
    assert p.bloom_spread() == {2: 2, 3: 3, 4: 1}
    text = papers.as_text(p, s.code)
    assert "Q1." in text and "[CO1, BL2, 5 marks]" in text and "Bloom's spread: L2 Understand: 2" in text
    q = papers.Question("MCQ", "MCQ1", "Which structure is LIFO?", 2, "CO2", 1, 1,
                        options=["Queue", "Stack", "Tree", "Graph"], answer="B")
    g = papers.google_forms_text([q])
    assert g.splitlines()[:5] == ["MCQ1. Which structure is LIFO?", "Queue", "Stack", "Tree", "Graph"]
    assert "Correct answer: Stack" in g


def test_key_masking_round_trip_and_matches_the_web_page():
    key = "gsk_TESTkey1234567890abcdefABCDEF"
    m = mask(key)
    assert m.startswith("copo1:") and "gsk_" not in m and unmask(m) == key
    assert m == "copo1:1PPwqPWOtbqtstic09UyMyMpJ0hcDloqIwQ0RgcaSDsk"  # same as web/mask.html gives
    assert unmask("plain-key") == "plain-key"
    html = (ROOT / "web" / "mask.html").read_text()
    from copo import keymask

    assert keymask._PAD.decode() in html


def test_build_injects_the_masked_secret(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_site", ROOT / "web" / "build_site.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    repo_cfg = ROOT / "capstones/copo_mapper/copo/ai_config.py"
    before = repo_cfg.read_text()
    cfg = tmp_path / "ai_config.py"  # works whether or not the repository already holds a masked key
    cfg.write_text('MASKED_KEY = ""\nBASE_URL = "https://api.groq.com/openai/v1"\nMODEL = "llama-3.3-70b-versatile"\n')
    assert not bs.inject_ai_settings(cfg, {})
    assert bs.inject_ai_settings(cfg, {"AI_API_KEY": "gsk_secret123", "AI_MODEL": "openai/gpt-oss-20b"})
    text = cfg.read_text()
    assert "gsk_secret123" not in text and "MASKED_KEY = 'copo1:" in text and "openai/gpt-oss-20b" in text
    ns: dict = {}
    exec(text, ns)
    assert unmask(ns["MASKED_KEY"]) == "gsk_secret123"
    assert repo_cfg.read_text() == before  # the build never writes the key into the repository


# --------------------------------------------------------------------------- fake OpenAI-compatible service


class _Fake(BaseHTTPRequestHandler):
    mode = "ok"
    seen: list = []
    missing: set = set()

    def log_message(self, *a):
        pass

    def _send(self, content):
        out = json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append((self.headers.get("Authorization"), body))
        if body["model"] in _Fake.missing:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "The model does not exist", "code": "model_not_found"}}')
            return
        if _Fake.mode == "429-once":
            _Fake.mode = "ok"
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "Rate limit reached. Please try again in 200ms."}}')
            return
        if _Fake.mode == "429":
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "Rate limit reached. Please try again in 55s."}}')
            return
        user = body["messages"][1]["content"]
        if '"lectures"' in user:
            k = int(re.search(r"exactly (\d+) lectures", user).group(1))
            unit = re.search(r"Unit (\d+):", user).group(1)
            self._send({"lectures": [f"{i}. Lecture {i} of unit {unit}: a specific topic" for i in range(1, k + 1)]})
            return
        if '{"text"' in user:
            self._send({"text": user.split("OCR text:\n", 1)[1].replace("spocks", "species")})
            return
        items = json.loads(user[user.rindex("\n[") + 1:])
        if '"cos"' in user:
            self._send({"cos": [{"id": it["id"], "text": f"{it['verbs'][0].capitalize()} the main ideas of the units "
                                 f"{it['units']} using clear examples from the syllabus topics"} for it in items]})
            return
        if '"mcqs"' in user:
            content = {"mcqs": [{"id": it["id"], "question": f"Which statement about {it['topic']} is correct ({it['id']})?",
                                 "options": ["A) first", "second", "third", "fourth"], "answer": "A"} for it in items]}
            if len(items) > 1:
                content["mcqs"][0]["options"] = ["same", "same", "x", "y"]  # broken: asked for again
                content["mcqs"][1]["answer"] = "first"  # the answer given as text is understood
        else:
            content = {"questions": [{"id": it["id"], "text": ("Compute the result for the values 3, 5 and 8 on "
                                     if it["type"] == "Numerical" else "Explain clearly with an example ")
                                      + it["topic"] + "."} for it in items]}
        out = json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture()
def fake_ai(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("AI_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.delenv("AI_API_KEY", raising=False)
    _Fake.mode, _Fake.seen, _Fake.missing = "ok", [], set()
    yield srv
    srv.shutdown()


def test_ai_mcqs_and_rewording(ds, fake_ai):
    s, cos = ds
    cfg = ai.get_config(mask("gsk_teacher"))
    assert cfg.source == "yours" and cfg.key == "gsk_teacher"
    bp = papers.mcq_blueprint(s, cos)
    assert len(bp) == 50 and all(sum(q.unit == u for q in bp) == 10 for u in range(1, 6))
    assert sorted(q.bloom for q in bp if q.unit == 1) == [1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
    mcqs = ai.make_mcqs(cfg, s, bp)  # the broken item is asked for again and comes back right
    assert len(mcqs) == 50 and len(_Fake.seen) == 2 and mcqs[0].number == "MCQ1" and mcqs[0].options[0] == "first"
    _Fake.seen.clear()
    _Fake.mode = "429-once"  # waits as the service asks, then carries on
    steps = []
    mcqs, failed, short = ai.make_mcqs_by_unit(cfg, s, bp, lambda d, t, u: steps.append((d, u)))
    # one request per unit, one top-up per unit for its broken item, one retry after the 429
    assert len(_Fake.seen) == 11 and len(mcqs) == 50 and not failed and not short
    assert [q.number for q in mcqs][-1] == "MCQ50" and len({q.text for q in mcqs}) == 50 and {q.unit for q in mcqs} == {1, 2, 3, 4, 5}
    assert steps[0] == (0, 1) and steps[-1] == (5, None)
    assert _Fake.seen[0][0] == "Bearer gsk_teacher"
    shuffled = ai.shuffle_answers(mcqs, 3)
    assert all(q.options["ABCD".index(q.answer)] == "first" for q in shuffled)
    assert len({q.answer for q in shuffled}) > 1
    ps, n = ai.reword(cfg, s, papers.all_papers(s, cos))
    assert n == 6 + 16 + 15 and all(q.source == "ai" for p in ps for q in p.questions)
    assert [q.bloom for q in ps[0].questions] == [2, 3, 3, 2, 3, 4]  # the blueprint is kept


def test_ai_limit_gives_a_plain_message(ds, fake_ai):
    s, cos = ds
    _Fake.mode = "429"
    cfg = ai.get_config("gsk_x")
    with pytest.raises(ai.AIError, match="limit"):
        ai.make_mcqs(cfg, s, papers.mcq_blueprint(s, cos))


def test_no_key_means_no_ai(monkeypatch):
    monkeypatch.delenv("AI_API_KEY", raising=False)
    monkeypatch.setattr(ai.ai_config, "MASKED_KEY", "")
    assert ai.get_config("") is None
    monkeypatch.setattr(ai.ai_config, "MASKED_KEY", mask("gsk_shared"))
    cfg = ai.get_config("")
    assert cfg.source == "shared" and cfg.key == "gsk_shared"


def test_exports_include_papers(ds, tmp_path):
    from copo.export_excel import write_excel
    from copo.export_pdf import write_pdf
    from copo.model import Course
    from copo.pipeline import map_course

    s, cos = ds
    m, _ = map_course(Course(s.code, s.title), cos)
    ps = papers.all_papers(s, cos)
    mcq = ai.mcq_paper([papers.Question("MCQ", "MCQ1", "Which structure is LIFO?", 2, "CO2", 1, 1,
                                        options=["Queue", "Stack", "Tree", "Graph"], answer="B")])
    x = write_excel(m, tmp_path / "a.xlsx", papers=ps + [mcq])
    from openpyxl import load_workbook

    wb = load_workbook(x)
    assert {"Mid Term 1", "Mid Term 2 - PUT", "Assignments", "Multiple-choice questions"} <= set(wb.sheetnames)
    ws = wb["Mid Term 2 - PUT"]
    vals = [c.value for row in ws.iter_rows() for c in row if c.value is not None]
    assert "Q8b" in vals and "Bloom level" in vals
    pdf = write_pdf(m, tmp_path / "a.pdf", papers=ps + [mcq])
    from pypdf import PdfReader

    text = "".join(pg.extract_text() for pg in PdfReader(pdf).pages)
    assert "Mid Term 1" in text and "Bloom's spread" in text and "Answer: B" in text


def test_app_question_papers_tab(fake_ai, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(ai.ai_config, "MASKED_KEY", "")
    app = ROOT / "capstones" / "copo_mapper" / "app.py"
    at = testing.AppTest.from_file(str(app), default_timeout=120).run()
    at.button(key="example").click().run()
    assert not at.exception
    ps = at.session_state.papers
    assert [p.key for p in ps] == ["mt1", "put", "asg"] and len(ps[1].questions) == 16
    assert at.button(key="pap_mcq").disabled  # no key anywhere
    first = ps[0].questions[0].text
    at.button(key="pap_new").click().run()
    assert at.session_state.pap_seed == 1 and at.session_state.papers[0].questions[0].text != first
    at.text_input(key="own_ai_key").set_value("gsk_teacher").run()
    at.button(key="pap_mcq").click().run()
    assert not at.exception
    assert len(at.session_state.mcqs) == 50, at.session_state.ai_note
    at.button(key="pap_ai").click().run()
    assert "reworded" in at.session_state.ai_note
    assert all(q.source == "ai" for q in at.session_state.papers[0].questions)
    assert any("Google Forms" in e.label for e in at.expander)
    _Fake.mode = "429"
    at.button(key="pap_mcq").click().run()
    assert "limit" in at.session_state.ai_note and len(at.session_state.mcqs) == 50  # earlier MCQs kept
    _Fake.mode = "ok"
    before = [c.statement for c in at.session_state.cos]
    at.button(key="co_ai").click().run()
    assert not at.exception and [c.statement for c in at.session_state.cos] != before
    at.button(key="lec_ai").click().run()
    assert not at.exception and at.session_state.lectures[0].topic.startswith("Lecture 1 of unit 1")
    assert len(at.session_state.lectures) == 54


def test_retired_and_missing_models_fall_back(ds, fake_ai, monkeypatch):
    s, cos = ds
    monkeypatch.setenv("AI_MODEL", "llama-3.3-70b-versatile")  # shut down by Groq in August 2026
    cfg = ai.get_config("gsk_x")
    assert cfg.model == "openai/gpt-oss-120b"
    monkeypatch.setattr(ai, "FALLBACK_MODELS", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
    _Fake.missing = {"openai/gpt-oss-120b"}
    with pytest.raises(ai.AIError, match="not available"):  # a non-Groq service: no fallback list
        ai.make_mcqs(cfg, s, papers.mcq_blueprint(s, cos))
    monkeypatch.setattr(ai, "_post", _groq_alias(ai._post, cfg.base_url))
    cfg.base_url = "https://api.groq.com/openai/v1"
    assert len(ai.make_mcqs(cfg, s, papers.mcq_blueprint(s, cos))) == 50 and cfg.model == "openai/gpt-oss-20b"
    assert [b["model"] for _, b in _Fake.seen[-3:]] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"]
    assert _Fake.seen[-1][1].get("reasoning_effort") == "low"


def _groq_alias(post, local):
    return lambda url, payload, key, timeout=60: post(url.replace("https://api.groq.com/openai/v1", local),
                                                      payload, key, timeout)


def test_groq_key_goes_to_groq(monkeypatch):
    monkeypatch.delenv("AI_BASE_URL", raising=False)
    monkeypatch.delenv("AI_MODEL", raising=False)
    monkeypatch.setattr(ai.ai_config, "BASE_URL", "https://api.openai.com/v1")
    cfg = ai.get_config("gsk_abc")
    assert cfg.base_url == ai.GROQ_URL and cfg.model == "openai/gpt-oss-120b"


def test_coding_questions_for_programming_subjects():
    from copo.syllabus import parse_syllabus

    s = parse_syllabus("CS305 Object Oriented Programming & Methodology\n"
                       "1. Introduction: Object oriented thinking, features of object oriented paradigm, object model, "
                       "IO processing\n"
                       "2. Encapsulation - Classes and objects, access modifiers, static members of a class, constructors\n"
                       "3. Relationships - Inheritance: purpose and its types, \u2018is a\u2019 relationship, association, "
                       "aggregation, interfaces and abstract classes\n"
                       "4. Polymorphism: method overriding and overloading, virtual function, friend function\n"
                       "5. Strings, Exceptional handling, Multi-threading and Data collections.\n")
    cos = unit_cos(s)
    assert papers.course_language(s) == "C++ or Java"
    ps = papers.all_papers(s, cos)
    for p in ps:
        coding = [q for q in p.questions if q.kind == "Coding"]
        assert coding and all(q.text.startswith("Write a C++ or Java program") and q.bloom >= 3 for q in coding)
        tasks = [papers.coding_family(q.topic) for q in coding]
        assert len(tasks) == len(set(tasks))  # one task once per paper
    topics = [t for u in s.units for t in papers.unit_topics(u)]
    assert "is-a relationship" in topics and not any("\u2018" in t or "'" in t for t in topics)
    assert not papers.is_coding("sequence, activity and class diagrams")
    assert papers.course_language(__import__("copo.syllabus").syllabus.Syllabus(title="Programming in Python")) == "Python"


def test_ai_backup_for_cos_lecture_plan_and_photos(ds, fake_ai):
    from copo.lecture_plan import make_plan, plan_from_titles
    from copo.ocr import readable

    s, cos = ds
    cfg = ai.get_config("gsk_teacher")
    new = ai.write_cos(cfg, s, cos)
    assert [c.bloom_level for c in new] == [c.bloom_level for c in cos] and [c.units for c in new] == [c.units for c in cos]
    assert new[0].statement != cos[0].statement and new[0].statement.endswith(".")
    counts = {1: 4, 2: 3, 3: 3, 4: 2, 5: 2}
    titles = ai.lecture_titles(cfg, s, counts)
    assert {u: len(t) for u, t in titles.items()} == counts and titles[1][0] == "Lecture 1 of unit 1: a specific topic"
    plan = plan_from_titles(s.units, cos, titles, make_plan(s.units, cos, 14, counts))
    assert len(plan) == 14 and [x.number for x in plan] == list(range(1, 15)) and plan[4].co == "CO2"
    text = "Module 3: Biodiversity\nIntroduction - Definition: genetic, spocks and ecosystem diversity"
    assert "species" in ai.clean_ocr(cfg, text)
    assert readable("os ma Clete 8 ey YS sow Sr oR HEE arn SEER ier my ym") < 0.4
    assert readable(text) > 0.8


def test_no_coding_questions_outside_programming_courses():
    from copo.syllabus import parse_syllabus

    s = parse_syllabus("ES301 Energy and Environment\nModule 1: Ecosystems\nStructure and function of an ecosystem; "
                       "Food chains and food webs; Ecological pyramids; Energy flow in the ecosystem\n"
                       "Module 2: Pollution\nAir pollution; Water pollution; Noise pollution; Solid waste management\n")
    assert not papers.is_programming_course(s)
    assert all(q.kind != "Coding" for p in papers.all_papers(s, unit_cos(s)) for q in p.questions)
