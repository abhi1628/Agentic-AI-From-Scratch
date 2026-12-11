"""Read a department course file (.docx) and audit its CO-PO section.

Course files in Indian engineering colleges follow a common layout: a header
table (subject, code, semester, branch), the PO and PSO lists, "Course Outcome"
statements (CO1 - ...), the syllabus units, the list of lab experiments, a
"Mapping of Course Outcomes and Program Outcomes" table (numbers or H/M/L), and
often a table of each CO's Bloom level. ``read_course_file`` extracts all of it;
``audit`` checks it the way an NBA evaluator would, and ``audit_many`` adds
checks across several course files (for example one matrix copied into
different courses).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .bloom import LEVEL_NAMES, check_co, classify, strip_preamble

BLOOM_WORDS = {
    "remember": 1, "knowledge": 1, "understand": 2, "comprehension": 2, "understanding": 2,
    "apply": 3, "application": 3, "applying": 3, "analyze": 4, "analyse": 4, "analysis": 4, "analyzing": 4,
    "evaluate": 5, "evaluation": 5, "evaluating": 5, "create": 6, "synthesis": 6, "creating": 6,
}


@dataclass
class CourseFile:
    path: str = ""
    subject: str = ""
    code: str = ""
    semester: str = ""
    branch: str = ""
    session: str = ""
    po_count: int = 0
    psos: list[str] = field(default_factory=list)
    cos: list[str] = field(default_factory=list)  # statements, in order CO1..COn
    declared_bloom: dict[str, list[int]] = field(default_factory=dict)  # CO id -> levels the file states
    units: list[str] = field(default_factory=list)
    experiments: list[str] = field(default_factory=list)
    po_map: dict[str, dict[str, str]] = field(default_factory=dict)  # CO -> PO -> raw symbol
    pso_map: dict[str, dict[str, str]] = field(default_factory=dict)
    co_references: set[str] = field(default_factory=set)  # CO ids mentioned anywhere else in the file
    unit_links: dict[str, set[int]] = field(default_factory=dict)  # CO -> units, from test/assignment/lesson tables

    @property
    def unit_texts(self) -> dict[int, str]:
        return {i: u for i, u in enumerate(self.units, 1)}

    @property
    def co_ids(self) -> list[str]:
        return [f"CO{i}" for i in range(1, len(self.cos) + 1)]

    @property
    def label(self) -> str:
        return f"{self.code} {self.subject}".strip() or Path(self.path).stem


def _iter_blocks(doc):
    """Paragraph texts and tables (as lists of rows of unique cell texts), in document order."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(el, doc).text.strip()
            if text:
                yield "p", text
        elif tag == "tbl":
            rows = []
            for r in Table(el, doc).rows:
                cells, prev = [], None
                for c in r.cells:
                    if c._tc is prev:
                        continue
                    prev = c._tc
                    cells.append(re.sub(r"\s+", " ", c.text).strip())
                rows.append(cells)
            yield "t", rows


_CO_LINE = re.compile(r"^\s*CO\s*[-]?\s*(\d+)\s*[:.)\-–]\s*(.+)$", re.I)
_BLOOM_NOTE = re.compile(r"\(\s*bloom'?s?\s*:?\s*([^)]*)\)\s*$", re.I)
_PSO_LINE = re.compile(r"^\s*PSO\s*-?\s*(\d+)\s*[:.\-–]\s*(.+)$", re.I)


def _bloom_levels(text: str) -> list[int]:
    levels = sorted({BLOOM_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in BLOOM_WORDS})
    if not levels:
        levels = [int(d) for d in re.findall(r"\b([1-6])\b", text)][:1]
    return levels


def read_course_file(path: str | Path) -> CourseFile:
    import docx

    doc = docx.Document(str(path))
    cf = CourseFile(path=str(path))
    section = ""
    seen_po_heading = False
    all_text: list[str] = []
    heading_units: list[str] = []  # units written as a "Unit-I" heading followed by paragraphs
    unit_mode, unit_done = False, False
    for kind, block in _iter_blocks(doc):
        if kind == "p":
            text: str = block
            all_text.append(text)
            low = text.lower()
            um = re.match(r"^\s*unit\s*[-–:]?\s*([ivx]+|\d+)\b[\s:.\-–]*(.*)$", text, re.I)
            if um and not unit_done:
                from .units import _number

                n = _number(um.group(1))
                if n == len(heading_units) + 1:
                    heading_units.append(um.group(2).strip())
                    unit_mode = True
                    continue
                if n == 1 and heading_units:  # a second copy of the syllabus (adopted vs university)
                    unit_mode, unit_done = False, True
            if unit_mode:
                if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", text) or re.match(r"^(beyond|bridging|review)\b", low) or len(text) < 25:
                    unit_mode = not re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", text)
                    if not unit_mode:
                        unit_done = True
                    continue
                heading_units[-1] = (heading_units[-1] + " " + text).strip()
                continue
            if re.match(r"^(\d+\.\s*)?program(me)?\s+outcomes?\b", low) and not seen_po_heading:
                section, seen_po_heading = "po", True
                continue
            if re.match(r"^(\d+\.\s*)?program(me)?\s+(educational|specific)", low):
                section = "other"
            _meta_from_line(cf, text)
            if (m := _PSO_LINE.match(text)) and int(m.group(1)) == len(cf.psos) + 1:
                cf.psos.append(m.group(2).strip())
                continue
            if re.match(r"^(\d+\.\s*)?course\s+outcomes?\b", low):
                section = "co"
                continue
            if re.match(r"^(\d+\.\s*)?(syllabus|course\s+content)", low):
                section = "syllabus"
                continue
            if re.match(r"^\d+\.\s*[A-Za-z]", text) and section in ("co", "syllabus") and not _CO_LINE.match(text):
                if section == "syllabus" and len(text) > 40:
                    cf.units.append(re.sub(r"^\d+\.\s*", "", text))
                    continue
                section = "other"
            if section == "po" and len(text) > 30:
                cf.po_count += 1
            if (m := _CO_LINE.match(text)) and (section == "co" or len(cf.cos) < int(m.group(1))):
                n, statement = int(m.group(1)), m.group(2).strip()
                if n == len(cf.cos) + 1 and len(statement.split()) >= 3:
                    if b := _BLOOM_NOTE.search(statement):
                        cf.declared_bloom[f"CO{n}"] = _bloom_levels(b.group(1))
                        statement = statement[: b.start()].strip()
                    cf.cos.append(statement)
                    continue
            if section == "syllabus" and re.match(r"^unit\s*[-–]?\s*[ivx\d]+", low):
                continue
            if section == "syllabus" and cf.units == [] or (section == "syllabus" and len(text) > 60):
                if len(text) > 60:
                    cf.units.append(text)
        else:
            rows: list[list[str]] = block
            flat = " ".join(" ".join(r) for r in rows)
            all_text.append(flat)
            _read_table(cf, rows)
    if not cf.units and len([u for u in heading_units if u]) >= 2:
        cf.units = [u for u in heading_units]
    # where are COs referenced? (student capability lists, lesson plans, question papers)
    for t in all_text:
        for n in re.findall(r"\bCO\s?(\d{1,2})\b", t):
            cf.co_references.add(f"CO{int(n)}")
    return cf


_META = {"subject": r"name\s+of\s+subject|subject\s+name", "code": r"subject\s+code",
         "semester": r"semester", "branch": r"branch"}


def _meta_from_line(cf: CourseFile, text: str) -> None:
    """Header lines such as 'Name of Subject: X      Subject Code: CS 305'."""
    if len(text) > 200 or ":" not in text:
        return
    for key, pat in _META.items():
        m = re.search(rf"(?:{pat})\s*:\s*(.+?)(?:\s{{3,}}|\t|$)", text, re.I)
        if m and not getattr(cf, key):
            setattr(cf, key, m.group(1).strip())


def _read_table(cf: CourseFile, rows: list[list[str]]) -> None:
    if not rows:
        return
    head = " ".join(rows[0]).lower()
    # header key-value tables
    for r in rows:
        if len(r) >= 2:
            k, v = r[0].lower(), r[1]
            if "subject code" in k or k.strip() == "code":
                cf.code = cf.code or v
            elif "name of subject" in k or "subject name" in k:
                cf.subject = cf.subject or v
            elif k.startswith("semester"):
                cf.semester = cf.semester or v
            elif k.startswith("branch"):
                cf.branch = cf.branch or v
    _read_unit_links(cf, rows)
    # lab experiments
    if "experiment" in head and ("sr" in head or "s." in head):
        for r in rows[1:]:
            if len(r) >= 2 and len(r[1].split()) >= 3:
                cf.experiments.append(r[1])
        return
    # CO-PO mapping: rows start with CO n and contain PO-like columns
    header_rows = [r for r in rows[:4] if sum(bool(re.fullmatch(r"(PO)?\s*\d{1,2}", c.strip(), re.I)) for c in r) >= 5
                   and not any(re.fullmatch(r"CO\s*-?\s*\d+", c.strip(), re.I) for c in r)]
    co_rows = [r for r in rows if any(re.fullmatch(r"CO\s*-?\s*\d+", c.strip(), re.I) for c in r[:2])]
    if header_rows and co_rows and "program specific" not in head:
        hdr = header_rows[-1]
        cols = {}
        for j, c in enumerate(hdr):
            m = re.fullmatch(r"(?:PO)?\s*(\d{1,2})", c.strip(), re.I)
            if m:
                cols[j] = f"PO{int(m.group(1))}"
        for r in co_rows:
            co_cell = next(c for c in r[:2] if re.fullmatch(r"CO\s*-?\s*\d+", c.strip(), re.I))
            co = "CO" + re.sub(r"\D", "", co_cell)
            # align: rows may have an extra leading column (Sr. No) like the header
            offset = len(r) - len(hdr)
            cf.po_map[co] = {po: r[j + offset].strip() for j, po in cols.items() if 0 <= j + offset < len(r)}
        return
    # PSO table, transposed: rows PSO n, columns CO 1..n
    if "program specific" in head:
        hdr = next((r for r in rows[:3] if sum(bool(re.fullmatch(r"\d", c.strip())) for c in r) >= 2), None)
        if hdr:
            co_cols = {j: f"CO{int(c)}" for j, c in enumerate(hdr) if re.fullmatch(r"\d", c.strip())}
            for r in rows:
                if r is hdr or not r or not re.fullmatch(r"(PSO\s*)?\d", r[0].strip(), re.I):
                    continue
                pso = "PSO" + re.sub(r"\D", "", r[0])
                for j, co in co_cols.items():
                    if j < len(r):
                        cf.pso_map.setdefault(co, {})[pso] = r[j].strip()
        return
    # Bloom table: statement | level | target
    if "bloom" in head and len(rows[0]) >= 2:
        for r in rows[1:]:
            if len(r) < 2:
                continue
            statement = strip_preamble(r[0]).lower()[:60]
            for i, co in enumerate(cf.cos, 1):
                if statement and strip_preamble(co).lower()[:60] == statement:
                    cf.declared_bloom.setdefault(f"CO{i}", _bloom_levels(r[1]))


def _co_numbers(text: str) -> list[int]:
    t = text.strip()
    if not t or len(t) > 30:
        return []
    return [int(n) for n in re.findall(r"(?:CO\s*-?\s*)?(\d{1,2})", t, re.I) if 0 < int(n) < 13]


def _read_unit_links(cf: CourseFile, rows: list[list[str]]) -> None:
    """Unit -> CO pairs from tables with a unit column and a CO column (class tests, assignments,
    lesson plans). An entry that spans more than three units (an end-semester paper) says nothing
    about which unit builds which CO, so it is skipped."""
    from .units import parse_unit_list

    for hi, hdr in enumerate(rows[:3]):
        low = [c.strip().lower() for c in hdr]
        c_col = next((j for j, c in enumerate(low) if re.fullmatch(r"co|cos|co\s*covered|co\s*mapped|course\s+outcomes?", c)), None)
        if c_col is None:
            continue
        body = [r for r in rows[hi + 1:] if len(r) == len(hdr)]

        def unit_like(j: int, body: list[list[str]] = body) -> bool:
            vals = [r[j] for r in body if r[j].strip()]
            return bool(vals) and sum(bool(re.match(r"^\s*(unit|module)", v, re.I)) for v in vals) >= len(vals) / 2

        u_col = next((j for j, c in enumerate(low) if j != c_col and (re.match(r"^(unit|module)\b", c) or unit_like(j))), None)
        if u_col is None:
            continue
        current: list[int] = []
        for r in body:
            if len(r[u_col]) < 40 and (units := parse_unit_list(r[u_col])):
                current = units
            if not current or len(current) > 3:
                continue
            for n in _co_numbers(r[c_col]):
                cf.unit_links.setdefault(f"CO{n}", set()).update(current)
        return


# --------------------------------------------------------------------------- audit


@dataclass
class Finding:
    severity: str  # error | warning | info
    course: str
    where: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.course} {self.where}: {self.message}".replace("  ", " ")


def _symbols(cf: CourseFile) -> set[str]:
    return {v.upper() for row in list(cf.po_map.values()) + list(cf.pso_map.values()) for v in row.values() if v.strip()}


def audit(cf: CourseFile, scale_kind: str = "HL") -> list[Finding]:
    out: list[Finding] = []
    c = cf.label

    def add(sev, where, msg):
        out.append(Finding(sev, c, where, msg))

    n = len(cf.cos)
    if not n:
        add("error", "", "no Course Outcomes found (expected lines like 'CO1 - ...')")
        return out
    # COs
    for i, st in enumerate(cf.cos, 1):
        co = f"CO{i}"
        b = classify(st)
        for p in check_co(st):
            add("warning", co, f"wording: {p}")
        declared = cf.declared_bloom.get(co)
        if declared and b.level and b.level not in declared and abs(b.level - max(declared)) >= 1:
            names = "/".join(LEVEL_NAMES[d] for d in declared)
            add("warning", co, f"the file states Bloom level {names}, but the verbs ({', '.join(b.verbs) or '-'}) indicate "
                f"L{b.level} {LEVEL_NAMES[b.level]}")
    if len({strip_preamble(s).lower() for s in cf.cos}) < n:
        add("error", "", "two COs have the same statement")
    # references to COs that do not exist
    extra = sorted({r for r in cf.co_references if int(r[2:]) > n}, key=lambda x: int(x[2:]))
    if extra:
        add("error", "", f"the file refers to {', '.join(extra)}, but only CO1 to CO{n} are defined")
    # mapping table
    if not cf.po_map:
        add("error", "", "no CO-PO mapping table found")
    else:
        rows = sorted(cf.po_map, key=lambda x: int(x[2:]))
        missing = [co for co in cf.co_ids if co not in cf.po_map]
        surplus = [co for co in rows if co not in cf.co_ids]
        if missing:
            add("error", "mapping", f"no mapping row for {', '.join(missing)}")
        if surplus:
            add("error", "mapping", f"mapping rows for {', '.join(surplus)}, which are not defined as COs")
        syms = _symbols(cf)
        if scale_kind == "HL":
            odd = sorted(s for s in syms if s not in ("H", "L", "3", "2", "-") and s)
            if odd:
                add("warning", "mapping", f"uses {', '.join(odd)}; the department policy is High and Low only")
        n_po = max((len(r) for r in cf.po_map.values()), default=12)
        for co, row in cf.po_map.items():
            k = sum(1 for v in row.values() if v.strip() and v.strip() != "-")
            if k == 0 and co in cf.co_ids:
                add("error", co, "not mapped to any PO")
            elif k > 0.5 * n_po:
                add("warning", co, f"mapped to {k} of {n_po} POs; over-mapping is a common NBA observation")
        defined = [co for co in cf.co_ids if co in cf.po_map]
        if len(defined) >= 3:
            for po in sorted({p for r in cf.po_map.values() for p in r}, key=lambda x: int(x[2:])):
                if all(cf.po_map[co].get(po, "").strip() not in ("", "-") for co in defined):
                    add("warning", po, "mapped by every CO; a PO should be mapped only by the COs that build it")
            for pso in sorted({p for r in cf.pso_map.values() for p in r}):
                if all(cf.pso_map.get(co, {}).get(pso, "").strip() not in ("", "-") for co in defined):
                    add("warning", pso, "mapped by every CO")
        if not cf.pso_map and cf.psos:
            add("info", "", "the file lists PSOs but has no CO-PSO mapping table")
        # justification check against Bloom level: High on design/analysis for Remember/Understand COs
        for i, st in enumerate(cf.cos, 1):
            co, lvl = f"CO{i}", classify(st).level
            row = cf.po_map.get(co, {})
            for po, name in (("PO2", "problem analysis"), ("PO3", "design"), ("PO4", "investigation")):
                if lvl and lvl <= 2 and row.get(po, "").strip().upper() in ("3", "H"):
                    add("warning", f"{co}/{po}", f"High on {name} for an L{lvl} {LEVEL_NAMES[lvl]} CO; the CO's verbs cannot support it")
    if cf.units and cf.unit_links:
        from .model import CourseOutcome
        from .units import check as check_units

        cos = [CourseOutcome(co, st, units=sorted(cf.unit_links.get(co, ()))) for co, st in zip(cf.co_ids, cf.cos, strict=True)]
        for sev, where, msg in check_units(cos, list(range(1, len(cf.units) + 1))):
            add(sev, where, msg + " (from the unit and CO columns of the test and assignment tables)")
    if cf.po_count == 12:
        add("info", "", f"the file lists {cf.po_count} POs; NBA's SAR format from August 2024 has 11 POs (GAPC 2021)")
    return out


def _row(cf: CourseFile, co: str) -> tuple:
    return tuple(sorted((po, v.strip().upper()) for po, v in cf.po_map.get(co, {}).items() if v.strip() not in ("", "-")))


def audit_many(files: list[CourseFile], scale_kind: str = "HL") -> list[Finding]:
    out = [f for cf in files for f in audit(cf, scale_kind)]
    # one matrix copied into different courses: identical cells on every CO row the two files share
    copied: list[set[int]] = []
    for i, a in enumerate(files):
        for j in range(i + 1, len(files)):
            b = files[j]
            if (a.subject or "").lower() == (b.subject or "").lower():
                continue
            common = [co for co in a.po_map if co in b.po_map]
            if len(common) >= 3 and all(_row(a, co) == _row(b, co) and _row(a, co) for co in common):
                group = next((g for g in copied if i in g or j in g), None)
                if group is None:
                    copied.append({i, j})
                else:
                    group.update({i, j})
    for g in copied:
        names = "; ".join(files[k].label for k in sorted(g))
        out.append(Finding("error", "across courses", "mapping",
                           f"the same CO-PO matrix appears in {len(g)} different courses ({names}); "
                           "a mapping must come from each course's own COs"))
    co_groups: dict[tuple, list[CourseFile]] = defaultdict(list)
    for cf in files:
        co_groups[tuple(strip_preamble(s).lower() for s in cf.cos)].append(cf)
    for same in co_groups.values():
        if len(same) > 1:
            out.append(Finding("info", "across courses", "COs",
                               "same CO statements in " + "; ".join(f"{cf.label} ({Path(cf.path).name})" for cf in same)))
    return out


def faculty_matrix(cf: CourseFile, scale) -> dict[str, dict[str, int]]:
    """The file's own mapping as numbers on ``scale`` (for comparison with a generated one)."""
    from .scale import THREE_LEVEL

    syms = _symbols(cf)
    three_level = {"1", "2", "3"} <= syms or {"H", "M", "L"} <= syms

    def read(v: str) -> int:
        # a file written on 3/2/1 is read on that scale first, then collapsed (1 = slight, dropped on High/Low)
        return scale.collapse(THREE_LEVEL.parse(v)) if three_level else scale.parse(v)

    out: dict[str, dict[str, int]] = {}
    for co in cf.co_ids:
        row = {po: read(v) for po, v in cf.po_map.get(co, {}).items()}
        row.update({pso: read(v) for pso, v in cf.pso_map.get(co, {}).items()})
        if co in cf.po_map:
            out[co] = row
    return out
