"""Split a university's "scheme and syllabus" text into one syllabus per course.

Built for the layout of RGPV Bhopal's AICTE flexible-curricula PDFs (converted to
text, for example with ``pdftotext``), where every course starts on a new page:

    RAJIV GANDHI PROUDYOGIKI VISHWAVIDYALAYA, BHOPAL
    New Scheme Based On AICTE Flexible Curricula
    CSE-Data Science, III-Semester
    CD304 Database Management Systems
    1. Basic Concepts of Data ...          (or "Unit 1:", "UNIT I:", "UNIT1:")
    ...
    COURSE OUTCOMES:                       (some courses only)
    List of Experiments:                   (some courses only)
    Text Books / Reference Books

Other universities print the same parts with slightly different headings; pass
``page_marker`` for a different page header. The library is the input to the
"pick a course by code" box in the app and to ``python -m copo rgpv``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .syllabus import Syllabus, Unit, _split_topics

PAGE_MARKER = "RAJIV GANDHI PROUDYOGIKI VISHWAVIDYALAYA"

_CODE = re.compile(r"^\s*(?:(?:departmental|open)\s+elective\s*[-–]?\s*)?([A-Z]{2,3})\s*-?\s*(\d{3})\s*(\(\s*[A-Z]\s*\))?"
                   r"\s*[-–:]?\s*(.{3,90})$", re.I)
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8}
_UNIT = re.compile(r"^\s*(?:(?:unit|module)\s*[-–:]?\s*([IVX]+|\d)(?![a-z0-9])\s*[:.\-–]?|([1-6])\.\s*(?=[A-Z]))\s*(.*)$", re.I)
_OBJ_HEAD = re.compile(r"^\s*(course\s+(learning\s+)?objectives?|objectives?|prerequisites?)\b", re.I)
_STOP = re.compile(r"^\s*(text\s*books?|reference\s*books?|references?|suggested\s+(readings?|books?)|books?\s+recommended"
                   r"|list\s+of\s+(experiments?|programs?|practicals?)|suggested\s+list|course\s+outcomes?|lab\b)", re.I)
_CO_HEAD = re.compile(r"^\s*course\s+outcomes?\b", re.I)
_EXP_HEAD = re.compile(r"^\s*(suggested\s+)?list\s+of\s+(experiments?|programs?|practicals?)|^\s*suggested\s+list", re.I)
_ITEM = re.compile(r"^\s*(?:CO\s*)?(\d{1,2})\s*[.):\-–]\s*(.+)$", re.I)


@dataclass
class RgpvCourse:
    code: str
    title: str
    branch: str = ""
    semester: str = ""
    syllabus: Syllabus = field(default_factory=Syllabus)

    @property
    def key(self) -> str:
        return f"{self.code} {self.title} ({self.branch}, sem {self.semester})"


def normalise_code(code: str) -> str:
    """'CD 603 (A)', 'CD603(A)', 'cd-603 a' -> 'CD603A'."""
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def _semester(text: str) -> str:
    m = re.search(r"\b(VIII|VII|VI|IV|V|III|II|I)\s*[- ]?\s*sem", text, re.I)
    if m:
        return str(_ROMAN[m.group(1).upper()])
    m = re.search(r"(\d)\s*(st|nd|rd|th)?\s*sem", text, re.I)
    return m.group(1) if m else ""


def _items(lines: list[str]) -> list[str]:
    """Join wrapped numbered items: '1. Get clear understanding' + continuation lines."""
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        m = _ITEM.match(s)
        if m and int(m.group(1)) == len(out) + 1:
            out.append(m.group(2).strip())
        elif out and not re.match(r"^(after|on|at the end|students?|the student)", s, re.I):
            out[-1] += " " + s
    return [re.sub(r"\s+", " ", o).strip() for o in out]


def parse_block(block: str) -> RgpvCourse | None:
    lines = [ln.rstrip() for ln in block.splitlines()]
    head = None
    for i, line in enumerate(lines[:8]):
        m = _CODE.match(line)
        if m and not re.search(r"\d{2,}\s+\d{2,}", m.group(4)):  # not a scheme-table row
            head = i, m
            break
    if head is None:
        return None
    i, m = head
    code = f"{m.group(1).upper()}{m.group(2)}{(' (' + re.sub(r'[^A-Z]', '', m.group(3).upper()) + ')') if m.group(3) else ''}"
    title = m.group(4).strip(" -–:")
    context = " ".join(lines[:i])
    branch = next((ln.split(",")[0].strip() for ln in lines[:i] if "sem" in ln.lower() or "cse" in ln.lower()), "")
    syl = Syllabus(code=code, title=title)
    body = lines[i + 1 :]

    units: list[Unit] = []
    loose: list[str] = []  # content before any unit marker (some courses print no unit headings)
    section, co_lines, exp_lines = "units", [], []
    for line in body:
        s = line.strip()
        if not s:
            continue
        u = _UNIT.match(s)
        explicit_unit = bool(u and u.group(1))
        if _CO_HEAD.match(s):
            section = "co"
            rest = re.sub(r"^\s*course\s+outcomes?\s*:?", "", s, flags=re.I).strip()
            if rest and _ITEM.match(rest):
                co_lines.append(rest)
            continue
        if _EXP_HEAD.match(s):
            section = "exp"
            continue
        if _OBJ_HEAD.match(s) and section != "exp":
            section = "obj"
            syl.objectives.append(s)
            continue
        if re.match(r"^\s*course\s+contents?", s, re.I):
            section = "units"
            continue
        if _STOP.match(s):
            section = "stop"
            continue
        if explicit_unit and section in ("co", "obj", "units"):
            section = "units"
        if section == "co":
            co_lines.append(s)
        elif section == "exp":
            exp_lines.append(s)
        elif section == "obj":
            syl.objectives.append(s)
        elif section == "units":
            n = 0
            if u:
                n = _ROMAN.get((u.group(1) or "").upper()) or int(u.group(1) if (u.group(1) or "").isdigit() else u.group(2) or 0)
            if u and n == len(units) + 1:
                units.append(Unit(n, "", []))
                text = u.group(3)
            elif units:
                text = s
            else:
                loose.append(s)
                continue
            units[-1].title += (" " if units[-1].title else "") + text
    if not units and loose:
        units = [Unit(1, " ".join(loose), [])]
    for u in units:
        full = re.sub(r"\s+", " ", u.title).strip()
        name, sep, rest = full.partition(":")
        if sep and len(name) < 80:
            u.title, u.topics = name.strip(), _split_topics(rest)
        else:
            u.title, u.topics = full[:60], _split_topics(full)
    syl.units = units
    syl.outcomes = [o for o in _items(co_lines) if len(o.split()) >= 4][:8]
    syl.experiments = [e for e in _items(exp_lines) if len(e.split()) >= 3][:20]
    low = (title + " " + context).lower()
    if "lab" in low or "workshop" in low:
        syl.course_type = "lab"
    elif "project" in low or "internship" in low:
        syl.course_type = "project"
    elif syl.experiments:
        syl.course_type = "theory+lab"
    syl.raw = block
    return RgpvCourse(code, title, branch, _semester(context), syl)


def parse_library(text: str, page_marker: str = PAGE_MARKER) -> list[RgpvCourse]:
    blocks = re.split(rf"(?m)^.*{re.escape(page_marker)}.*$", text)
    out = []
    for b in blocks:
        c = parse_block(b)
        if c and c.syllabus.units:
            out.append(c)
    return out


def load_library(path: str | Path, page_marker: str = PAGE_MARKER) -> list[RgpvCourse]:
    return parse_library(Path(path).read_text(encoding="utf-8", errors="replace"), page_marker)


def find(courses: list[RgpvCourse], code: str, branch: str = "") -> list[RgpvCourse]:
    want = normalise_code(code)
    hits = [c for c in courses if normalise_code(c.code) == want]
    if branch:
        hits = [c for c in hits if branch.lower() in c.branch.lower()] or hits
    return hits
