"""Read a syllabus (PDF, DOCX, TXT or MD) and pull out the course details, units and COs.

Indian university syllabi share a recognisable shape: a header with course code,
title and credits; units or modules ("UNIT I", "Module 2", "Unit-3") each with a
title, topics and often contact hours; and sometimes a "Course Outcomes" list.
The parser below handles those layouts with regular expressions, and the reader
agent falls back to the LLM only when the layout is unusual.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}


@dataclass
class Unit:
    number: int
    title: str
    topics: list[str] = field(default_factory=list)
    hours: int | None = None
    body: str = ""  # the topics as written (commas and semicolons kept): lecture titles keep their context

    @property
    def text(self) -> str:
        return f"{self.title}: " + "; ".join(self.topics)


@dataclass
class Syllabus:
    code: str = ""
    title: str = ""
    credits: str = ""
    course_type: str = "theory"  # theory | lab | project
    units: list[Unit] = field(default_factory=list)
    outcomes: list[str] = field(default_factory=list)
    objectives: list[str] = field(default_factory=list)
    experiments: list[str] = field(default_factory=list)
    raw: str = ""

    def summary(self) -> str:
        lines = [f"{self.code} {self.title}".strip()]
        for u in self.units:
            hrs = f" ({u.hours} h)" if u.hours else ""
            lines.append(f"Unit {u.number}{hrs}: {u.title} - " + "; ".join(u.topics[:12]))
        return "\n".join(lines)


def read_text(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError("Reading PDF needs pypdf: pip install pypdf") from exc
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
    if suffix == ".docx":
        try:
            import docx
        except ImportError as exc:
            raise ImportError("Reading DOCX needs python-docx: pip install python-docx") from exc
        d = docx.Document(str(p))
        parts = [para.text for para in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(parts)
    return p.read_text(encoding="utf-8", errors="replace")


_UNIT = re.compile(
    r"^\s*(?:un[i1l]t|m[o0]d(?!els?\b|es?\b)[a-z1|]{1,4}|chapter)\s*(?:no\.?)?\s*[-:.\u2013\u2014]?\s*([ivx]+|\d+)\b\s*[-:.)\u2013\u2014]?\s*(.*)$",
    re.I | re.M,
)
_HOURS = re.compile(r"[\(\[]?\s*(\d{1,2})\s*(?:hours|hrs|hr|h|lectures|periods|l)\s*[\)\]]?\s*$", re.I)
_CODE = re.compile(r"(?:course\s*code|subject\s*code|code)\s*[:\-]?\s*([A-Z]{2,5}[\s-]?\d{2,4}[A-Z]?)", re.I)
_TITLE = re.compile(r"(?:course\s*(?:title|name)|subject\s*(?:title|name)|title)\s*[:\-]\s*(.+)", re.I)
_CREDITS = re.compile(r"credits?\s*[:\-]?\s*([0-9](?:\s*[-:]\s*[0-9]){0,3})", re.I)
_CO_HEAD = re.compile(r"^\s*(course\s+outcomes?|cos?\b|outcomes)\s*[:\-]?", re.I | re.M)
_CO_LINE = re.compile(r"^\s*(?:CO\s*[-]?\s*(\d+)|(\d+)[.)])\s*[:.)-]?\s*(.+)$", re.I | re.M)
_STOP_HEAD = re.compile(
    r"^\s*(text\s*books?|reference\s*books?|references|suggested\s+readings?|course\s+objectives?|"
    r"web\s*resources|e-?resources|list\s+of\s+experiments|mapping|assessment)\b",
    re.I | re.M,
)


def _number(token: str) -> int:
    t = token.lower()
    return ROMAN.get(t, int(t) if t.isdigit() else 0)


def _split_topics(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    parts, depth, current = [], 0, ""
    for i, ch in enumerate(text):
        depth += ch == "("
        depth -= ch == ")"
        boundary = ch in ";," or (ch == "." and text[i + 1 : i + 2] == " ")
        if depth <= 0 and boundary:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    out = []
    for p in parts:
        p = _TRAILING_FILLER.sub("", p.strip(" .-")).strip(" .,;:-")
        if len(p) > 2 and not _FILLER.match(p):
            out.append(p)
    return out


# "etc.", "and so on", "e.g." and the like are not topics: drop them alone, and trim them off the end
_FILLER = re.compile(r"^(etc|and so on|and so forth|and others|others|and more|and many more|so on|e\.?g|i\.?e|"
                     r"like|such as|including|related topics|various|miscellaneous)\.?$", re.I)
_TRAILING_FILLER = re.compile(r"[\s,]*\b(etc|and so on|and so forth|and many more|and more)\b\.*\s*$", re.I)


_NUMBERED = re.compile(r"^\s*\(?(\d{1,2}|[ivx]{1,4})\s*[.)]\s+(\S.*)$", re.I | re.M)
_CODE_LINE = re.compile(r"^\s*([A-Z]{2,4}[\s-]?\d{3}[A-Z]?(?:\s*\([A-Z]\))?)\s*[-:\u2013]?\s+([A-Za-z].{3,90})$", re.M)


def _numbered_blocks(text: str) -> list[tuple[int, str, str]]:
    """Units written as '1. Introduction: ...', '2) ...', 'I. ...' with no 'Unit' word.

    Every run 1, 2, 3 ... of numbered lines is a candidate; runs that sit right under a heading such
    as Course Objectives, Course Outcomes, References or List of Experiments are lists, not units.
    The longest remaining run (at least two items) is taken; continuation lines belong to the item
    above. Returns (number, first line, rest).
    """
    items = [(m, _number(m.group(1))) for m in _NUMBERED.finditer(text)]
    runs: list[list] = []
    for m, n in items:
        if runs and runs[-1] and n == runs[-1][-1][1] + 1:
            runs[-1].append((m, n))
        elif n == 1:
            runs.append([(m, n)])

    def under_heading(run) -> bool:
        before = text[max(0, run[0][0].start() - 160): run[0][0].start()]
        last = [ln for ln in before.splitlines() if ln.strip()][-1:] or [""]
        return bool(_STOP_HEAD.search(last[0]) or _CO_HEAD.search(last[0]))

    best: list[tuple[int, str, str]] = []
    for run in runs:
        if len(run) < 2 or under_heading(run):
            continue
        out = []
        for k, (m, n) in enumerate(run):
            end = run[k + 1][0].start() if k + 1 < len(run) else len(text)
            body = text[m.end():end]
            if k + 1 == len(run):  # the last item stops at the next heading
                stops = [x.start() for x in (_STOP_HEAD.search(body), _CO_HEAD.search(body)) if x]
                body = body[: min(stops)] if stops else body
            out.append((n, m.group(2).strip(), body))
        # a run of very short one-liners is a list (books, objectives), not units
        if sum(len((f + " " + b).split()) for _, f, b in out) / len(out) >= 4 and len(out) > len(best):
            best = out
    return best


def _unit_from(number: int, title_line: str, body: str) -> Unit:
    hours = None
    if hm := _HOURS.search(title_line):
        hours = int(hm.group(1))
        title_line = title_line[: hm.start()].strip(" -:|")
    # Title may be followed on the same line by topics after ':' or '-'
    sep = re.search(r":|\s-\s|\s[\u2013\u2014]\s|(?<=[a-z])-\s", title_line)
    title, rest = (title_line[: sep.start()], title_line[sep.end() :]) if sep else ("", title_line)
    body_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if body_lines and (hm := _HOURS.search(body_lines[-1])) and len(body_lines[-1]) < 20:
        hours = hours or int(hm.group(1))
        body_lines = body_lines[:-1]
    written = " ".join([rest] + body_lines)
    topics = _split_topics(written)
    if not title and topics:
        title = topics.pop(0)
        if len(title.split()) == 1 and topics and len(topics[0].split()) <= 3:  # "Strings, Exceptional handling, ..."
            title = f"{title} and {topics.pop(0)}"
        written = ""  # the title came out of it
    return Unit(number, title.strip(" :-"), topics, hours, written.strip())


def parse_syllabus(text: str) -> Syllabus:
    s = Syllabus(raw=text)
    if m := _CODE.search(text):
        s.code = re.sub(r"\s+", "", m.group(1)).upper()
    if m := _TITLE.search(text):
        s.title = m.group(1).strip().split("  ")[0].strip(" |")
    if m := _CREDITS.search(text):
        s.credits = m.group(1).replace(" ", "")
    low = text.lower()
    if re.search(r"\b(laboratory|lab\b|practical|list of experiments)", low):
        s.course_type = "lab"
    if re.search(r"\b(major project|mini project|capstone|project work|internship)\b", low[:600]):
        s.course_type = "project"

    # Units: text between one unit header and the next stop marker
    heads = list(_UNIT.finditer(text))
    for i, h in enumerate(heads):
        start = h.end()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[start:end]
        stops = [x for x in (_STOP_HEAD.search(body), _CO_HEAD.search(body)) if x]
        if stops:
            body = body[: min(x.start() for x in stops)]
        title_line = h.group(2).strip()
        hours = None
        if hm := _HOURS.search(title_line):
            hours = int(hm.group(1))
            title_line = title_line[: hm.start()].strip(" -:|")
        # Title may be followed on the same line by topics after ':' or '-'
        sep = re.search(r":|\s-\s|\s[–—]\s", title_line)
        title, rest = (title_line[: sep.start()], title_line[sep.end() :]) if sep else (title_line, "")
        body_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if body_lines and (hm := _HOURS.search(body_lines[-1])) and len(body_lines[-1]) < 20:
            hours = hours or int(hm.group(1))
            body_lines = body_lines[:-1]
        written = " ".join([rest] + body_lines)
        topics = _split_topics(written)
        if not title and topics:
            title, written = topics.pop(0), ""
        s.units.append(Unit(_number(h.group(1)) or i + 1, title.strip(" :-"), topics, hours, written.strip()))

    if not s.units:
        s.units = [_unit_from(n, first, body) for n, first, body in _numbered_blocks(text)]
    if not s.units:  # no headings at all: paragraphs, or the whole text as one unit
        body = text[: (_STOP_HEAD.search(text) or re.search(r"\Z", text)).start()]
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if len(p.split()) >= 8]
        if 2 <= len(paras) <= 10:
            s.units = [_unit_from(i, p.splitlines()[0], "\n".join(p.splitlines()[1:])) for i, p in enumerate(paras, 1)]
        elif len(body.split()) >= 8:
            s.units = [_unit_from(1, "", body)]
    if not s.code and (m := _CODE_LINE.search(text[:1500])):
        s.code = re.sub(r"\s+", "", m.group(1)).upper()
        s.title = s.title or m.group(2).strip(" |")
    lab_list = re.search(r"list\s+of\s+(experiments|practicals)", text, re.I)
    if (s.course_type == "lab" and len(s.units) >= 2 and lab_list and not re.search(r"\b(lab|laboratory|practical)", s.title, re.I)
            and text.find(s.units[0].title or "\0") < lab_list.start()):
        s.course_type = "theory+lab"  # a theory syllabus whose experiments follow the units

    # Existing COs, if the syllabus lists them
    head = _CO_HEAD.search(text)
    if head:
        block = text[head.end():]
        stop = _STOP_HEAD.search(block)
        unit = _UNIT.search(block)
        cut = min(x.start() for x in (stop, unit) if x) if (stop or unit) else len(block)
        for m in _CO_LINE.finditer(block[:cut]):
            statement = m.group(3).strip()
            if len(statement.split()) >= 3:
                s.outcomes.append(statement)
    return s


def load_syllabus(path: str | Path) -> Syllabus:
    return parse_syllabus(read_text(path))
