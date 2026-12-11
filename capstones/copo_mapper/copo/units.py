"""The Unit-to-CO table: which syllabus units each Course Outcome covers.

Teachers organise COs in different ways. Some write one CO per unit; some let one CO
cover several units ("Units 1 and 2 -> CO1"); some let one unit feed two COs (theory
in CO1, its application in CO3). So the links are many-to-many, stored on each CO as
``CourseOutcome.units`` and edited as a Unit x CO tick table in the app, a CSV, or a
short text such as ``CO1: 1-2; CO2: 3; CO3: 3,4``.

The table matters for three things:

1. **Evidence.** The mapper reads the syllabus content of each CO's units, so a CO
   written briefly ("Apply SQL to query databases") still gets credit for the tools
   and techniques its units teach.
2. **Coverage.** Every unit should be assessed through some CO, and every CO should
   be taught in some unit. ``check`` reports both gaps.
3. **The course file.** The table is exported to Excel and PDF next to the matrix.

``suggest`` proposes links when a teacher has not given any: it compares each CO with
each unit's content, then makes sure every unit belongs to at least one CO.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from agentcore.retrieval import tokenize

from .bloom import strip_preamble
from .model import CourseOutcome

_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
_STOP = set(tokenize("understand explain describe apply analyze analyse evaluate design develop implement "
                     "demonstrate identify use using various different basic concept concepts fundamental "
                     "fundamentals technique techniques method methods problem problems solve solution "
                     "solutions real world appropriate effective efficient knowledge ability able student"))


def _number(token: str) -> int:
    t = token.strip().lower().strip(".")
    if t.isdigit():
        return int(t)
    return _ROMAN.get(t, 0)


def parse_unit_list(text: str) -> list[int]:
    """'1, 2', '1-3', 'I and II', 'Unit 1 & 2', 'III to V' -> sorted unit numbers."""
    t = re.sub(r"units?|modules?", " ", str(text).lower())
    out: set[int] = set()
    for a, b in re.findall(r"\b([ivx]+|\d+)\s*(?:-|–|to)\s*([ivx]+|\d+)\b", t):
        lo, hi = _number(a), _number(b)
        if lo and hi and lo <= hi <= lo + 10:
            out.update(range(lo, hi + 1))
    t = re.sub(r"\b([ivx]+|\d+)\s*(?:-|–|to)\s*([ivx]+|\d+)\b", " ", t)
    for tok in re.findall(r"\b([ivx]+|\d+)\b", t):
        if n := _number(tok):
            out.add(n)
    return sorted(out)


def parse_links(text: str) -> dict[str, list[int]]:
    """'CO1: 1-2; CO2: 3; CO3: 3,4' (or one per line) -> {'CO1': [1, 2], ...}."""
    links: dict[str, list[int]] = {}
    for part in re.split(r"[;\n]+", text):
        m = re.match(r"\s*(CO\s*\d+)\s*[:=\-–>]+\s*(.*)$", part, re.I)
        if m:
            links[re.sub(r"\s", "", m.group(1)).upper()] = parse_unit_list(m.group(2))
    return links


def format_links(cos: list[CourseOutcome]) -> str:
    return "; ".join(f"{c.id}: {','.join(map(str, c.units)) or '-'}" for c in cos)


def apply_links(cos: list[CourseOutcome], links: dict[str, list[int]]) -> list[CourseOutcome]:
    for c in cos:
        if c.id in links:
            c.units = sorted(set(links[c.id]))
    return cos


# --------------------------------------------------------------------------- suggestion


def _terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in _STOP}


def overlap_scores(cos: list[CourseOutcome], unit_texts: dict[int, str]) -> dict[str, dict[int, float]]:
    """How much of each CO's distinctive content each unit teaches (0..1).

    Words are weighted by how few units contain them, so a word every unit shares ("deep",
    "learning" in a Deep Learning course) says nothing, while "normalization" points at one unit.
    """
    import math

    unit_terms = {n: _terms(t) for n, t in unit_texts.items()}
    n_units = len(unit_terms) or 1
    df: dict[str, int] = {}
    for ts in unit_terms.values():
        for t in ts:
            df[t] = df.get(t, 0) + 1

    def weight(t: str) -> float:
        return math.log((n_units + 1) / (df.get(t, 0) + 0.5)) if df.get(t) else 0.0

    out: dict[str, dict[int, float]] = {}
    for c in cos:
        words = {w for w in _terms(strip_preamble(c.statement)) if df.get(w, 0) < n_units or n_units == 1}
        total = sum(weight(w) for w in words) or 1.0
        out[c.id] = {n: sum(weight(w) for w in words & ut) / total for n, ut in unit_terms.items()}
    return out


def suggest(cos: list[CourseOutcome], unit_texts: dict[int, str], keep_existing: bool = True) -> dict[str, list[int]]:
    """Propose a many-to-many Unit -> CO table.

    A CO gets every unit that shares at least half as much of its content as its best unit
    (so a CO about "relational algebra and SQL" takes both units that teach them). Then every
    unit not yet covered goes to the CO it overlaps most. With no overlap at all (template COs),
    units are spread over the COs in order.
    """
    units = sorted(unit_texts)
    if not cos or not units:
        return {c.id: list(c.units) for c in cos}
    scores = overlap_scores(cos, unit_texts)
    links: dict[str, set[int]] = {}
    for c in cos:
        if keep_existing and c.units:
            links[c.id] = set(c.units)
            continue
        best = max(scores[c.id].values())
        links[c.id] = {n for n, s in scores[c.id].items() if best > 0 and s >= max(0.5 * best, 0.15)}
    for n in units:
        if not any(n in v for v in links.values()):
            col = {c.id: scores[c.id][n] for c in cos if not (keep_existing and c.units)}
            if col and max(col.values()) > 0:
                links[max(col, key=col.get)].add(n)
    # fallback for COs and units that matched nothing: spread units over COs in order
    free_cos = [c for c in cos if not links[c.id]]
    if free_cos:
        uncovered = [n for n in units if not any(n in v for v in links.values())] or units
        for i, c in enumerate(free_cos):
            a = i * len(uncovered) // len(free_cos)
            b = max(a + 1, (i + 1) * len(uncovered) // len(free_cos))
            links[c.id].update(uncovered[a:b])
    leftover = [n for n in units if not any(n in v for v in links.values())]
    for i, n in enumerate(leftover):
        links[cos[min(i * len(cos) // max(len(leftover), 1), len(cos) - 1)].id].add(n)
    return {k: sorted(v) for k, v in links.items()}


# --------------------------------------------------------------------------- checks


def check(cos: list[CourseOutcome], unit_numbers: list[int]) -> list[tuple[str, str, str]]:
    """Coverage problems as (severity, where, message)."""
    out: list[tuple[str, str, str]] = []
    known = set(unit_numbers)
    if not known:
        return out
    if not any(c.units for c in cos):
        return [("info", "", "no Unit-to-CO links given; suggest them or fill in the table")]
    for c in cos:
        if not c.units:
            out.append(("warning", c.id, "is not linked to any unit; which part of the syllabus teaches it?"))
        bad = [u for u in c.units if u not in known]
        if bad:
            out.append(("error", c.id, f"refers to unit {', '.join(map(str, bad))}, which the syllabus does not have"))
    for n in sorted(known):
        if not any(n in c.units for c in cos):
            out.append(("warning", f"Unit {n}", "is not covered by any CO, so it is taught but never assessed through a CO"))
    return out


# --------------------------------------------------------------------------- table I/O


def as_table(cos: list[CourseOutcome], unit_titles: dict[int, str]) -> list[dict]:
    """Rows Unit x CO with True/False, for display and editing."""
    return [{"Unit": n, "Title": unit_titles.get(n, ""), **{c.id: n in c.units for c in cos}} for n in sorted(unit_titles)]


def from_table(rows: list[dict], cos: list[CourseOutcome]) -> list[CourseOutcome]:
    for c in cos:
        c.units = sorted(int(r["Unit"]) for r in rows if _truthy(r.get(c.id)))
    return cos


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "x", "y", "yes", "✓", "✔")


def write_csv(cos: list[CourseOutcome], unit_titles: dict[int, str], path: str | Path | None = None) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Unit", "Title"] + [c.id for c in cos])
    for r in as_table(cos, unit_titles):
        w.writerow([r["Unit"], r["Title"]] + ["x" if r[c.id] else "" for c in cos])
    if path:
        Path(path).write_text(buf.getvalue(), encoding="utf-8")
    return buf.getvalue()


def read_csv(source: str | Path | io.StringIO) -> dict[str, list[int]]:
    """A Unit x CO CSV (x / 1 / yes in the CO columns) -> {'CO1': [1, 2], ...}."""
    f = source if isinstance(source, io.StringIO) else open(source, encoding="utf-8-sig", newline="")  # noqa: SIM115
    try:
        rows = list(csv.DictReader(f))
    finally:
        if not isinstance(source, io.StringIO):
            f.close()
    links: dict[str, list[int]] = {}
    for r in rows:
        units = parse_unit_list(r.get("Unit", ""))
        for key, v in r.items():
            if key and re.fullmatch(r"CO\s*\d+", key.strip(), re.I) and _truthy(v):
                links.setdefault(key.strip().upper().replace(" ", ""), []).extend(units)
    return {k: sorted(set(v)) for k, v in links.items()}
