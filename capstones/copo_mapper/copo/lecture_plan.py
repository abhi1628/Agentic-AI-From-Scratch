"""Unit-wise lecture plan: how many lectures each unit gets, and what each lecture covers.

The total (54 by default, a common figure for a 4-credit theory course) is split across units in
proportion to the contact hours the syllabus gives, or, when the hours are missing, to the number of
topics in each unit. Every unit gets at least one lecture, and the counts always add up to the total
(largest-remainder rounding). Teachers can then change any unit's count.

Inside a unit, topics are spread over its lectures in syllabus order. A unit with more lectures than
topics gives the extra time to its longest topics ("(contd.)") and ends with a revision and
problem-solving lecture; a unit with fewer lectures than topics groups neighbouring topics.
Each lecture is tagged with the CO that covers its unit (the best-matching CO when several do) and
that CO's Bloom level, which is what NBA course files ask for.

    >>> from copo.syllabus import Unit
    >>> allocate([Unit(1, "A", ["a", "b", "c", "d"]), Unit(2, "B", ["e", "f"])], 9)
    {1: 6, 2: 3}
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

from agentcore.retrieval import tokenize

from .bloom import LEVEL_NAMES
from .model import CourseOutcome
from .syllabus import Unit

DEFAULT_TOTAL = 54
REVISION = "Revision and problem solving"


@dataclass
class Lecture:
    number: int
    unit: int
    topic: str
    co: str = ""
    bloom_level: int = 0

    @property
    def bloom_tag(self) -> str:
        return f"L{self.bloom_level} {LEVEL_NAMES.get(self.bloom_level, '')}".strip() if self.bloom_level else ""


# --------------------------------------------------------------------------- how many lectures per unit


def weights(units: list[Unit]) -> dict[int, float]:
    if units and all(u.hours for u in units):
        return {u.number: float(u.hours) for u in units}
    return {u.number: float(max(1, len(merge_fragments(u.topics)))) for u in units}


def allocate(units: list[Unit], total: int = DEFAULT_TOTAL) -> dict[int, int]:
    """Lectures per unit, proportional to hours (or topic count), at least 1 each, summing to `total`."""
    if not units:
        return {}
    total = max(total, len(units))
    w = weights(units)
    s = sum(w.values())
    spare = total - len(units)  # one lecture each first, the rest by weight
    exact = {n: spare * v / s for n, v in w.items()}
    counts = {n: 1 + int(x) for n, x in exact.items()}
    left = total - sum(counts.values())
    for n in sorted(exact, key=lambda k: (-(exact[k] - int(exact[k])), k))[:left]:
        counts[n] += 1
    return counts


# --------------------------------------------------------------------------- what each lecture covers


def merge_fragments(topics: list[str]) -> list[str]:
    """Rejoin list items that a comma split apart: ['Insertion', 'selection', 'merge and quick sort']
    -> ['Insertion, selection, merge and quick sort']."""
    out: list[str] = []
    run: list[str] = []
    for t in (x.strip() for x in topics):
        if not t:
            continue
        if len(t.split()) == 1:
            run.append(t)
            continue
        if run and " and " in t:  # at most two loose words belong to the list that ends here
            out.extend(run[:-2])
            out.append(", ".join(run[-2:] + [t]))
        else:
            out.extend(run)
            out.append(t)
        run = []
    out.extend(run)
    return [t[:1].upper() + t[1:] for t in out]


def _spread(topics: list[str], k: int) -> list[str]:
    """k lecture titles covering the topics in order."""
    if k <= 0:
        return []
    if not topics:
        return [REVISION] * k
    if k < len(topics):  # group neighbours
        size, extra = divmod(len(topics), k)
        out, i = [], 0
        for j in range(k):
            n = size + (1 if j < extra else 0)
            out.append("; ".join(topics[i:i + n]))
            i += n
        return out
    revision = 1 if k >= len(topics) + 2 else 0
    spare = k - len(topics) - revision
    extra = {i: 0 for i in range(len(topics))}
    # longest topics get the spare lectures first, round-robin
    order = sorted(range(len(topics)), key=lambda i: (-len(topics[i].split()), i))
    for j in range(spare):
        extra[order[j % len(order)]] += 1
    out = []
    for i, t in enumerate(topics):
        out.append(t)
        out.extend([f"{t} (contd.)"] * extra[i])
    return out + [REVISION] * revision


def _best_co(topic: str, cos: list[CourseOutcome]) -> CourseOutcome | None:
    if not cos:
        return None
    words = set(tokenize(topic))
    return max(cos, key=lambda c: (len(words & set(tokenize(c.statement))), -cos.index(c)))


def make_plan(units: list[Unit], cos: list[CourseOutcome], total: int = DEFAULT_TOTAL,
              per_unit: dict[int, int] | None = None) -> list[Lecture]:
    """The lecture-by-lecture plan. `per_unit` overrides the automatic split for any unit."""
    counts = allocate(units, total)
    if per_unit:
        counts.update({n: max(0, int(v)) for n, v in per_unit.items() if n in counts})
    lectures: list[Lecture] = []
    for u in units:
        covering = [c for c in cos if u.number in c.units]
        for title in _spread(merge_fragments(u.topics), counts.get(u.number, 0)):
            co = _best_co(title, covering) if title != REVISION else (covering[-1] if covering else None)
            lectures.append(Lecture(len(lectures) + 1, u.number, title, co.id if co else "",
                                    co.bloom_level if co else 0))
    return lectures


def unit_summary(lectures: list[Lecture], units: list[Unit]) -> list[dict]:
    rows = []
    for u in units:
        ls = [x for x in lectures if x.unit == u.number]
        cos = sorted({x.co for x in ls if x.co}, key=lambda c: int(re.sub(r"\D", "", c) or 0))
        rows.append({"Unit": u.number, "Title": u.title, "Lectures": len(ls),
                     "From": ls[0].number if ls else "", "To": ls[-1].number if ls else "",
                     "COs": ", ".join(cos)})
    return rows


def to_csv(lectures: list[Lecture]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Lecture", "Unit", "Topic", "CO", "Bloom level", "Planned date", "Date conducted", "Remarks"])
    for x in lectures:
        w.writerow([x.number, x.unit, x.topic, x.co, x.bloom_tag, "", "", ""])
    return buf.getvalue()
