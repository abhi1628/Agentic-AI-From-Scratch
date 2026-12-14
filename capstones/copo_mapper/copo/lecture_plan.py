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
    # square root of the topic count: a unit listing 22 short items (Acts, case studies) needs more time
    # than one with 12, but not twice as much
    return {u.number: max(1, len(plan_topics(u))) ** 0.5 for u in units}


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
    pending = ""  # "Linked lists: singly" + "doubly and circular linked lists"
    for t in (x.strip() for x in topics):
        if not t:
            continue
        if pending:
            if " and " in t or len(t.split()) == 1:
                t, pending = f"{pending}, {t}", ""
            else:
                out.append(pending)
                pending = ""
        if re.search(r":\s*\w+$", t) and len(t.split()) <= 4 and not run:
            pending = t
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
    if pending:
        out.append(pending)
    return [t[:1].upper() + t[1:] for t in out]


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:]


def _follow_up(topic: str, n: int) -> str:
    """Title for the n-th extra lecture on a topic: practice that suits the topic, never just "(contd.)"."""
    from .papers import is_coding, is_numerical

    if is_numerical(topic):
        kinds = ["solved numerical problems", "practice problems and discussion"]
    elif is_coding(topic):
        kinds = ["programs and worked examples", "programming practice"]
    else:
        kinds = ["examples and applications", "case study and discussion", "comparison and review"]
    words = topic.split()
    short = topic if len(words) <= 7 else " ".join(words[:6]).rstrip(",;:&-–") + "..."
    return f"{short}: {kinds[n % len(kinds)]}"


_INTRO = re.compile(r"^\s*(introduction|overview|basics|fundamentals|preliminar)", re.I)


def _spread(topics: list[str], k: int, title: str = "", number: int = 0) -> list[str]:
    """k lecture titles covering the topics in order: an introduction when there is room, every topic,
    practice lectures on the longest topics, and one revision lecture at the end of the unit."""
    if k <= 0:
        return []
    name = title.strip() or f"Unit {number}"
    if not topics:  # nothing but a title: still a sensible sequence
        topics = [f"{name}: basic concepts and terminology", f"{name}: methods and techniques",
                  f"{name}: applications"]
    if k < len(topics):  # group neighbours
        size, extra = divmod(len(topics), k)
        out, i = [], 0
        for j in range(k):
            n = size + (1 if j < extra else 0)
            out.append("; ".join(topics[i:i + n]))
            i += n
        return out
    intro = 1 if k >= len(topics) + 3 and title and not _INTRO.match(title) else 0
    revision = 1 if k >= len(topics) + 2 else 0
    spare = k - len(topics) - revision - intro
    extra = {i: 0 for i in range(len(topics))}
    order = sorted(range(len(topics)), key=lambda i: (-len(topics[i].split()), i))  # longest topics first
    for j in range(spare):
        extra[order[j % len(order)]] += 1
    out = [f"Introduction to {name}: overview, need and scope"] if intro else []
    for i, t in enumerate(topics):
        out.append(t)
        out.extend(_follow_up(t, n) for n in range(extra[i]))
    if revision:
        out.append(f"Unit {number} revision, problem solving and doubt clearing" if number else REVISION)
    return out


def plan_topics(u: Unit) -> list[str]:
    """The unit's topics as lecture titles: fragments rejoined, filler and misread text left out."""
    from .ocr import readable

    out = []
    for t in merge_fragments(u.topics):
        t = re.sub(r"\s+", " ", t).strip(" .;:-")
        if len(t) > 2 and readable(t) >= 0.5:
            out.append(_cap(t))
    return out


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
        for title in _spread(plan_topics(u), counts.get(u.number, 0), u.title, u.number):
            revision = title == REVISION or title.startswith(f"Unit {u.number} revision")
            co = _best_co(title, covering) if not revision else (covering[-1] if covering else None)
            lectures.append(Lecture(len(lectures) + 1, u.number, title, co.id if co else "",
                                    co.bloom_level if co else 0))
    return lectures


def plan_from_titles(units: list[Unit], cos: list[CourseOutcome], titles: dict[int, list[str]],
                     fallback: list[Lecture]) -> list[Lecture]:
    """A plan from lecture titles per unit (e.g. written by an AI model); units without titles keep their
    lectures from `fallback`. Each lecture gets the unit's best-matching CO, as in make_plan."""
    lectures: list[Lecture] = []
    for u in units:
        covering = [c for c in cos if u.number in c.units]
        if u.number in titles:
            for t in titles[u.number]:
                revision = "revision" in t.lower()
                co = (covering[-1] if covering else None) if revision else _best_co(t, covering)
                lectures.append(Lecture(len(lectures) + 1, u.number, t, co.id if co else "", co.bloom_level if co else 0))
        else:
            for x in fallback:
                if x.unit == u.number:
                    lectures.append(Lecture(len(lectures) + 1, x.unit, x.topic, x.co, x.bloom_level))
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
