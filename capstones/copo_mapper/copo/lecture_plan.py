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
        kinds = ["solved numerical problems", "practice problems and discussion", "tutorial and problem solving"]
    elif is_coding(topic):
        kinds = ["programs and worked examples", "programming practice", "debugging and lab exercises"]
    else:
        kinds = ["examples and applications", "case study and discussion", "comparison and review"]
    words = topic.split()
    short = topic if len(words) <= 7 else " ".join(words[:6]).rstrip(",;:&-–") + "..."
    return f"{short}{' -' if ':' in short else ':'} {kinds[n % len(kinds)]}"


_INTRO = re.compile(r"^\s*(introduction|overview|basics|fundamentals|preliminar)", re.I)


# --------------------------------------------------------------------------- topics with their context
# A syllabus line such as "Cause, effects and control measures of Air pollution, Water pollution, Soil
# pollution" or "Alternatives to fossil fuels - biomass, wind, solar" is one idea with a list in it.
# Splitting it at every comma gives lectures called "Soil pollution" or "Wind"; a _Group keeps the
# shared part (the head) so that every lecture made from the list still says what it is about.


@dataclass
class _Group:
    text: str  # the clause as written: the title when the group is taught in one lecture
    items: list[str]
    head: str = ""
    style: str = "list"  # "head": "Head: items" | "of": "Items: head" | "list": plain list

    def chunks(self) -> list[list[str]]:
        """The smallest pieces a lecture can take: a one-word item stays with the item before it
        ("Binary trees, traversals"), and a list of single words goes in threes ("wind, solar, tidal")."""
        if all(len(i.split()) == 1 for i in self.items):
            n = max(1, len(self.items) // 3)
            size, extra = divmod(len(self.items), n)
            out, i = [], 0
            for j in range(n):
                out.append(self.items[i:i + size + (1 if j < extra else 0)])
                i += len(out[-1])
            return out
        out: list[list[str]] = []
        for item in self.items:
            if out and len(item.split()) == 1:
                out[-1].append(item)
            elif out and len(out[-1]) == 1 and len(out[-1][0].split()) == 1:  # "Producers, consumers and ..."
                out[-1].append(item)
            else:
                out.append([item])
        return out

    def max_parts(self) -> int:
        return len(self.chunks()) if len(self.items) > 1 else 1

    def titles(self, n: int) -> list[str]:
        if n <= 1:
            return [_cap(self.text)]
        chunks = self.chunks()
        size, extra = divmod(len(chunks), n)
        out, i = [], 0
        for j in range(n):
            take = size + (1 if j < extra else 0)
            part = [x for c in chunks[i:i + take] for x in c]
            i += take
            joined = _join(part)
            if self.style == "head":
                out.append(f"{_cap(self.head)}: {joined}")
            elif self.style == "of":
                out.append(f"{_cap(joined)}: {_lower(self.head)}")
            else:
                out.append(_cap(joined))
        return out


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if any(" and " in i for i in items):  # keep the syllabus wording: "global, National and local"
        return ", ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _lower(text: str) -> str:
    """'Definition, Cause, effects' -> 'definition, cause, effects'; acronyms (NBA, IoT) stay."""
    return " ".join(w if sum(c.isupper() for c in w) > 1 else w.lower() for w in text.split())


def _top_split(text: str, seps: str = ",") -> list[str]:
    """Split at separators outside brackets."""
    parts, depth, cur = [], 0, ""
    for i, ch in enumerate(text):
        depth += ch in "(["
        depth -= ch in ")]"
        cut = depth <= 0 and (ch in seps or (ch == "." and "." in seps and text[i + 1:i + 2] in (" ", "")))
        if cut:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


_HEAD_SEP = re.compile(r":\s|\s[-\u2013\u2014]\s")
_LETTERED = re.compile(r"\(\s*[a-hA-H]\s*[).]\s*")  # (a) Forest ... (b) Desert ... ("(a." when misread)
_LEAD_AND = re.compile(r"^(and|or|&)\s+", re.I)


def _items(text: str) -> list[str]:
    items = [_LEAD_AND.sub("", x).strip(" .:-") for x in _top_split(text)]
    items = [x for x in items if x]
    if len(items) >= 2 and " and " in items[-1]:  # "..., wave, tidal and hydrogen"
        a, b = items[-1].rsplit(" and ", 1)
        if max(len(a.split()), len(b.split())) <= max(len(x.split()) for x in items[:-1]):
            items[-1:] = [a, b]
    return items


def _clauses(text: str) -> list[str]:
    from .syllabus import _FILLER, _TRAILING_FILLER

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(?i:\b(case stud(?:y|ies)))\s+(?=[A-Z])", r"\1; ", text)  # "Case Studies Wasteland ..."
    text = re.sub(r"[,;]\s+(?=(?:its|their)\s)", ": ", text, flags=re.I)  # "Resettlement of people, its problems"
    out: list[str] = []
    for clause in _top_split(text, ";."):
        # "..., Remedies & alternatives for fossil fuels - biomass, wind" starts a new idea of its own
        pieces = _top_split(clause)
        cur: list[str] = []
        for k, piece in enumerate(pieces):
            if cur and piece[:1].isupper() and _HEAD_SEP.search(piece + " ") and k + 1 < len(pieces):
                out.append(", ".join(cur))
                cur = []
            cur.append(piece)
        if cur:
            out.append(", ".join(cur))
    clean: list[str] = []
    for c in out:
        c = _TRAILING_FILLER.sub("", re.sub(r"^[+*•·=>-]+\s+", "", c.strip())).strip(" .,;:-")
        if len(c) <= 2 or _FILLER.match(c):
            continue
        if clean and re.match(r"(?i)(its|their|these|this)\b", c):  # "Resettlement of people; its problems"
            clean[-1] = f"{clean[-1]}: {c}"
        elif clean and re.fullmatch(r"(?i)case stud(y|ies)", c):
            clean[-1] = f"{clean[-1]} (case studies)"
        else:
            clean.append(c)
    return clean


def _group(clause: str) -> _Group:
    if m := _LETTERED.search(clause):  # "... of the following ecosystem (a) Forest ecosystem (b) Grassland ..."
        items = [x.strip(" ,;.") for x in _LETTERED.split(clause[m.start():]) if x.strip(" ,;.")]
        pre = clause[:m.start()].strip(" :-,")
        if len(items) >= 2:
            of = re.search(r"\s+of\s+(the\s+)?(following\s+)?[\w ]{0,20}$", pre)
            if of:
                return _Group(clause, items, pre[:of.start()], "of")
            return _Group(clause, items, pre, "head" if pre else "list")
    for m in re.finditer(r"\s+of\s+", clause):  # "Causes and effects of Air pollution, Water pollution, ..."
        head, rest = clause[:m.start()], clause[m.end():]
        items = _items(rest)
        if "," in head and len(items) >= 3 and len(head.split()) <= 10:
            last = [i.split()[-1].lower()[:3] for i in items if i.split()]  # "pollution", misread "polluson"
            if max(last.count(w) for w in last) * 2 >= len(items):
                return _Group(clause, items, head, "of")
        break
    seps = [m for m in _HEAD_SEP.finditer(clause + " ") if "," not in clause[:m.start()].replace("(", "[")
            or "(" in clause[:m.start()]]
    for m in reversed(seps):
        head, rest = clause[:m.start()].strip(), clause[m.end():].strip()
        items = _items(rest)
        if len(items) >= 2 and 0 < len(head.split()) <= 10:
            return _Group(clause, items, head, "head")
    items = _items(clause)
    return _Group(clause, items if len(items) >= 2 else [clause])


def plan_groups(u: Unit) -> list[_Group]:
    """The unit's topics as lecture-sized groups, each keeping its context."""
    from .ocr import readable

    text = u.body
    if not text:  # only the comma-split topics: lowercase or one-word pieces belong to the topic before
        prev = ""
        for t in (x.strip() for x in u.topics):
            if not t:
                continue
            same = prev.split()[-1:] == t.split()[-1:] and len(t.split()) <= 3  # "Air pollution, Water pollution"
            joint = ", " if t[:1].islower() or len(t.split()) == 1 or same else "; "
            text, prev = (f"{text}{joint}{t}" if text else t), t
    return [_group(_cap(c)) for c in _clauses(text) if readable(c) >= 0.5]


def _spread(topics: list, k: int, title: str = "", number: int = 0) -> list[str]:
    """k lecture titles covering the topics in order: an introduction when there is room, every topic,
    lists split into lectures of their own (each keeping its context), practice lectures on the longest
    topics, and one revision lecture at the end of the unit. `topics` are strings or _Groups."""
    if k <= 0:
        return []
    name = title.strip() or f"Unit {number}"
    groups = [t if isinstance(t, _Group) else _Group(t, [t]) for t in topics]
    if not groups:  # nothing but a title: still a sensible sequence
        groups = [_Group(f"{name}: {x}", [x]) for x in ("basic concepts and terminology", "methods and techniques",
                                                         "applications")]
    if k < len(groups):  # group neighbours
        size, extra = divmod(len(groups), k)
        out, i = [], 0
        for j in range(k):
            n = size + (1 if j < extra else 0)
            out.append("; ".join(_cap(g.text) for g in groups[i:i + n]))
            i += n
        return out
    intro = 1 if k >= len(groups) + 3 and title and not _INTRO.match(title) else 0
    revision = 1 if k >= len(groups) + 2 else 0
    spare = k - len(groups) - revision - intro
    parts = [1] * len(groups)
    while spare > 0:  # first give each list item a lecture of its own
        open_ = [i for i, g in enumerate(groups) if parts[i] < g.max_parts()]
        if not open_:
            break
        i = max(open_, key=lambda i: (len(groups[i].items) / parts[i], -i))
        parts[i] += 1
        spare -= 1
    slots = [t for g, n in zip(groups, parts, strict=True) for t in g.titles(n)]
    extra = {i: 0 for i in range(len(slots))}
    order = sorted(range(len(slots)), key=lambda i: (-len(slots[i].split()), i))  # longest topics first
    for j in range(spare):
        extra[order[j % len(order)]] += 1
    out = [f"Introduction to {name}: overview, need and scope"] if intro else []
    for i, t in enumerate(slots):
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
        for title in _spread(plan_groups(u), counts.get(u.number, 0), u.title, u.number):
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
