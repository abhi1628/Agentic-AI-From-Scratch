"""Write one Course Outcome per unit (or per group of units), with Bloom levels that rise through the course.

Most syllabi build up: the first unit lays foundations, middle units apply and analyse them, and the
last unit asks students to judge or design. So the first CO sits at L2 Understand, the last at L5
Evaluate (L6 Create for lab and project courses, or when the last unit is about design), and the COs
in between climb evenly. Each CO starts with one measurable verb chosen to suit the unit's content
("Implement" for algorithms, "Solve" for mathematical units, "Apply" otherwise) and names the unit's
main topics, so every CO is specific to the course and can be assessed.

These are drafts written by rules. They are usually good, but a teacher should read and edit them.

    >>> from copo.syllabus import Syllabus, Unit
    >>> s = Syllabus("CS1", "Demo", units=[Unit(1, "Basics", ["Sets", "Relations"]), Unit(2, "Graphs", ["Trees"])])
    >>> [c.bloom_level for c in unit_cos(s)]
    [2, 5]
"""

from __future__ import annotations

import re

from .bloom import NON_MEASURABLE, VERB_LEVEL, classify, strip_preamble
from .model import CourseOutcome
from .syllabus import Syllabus, Unit
from .units import parse_unit_list

LEVEL_WORDS = {1: "Remember", 2: "Understand", 3: "Apply", 4: "Analyze", 5: "Evaluate", 6: "Create"}

_ALGORITHMIC = re.compile(
    r"\b(algorithm\w*|sort\w*|search\w*|program\w*|stack|queue|tree|graph|linked list|code|coding|function|"
    r"quer(y|ies)|sql|thread|socket|protocol|implement\w*|hash\w*|recursion|python|java|"
    r"array|pointer|loop|api|regression|classifier|neural)\b",
    re.I,
)
_MATHEMATICAL = re.compile(
    r"\b(equation\w*|theorem\w*|transform\w*|numerical|probabilit\w*|matri(x|ces)|calculus|integra\w*|"
    r"differential|derivative\w*|statistic\w*|laplace|fourier|vector\w*|eigen\w*|series|interpolation)\b",
    re.I,
)
_DESIGN = re.compile(r"\b(design\w*|develop\w*|architecture|build\w*|prototype|mini project|product)\b", re.I)
_GENERIC_TOPIC = re.compile(r"^(introduction|overview|basics?|fundamentals?|applications?|examples?|revision|"
                            r"case stud(y|ies)|definition\w*|need|scope|history|comparison|operations|advantages|"
                            r"types|terminology)\b", re.I)
_TITLE_PREFIX = re.compile(r"^(an?\s+)?(introduction|overview|fundamentals|basics)\s+(to|of|and)\s+", re.I)


# --------------------------------------------------------------------------- levels


def rising_levels(n: int, top: int = 5, bottom: int = 2) -> list[int]:
    """Bloom levels for n COs, climbing evenly from `bottom` to `top` (5 COs, top 5: 2, 3, 4, 4, 5)."""
    if n <= 0:
        return []
    if n == 1:
        return [3]
    return [int(bottom + (top - bottom) * i / (n - 1) + 0.5) for i in range(n)]


def top_level(s: Syllabus, last: list[Unit]) -> int:
    """L6 for lab/project courses or a design-flavoured last unit, L5 otherwise."""
    if s.course_type in ("lab", "project", "theory+lab"):
        return 6
    text = " ".join(u.text for u in last)
    return 6 if len(_DESIGN.findall(text)) >= 2 else 5


# --------------------------------------------------------------------------- groups


def parse_groups(text: str, units: list[int]) -> list[list[int]]:
    """'1-2, 3, 4, 5' -> [[1, 2], [3], [4], [5]]. Units not named get a CO of their own."""
    groups: list[list[int]] = []
    seen: set[int] = set()
    for part in re.split(r"[;,]|\s{2,}", text or ""):
        nums = [n for n in parse_unit_list(part) if n in units and n not in seen]
        if nums:
            groups.append(nums)
            seen.update(nums)
    groups += [[n] for n in units if n not in seen]
    return sorted(groups, key=min)


def format_groups(groups: list[list[int]]) -> str:
    out = []
    for g in groups:
        g = sorted(g)
        consecutive = g == list(range(g[0], g[-1] + 1))
        out.append(f"{g[0]}-{g[-1]}" if len(g) > 1 and consecutive else "+".join(map(str, g)))
    return ", ".join(out)


# --------------------------------------------------------------------------- wording


_LEAD = re.compile(r"^((an?|the)\s+|(basic\s+)?concepts?\s+of\s+|study\s+of\s+|introduction\s+(history\s+)?(to|of)\s+|"
                   r"overview\s+of\s+|(an?\s+)?introduction\s+|fundamentals\s+of\s+|basics\s+of\s+)", re.I)
_JUNK = re.compile(r"\b(etc|its|their|e\.g|i\.e|like|purpose)\b|\.\s*\w|\w{19,}", re.I)


def _clean_topic(t: str) -> str:
    t = re.sub(r"\([^)]*\)?", "", t)  # drop bracketed examples: "minimum spanning trees (Prim, Kruskal)"
    t = re.sub(r"^[^:]{1,25}:\s*", "", t) if ":" in t else t  # "applications: expression evaluation"
    t = re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s+", " ", t)).strip(" .;:-\u2013")
    for _ in range(3):
        t = re.sub(r"^(and|or)\s+", "", _LEAD.sub("", t).strip(), flags=re.I)
    # lower-case ordinary words; keep acronyms and mixed-case names ("SQL", "MLPs", "McCulloch", "IEEE")
    return " ".join(w if sum(ch.isupper() for ch in w) > 1 else w.lower() for w in t.split())


def _shape(u: Unit) -> tuple[str, list[str]]:
    """(subject, topics) of a unit, also when the syllabus gives only one long run-on title."""
    title = re.sub(r"^introduction\s+and\s+", "", _TITLE_PREFIX.sub("", u.title.strip()), flags=re.I) or u.title
    topics = list(u.topics)
    chunks = [c for c in re.split(r"\s*[,;:\u2013]\s*|\s+-\s+", title) if c.strip()]
    if len(title.split()) > 7 or len(chunks) > 3:
        topics = chunks[1:] + topics
        title = chunks[0] if chunks else title
    subj = re.sub(r"\s+and\s+(its|their)\s+\w+$", "", _clean_topic(title))
    # a generic title ("Introduction", "Basics") borrows the first real topic
    while topics and (not subj or _GENERIC_TOPIC.match(subj) and len(subj.split()) <= 2):
        first = _clean_topic(topics.pop(0).split(":")[0])
        if first and not _JUNK.search(first) and not _GENERIC_TOPIC.match(first):
            subj = first
    if len(subj.split()) > 7:
        subj = " ".join(subj.split()[:6])
    return subj, topics


def key_topics(units: list[Unit], k: int = 3) -> list[str]:
    """The k most informative topics of the units, in syllabus order."""
    cands = []
    for u in units:
        subj, topics = _shape(u)
        for t in topics:
            c = _clean_topic(t)
            n = len(c.split())
            if not c or _GENERIC_TOPIC.match(c) or n > 7 or _JUNK.search(c) or c == subj:
                continue
            score = min(n, 4) + (1 if n >= 2 else 0) - (2 if " and " in c else 0)
            cands.append((score, len(cands), c))
    best = sorted(cands, key=lambda x: (-x[0], x[1]))[:k]
    chosen = [c for _, _, c in sorted(best, key=lambda x: x[1])]
    seen, out = set(), []
    for c in chosen:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def join(items: list[str]) -> str:
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def subject(units: list[Unit]) -> str:
    """'Introduction and Linear Data Structures' -> 'linear data structures'."""
    return join([_shape(u)[0] for u in units])


def has_content(u: Unit) -> bool:
    """True when the unit has real words to write a CO about (not just 'Unit 1')."""
    words = re.findall(r"[A-Za-z]{3,}", " ".join([u.title] + list(u.topics)))
    return len([w for w in words if w.lower() not in ("unit", "module", "chapter")]) >= 2


def write_co(level: int, units: list[Unit], course_type: str = "theory") -> str:
    """One CO sentence at the given Bloom level for the given units."""
    subj = subject(units)
    topics = join(key_topics(units, 3 if level <= 3 else 2)) or subj
    text = " ".join(u.text for u in units)
    if level <= 1:
        return f"Define and list the basic terms of {subj}, such as {topics}."
    if level == 2:
        return f"Explain the concepts of {subj}, including {topics}."
    if level == 3:
        if len({m.group(0).lower() for m in _ALGORITHMIC.finditer(text)}) >= 2:  # one stray "function" does not make a unit algorithmic
            return f"Implement {topics} to solve given problems on {subj}."
        if _MATHEMATICAL.search(text):
            return f"Solve engineering problems on {subj} using {topics}."
        return f"Apply {subj} techniques such as {topics} to given engineering problems."
    if level == 4:
        return f"Analyze {topics}, and compare alternative approaches to a given problem on {subj}."
    if level == 5:
        return f"Evaluate {subj} techniques such as {topics}, and justify the most suitable one for a given application."
    verb = "Design and develop" if course_type in ("lab", "project", "theory+lab") else "Design"
    return f"{verb} a solution for a given real-world problem using {subj} concepts such as {topics}."


def even_groups(units: list[int], n: int) -> list[list[int]]:
    """Spread units over n COs in order (6 units, 4 COs: [1, 2], [3, 4], [5], [6])."""
    n = max(1, min(n, len(units)))
    size, extra = divmod(len(units), n)
    out, i = [], 0
    for k in range(n):
        j = i + size + (1 if k < extra else 0)
        out.append(units[i:j])
        i = j
    return out


def unit_cos(s: Syllabus, groups: list[list[int]] | None = None, levels: list[int] | None = None) -> list[CourseOutcome]:
    """One CO per group of units (default: one per unit), with rising Bloom levels."""
    units = [u for u in s.units if has_content(u)]  # never write a CO about an empty "Unit 1"
    if not units:
        return []
    by_no = {u.number: u for u in units}
    groups = [g for g in (groups or [[u.number] for u in units]) if any(n in by_no for n in g)]
    if levels is None:
        last = [by_no[n] for n in groups[-1] if n in by_no]
        levels = rising_levels(len(groups), top_level(s, last))
    cos = []
    for i, (g, lvl) in enumerate(zip(groups, levels, strict=False), 1):
        us = [by_no[n] for n in g if n in by_no]
        cos.append(CourseOutcome.make(f"CO{i}", write_co(lvl, us, s.course_type), [u.number for u in us]))
    return cos


# --------------------------------------------------------------------------- teacher's own COs


def split_statements(text: str) -> list[str]:
    """Pasted COs, one per line; numbering such as 'CO1:', '1.' or 'a)' is removed."""
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(\(?[a-z0-9]{1,3}[.)]|[-*•])\s+", "", line.strip(), flags=re.I)
        line = strip_preamble(line).strip()
        if len(line.split()) >= 2:
            out.append(line)
    return out


def advice(statement: str, expected: int | None = None) -> str:
    """One plain-language suggestion for a CO, or '' when it looks fine."""
    r = classify(statement)
    words = strip_preamble(statement).split()
    first = words[0].lower() if words else ""
    if r.non_measurable:
        v = r.non_measurable[0]
        return f"'{v.capitalize()}' cannot be measured in an exam. Start with: {NON_MEASURABLE[v].split(' (')[0]}."
    if r.level == 0:
        return "Start with an action verb such as Explain, Apply, Analyze, Evaluate or Design."
    if first and first not in VERB_LEVEL and first.rstrip("s") not in VERB_LEVEL:
        return f"Begin the CO with its action verb ('{r.verb.capitalize()}') rather than '{words[0]}'."
    if len(words) < 5:
        return "Too short to assess: name the topic and the kind of problem."
    if len(words) > 40:
        return "Too long: keep one CO to one sentence with one main verb."
    if expected and r.level < expected - 1:
        stronger = {3: "Apply / Implement / Solve", 4: "Analyze / Compare", 5: "Evaluate / Justify", 6: "Design / Develop"}
        return (f"L{r.level} is low for this point in the course; a stronger verb would be "
                f"{stronger.get(expected, 'Apply')} (L{expected}).")
    return ""
