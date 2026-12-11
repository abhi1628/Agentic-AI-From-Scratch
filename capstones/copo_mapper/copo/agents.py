"""The four agents of the CO-PO mapper.

Every agent works without a model (rules only) and gets better with one:

- ``ReaderAgent``    syllabus file -> course details, units, existing COs
- ``COWriterAgent``  units -> well-formed COs with Bloom levels; cleans existing COs
- ``MapperAgent``    COs -> CO-PO/PSO matrix with strengths and justifications
- ``ReviewerAgent``  matrix -> issues; drives the revise loop with the mapper

With an LLM, the mapper is given (1) the official PO statements, (2) rubric
passages retrieved for that CO from the guidance knowledge base, and (3) the
rule engine's mapping as a reference it must agree with or explain away. Its
output is validated, and Bloom-level caps are enforced in code afterwards, so a
model can never produce a strength the CO's cognitive level cannot support.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from agentcore.llm import LLM
from agentcore.parsing import ParseError, ask_json
from agentcore.retrieval import hybrid_search

from .bloom import LEVEL_NAMES, check_co, classify, strip_preamble
from .frameworks import Framework
from .guidance import GENERAL_RULES, build_knowledge_base
from .model import CoPoMatrix, Course, CourseOutcome
from .review import Issue, apply_fixes, review
from .rules import cap_for, collapse, map_cell, rule_map
from .scale import THREE_LEVEL, Scale
from .sparsity import SparsityPolicy, enforce
from .syllabus import Syllabus, Unit, parse_syllabus, read_text

Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


# --------------------------------------------------------------------------- Reader


READER_PROMPT = """Extract the structure of this course syllabus. Return JSON:
{{"code": "...", "title": "...", "course_type": "theory|lab|project",
  "units": [{{"number": 1, "title": "...", "topics": ["...", "..."], "hours": 8}}],
  "outcomes": ["existing course outcome statements, if the syllabus lists any"]}}

Syllabus:
{text}"""


class ReaderAgent:
    def __init__(self, llm: LLM | None = None, log: Log = _quiet) -> None:
        self.llm, self.log = llm, log

    def read(self, path_or_text: str, is_text: bool = False) -> Syllabus:
        text = path_or_text if is_text else read_text(path_or_text)
        s = parse_syllabus(text)
        self.log(f"reader: parsed {len(s.units)} units and {len(s.outcomes)} existing COs with rules")
        if (len(s.units) < 2 or not s.title) and self.llm is not None:
            self.log("reader: layout not recognised, asking the LLM to extract it")
            data = ask_json(self.llm, READER_PROMPT.format(text=text[:12000]))
            s.code = s.code or str(data.get("code", ""))
            s.title = s.title or str(data.get("title", ""))
            s.course_type = data.get("course_type", s.course_type) if data.get("course_type") in ("theory", "lab", "project") else s.course_type
            if len(s.units) < 2:
                s.units = [
                    Unit(int(u.get("number", i + 1)), str(u.get("title", "")), [str(t) for t in u.get("topics", [])], u.get("hours"))
                    for i, u in enumerate(data.get("units", []))
                ]
            s.outcomes = s.outcomes or [str(o) for o in data.get("outcomes", [])]
        return s


# --------------------------------------------------------------------------- CO writer

CO_WRITER_PROMPT = """You are an expert in outcome-based education for NBA accreditation in India.
Write {n} Course Outcomes (COs) for this course.

Course: {code} {title} ({course_type})
Units:
{units}

Rules:
- Each CO is one sentence that starts with ONE measurable action verb from revised Bloom's taxonomy
  (for example Explain, Apply, Implement, Analyze, Compare, Evaluate, Design, Develop).
- Never use understand, know, learn, appreciate or study.
- Name the specific content (from the units) and, where useful, the context or tool.
- Together the COs must cover every unit, and the levels should rise from Understand to Apply,
  Analyze and, where the course allows, Evaluate or Create.
- 12 to 30 words each. Do not start with "Students will be able to".

Return JSON: {{"cos": [{{"statement": "...", "units": [1]}}]}}"""

CO_FIX_PROMPT = """Rewrite this Course Outcome so it fixes the problems listed, keeping its meaning and content.
Start with one measurable Bloom's verb. Return JSON: {{"statement": "..."}}

CO: {co}
Problems: {problems}"""

TEMPLATE_VERBS = ["Explain", "Apply", "Apply", "Analyze", "Evaluate", "Design and develop"]


class COWriterAgent:
    def __init__(self, llm: LLM | None = None, log: Log = _quiet) -> None:
        self.llm, self.log = llm, log

    def from_statements(self, statements: list[str], improve: bool = False) -> list[CourseOutcome]:
        cos = []
        for i, st in enumerate(statements, 1):
            clean = strip_preamble(st)
            problems = check_co(clean)
            if improve and problems and self.llm is not None:
                try:
                    data = ask_json(self.llm, CO_FIX_PROMPT.format(co=clean, problems="; ".join(problems)))
                    new = strip_preamble(str(data.get("statement", "")))
                    if new and len(check_co(new)) < len(problems):
                        self.log(f"co-writer: rewrote CO{i}: {clean!r} -> {new!r}")
                        clean = new
                except ParseError:
                    pass
            cos.append(CourseOutcome.make(f"CO{i}", clean))
        return cos

    def draft(self, s: Syllabus, n: int | None = None) -> list[CourseOutcome]:
        n = n or max(4, min(6, len(s.units) or 5))
        if self.llm is None:
            self.log("co-writer: no model, drafting template COs from the units (edit them before use)")
            return self._template(s, n)
        units = "\n".join(f"Unit {u.number}: {u.title} - {'; '.join(u.topics[:10])}" for u in s.units)

        def check(data: dict) -> str:
            items = data.get("cos") if isinstance(data, dict) else None
            if not items or not isinstance(items, list):
                return "expected a 'cos' list"
            bad = [f"CO{i}: {p[0]}" for i, c in enumerate(items, 1) if (p := check_co(str(c.get("statement", ""))))]
            return "; ".join(bad[:4])

        try:
            data = ask_json(
                self.llm,
                CO_WRITER_PROMPT.format(n=n, code=s.code, title=s.title, course_type=s.course_type, units=units),
                check=check,
            )
        except ParseError as exc:
            self.log(f"co-writer: model output kept failing checks ({exc}); using templates")
            return self._template(s, n)
        return [
            CourseOutcome.make(f"CO{i}", strip_preamble(str(c["statement"])), [int(u) for u in c.get("units", [])])
            for i, c in enumerate(data["cos"][:n], 1)
        ]

    @staticmethod
    def _template(s: Syllabus, n: int) -> list[CourseOutcome]:
        units = s.units or [Unit(1, s.title or "the course content")]
        cos = []
        for i in range(n):
            u = units[min(i, len(units) - 1)]
            verb = TEMPLATE_VERBS[min(i, len(TEMPLATE_VERBS) - 1)] if i < n - 1 else "Design and develop"
            topics = ", ".join(t.lower() for t in u.topics[:3]) or u.title.lower()
            if verb == "Design and develop":
                text = f"Design and develop a solution to a given problem using {u.title.lower()} concepts such as {topics}"
            elif verb == "Explain":
                text = f"Explain the concepts of {u.title.lower()} including {topics}"
            elif verb == "Analyze":
                text = f"Analyze problems involving {u.title.lower()} such as {topics} and compare alternative approaches"
            elif verb == "Evaluate":
                text = f"Evaluate the suitability of {u.title.lower()} techniques such as {topics} for a given problem"
            else:
                text = f"Apply {u.title.lower()} concepts such as {topics} to solve engineering problems"
            cos.append(CourseOutcome.make(f"CO{i + 1}", text, [u.number]))
        return cos


# --------------------------------------------------------------------------- Mapper

MAPPER_SYSTEM = """You are a senior NBA (National Board of Accreditation, India) evaluator who maps Course
Outcomes to Programme Outcomes precisely and conservatively. You never over-map."""

MAPPER_PROMPT = """Map ONE Course Outcome to the programme outcomes below.

Course: {code} {title} (course type: {course_type})
{co_id}: {co}
Bloom level of this CO: L{bloom} {bloom_name} (main verb: {verb})

Programme outcomes:
{outcomes}

Mapping guidance (retrieved for this CO):
{guidance}

Reference mapping from a transparent rules engine (agree, or change a cell when the CO clearly
justifies it; explain every change):
{reference}

Strength scale: 3 = substantial, 2 = moderate, 1 = slight, 0 = no mapping.
{scale_note}
Map sparsely: a typical CO builds 2 to 4 POs. Map a PO only when assessing this CO also assesses that PO.
Return JSON with one entry for EVERY outcome id listed above:
{{"mappings": [{{"outcome": "PO1", "level": 0, "justification": "one sentence naming the CO's verb or content"}}]}}
Use an empty justification only for level 0."""

REVISE_PROMPT = """A reviewer raised these issues with your mapping of {co_id} ("{co}"):
{issues}

Return the corrected mapping for {co_id} in the same JSON format, with an entry for every outcome."""


@dataclass
class MapperAgent:
    framework: Framework
    llm: LLM | None = None
    log: Log = _quiet
    k_guidance: int = 6
    scale: Scale = THREE_LEVEL
    lab_experiments: list[str] = field(default_factory=list)
    unit_texts: dict[int, str] = field(default_factory=dict)
    kb: object = field(init=False)

    def __post_init__(self) -> None:
        self.kb = build_knowledge_base(self.framework)

    def map(self, course: Course, cos: list[CourseOutcome]) -> CoPoMatrix:
        m = rule_map(course, self.framework, cos, self.scale, self.lab_experiments, self.unit_texts)
        self.log(f"mapper: rules mapped {len(cos)} COs x {len(self.framework.outcomes)} outcomes")
        if self.llm is None:
            return m
        for co in cos:
            self._llm_map_co(m, co)
        collapse(m)
        return m

    def revise(self, m: CoPoMatrix, co_id: str, issues: list[Issue]) -> None:
        if self.llm is None:
            return
        co = next(c for c in m.cos if c.id == co_id)
        self._llm_map_co(m, co, extra=REVISE_PROMPT.format(co_id=co.id, co=co.statement, issues="\n".join(f"- {i.message}" for i in issues)))

    # -------------------------------------------------------------- internals

    def guidance_for(self, co: CourseOutcome) -> str:
        hits = hybrid_search(co.statement + " " + LEVEL_NAMES.get(co.bloom_level, ""), self.kb, k=self.k_guidance)
        passages = [h.text for h in hits if h.meta.get("kind") != "outcome"]
        return "\n".join(f"- {p}" for p in GENERAL_RULES[:3] + passages)

    def _prompt(self, m: CoPoMatrix, co: CourseOutcome) -> str:
        outcomes = "\n".join(f"{o.id} ({o.title}): {o.statement}" for o in self.framework.outcomes)
        reference = "\n".join(
            f"{o.id}: {m.level(co.id, o.id)}" + (f" - {m.cell(co.id, o.id).justification}" if m.level(co.id, o.id) else "")
            for o in self.framework.outcomes
        )
        return MAPPER_PROMPT.format(
            code=m.course.code,
            title=m.course.title,
            course_type=m.course.course_type,
            co_id=co.id,
            co=co.statement + (f"\n(The CO covers syllabus units {', '.join(map(str, co.units))}: "
                               f"{m.unit_text(co)[:600]})" if m.unit_text(co) else ""),
            bloom=co.bloom_level,
            bloom_name=LEVEL_NAMES.get(co.bloom_level, "?"),
            verb=co.bloom_verb or "?",
            outcomes=outcomes,
            guidance=self.guidance_for(co),
            reference=reference,
            scale_note=(
                "This department maps with High and Low only: use 3 for High, 2 for Low, and 0 otherwise; "
                "1 is treated as not mapped." if self.scale.kind == "HL" else ""
            ),
        )

    def _check(self, data: object) -> str:
        if not isinstance(data, dict) or not isinstance(data.get("mappings"), list):
            return "expected {'mappings': [...]}"
        ids = set(self.framework.ids)
        seen = set()
        for item in data["mappings"]:
            oid = str(item.get("outcome", "")).upper().replace(" ", "")
            if oid not in ids:
                return f"unknown outcome id {item.get('outcome')!r}; use only {sorted(ids)}"
            try:
                lvl = int(item.get("level", 0))
            except (TypeError, ValueError):
                return f"level for {oid} must be 0, 1, 2 or 3"
            if lvl not in (0, 1, 2, 3):
                return f"level for {oid} must be 0, 1, 2 or 3"
            if lvl > 0 and len(str(item.get("justification", "")).split()) < 5:
                return f"give a specific one-sentence justification for {oid}"
            seen.add(oid)
        missing = ids - seen
        return f"missing outcomes: {sorted(missing)}" if missing else ""

    def _llm_map_co(self, m: CoPoMatrix, co: CourseOutcome, extra: str = "") -> None:
        prompt = self._prompt(m, co) + ("\n\n" + extra if extra else "")
        try:
            data = ask_json(self.llm, prompt, system=MAPPER_SYSTEM, check=self._check)
        except ParseError as exc:
            self.log(f"mapper: {co.id} - model output invalid after retries ({exc}); keeping rule mapping")
            return
        changed = 0
        for item in data["mappings"]:
            oid = str(item["outcome"]).upper().replace(" ", "")
            outcome = self.framework.get(oid)
            level = int(item["level"])
            cap = cap_for(outcome, co.bloom_level)
            why = str(item.get("justification", "")).strip()
            if level > cap:
                why += f" (capped at {cap} for a {co.bloom_tag} CO)"
                level = cap
            ref = m.level(co.id, oid)
            evidence = m.cell(co.id, oid).evidence
            changed += level != ref
            m.set(co.id, oid, level, why if level else "", "llm", evidence + ([f"rules suggested {ref}"] if level != ref else []))
        self.log(f"mapper: {co.id} mapped by LLM ({changed} cells differ from the rules)")


# --------------------------------------------------------------------------- Reviewer

LLM_REVIEW_PROMPT = """Review this CO-PO mapping for an NBA file. Look for over-mapping, strengths that the CO
wording does not support, and justifications that are vague or wrong.

{matrix}

Return JSON: {{"issues": [{{"co": "CO1", "outcome": "PO3", "message": "...", "suggested_level": 1}}]}}
Return an empty list when the mapping is sound."""


class ReviewerAgent:
    def __init__(self, llm: LLM | None = None, log: Log = _quiet) -> None:
        self.llm, self.log = llm, log

    def review(self, m: CoPoMatrix) -> list[Issue]:
        issues = review(m)
        if self.llm is not None:
            issues += self._llm_review(m)
        return issues

    def _llm_review(self, m: CoPoMatrix) -> list[Issue]:
        lines = []
        for co in m.cos:
            lines.append(f"{co.id} ({co.bloom_tag}): {co.statement}")
            for o in m.outcomes:
                c = m.cell(co.id, o.id)
                if c.level:
                    lines.append(f"   {o.id}={c.level}: {c.justification}")
        try:
            data = ask_json(self.llm, LLM_REVIEW_PROMPT.format(matrix="\n".join(lines)))
        except ParseError:
            return []
        out = []
        valid_cos = {c.id for c in m.cos}
        for it in data.get("issues", []) if isinstance(data, dict) else []:
            co, oid = str(it.get("co", "")), str(it.get("outcome", "")).upper()
            if co in valid_cos and oid in m.framework.ids:
                lvl = it.get("suggested_level")
                fix = int(lvl) if isinstance(lvl, int | float) and 0 <= int(lvl) <= 3 else None
                # the LLM reviewer may lower strengths, never raise them past the Bloom cap
                if fix is not None:
                    fix = min(fix, cap_for(m.framework.get(oid), next(c for c in m.cos if c.id == co).bloom_level))
                out.append(Issue("warning", co, oid, "LLM reviewer: " + str(it.get("message", "")), fix))
        return out


def review_loop(
    m: CoPoMatrix,
    mapper: MapperAgent,
    reviewer: ReviewerAgent,
    rounds: int = 2,
    log: Log = _quiet,
    sparsity: SparsityPolicy | None = None,
) -> list[Issue]:
    """Review, fix, review again. Returns the issues still open at the end."""
    issues = reviewer.review(m)
    for r in range(1, rounds + 1):
        fixable = [i for i in issues if i.outcome and i.co and (i.fix_level is not None or i.severity == "error")]
        if not fixable:
            break
        if mapper.llm is not None:
            for co_id in sorted({i.co for i in fixable}):
                mapper.revise(m, co_id, [i for i in fixable if i.co == co_id])
        n = apply_fixes(m, [i for i in fixable if i.fix_level is not None])
        log(f"reviewer: round {r}: {len(fixable)} issues sent back, {n} cells corrected")
        issues = reviewer.review(m)
    for co in m.cos:  # Bloom levels may have been edited by hand; recheck the caps once more
        for o in m.outcomes:
            if m.level(co.id, o.id) > cap_for(o, co.bloom_level):
                m.cell(co.id, o.id).level = cap_for(o, co.bloom_level)
    collapse(m)
    if sparsity is not None:
        removed = enforce(m, sparsity)
        if removed:
            log(f"sparsity: removed {len(removed)} weak link(s): " + "; ".join(removed[:6]))
        issues = reviewer.review(m)
    return issues


def explain_cell(m: CoPoMatrix, co_id: str, oid: str) -> str:
    """Human-readable explanation of one cell, with the rule evidence."""
    co = next(c for c in m.cos if c.id == co_id)
    cell = m.cell(co_id, oid)
    level, _, lines, score = map_cell(m.framework.get(oid), co, m.course, m.lab_experiments, m.unit_text(co))
    shown = m.scale.label(cell.level)
    out = [f"{co_id} -> {oid}: {shown} ({cell.source})", f"Justification: {cell.justification or '-'}"]
    if co.units:
        out.append(f"Units covered: {', '.join(map(str, co.units))}")
    out.append(f"Rule engine strength {level or '-'} on the 1-3 scale (evidence score {score}); evidence:")
    out += [f"  {line}" for line in lines] or ["  (no evidence)"]
    out += [f"  {e}" for e in cell.evidence if e.startswith(("sparsity", "dropped", "reviewer"))]
    return "\n".join(out)


def classify_text(co: str) -> str:
    b = classify(co)
    return f"{b.tag} (verb: {b.verb or '-'})"
