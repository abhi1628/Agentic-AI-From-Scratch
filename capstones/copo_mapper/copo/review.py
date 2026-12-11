"""The reviewer: checks a CO-PO matrix the way an NBA evaluator would.

Each check returns ``Issue`` objects. An issue may carry ``fix_level``, the
strength the cell should have; the pipeline applies those automatically in
rules mode, or sends the issues back to the LLM mapper to revise in LLM mode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentcore.retrieval import tokenize

from .bloom import check_co, strip_preamble
from .model import CoPoMatrix
from .rules import KEYWORDS, _has, cap_for

PROFESSIONAL = {"society", "environment", "ethics", "teamwork", "communication", "project_mgmt", "lifelong"}
GENERIC = re.compile(r"^(it |this co )?(is )?(related|relevant|linked|mapped|connected) to (the )?po", re.I)


@dataclass
class Issue:
    severity: str  # error | warning | info
    co: str
    outcome: str
    message: str
    fix_level: int | None = None

    def __str__(self) -> str:
        where = f"{self.co}/{self.outcome}".strip("/") or "course"
        return f"[{self.severity}] {where}: {self.message}"


def review(m: CoPoMatrix, max_per_co: float = 0.6) -> list[Issue]:
    issues: list[Issue] = []
    n_pos = len(m.framework.pos)
    for co in m.cos:
        text = strip_preamble(co.statement).lower()
        for problem in check_co(co.statement):
            issues.append(Issue("warning", co.id, "", f"CO wording: {problem}"))
        mapped = [o for o in m.framework.pos if m.level(co.id, o.id) > 0]
        if len(mapped) > max_per_co * n_pos:
            issues.append(
                Issue("warning", co.id, "", f"maps to {len(mapped)} of {n_pos} POs; check for over-mapping and keep the strongest links")
            )
        if not mapped:
            issues.append(Issue("error", co.id, "", "not mapped to any PO; every CO should support at least one PO"))
        for o in m.outcomes:
            cell = m.cell(co.id, o.id)
            if cell.level == 0:
                continue
            cap = cap_for(o, co.bloom_level)
            if cell.level > cap:
                issues.append(
                    Issue("error", co.id, o.id, f"strength {cell.level} exceeds what a {co.bloom_tag} CO supports", cap)
                )
            themes = set(o.themes) & PROFESSIONAL
            if themes and m.course.course_type in ("theory", "theory+lab"):
                evidence = any(_has(text, KEYWORDS[t]) for t in themes)
                if not evidence and cell.level >= 2:
                    issues.append(
                        Issue(
                            "error",
                            co.id,
                            o.id,
                            f"{o.title} mapped at {cell.level} but the CO never mentions it in a theory course",
                            1 if "project" in text and "project_mgmt" in themes else 0,
                        )
                    )
            j = cell.justification.strip()
            if not j:
                issues.append(Issue("warning", co.id, o.id, "missing justification"))
            elif len(j.split()) < 6 or GENERIC.search(j):
                issues.append(Issue("warning", co.id, o.id, f"justification is too generic: {j!r}"))
            elif cell.source == "llm" and not (set(tokenize(j)) & set(tokenize(text + " " + co.bloom_tag))):
                issues.append(Issue("warning", co.id, o.id, "justification does not refer to anything in the CO"))

    # Course-level patterns
    levels = [m.level(c.id, o.id) for c in m.cos for o in m.framework.pos if m.level(c.id, o.id)]
    if levels and len(levels) > 6 and all(v == 3 for v in levels):
        issues.append(Issue("error", "", "", "every mapped cell is 3; strengths should reflect real differences"))
    blooms = [c.bloom_level for c in m.cos]
    if blooms and max(blooms) <= 2:
        issues.append(Issue("warning", "", "", "all COs are at Remember/Understand; add Apply or higher COs"))
    if m.cos and not any(m.level(c.id, "PO1") for c in m.cos):
        issues.append(Issue("warning", "", "PO1", "no CO maps to Engineering Knowledge, unusual for a technical course"))
    if len(m.cos) >= 3:
        for o in m.outcomes:
            if all(m.level(c.id, o.id) for c in m.cos):
                issues.append(Issue("warning", "", o.id, "mapped by every CO; map a PO only from the COs that build it"))
    allowed = set(m.scale.values) | {0}
    odd = sorted({m.level(c.id, o.id) for c in m.cos for o in m.outcomes} - allowed)
    if odd:
        issues.append(Issue("error", "", "", f"levels {odd} are not on this matrix's scale ({m.scale.legend})"))
    if m.unit_texts:
        from .units import check as check_units

        for sev, where, msg in check_units(m.cos, sorted(m.unit_texts)):
            co, unit = (where, "") if where.startswith("CO") else ("", where)
            issues.append(Issue(sev, co, unit, msg))
    statements = [strip_preamble(c.statement).lower() for c in m.cos]
    if len(set(statements)) < len(statements):
        issues.append(Issue("error", "", "", "two COs have identical statements"))
    return issues


def apply_fixes(m: CoPoMatrix, issues: list[Issue]) -> int:
    """Apply issues that carry a fix_level. Returns how many cells changed."""
    changed = 0
    for issue in issues:
        if issue.fix_level is None or not issue.outcome:
            continue
        cell = m.cell(issue.co, issue.outcome)
        if cell.level != issue.fix_level:
            old = cell.level
            cell.level = issue.fix_level
            note = f" Reviewer changed {old} -> {issue.fix_level}: {issue.message}."
            cell.justification = (cell.justification + note).strip() if issue.fix_level else ""
            cell.evidence.append(f"reviewer: {issue.message}")
            changed += 1
    return changed
