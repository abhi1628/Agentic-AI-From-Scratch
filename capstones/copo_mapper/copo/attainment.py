"""CO and PO attainment from student marks.

Inputs
------
marks.csv          one row per student: ``student_id, <question columns...>``.
                   A blank cell means the student did not take that assessment.
question_map.csv   one row per question column: ``question, co, max_marks, component``.
                   ``co`` is CO1, or several as ``CO1;CO2``, or ``ALL`` (for example a
                   semester-end exam reported only as a total).
                   ``component`` names the assessment (CIE1, Quiz, Assignment, SEE...).
survey.csv         optional course exit survey: ``co, rating`` with the average rating (1-5).

Method (every number is configurable in ``AttainmentConfig``)
-------------------------------------------------------------
1. For each CO and each assessment category (internal or external), a student's
   score is the percentage of marks obtained on the questions for that CO.
2. A student attains the CO when that score is at least ``threshold`` (60%).
3. The attainment level comes from the percentage of students who attain it:
   >= 70% of students -> 3, >= 60% -> 2, >= 50% -> 1, else 0.
4. Direct attainment = ``w_internal`` x internal level + ``w_external`` x external level.
5. Final CO attainment = ``w_direct`` x direct + ``w_indirect`` x survey level,
   where survey level = average rating / 5 x 3. Without a survey, final = direct.
6. PO attainment from this course = sum(mapping x CO attainment) / sum(mapping),
   over the COs that map to that PO.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .model import CoPoMatrix

EXTERNAL = re.compile(r"\b(see|ese|external|end[\s-]?sem\w*|semester[\s-]end|university)\b", re.I)


@dataclass
class AttainmentConfig:
    threshold: float = 60.0  # % marks a student needs to attain a CO
    level_cutoffs: tuple[float, float, float] = (50.0, 60.0, 70.0)  # % students for levels 1, 2, 3
    w_internal: float = 0.4
    w_external: float = 0.6
    w_direct: float = 0.8
    w_indirect: float = 0.2
    target: float = 2.0  # target attainment level for every CO

    def level(self, pct_students: float) -> int:
        l1, l2, l3 = self.level_cutoffs
        return 3 if pct_students >= l3 else 2 if pct_students >= l2 else 1 if pct_students >= l1 else 0


@dataclass
class Question:
    name: str
    cos: list[str]
    max_marks: float
    component: str

    @property
    def external(self) -> bool:
        return bool(EXTERNAL.search(self.component.replace("_", " ")))


@dataclass
class COAttainment:
    co: str
    students: dict[str, int] = field(default_factory=dict)  # category -> students assessed
    pct_attained: dict[str, float] = field(default_factory=dict)  # category -> % students attaining
    levels: dict[str, int] = field(default_factory=dict)  # category -> level 0..3
    direct: float = 0.0
    indirect: float | None = None
    final: float = 0.0
    target: float = 2.0

    @property
    def attained(self) -> bool:
        return self.final >= self.target


@dataclass
class AttainmentResult:
    config: AttainmentConfig
    cos: list[COAttainment]
    pos: dict[str, float | None]
    n_students: int

    def co(self, co_id: str) -> COAttainment:
        return next(c for c in self.cos if c.co == co_id)

    def to_dict(self) -> dict:
        return {
            "config": asdict(self.config),
            "n_students": self.n_students,
            "cos": [asdict(c) | {"attained": c.attained} for c in self.cos],
            "pos": self.pos,
        }

    def gaps(self) -> list[str]:
        """Plain-language action points for COs below target."""
        out = []
        for c in self.cos:
            if not c.attained:
                weak = min(c.levels, key=c.levels.get) if c.levels else "assessment"
                out.append(
                    f"{c.co}: attainment {c.final:.2f} is below the target {c.target:.1f}. The weakest component is "
                    f"{weak} ({c.pct_attained.get(weak, 0):.0f}% of students reached {self.config.threshold:.0f}%). "
                    "Plan remedial sessions and additional practice on this CO, and review its assessment questions."
                )
        return out


# --------------------------------------------------------------------------- reading inputs


def _rows(source: str | Path | io.StringIO) -> list[dict[str, str]]:
    if isinstance(source, io.StringIO):
        return list(csv.DictReader(source))
    text = Path(source).read_text(encoding="utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def read_question_map(source) -> list[Question]:
    out = []
    for r in _rows(source):
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        cos = [c.strip().upper().replace(" ", "") for c in r.get("co", "").replace(",", ";").split(";") if c.strip()]
        out.append(Question(r["question"], cos, float(r["max_marks"]), r.get("component", "CIE") or "CIE"))
    return out


def read_marks(source) -> list[dict[str, float | None]]:
    out = []
    for r in _rows(source):
        row: dict[str, float | None] = {}
        for k, v in r.items():
            if k is None:
                continue
            key = k.strip()
            v = (v or "").strip()
            if key.lower() in ("student_id", "roll_no", "roll", "usn", "id", "name"):
                row["_id"] = v  # type: ignore[assignment]
                continue
            row[key] = None if v in ("", "AB", "ab", "-", "NA") else float(v)
        out.append(row)
    return out


def read_survey(source) -> dict[str, float]:
    return {r["co"].strip().upper(): float(r["rating"]) for r in _rows(source) if r.get("rating")}


# --------------------------------------------------------------------------- computing


def compute(
    matrix: CoPoMatrix,
    marks: list[dict[str, float | None]],
    questions: list[Question],
    config: AttainmentConfig | None = None,
    survey: dict[str, float] | None = None,
) -> AttainmentResult:
    cfg = config or AttainmentConfig()
    co_ids = [c.id for c in matrix.cos]
    missing_cols = [q.name for q in questions if marks and q.name not in marks[0]]
    if missing_cols:
        raise ValueError(f"question_map lists columns that are not in the marks file: {missing_cols}")
    results = []
    for co in co_ids:
        res = COAttainment(co, target=cfg.target)
        for category, is_ext in (("internal", False), ("external", True)):
            qs = [q for q in questions if q.external == is_ext and (co in q.cos or "ALL" in q.cos)]
            if not qs:
                continue
            attained = assessed = 0
            for student in marks:
                got = sum(student[q.name] or 0 for q in qs if student.get(q.name) is not None)
                out_of = sum(q.max_marks for q in qs if student.get(q.name) is not None)
                if out_of == 0:
                    continue
                assessed += 1
                attained += (100 * got / out_of) >= cfg.threshold
            if assessed:
                pct = 100 * attained / assessed
                res.students[category] = assessed
                res.pct_attained[category] = round(pct, 1)
                res.levels[category] = cfg.level(pct)
        if "internal" in res.levels and "external" in res.levels:
            w = cfg.w_internal + cfg.w_external
            res.direct = (cfg.w_internal * res.levels["internal"] + cfg.w_external * res.levels["external"]) / w
        elif res.levels:
            res.direct = float(next(iter(res.levels.values())))
        if survey and co in survey:
            res.indirect = round(min(max(survey[co], 0), 5) / 5 * 3, 2)
            res.final = (cfg.w_direct * res.direct + cfg.w_indirect * res.indirect) / (cfg.w_direct + cfg.w_indirect)
        else:
            res.final = res.direct
        res.direct, res.final = round(res.direct, 2), round(res.final, 2)
        results.append(res)

    finals = {r.co: r.final for r in results}
    pos: dict[str, float | None] = {}
    for o in matrix.outcomes:
        num = sum(matrix.level(c, o.id) * finals[c] for c in co_ids)
        den = sum(matrix.level(c, o.id) for c in co_ids)
        pos[o.id] = round(num / den, 2) if den else None
    return AttainmentResult(cfg, results, pos, len(marks))


def compute_from_files(matrix: CoPoMatrix, marks_csv, question_map_csv, survey_csv=None, config=None) -> AttainmentResult:
    survey = read_survey(survey_csv) if survey_csv else None
    return compute(matrix, read_marks(marks_csv), read_question_map(question_map_csv), config, survey)
