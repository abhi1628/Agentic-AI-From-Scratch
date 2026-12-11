"""Data model: course outcomes, mapping cells and the CO-PO matrix."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .bloom import LEVEL_NAMES, classify
from .frameworks import Framework, Outcome, get_framework
from .scale import THREE_LEVEL, Scale


@dataclass
class CourseOutcome:
    id: str
    statement: str
    bloom_level: int = 0
    bloom_verb: str = ""
    units: list[int] = field(default_factory=list)

    @classmethod
    def make(cls, id: str, statement: str, units: list[int] | None = None, bloom_level: int | None = None):
        b = classify(statement)
        return cls(id, statement.strip(), bloom_level or b.level, b.verb, units or [])

    @property
    def bloom_tag(self) -> str:
        return f"L{self.bloom_level} {LEVEL_NAMES.get(self.bloom_level, '?')}"


@dataclass
class Cell:
    level: int = 0
    justification: str = ""
    source: str = "rules"  # rules | llm | faculty
    evidence: list[str] = field(default_factory=list)
    score: float = 0.0  # evidence strength, used to decide which links to keep when thinning a matrix


@dataclass
class Course:
    code: str = ""
    title: str = ""
    course_type: str = "theory"  # theory | lab | project | theory+lab
    program: str = ""
    semester: str = ""
    academic_year: str = ""
    faculty: str = ""


@dataclass
class CoPoMatrix:
    course: Course
    framework: Framework
    cos: list[CourseOutcome]
    cells: dict[str, dict[str, Cell]] = field(default_factory=dict)  # cells[co_id][outcome_id]
    notes: list[str] = field(default_factory=list)
    scale: Scale = THREE_LEVEL
    lab_experiments: list[str] = field(default_factory=list)
    unit_texts: dict[int, str] = field(default_factory=dict)  # syllabus unit number -> "title: topics"

    def unit_text(self, co: CourseOutcome) -> str:
        """The syllabus content of the units this CO covers (the Unit-to-CO table)."""
        return " ".join(self.unit_texts.get(u, "") for u in co.units).strip()

    @property
    def outcomes(self) -> list[Outcome]:
        return self.framework.outcomes

    def cell(self, co_id: str, oid: str) -> Cell:
        return self.cells.setdefault(co_id, {}).setdefault(oid, Cell())

    def set(self, co_id: str, oid: str, level: int, justification: str = "", source: str = "rules", evidence=None,
            score: float | None = None):
        level = int(level)
        self.cells.setdefault(co_id, {})[oid] = Cell(
            level, justification, source, list(evidence or []), float(level if score is None else score)
        )

    def label(self, co_id: str, oid: str) -> str:
        return self.scale.label(self.level(co_id, oid))

    def mapped(self, co_id: str, pos_only: bool = False) -> list[str]:
        outs = self.framework.pos if pos_only else self.outcomes
        return [o.id for o in outs if self.level(co_id, o.id) > 0]

    def level(self, co_id: str, oid: str) -> int:
        return self.cells.get(co_id, {}).get(oid, Cell()).level

    def row(self, co_id: str) -> list[int]:
        return [self.level(co_id, o.id) for o in self.outcomes]

    def column_average(self, oid: str) -> float | None:
        """NBA convention: the average of the mapped (non-blank) values in a column."""
        vals = [self.level(c.id, oid) for c in self.cos if self.level(c.id, oid) > 0]
        return round(sum(vals) / len(vals), 2) if vals else None

    def averages(self) -> dict[str, float | None]:
        return {o.id: self.column_average(o.id) for o in self.outcomes}

    def as_rows(self) -> list[dict]:
        rows = []
        for co in self.cos:
            row = {"CO": co.id, "Statement": co.statement, "Bloom": co.bloom_tag}
            row.update({o.id: self.label(co.id, o.id) for o in self.outcomes})
            rows.append(row)
        return rows

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        return {
            "course": asdict(self.course),
            "framework": self.framework.key,
            "psos": [p.statement for p in self.framework.psos],
            "cos": [asdict(c) for c in self.cos],
            "cells": {co: {o: asdict(cell) for o, cell in row.items()} for co, row in self.cells.items()},
            "notes": self.notes,
            "scale": {"kind": self.scale.kind, "low_value": self.scale.low_value},
            "lab_experiments": self.lab_experiments,
            "unit_texts": {str(k): v for k, v in self.unit_texts.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> CoPoMatrix:
        fw = get_framework(d.get("framework", "nba2024"), d.get("psos") or None)
        sc = d.get("scale") or {}
        m = cls(
            Course(**d.get("course", {})),
            fw,
            [CourseOutcome(**c) for c in d["cos"]],
            notes=d.get("notes", []),
            scale=Scale(sc.get("kind", "123"), sc.get("low_value", 2)),
            lab_experiments=d.get("lab_experiments", []),
            unit_texts={int(k): v for k, v in (d.get("unit_texts") or {}).items()},
        )
        for co, row in d.get("cells", {}).items():
            for o, cell in row.items():
                m.cells.setdefault(co, {})[o] = Cell(**cell)
        return m

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CoPoMatrix:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
