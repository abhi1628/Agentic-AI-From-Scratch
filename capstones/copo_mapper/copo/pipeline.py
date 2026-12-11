"""Run the whole CO-PO workflow in one call, with or without an LLM.

    from copo.pipeline import run
    result = run("data/samples/CS301_data_structures_syllabus.txt", psos=[...])
    result.matrix.save("cs301.json")
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentcore.llm import LLM

from .agents import COWriterAgent, MapperAgent, ReaderAgent, ReviewerAgent, review_loop
from .attainment import AttainmentConfig, AttainmentResult, compute_from_files
from .frameworks import get_framework
from .model import CoPoMatrix, Course, CourseOutcome
from .review import Issue
from .scale import THREE_LEVEL, Scale
from .sparsity import SparsityPolicy
from .syllabus import Syllabus
from .units import apply_links, format_links, suggest


def unit_texts_of(s: Syllabus) -> dict[int, str]:
    return {u.number: u.text for u in s.units}


@dataclass
class RunResult:
    syllabus: Syllabus
    matrix: CoPoMatrix
    issues: list[Issue]
    attainment: AttainmentResult | None = None
    log: list[str] = field(default_factory=list)


def map_course(
    course: Course,
    cos: list[CourseOutcome],
    framework_key: str = "nba2024",
    psos: list[str] | None = None,
    llm: LLM | None = None,
    review_rounds: int = 2,
    log=print,
    scale: Scale = THREE_LEVEL,
    sparsity: SparsityPolicy | None = None,
    lab_experiments: list[str] | None = None,
    unit_texts: dict[int, str] | None = None,
    suggest_units: bool = True,
) -> tuple[CoPoMatrix, list[Issue]]:
    """Map COs to POs/PSOs. ``unit_texts`` (unit number -> content) feeds the Unit-to-CO table: COs
    without unit links get suggested ones when ``suggest_units`` is on."""
    fw = get_framework(framework_key, psos)
    unit_texts = dict(unit_texts or {})
    if unit_texts and suggest_units and any(not c.units for c in cos):
        apply_links(cos, suggest(cos, unit_texts))
        log("units: suggested Unit-to-CO links " + format_links(cos))
    mapper = MapperAgent(fw, llm, log, scale=scale, lab_experiments=list(lab_experiments or []), unit_texts=unit_texts)
    matrix = mapper.map(course, cos)
    issues = review_loop(matrix, mapper, ReviewerAgent(llm, log), rounds=review_rounds, log=log, sparsity=sparsity)
    return matrix, issues


def run(
    syllabus_path: str,
    framework_key: str = "nba2024",
    psos: list[str] | None = None,
    llm: LLM | None = None,
    cos: list[str] | None = None,
    course_type: str | None = None,
    improve_cos: bool = True,
    marks_csv: str | None = None,
    question_map_csv: str | None = None,
    survey_csv: str | None = None,
    attainment_config: AttainmentConfig | None = None,
    review_rounds: int = 2,
    verbose: bool = True,
    scale: Scale = THREE_LEVEL,
    sparsity: SparsityPolicy | None = None,
    unit_links: dict[str, list[int]] | None = None,
) -> RunResult:
    lines: list[str] = []

    def log(msg: str) -> None:
        lines.append(msg)
        if verbose:
            print(msg)

    syllabus = ReaderAgent(llm, log).read(syllabus_path)
    writer = COWriterAgent(llm, log)
    statements = cos or syllabus.outcomes
    course_outcomes = writer.from_statements(statements, improve=improve_cos) if statements else writer.draft(syllabus)
    course = Course(syllabus.code, syllabus.title, course_type or syllabus.course_type)
    if unit_links:
        apply_links(course_outcomes, unit_links)
    matrix, issues = map_course(
        course, course_outcomes, framework_key, psos, llm, review_rounds, log, scale, sparsity, syllabus.experiments,
        unit_texts_of(syllabus),
    )
    attainment = None
    if marks_csv and question_map_csv:
        attainment = compute_from_files(matrix, marks_csv, question_map_csv, survey_csv, attainment_config)
        log(f"attainment: {sum(c.attained for c in attainment.cos)}/{len(attainment.cos)} COs reached the target")
    return RunResult(syllabus, matrix, issues, attainment, lines)
