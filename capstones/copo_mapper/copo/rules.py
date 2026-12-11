"""A transparent, rule-based CO-PO mapper.

For every CO and every outcome theme, the rules collect *evidence*: the Bloom
level, action verbs, content keywords and the course type. Each piece of
evidence proposes a strength; the cell gets the strongest proposal, and the
justification lists the evidence that produced it. Nothing is hidden, so a
faculty member can see exactly why a cell is 2 and not 3, and change the rule.

The rules run with no model at all. In LLM mode they serve as a reference
mapping the model must agree with or argue against, and as the guard that caps
strengths the CO's Bloom level cannot support.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentcore.retrieval import HashingEmbedder, tokenize

from .bloom import LEVEL_NAMES, strip_preamble
from .frameworks import Framework, Outcome
from .model import CoPoMatrix, Course, CourseOutcome
from .scale import THREE_LEVEL, Scale


@dataclass
class Evidence:
    level: int
    reason: str


def _has(text: str, words: list[str]) -> list[str]:
    """Which of the keywords/phrases occur in text (word-boundary match, simple plurals)."""
    found = []
    for w in words:
        if re.search(rf"(?<![a-z]){re.escape(w)}(s|es|ed|ing)?(?![a-z])", text):
            found.append(w)
    return found


# Keyword lists per theme. Phrases are matched on the lower-cased CO text.
KEYWORDS = {
    "problem": ["solve", "problem", "complexity", "efficiency", "efficient", "performance", "formulate",
                "identify", "optimal", "optimization", "trade-off", "tradeoff", "constraint", "requirement"],
    "design_verbs": ["design", "develop", "create", "build", "architect", "prototype", "formulate", "devise",
                     "propose", "compose", "synthesize", "invent", "engineer"],
    "construct_verbs": ["implement", "construct", "program", "code", "write", "configure", "deploy",
                        "assemble", "integrate"],
    "design_objects": ["system", "application", "solution", "component", "module", "process", "circuit",
                       "architecture", "algorithm", "software", "product", "prototype", "interface"],
    "investigation": ["experiment", "investigate", "measure", "measurement", "test", "testing", "benchmark",
                      "simulation", "simulate", "data analysis", "analysis of data", "empirical", "interpret", "validate", "verify",
                      "hyper parameter", "hyperparameter", "tuning", "performance parameter", "performance metric",
                      "accuracy", "evaluation metric", "insight",
                      "observation", "result", "analysis of data", "case study", "evaluate the performance"],
    "tools_named": ["tool", "simulator", "python", "java", "c++", "matlab", "scilab", "octave",
                    "ide", "framework", "library", "cad", "autocad", "solidworks", "ansys", "git", "uml",
                    "sql", "mysql", "nosql", "cloud", "platform", "spreadsheet", "excel", "labview", "verilog",
                    "vhdl", "spice", "ltspice", "multisim", "ns-3", "ns3", "wireshark", "tensorflow",
                    "pytorch", "scikit-learn", "keras", "opencv", "hadoop", "hive", "pig", "spark", "mongodb", "mapreduce",
                    "analytics tool", "hadoop ecosystem", "power bi", "tableau", "jupyter", "arduino", "raspberry pi", "plc", "linux", "docker", "r programming",
                    "programming language", "instrument", "oscilloscope", "compiler", "debugger", "case tool"],
    "society": ["society", "societal", "social", "health", "safety", "legal", "law", "cultural", "public",
                "community", "human", "impact"],
    "environment": ["environment", "environmental", "sustainable", "sustainability", "green", "energy",
                    "carbon", "pollution", "waste", "ecolog", "climate", "recycl", "renewable"],
    "ethics": ["ethic", "ethical", "ethics", "professional", "responsibility", "intellectual property", "ipr",
               "plagiarism", "privacy", "copyright", "code of conduct", "human values", "academic integrity",
               "professional integrity",
               "diversity", "inclusion", "cyber law", "licens", "norms", "standards of conduct"],
    "teamwork": ["team", "teams", "group", "collaborate", "collaboration", "collaboratively", "peer", "leader",
                 "leadership", "multidisciplinary", "multi-disciplinary", "team member"],
    "communication": ["report", "present", "presentation", "document", "documentation", "communicate",
                      "communication", "technical writing", "seminar", "viva", "oral", "written", "srs",
                      "specification", "poster", "publish", "write-up"],
    "project_mgmt": ["project management", "manage", "management", "cost", "budget", "schedule",
                     "scheduling", "effort", "estimation", "economic", "finance", "financial", "risk",
                     "resource", "cocomo", "gantt", "pert", "cpm", "entrepreneur", "plan a project",
                     "project plan", "planning"],
    "lifelong": ["emerging", "recent", "trend", "advanced", "research", "latest", "on-going", "ongoing", "state of the art",
                 "state-of-the-art", "contemporary", "self-study", "independently", "independent learning",
                 "literature", "future", "new technolog", "lifelong", "life-long"],
}


# Phrases whose words would otherwise trigger the wrong outcome: "data management" is not project
# management, "social network graphs" are not about society, "database integrity" is not ethics.
FALSE_FRIENDS = [
    "data management", "memory management", "concurrency management", "database management", "file management",
    "management system", "transaction management", "storage management", "resource management unit",
    "social network", "social media", "data integrity", "database integrity", "referential integrity",
    "entity integrity", "integrity constraint", "static member", "data member", "class member", "member function",
    "group by", "system software",
]


def mask_false_friends(text: str) -> str:
    for phrase in FALSE_FRIENDS:
        text = re.sub(rf"(?<![a-z]){re.escape(phrase)}s?(?![a-z])", " ", text)
    return text


PERFORMANCE = {"performance", "efficiency", "efficient", "complexity", "optimal", "trade-off", "tradeoff"}


def _short(text: str, n: int = 60) -> str:
    return text if len(text) <= n else text[: n - 3].rsplit(" ", 1)[0] + "..."


def matching_experiments(co: CourseOutcome, experiments: list[str], min_shared: int = 2) -> list[tuple[int, str]]:
    """Lab experiments whose content overlaps this CO (shared non-generic words)."""
    co_tokens = set(tokenize(strip_preamble(co.statement))) - _GENERIC
    out = []
    for i, exp in enumerate(experiments, 1):
        shared = co_tokens & (set(tokenize(exp)) - _GENERIC)
        if len(shared) >= min_shared:
            out.append((len(shared), i, exp))
    return [(i, e) for _, i, e in sorted(out, reverse=True)]


def theme_evidence(theme: str, co: CourseOutcome, course: Course, lab: list[tuple[int, str]] | None = None) -> list[Evidence]:
    """All the evidence for one theme. The cell strength is the max proposed level."""
    lab = lab or []
    text = mask_false_friends(strip_preamble(co.statement).lower())
    lvl = co.bloom_level
    tag = f"Bloom L{lvl} ({LEVEL_NAMES.get(lvl, '?')})"
    verb = co.bloom_verb
    ctype = course.course_type
    ev: list[Evidence] = []
    k = {name: _has(text, words) for name, words in KEYWORDS.items()}
    soft_only = lvl == 0 or (not k["problem"] and not k["design_objects"] and lvl <= 3 and (
        k["teamwork"] or k["communication"]) and not k["construct_verbs"] and not k["design_verbs"])

    if theme == "knowledge":
        if soft_only:
            ev.append(Evidence(1, "the CO is mainly a professional skill; it draws on knowledge only slightly"))
        elif lvl == 1:
            ev.append(Evidence(1, f"{tag}: recalling facts uses knowledge at a basic level"))
        elif lvl == 2:
            ev.append(Evidence(3, f"{tag}: explaining the core concepts of the discipline is engineering knowledge itself"))
        elif lvl == 3:
            ev.append(Evidence(3, f"{tag}, verb '{verb}': applies fundamentals of the discipline to problems"))
        else:
            ev.append(Evidence(2, f"{tag}: knowledge supports a CO whose focus is higher-order (analysis/design)"))

    elif theme == "analysis":
        if lvl == 4:
            ev.append(Evidence(3, f"{tag}, verb '{verb}': students analyze problems and reach conclusions"))
        elif lvl == 5:
            ev.append(Evidence(3, f"{tag}, verb '{verb}': evaluating alternatives means analysing them and reaching substantiated conclusions"))
        elif lvl == 6:
            ev.append(Evidence(2, f"{tag}: designing a solution requires analysing the problem first"))
        elif lvl == 3:
            if k["problem"]:
                ev.append(Evidence(2, f"{tag}: applies methods to defined problems ({', '.join(k['problem'][:3])})"))
            else:
                ev.append(Evidence(1, f"{tag}: applying a method involves some problem analysis"))
        elif lvl == 2 and k["problem"]:
            ev.append(Evidence(1, f"{tag}: mentions {', '.join(k['problem'][:2])}, but only at Understand level"))

    elif theme == "design":
        if lvl == 6 and (verb in KEYWORDS["design_verbs"] or k["design_verbs"]):
            ev.append(Evidence(3, f"{tag}, verb '{verb}': students design/develop a solution"))
        elif k["design_verbs"] and lvl >= 3:
            ev.append(Evidence(2, f"design verb ({', '.join(k['design_verbs'][:2])}) in a {tag} CO"))
        elif k["construct_verbs"] and lvl >= 3:
            objs = f" a {k['design_objects'][0]}" if k["design_objects"] else ""
            ev.append(Evidence(2, f"verb '{k['construct_verbs'][0]}': students construct{objs} from known designs"))
        elif lvl in (3, 4, 5) and k["design_objects"]:
            ev.append(Evidence(1, f"{tag} work on {k['design_objects'][0]}s touches design choices"))

    elif theme == "investigation":
        strong = [w for w in k["investigation"] if w in ("experiment", "investigate", "measure", "measurement",
                                                         "benchmark", "simulation", "simulate", "empirical",
                                                         "performance parameter", "performance metric",
                                                         "evaluation metric", "evaluate the performance",
                                                         "hyper parameter", "hyperparameter")]
        if strong and lvl >= 4:
            ev.append(Evidence(3, f"{tag} with investigation ({', '.join(strong[:2])})"))
        elif strong and lvl >= 3:
            ev.append(Evidence(2, f"investigative activity ({', '.join(strong[:2])}) at {tag}"))
        elif k["investigation"] and lvl >= 3:
            ev.append(Evidence(2 if lvl >= 4 else 1, f"{tag} involving {', '.join(k['investigation'][:2])}"))
        elif lvl in (4, 5) and (perf := [w for w in k["problem"] if w in PERFORMANCE]):
            ev.append(Evidence(2, f"{tag}, verb '{verb}': comparing or evaluating {', '.join(perf[:2])} is an empirical investigation"))
        if ctype == "lab" and lvl >= 3:
            ev.append(Evidence(2, "laboratory course: experiments with observation and interpretation of results"))
        for n, exp in lab:
            if lvl >= 3 and _has(exp.lower(), ["analyze", "analyse", "compare", "evaluate", "test", "measure", "assess", "interpret"]):
                ev.append(Evidence(2, f"lab experiment {n} ('{_short(exp)}') investigates this CO's content experimentally"))
                break
        if ctype == "project":
            ev.append(Evidence(2, "project course: students investigate an open problem"))

    elif theme == "tools":
        if k["tools_named"] and lvl >= 3:
            ev.append(Evidence(3, f"names tools/platforms ({', '.join(k['tools_named'][:3])}) that students use"))
        elif k["tools_named"]:
            ev.append(Evidence(1, f"mentions tools ({', '.join(k['tools_named'][:2])}) at {tag}"))
        if lvl >= 3 and set(k["construct_verbs"]) & {"implement", "program", "code", "write", "configure", "deploy"}:
            ev.append(Evidence(2, f"verb '{k['construct_verbs'][0]}': implementation needs programming tools"))
        if "simulate" in k["investigation"] or "simulation" in k["investigation"]:
            ev.append(Evidence(2, "simulation needs modern engineering tools"))
        if ctype == "lab":
            ev.append(Evidence(2, "laboratory course: hands-on use of tools and equipment"))
        for n, exp in lab:
            if lvl >= 3:
                tools = _has(exp.lower(), KEYWORDS["tools_named"])
                what = f" with {', '.join(tools[:2])}" if tools else ""
                ev.append(Evidence(2, f"practised in lab experiment {n} ('{_short(exp)}'){what}"))
                break

    elif theme in ("society", "environment", "ethics"):
        found = k[theme]
        if theme == "society":
            found = [w for w in found if w != "impact" or "societ" in text or "social" in text]
        if found:
            strength = 3 if lvl >= 4 else 2
            what = {"society": "societal, health, safety or legal aspects", "environment": "environmental and "
                    "sustainability aspects", "ethics": "ethical and professional responsibilities"}[theme]
            ev.append(Evidence(strength, f"the CO explicitly addresses {', '.join(found[:3])}, building awareness of {what}"))

    elif theme == "teamwork":
        if k["teamwork"]:
            ev.append(Evidence(3, f"the CO requires {' / '.join(k['teamwork'][:2])} work, so students function as members or leaders of a team"))
        elif ctype == "project":
            ev.append(Evidence(3, "project course: students work in teams"))
        elif ctype == "lab":
            ev.append(Evidence(1, "laboratory course: experiments done in batches"))

    elif theme == "communication":
        if "present" in k["communication"] or "presentation" in k["communication"] or "communicate" in k["communication"]:
            ev.append(Evidence(3, "the CO requires students to present or communicate their work, an assessed communication outcome"))
        elif k["communication"]:
            ev.append(Evidence(2, f"the CO requires {' / '.join(k['communication'][:2])}, which develops written technical communication"))
        elif ctype == "project":
            ev.append(Evidence(3, "project course: report and presentation are assessed"))
        elif ctype == "lab":
            ev.append(Evidence(1, "laboratory course: students write lab records"))

    elif theme == "project_mgmt":
        strong = [w for w in k["project_mgmt"] if w not in ("resource", "planning", "manage")]
        if strong:
            ev.append(Evidence(3 if lvl >= 3 else 2, f"the CO involves {', '.join(strong[:3])}, applying engineering management and economic decision-making"))
        elif k["project_mgmt"]:
            ev.append(Evidence(1, f"the CO mentions {', '.join(k['project_mgmt'][:2])}, touching management only slightly"))
        elif "project" in text:
            ev.append(Evidence(1, "the CO involves a project, which needs some planning and resource management"))
        if ctype == "project":
            ev.append(Evidence(2, "project course: students plan and manage their project"))

    elif theme == "lifelong":
        if k["lifelong"]:
            ev.append(Evidence(2, f"CO involves {', '.join(k['lifelong'][:2])} topics, which need learning beyond the syllabus"))
        elif lvl == 6:
            ev.append(Evidence(1, f"{tag}: open-ended development needs independent learning"))
        if ctype == "project":
            ev.append(Evidence(2, "project course: students learn new tools and literature independently"))

    return ev


# --------------------------------------------------------------------------- PSOs

_embedder = HashingEmbedder(dim=1024)
_GENERIC = set(tokenize("apply knowledge design develop solution solutions problem problems engineering "
                        "real world real-world ability able using use modern various different given appropriate "
                        "efficient effective based field area concept concepts technique techniques"))


# PSOs are programme-specific prose. Each PSO is matched to one or more competency
# profiles by its own wording; a CO supports the PSO when its content hits the profile.
PSO_PROFILES = {
    "systems": (
        ["computer system", "system software", "networking", "cloud", "operating system", "hardware",
         "embedded", "iot", "infrastructure"],
        ["operating system", "network", "cloud", "distributed", "hadoop", "big data", "storage", "indexing",
         "file organization", "transaction", "concurrency", "architecture", "hardware", "scalable",
         "security", "embedded", "compiler", "parallel", "gpu", "multi-threading", "multimedia", "web"],
    ),
    "software": (
        ["software", "programming"],
        ["program", "programming", "software", "class", "object", "oop", "sql", "query", "implement", "develop",
         "application", "code", "framework", "java", "python", "c++", "api", "web", "testing", "uml",
         "exception", "multi-threading", "database"],
    ),
    "math": (
        ["mathematics", "science concepts", "algorithm", "data structure", "computation"],
        ["algorithm", "data structure", "mathematics", "statistic", "probability", "linear algebra", "optimization",
         "optimal", "graph", "hashing", "relational algebra", "functional dependency", "complexity", "regression",
         "neural network", "hyper parameter", "theories", "theory", "performance parameter"],
    ),
    "data": (
        ["data science", "analytics", "machine learning", "artificial intelligence"],
        ["data", "analytics", "machine learning", "deep learning", "neural", "predict", "big data",
         "visualization", "insight", "mining"],
    ),
    "career": (
        ["career", "entrepreneur", "higher studies", "research"],
        ["research", "on-going", "ongoing", "emerging", "recent", "industry", "entrepreneur", "innovation",
         "start-up", "startup"],
    ),
}


def pso_profiles(pso: Outcome) -> list[str]:
    """Competencies a PSO names. A short title ("Proficiency in Computer Systems: ...") decides on its own."""
    text = pso.statement.lower()
    head, sep, _ = text.partition(":")
    if sep and len(head) <= 70:
        titled = [name for name, (triggers, _) in PSO_PROFILES.items() if _has(head, triggers)]
        if titled:
            return titled
    text = mask_false_friends(text)
    return [name for name, (triggers, _) in PSO_PROFILES.items() if _has(text, triggers)]


def pso_evidence(pso: Outcome, co: CourseOutcome) -> list[Evidence]:
    text = mask_false_friends(strip_preamble(co.statement).lower())
    lvl = co.bloom_level
    ev: list[Evidence] = []
    for name in pso_profiles(pso):
        hits = _has(text, PSO_PROFILES[name][1])
        if not hits:
            continue
        if len(hits) >= 2 and lvl >= 3:
            level = 3
        elif len(hits) >= 2 or lvl >= 3:
            level = 2
        else:
            level = 1
        ev.append(Evidence(level, f"the CO's content ({', '.join(hits[:3])}) builds the PSO's {name} competency at Bloom L{lvl}"))
    co_tokens = set(tokenize(text)) - _GENERIC
    shared = sorted(co_tokens & (set(tokenize(pso.statement)) - _GENERIC))
    if len(shared) >= 2:
        ev.append(Evidence(2 if lvl >= 3 else 1, f"the CO and PSO share specific terms ({', '.join(shared[:4])})"))
    return ev


# --------------------------------------------------------------------------- the mapper

# Bloom level caps for the problem-solving outcomes (see GENERAL_RULES in guidance.py)
CAPS = {"analysis": {1: 1, 2: 1}, "design": {1: 0, 2: 1}, "investigation": {1: 0, 2: 1}}


def cap_for(outcome: Outcome, bloom_level: int) -> int:
    cap = 3
    for theme in outcome.themes:
        cap = min(cap, CAPS.get(theme, {}).get(bloom_level, 3))
    return cap


UNIT_STRONG_INVESTIGATION = ("experiment", "investigate", "measurement", "benchmark", "simulation", "simulate",
                             "empirical", "performance metric", "evaluation metric", "hyper parameter", "hyperparameter",
                             "cross validation", "cross-validation", "confusion matrix", "testing")


def unit_evidence(theme: str, co: CourseOutcome, unit_text: str, units: list[int]) -> list[Evidence]:
    """Supporting evidence from the syllabus units the CO covers (the Unit-to-CO table).

    Units describe what is taught, not what the student does, so unit evidence never goes
    above Low on its own and needs a CO at the right Bloom level to count.
    """
    if not unit_text:
        return []
    text = mask_false_friends(unit_text.lower())
    lvl = co.bloom_level
    where = f"unit{'s' if len(units) > 1 else ''} {', '.join(map(str, units))}"
    if theme == "tools" and lvl >= 3 and (tools := _has(text, KEYWORDS["tools_named"])):
        tools = [t for t in tools if t not in ("tool", "framework", "library", "platform", "instrument")] or tools
        return [Evidence(2, f"its {where} teach {', '.join(tools[:3])}, which students use at Bloom L{lvl}")]
    if theme == "investigation" and lvl >= 4 and (hits := _has(text, list(UNIT_STRONG_INVESTIGATION))):
        return [Evidence(2, f"its {where} cover {', '.join(hits[:2])}, used to investigate at Bloom L{lvl}")]
    if theme in ("society", "environment", "ethics") and len(hits := _has(text, KEYWORDS[theme])) >= 2:
        if theme == "society":
            hits = [w for w in hits if w not in ("impact", "human", "public")]
        if len(hits) >= 2:
            return [Evidence(2, f"its {where} teach {', '.join(hits[:3])}")]
    return []


def pso_unit_evidence(pso: Outcome, co: CourseOutcome, unit_text: str, units: list[int]) -> list[Evidence]:
    if not unit_text:
        return []
    text = mask_false_friends(unit_text.lower())
    co_text = mask_false_friends(strip_preamble(co.statement).lower())
    out = []
    for name in pso_profiles(pso):
        hits = _has(text, PSO_PROFILES[name][1])
        if len(hits) >= 3:
            # units support a PSO link the CO itself points to; on their own they only count as slight
            own = _has(co_text, PSO_PROFILES[name][1])
            level = 2 if own and co.bloom_level >= 3 else 1
            where = f"unit{'s' if len(units) > 1 else ''} {', '.join(map(str, units))}"
            out.append(Evidence(level, f"its {where} build the PSO's {name} competency ({', '.join(hits[:3])})"))
    return out


def map_cell(outcome: Outcome, co: CourseOutcome, course: Course, lab_experiments: list[str] | None = None,
             unit_text: str = ""):
    """Return (level, justification, evidence lines, score) for one CO and one outcome.

    ``unit_text`` is the syllabus content of the units this CO covers (see ``copo.units``).
    """
    evidence: list[Evidence] = []
    if "pso" in outcome.themes:
        evidence = pso_evidence(outcome, co) + pso_unit_evidence(outcome, co, unit_text, co.units)
    else:
        lab = matching_experiments(co, lab_experiments or [])
        for theme in outcome.themes:
            evidence += theme_evidence(theme, co, course, lab)
            evidence += unit_evidence(theme, co, unit_text, co.units)
    if not evidence:
        return 0, "", [], 0.0
    best = max(evidence, key=lambda e: e.level)
    level = min(best.level, cap_for(outcome, co.bloom_level))
    lines = [f"[{e.level}] {e.reason}" for e in sorted(evidence, key=lambda e: -e.level)]
    justification = best.reason[0].upper() + best.reason[1:]
    if level < best.level:
        justification += f" (capped at {level}: a Bloom L{co.bloom_level} CO cannot support more)"
    supporting = sum(1 for e in evidence if e.level >= 2) - 1
    score = level + 0.1 * max(0, min(supporting, 3))
    return level, justification + ".", lines, round(score, 2)


def collapse(m: CoPoMatrix) -> None:
    """Apply the matrix's scale to every cell (on High/Low, slight links are dropped)."""
    for row in m.cells.values():
        for cell in row.values():
            new = m.scale.collapse(cell.level)
            if new != cell.level:
                if new == 0:
                    cell.evidence.append(f"dropped: strength {cell.level} is below Low on the High/Low scale")
                    cell.justification = ""
                cell.level = new
    # Every CO must contribute to at least one PO: keep its strongest link as Low rather than leave the row empty.
    if m.scale.kind == "HL":
        for co in m.cos:
            row = m.cells.get(co.id, {})
            pos = [o.id for o in m.framework.pos if o.id in row]
            if pos and not any(row[p].level for p in pos):
                best = max(pos, key=lambda p: (row[p].score, -pos.index(p)))
                if row[best].score > 0:
                    row[best].level = m.scale.low_value
                    row[best].evidence.append("kept as Low: it is this CO's strongest link, and every CO must map to a PO")
                    row[best].justification = (row[best].evidence[0].split("] ", 1)[-1] if row[best].evidence else "")


def rule_map(
    course: Course,
    framework: Framework,
    cos: list[CourseOutcome],
    scale: Scale = THREE_LEVEL,
    lab_experiments: list[str] | None = None,
    unit_texts: dict[int, str] | None = None,
) -> CoPoMatrix:
    m = CoPoMatrix(course, framework, cos, scale=scale, lab_experiments=list(lab_experiments or []),
                   unit_texts=dict(unit_texts or {}))
    for co in cos:
        ut = m.unit_text(co)
        for o in framework.outcomes:
            level, why, lines, score = map_cell(o, co, course, m.lab_experiments, ut)
            m.set(co.id, o.id, level, why, "rules", lines, score)
    collapse(m)
    return m
