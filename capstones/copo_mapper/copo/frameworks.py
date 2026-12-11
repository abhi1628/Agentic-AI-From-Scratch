"""Programme Outcome frameworks used by NBA (National Board of Accreditation, India).

Two frameworks are included:

- ``NBA_2024`` (default): the 11 POs in NBA's revised UG Engineering SAR format
  (Annexure II, August 2024 format onwards), aligned with the IEA Graduate
  Attributes and Professional Competencies (GAPC) version 4, 2021. Each PO lists
  the Washington Accord knowledge profile (WK) it draws on.
- ``NBA_2015``: the 12 POs used in SAR formats up to 2023. Many institutions still
  map existing courses against these, so both are supported.

Statements are transcribed from the NBA SAR formats. Before submitting a file,
compare them with the SAR format your institution is being assessed under.

Each PO also carries ``themes``. The rule-based mapper reasons about themes
(knowledge, analysis, design, ...), so the same rules work for both frameworks.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Outcome:
    id: str
    title: str
    statement: str
    themes: tuple[str, ...] = ()
    wk: str = ""

    @property
    def label(self) -> str:
        return f"{self.id}: {self.title}"


@dataclass
class Framework:
    key: str
    name: str
    source: str
    pos: list[Outcome]
    psos: list[Outcome] = field(default_factory=list)

    @property
    def outcomes(self) -> list[Outcome]:
        return self.pos + self.psos

    @property
    def ids(self) -> list[str]:
        return [o.id for o in self.outcomes]

    def get(self, oid: str) -> Outcome:
        for o in self.outcomes:
            if o.id == oid:
                return o
        raise KeyError(oid)

    def with_psos(self, psos: list[Outcome] | list[str]) -> Framework:
        items = [
            p if isinstance(p, Outcome) else Outcome(f"PSO{i}", f"Programme Specific Outcome {i}", p.strip(), ("pso",))
            for i, p in enumerate(psos, 1)
            if (p.statement if isinstance(p, Outcome) else str(p)).strip()
        ]
        return Framework(self.key, self.name, self.source, self.pos, items)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# NBA, SAR format 2024 onwards (11 POs, GAPC 2021)
# --------------------------------------------------------------------------- #

NBA_2024 = Framework(
    key="nba2024",
    name="NBA UG Engineering, 11 POs (SAR 2024 onwards, GAPC 2021)",
    source="NBA SAR UG Engineering Tier I format, 1 August 2024, Annexure II",
    pos=[
        Outcome(
            "PO1",
            "Engineering Knowledge",
            "Apply knowledge of mathematics, natural science, computing, engineering fundamentals and an "
            "engineering specialization as specified in WK1 to WK4 respectively to develop to the solution "
            "of complex engineering problems.",
            ("knowledge",),
            "WK1-WK4",
        ),
        Outcome(
            "PO2",
            "Problem Analysis",
            "Identify, formulate, review research literature and analyze complex engineering problems "
            "reaching substantiated conclusions with consideration for sustainable development.",
            ("analysis",),
            "WK1-WK4",
        ),
        Outcome(
            "PO3",
            "Design/Development of Solutions",
            "Design creative solutions for complex engineering problems and design/develop "
            "systems/components/processes to meet identified needs with consideration for the public health "
            "and safety, whole-life cost, net zero carbon, culture, society and environment as required.",
            ("design",),
            "WK5",
        ),
        Outcome(
            "PO4",
            "Conduct Investigations of Complex Problems",
            "Conduct investigations of complex engineering problems using research-based knowledge including "
            "design of experiments, modelling, analysis & interpretation of data to provide valid conclusions.",
            ("investigation",),
            "WK8",
        ),
        Outcome(
            "PO5",
            "Engineering Tool Usage",
            "Create, select and apply appropriate techniques, resources and modern engineering & IT tools, "
            "including prediction and modelling recognizing their limitations to solve complex engineering "
            "problems.",
            ("tools",),
            "WK2 and WK6",
        ),
        Outcome(
            "PO6",
            "The Engineer and The World",
            "Analyze and evaluate societal and environmental aspects while solving complex engineering "
            "problems for its impact on sustainability with reference to economy, health, safety, legal "
            "framework, culture and environment.",
            ("society", "environment"),
            "WK1, WK5 and WK7",
        ),
        Outcome(
            "PO7",
            "Ethics",
            "Apply ethical principles and commit to professional ethics, human values, diversity and "
            "inclusion; adhere to national & international laws.",
            ("ethics",),
            "WK9",
        ),
        Outcome(
            "PO8",
            "Individual and Collaborative Team work",
            "Function effectively as an individual, and as a member or leader in diverse/multi-disciplinary teams.",
            ("teamwork",),
        ),
        Outcome(
            "PO9",
            "Communication",
            "Communicate effectively and inclusively within the engineering community and society at large, "
            "such as being able to comprehend and write effective reports and design documentation, make "
            "effective presentations considering cultural, language, and learning differences.",
            ("communication",),
        ),
        Outcome(
            "PO10",
            "Project Management and Finance",
            "Apply knowledge and understanding of engineering management principles and economic "
            "decision-making and apply these to one's own work, as a member and leader in a team, and to "
            "manage projects and in multidisciplinary environments.",
            ("project_mgmt",),
        ),
        Outcome(
            "PO11",
            "Life-Long Learning",
            "Recognize the need for, and have the preparation and ability for i) independent and life-long "
            "learning ii) adaptability to new and emerging technologies and iii) critical thinking in the "
            "broadest context of technological change.",
            ("lifelong",),
            "WK8",
        ),
    ],
)

# --------------------------------------------------------------------------- #
# NBA, SAR formats up to 2023 (12 POs)
# --------------------------------------------------------------------------- #

NBA_2015 = Framework(
    key="nba2015",
    name="NBA UG Engineering, 12 POs (SAR formats up to 2023)",
    source="NBA SAR UG Engineering Tier I/II formats (2015 to 2023), Program Outcomes",
    pos=[
        Outcome(
            "PO1",
            "Engineering knowledge",
            "Apply the knowledge of mathematics, science, engineering fundamentals, and an engineering "
            "specialization to the solution of complex engineering problems.",
            ("knowledge",),
        ),
        Outcome(
            "PO2",
            "Problem analysis",
            "Identify, formulate, review research literature, and analyze complex engineering problems "
            "reaching substantiated conclusions using first principles of mathematics, natural sciences, "
            "and engineering sciences.",
            ("analysis",),
        ),
        Outcome(
            "PO3",
            "Design/development of solutions",
            "Design solutions for complex engineering problems and design system components or processes "
            "that meet the specified needs with appropriate consideration for the public health and safety, "
            "and the cultural, societal, and environmental considerations.",
            ("design",),
        ),
        Outcome(
            "PO4",
            "Conduct investigations of complex problems",
            "Use research-based knowledge and research methods including design of experiments, analysis "
            "and interpretation of data, and synthesis of the information to provide valid conclusions.",
            ("investigation",),
        ),
        Outcome(
            "PO5",
            "Modern tool usage",
            "Create, select, and apply appropriate techniques, resources, and modern engineering and IT tools "
            "including prediction and modeling to complex engineering activities with an understanding of "
            "the limitations.",
            ("tools",),
        ),
        Outcome(
            "PO6",
            "The engineer and society",
            "Apply reasoning informed by the contextual knowledge to assess societal, health, safety, legal "
            "and cultural issues and the consequent responsibilities relevant to the professional "
            "engineering practice.",
            ("society",),
        ),
        Outcome(
            "PO7",
            "Environment and sustainability",
            "Understand the impact of the professional engineering solutions in societal and environmental "
            "contexts, and demonstrate the knowledge of, and need for sustainable development.",
            ("environment",),
        ),
        Outcome(
            "PO8",
            "Ethics",
            "Apply ethical principles and commit to professional ethics and responsibilities and norms of "
            "the engineering practice.",
            ("ethics",),
        ),
        Outcome(
            "PO9",
            "Individual and team work",
            "Function effectively as an individual, and as a member or leader in diverse teams, and in "
            "multidisciplinary settings.",
            ("teamwork",),
        ),
        Outcome(
            "PO10",
            "Communication",
            "Communicate effectively on complex engineering activities with the engineering community and "
            "with society at large, such as, being able to comprehend and write effective reports and design "
            "documentation, make effective presentations, and give and receive clear instructions.",
            ("communication",),
        ),
        Outcome(
            "PO11",
            "Project management and finance",
            "Demonstrate knowledge and understanding of the engineering and management principles and apply "
            "these to one's own work, as a member and leader in a team, to manage projects and in "
            "multidisciplinary environments.",
            ("project_mgmt",),
        ),
        Outcome(
            "PO12",
            "Life-long learning",
            "Recognize the need for, and have the preparation and ability to engage in independent and "
            "life-long learning in the broadest context of technological change.",
            ("lifelong",),
        ),
    ],
)

FRAMEWORKS = {f.key: f for f in (NBA_2024, NBA_2015)}

# Washington Accord knowledge profile (GAPC 2021), short form, for reference in reports.
WK_PROFILE = {
    "WK1": "Natural sciences and awareness of relevant social sciences",
    "WK2": "Mathematics, numerical analysis, data analysis, statistics, computer and information science",
    "WK3": "Engineering fundamentals required in the discipline",
    "WK4": "Engineering specialist knowledge at the forefront of the discipline",
    "WK5": "Engineering design and operations, including resource use and environmental impact",
    "WK6": "Engineering practice (technology) in the practice areas of the discipline",
    "WK7": "Role of engineering in society: sustainability, economics, health, safety, legal and cultural issues",
    "WK8": "Engagement with current research literature and critical thinking",
    "WK9": "Ethics, inclusive behaviour and conduct; professional responsibility",
}

# Mapping strength scale printed in NBA SAR Table 1.4.2 notes.
LEVELS = {0: "-", 1: "1 (Slight / Low)", 2: "2 (Moderate / Medium)", 3: "3 (Substantial / High)"}


def get_framework(key: str = "nba2024", psos: list[str] | None = None) -> Framework:
    fw = FRAMEWORKS[key]
    return fw.with_psos(psos) if psos else fw


def parse_psos(text: str) -> list[str]:
    """PSO statements pasted one per line. A leading label such as "PSO1:", "PSO 2 -", "1." or "a)" is
    removed; a heading inside the statement ("Proficiency in Computer Systems: ...") is kept, because the
    mapper reads the PSO's theme from it."""
    out = []
    for line in (text or "").splitlines():
        t = re.sub(r"^\s*(?:PSO\s*[-.]?\s*\d+|\(?\d{1,2}[.)]|\(?[a-d][.)])\s*[:.)\-\u2013]?\s*", "", line.strip(), flags=re.I)
        if len(t.split()) >= 3:
            out.append(t.strip())
    return out


def load_psos(path: str | Path) -> list[str]:
    """PSOs from a JSON list of strings or a text file with one PSO per line."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        data = json.loads(text)
        return [d["statement"] if isinstance(d, dict) else str(d) for d in data]
    return [line.split(":", 1)[-1].strip() for line in text.splitlines() if line.strip()]
