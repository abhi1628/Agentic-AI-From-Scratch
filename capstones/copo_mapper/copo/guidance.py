"""The mapping rubric: what justifies a 1, 2 or 3 for each kind of outcome.

This text is the knowledge base the LLM mapper retrieves from (RAG), and the same
reasoning is encoded as rules in ``rules.py``. It was written for this project
from the PO statements and common NBA practice; it is guidance, not an NBA
document. Departments can edit it to match their own mapping policy.
"""

from __future__ import annotations

from agentcore.retrieval import VectorStore

from .frameworks import Framework

GENERAL_RULES = [
    "Map a CO to a PO only when achieving the CO clearly builds the competency the PO describes. "
    "A topic being loosely related is not enough. Leave the cell blank ('-') when in doubt.",
    "Strength 3 (substantial) means the CO directly develops the PO and assessment of the CO also "
    "assesses the PO. Strength 2 (moderate) means the PO is a significant part of the CO but not its "
    "focus. Strength 1 (slight) means the PO is touched but not assessed in any depth.",
    "The cognitive level of the CO limits the strength: a Remember or Understand CO cannot develop "
    "problem analysis, design or investigation substantially. Use at most 1 for PO2, PO3 and PO4 for "
    "Bloom levels 1 and 2.",
    "Professional outcomes (society, environment, ethics, teamwork, communication, project management, "
    "life-long learning) need explicit evidence in the CO statement or in how the course is delivered "
    "(lab, project, seminar). Do not map them from a theory CO that never mentions them.",
    "A typical CO maps to two to five outcomes. Mapping one CO to most of the POs is over-mapping and "
    "is a common observation in NBA visits.",
    "Every justification must name what in the CO supports the strength: the action verb, the content, "
    "or the activity. Generic phrases such as 'related to PO' are not justifications.",
]

THEME_RUBRIC = {
    "knowledge": "Engineering knowledge (PO1). 3 when the CO applies mathematics, science, computing or "
    "engineering fundamentals to solve problems (Apply and above). 2 when the CO explains or describes "
    "core concepts (Understand) or when knowledge supports a higher-order CO focused on analysis or design. "
    "1 when the CO only recalls facts (Remember).",
    "analysis": "Problem analysis (PO2). 3 when the CO asks students to analyze, compare, examine, "
    "formulate or identify problems and reach conclusions (Analyze). 2 when the CO applies methods to solve "
    "defined problems or evaluates options. 1 when analysis is only implied. At most 1 for Remember or "
    "Understand COs.",
    "design": "Design and development of solutions (PO3). 3 when the CO asks students to design, develop, "
    "create or build a system, component, process or algorithm for stated needs (Create). 2 when the CO "
    "implements or constructs a known solution. 1 when design choices are only touched. Consider public "
    "health, safety, cost and environment only when the CO mentions them.",
    "investigation": "Investigation of complex problems (PO4). 3 when the CO involves experiments, "
    "measurement, testing, simulation studies or analysis and interpretation of data to reach valid "
    "conclusions. 2 when the CO compares or evaluates performance empirically or applies testing. 1 in a lab "
    "course where experiments are routine.",
    "tools": "Modern tool usage (PO5). 3 when the CO names software, languages, simulators, instruments or "
    "platforms that students select and use. 2 when the CO implements, programs or simulates, which needs "
    "tools, without naming them. 1 when tools are incidental.",
    "society": "Engineer and society (PO6 in 2024, PO6 in 2015). Map only when the CO mentions societal, "
    "health, safety, legal, cultural or public-impact aspects. 3 when students analyze or evaluate those "
    "impacts, 2 when they apply them as constraints, 1 when they are mentioned.",
    "environment": "Environment and sustainability (PO6 in 2024, PO7 in 2015). Map only when the CO "
    "mentions environment, sustainability, energy, carbon, waste or green design.",
    "ethics": "Ethics (PO7 in 2024, PO8 in 2015). Map only when the CO mentions ethics, professional "
    "responsibility, intellectual property, privacy, plagiarism, standards of conduct or laws.",
    "teamwork": "Individual and team work (PO8 in 2024, PO9 in 2015). Map when the CO or the course "
    "involves team, group or collaborative work. 3 for team projects, 1 for lab batches.",
    "communication": "Communication (PO9 in 2024, PO10 in 2015). Map when the CO requires reports, "
    "documentation, presentations, specifications or seminars. 3 when students present or write as an "
    "assessed outcome, 2 when they document their work.",
    "project_mgmt": "Project management and finance (PO10 in 2024, PO11 in 2015). Map when the CO involves "
    "cost, effort or schedule estimation, budgeting, planning, risk or resource management, or economic "
    "decisions. 'Project' alone is at most 1.",
    "lifelong": "Life-long learning (PO11 in 2024, PO12 in 2015). Map when the CO involves emerging or "
    "recent technologies, research literature, self-study or open-ended work that needs learning beyond "
    "the syllabus. Usually 1, sometimes 2; rarely 3 outside seminars and projects.",
    "pso": "Programme Specific Outcomes. Map by how directly the CO's content and level build the "
    "specific competency in the PSO statement. 3 when the CO's content is central to the PSO and at Apply "
    "level or above, 2 when it is a significant part, 1 when it is supporting knowledge.",
}


def build_knowledge_base(framework: Framework) -> VectorStore:
    """Index PO statements, the rubric and the general rules for retrieval."""
    store = VectorStore()
    texts, metas = [], []
    for o in framework.outcomes:
        texts.append(f"{o.id} {o.title}: {o.statement}")
        metas.append({"kind": "outcome", "id": o.id})
        for theme in o.themes:
            texts.append(f"Rubric for {o.id} ({o.title}). {THEME_RUBRIC[theme]}")
            metas.append({"kind": "rubric", "id": o.id})
    for i, rule in enumerate(GENERAL_RULES):
        texts.append(rule)
        metas.append({"kind": "rule", "id": f"R{i + 1}"})
    store.add(texts, metas)
    return store
