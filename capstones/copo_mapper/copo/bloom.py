"""Revised Bloom's taxonomy (Anderson and Krathwohl, 2001) for Course Outcomes.

``classify`` finds the action verbs of a CO and returns its cognitive level.
``check_co`` lists quality problems that NBA evaluators commonly raise
(non-measurable verbs, several unrelated verbs, missing condition or content).

Some verbs appear at more than one level in published lists (for example
"compare" is Understand in Anderson and Krathwohl, but Analyze in many
university CO guides). Each verb here is placed at the level it most often has
in engineering COs; you can always override the level in the app.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LEVEL_NAMES = {1: "Remember", 2: "Understand", 3: "Apply", 4: "Analyze", 5: "Evaluate", 6: "Create"}

VERBS: dict[int, list[str]] = {
    1: """define list state name recall recognize recognise label memorize reproduce match quote enumerate
    mention record repeat identify locate tabulate""".split(),
    2: """explain describe discuss summarize summarise interpret illustrate paraphrase outline infer
    exemplify express review restate extend translate classify understand comprehend represent
    associate characterize""".split(),
    3: """apply solve use compute calculate implement execute demonstrate construct show prepare operate
    perform practice practise sketch simulate program code determine estimate employ utilize utilise
    manipulate modify conduct measure write draw configure deploy model convert derive trace
    choose_apply""".split(),
    4: """analyze analyse compare contrast differentiate distinguish examine investigate categorize
    categorise organize organise deconstruct attribute inspect test debug diagnose discriminate correlate
    experiment dissect detect troubleshoot""".split(),
    5: """evaluate assess justify critique judge appraise defend argue recommend validate verify prioritize
    prioritise rank select choose decide conclude benchmark interpret_results optimize optimise""".split(),
    6: """design develop create formulate compose plan propose devise invent generate build produce
    synthesize synthesise integrate assemble author prototype architect engineer innovate""".split(),
}
VERB_LEVEL = {v: lvl for lvl, verbs in VERBS.items() for v in verbs if "_" not in v}

# Verbs that cannot be measured by an assessment. NBA reviewers ask for these to be rewritten.
NON_MEASURABLE = {
    "understand": "explain / describe / interpret",
    "know": "define / list / state",
    "learn": "apply / explain (say what the student will do)",
    "appreciate": "explain the importance of / justify",
    "study": "describe / analyze",
    "familiarize": "describe / identify",
    "familiarise": "describe / identify",
    "aware": "describe / explain",
    "comprehend": "explain / interpret",
    "grasp": "explain",
    "realize": "explain",
    "gain": "apply / explain",
}

# Words that show the previous word is a noun ("test automation", "design patterns"), not a verb
NOUN_FOLLOWERS = {"automation", "case", "cases", "suite", "data", "bench", "results", "pattern", "patterns",
                  "document", "documents", "principles", "issues", "plan", "plans", "model", "models"}

_PREAMBLE = re.compile(
    r"^\s*(co\s*\d+\s*[:.)-]?\s*)?((the\s+)?(students?|learners?)\s+(will|shall|should)\s+(be\s+able\s+to|)\s*"
    r"|(be\s+)?able\s+to\s+|on\s+(successful\s+)?completion\s+of\s+(the|this)\s+course,?\s*(the\s+)?"
    r"(students?|learners?)?\s*(will|shall|should)?\s*(be\s+able\s+to)?\s*)",
    re.I,
)


def strip_preamble(text: str) -> str:
    """Remove 'CO1:', 'Students will be able to', etc., and capitalise the verb."""
    t = _PREAMBLE.sub("", text.strip()).strip(" :-")
    t = re.sub(r"^\s*(co\s*\d+\s*[:.)-]\s*)", "", t, flags=re.I)
    return t[:1].upper() + t[1:] if t else t


def _base(word: str) -> str:
    w = word.lower()
    if w in VERB_LEVEL or w in NON_MEASURABLE:
        return w
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ing", "e"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("d", "")):
        if w.endswith(suffix):
            cand = w[: -len(suffix)] + repl
            if cand in VERB_LEVEL or cand in NON_MEASURABLE:
                return cand
    return w


@dataclass
class BloomResult:
    level: int
    verb: str
    verbs: list[str] = field(default_factory=list)
    non_measurable: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return LEVEL_NAMES.get(self.level, "Unknown")

    @property
    def tag(self) -> str:
        return f"L{self.level} {self.name}" if self.level else "L? Unknown"


def action_verbs(co: str) -> list[str]:
    """Verbs in action position: the first word, and words starting a coordinated clause."""
    text = strip_preamble(co)
    words = re.findall(r"[A-Za-z]+|[,;/]|\band\b|\bor\b", text)
    found: list[str] = []
    expect_verb, in_purpose = True, False
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in (",", ";"):
            expect_verb, in_purpose = True, False
            continue
        if lw in ("/", "and", "or"):
            expect_verb = True
            continue
        if lw in ("to", "for", "by", "using", "with"):
            in_purpose = True  # "... to verify", "... by applying": purpose, not the CO's own action
        if expect_verb and lw.endswith("ly") and len(lw) > 4 and _base(lw) not in VERB_LEVEL:
            continue  # "Skilfully demonstrate", "Effectively use": the verb follows the adverb
        if found and lw.endswith("ing"):
            expect_verb = False  # ", demonstrating ...", ", creating ...": a participle describes, it is not the CO's action
            continue
        base = _base(lw)
        nxt = words[i + 1].lower() if i + 1 < len(words) else ""
        noun_use = nxt in NOUN_FOLLOWERS
        if expect_verb and not in_purpose and not noun_use and (base in VERB_LEVEL or base in NON_MEASURABLE):
            found.append(base)
        expect_verb = False
    return found


def classify(co: str) -> BloomResult:
    verbs = action_verbs(co)
    measurable = [v for v in verbs if v in VERB_LEVEL]
    non_meas = [v for v in verbs if v in NON_MEASURABLE]
    if not measurable:
        # Fall back to any Bloom verb anywhere in the sentence (lower confidence).
        for w in re.findall(r"[A-Za-z]+", strip_preamble(co)):
            b = _base(w)
            if b in VERB_LEVEL:
                measurable = [b]
                break
    if not measurable:
        return BloomResult(2 if non_meas else 0, non_meas[0] if non_meas else "", verbs, non_meas)
    top = max(measurable, key=lambda v: VERB_LEVEL[v])
    return BloomResult(VERB_LEVEL[top], top, verbs, sorted(set(non_meas)))


def check_co(co: str) -> list[str]:
    """Quality issues for one CO statement ([] when it looks fine)."""
    issues = []
    text = strip_preamble(co)
    result = classify(co)
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return ["CO is empty"]
    for v in result.non_measurable:
        issues.append(f"'{v}' is not measurable; use {NON_MEASURABLE.get(v, 'an action verb')}")
    if result.level == 0:
        issues.append("no Bloom's action verb found at the start; begin with a measurable verb")
    distinct_levels = {VERB_LEVEL[v] for v in result.verbs if v in VERB_LEVEL}
    if len(distinct_levels) > 2:
        issues.append("more than two action verbs at different levels; split into separate COs or keep the main one")
    if len(words) < 5:
        issues.append("too short to be assessable; name the content and context")
    if len(words) > 40:
        issues.append("too long; keep a CO to one assessable sentence")
    return issues


def suggest_verbs(level: int, n: int = 6) -> list[str]:
    return [v for v in VERBS.get(level, []) if "_" not in v][:n]
