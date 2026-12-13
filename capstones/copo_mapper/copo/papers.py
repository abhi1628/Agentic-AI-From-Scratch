"""Question papers from the syllabus: Mid Term 1, Mid Term 2 / PUT, assignments and MCQs.

Every question carries its unit, CO, Bloom's level (as a number), marks, and whether it is a
numerical or a theory question. The offline writer below needs no model:

* It picks a different topic of the unit for each question (in a shuffled but repeatable order, so
  "New set" gives fresh questions and the same seed gives the same paper).
* A topic that is usually examined with numbers (sorting, hashing, shortest paths, CPU scheduling,
  K-maps, matrices, subnetting, COCOMO, regression...) gets a numerical question with real data
  to work on. A topic that is numerical but has no generator here gets a numerical question with
  a note to add the values. Every other topic gets a theory question whose verb matches the level.

With an AI key (`copo.ai`), the same blueprint (unit, topic, CO, level, marks, numerical or not)
is sent to the model to word the questions and write MCQs; anything the model gets wrong falls back
to the offline question, so a paper is always complete.

Defaults (all can be changed by the caller):

* Mid Term 1: Q1-Q3 from Unit 1 at L2, L3, L3 and Q4-Q6 from Unit 2 at L2, L3, L4; 5 marks each,
  attempt any four (20 marks).
* Mid Term 2 / PUT: Q1-Q8, each with parts a and b, 7 marks each; Q1-Q5 cover Units 1-5 and Q6-Q8
  mix units; part a at L2-L3, part b at L3-L5; attempt any five (70 marks), the RGPV pattern.
* Assignments: three per unit at L2, L3 and L4 (L5 for the last unit), 5 marks each.
* MCQs: two per unit, 1 mark each, L1-L3 (written by the AI model only).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from agentcore.retrieval import tokenize

from .bloom import LEVEL_NAMES
from .lecture_plan import merge_fragments
from .model import CourseOutcome
from .syllabus import Syllabus, Unit
from .unitcos import _GENERIC_TOPIC, _JUNK, _clean_topic


@dataclass
class Question:
    paper: str
    number: str  # "Q1", "Q3b", "A2.1", "MCQ4"
    text: str
    unit: int
    co: str
    bloom: int
    marks: int
    kind: str = "Theory"  # Theory | Numerical
    topic: str = ""
    options: list[str] = field(default_factory=list)  # MCQs only
    answer: str = ""  # MCQs only: "A".."D"
    source: str = "rules"  # rules | ai

    @property
    def tag(self) -> str:
        return f"[{self.co}, BL{self.bloom}, {self.marks} mark{'s' if self.marks != 1 else ''}]"


@dataclass
class Paper:
    key: str
    title: str
    instructions: str
    questions: list[Question]
    max_marks: int = 0

    def bloom_spread(self) -> dict[int, int]:
        return dict(sorted(Counter(q.bloom for q in self.questions).items()))

    def marks_by_co(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for q in self.questions:
            out[q.co] = out.get(q.co, 0) + q.marks
        return dict(sorted(out.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0)))


# --------------------------------------------------------------------------- numerical questions with data
# (pattern on the topic, generator(rng, topic) -> question text). Data is small enough for an exam.


def _nums(rng: random.Random, n: int, lo: int = 3, hi: int = 99) -> list[int]:
    return rng.sample(range(lo, hi), n)


def _edges(rng: random.Random, directed: bool = False) -> str:
    pairs = [("A", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "D"), ("C", "E"), ("D", "E"), ("D", "F"),
             ("E", "F")]
    arrow = "->" if directed else "-"
    return ", ".join(f"{a}{arrow}{b} ({rng.randint(1, 15)})" for a, b in pairs)


def _sort_q(rng, topic):
    algo = next((a for a in ("bubble", "insertion", "selection", "merge", "quick", "heap", "radix", "shell", "counting")
                 if a in topic.lower()), rng.choice(["insertion", "merge", "quick"]))
    data = ", ".join(map(str, _nums(rng, 8)))
    return f"Sort the list {data} in ascending order using {algo} sort. Show the list after each pass and count the comparisons."


def _search_q(rng, topic):
    xs = sorted(_nums(rng, 10))
    key = rng.choice(xs)
    return f"Search for {key} in the sorted list {', '.join(map(str, xs))} using binary search. Show low, high and mid at every step."


def _hash_q(rng, topic):
    keys = ", ".join(map(str, _nums(rng, 7, 10, 99)))
    method = "quadratic probing" if "quadratic" in topic.lower() else rng.choice(["linear probing", "chaining"])
    return f"Insert the keys {keys} into a hash table of size 10 using h(k) = k mod 10 and {method} for collisions. Draw the final table."


def _tree_q(rng, topic):
    kind = next((k for k in ("AVL tree", "B-tree", "heap", "red-black tree") if k.split()[0].lower() in topic.lower()),
                "binary search tree")
    keys = ", ".join(map(str, _nums(rng, 9)))
    extra = " of order 3" if kind == "B-tree" else ""
    show = "rotations" if kind == "AVL tree" else "the tree after each insertion"
    return f"Insert the keys {keys} one by one into an empty {kind}{extra}. Show {show}."


def _traversal_q(rng, topic):
    keys = ", ".join(map(str, _nums(rng, 8)))
    return (f"Build a binary search tree by inserting {keys}, then write its inorder, preorder and postorder "
            "traversals.")


def _shortest_q(rng, topic):
    algo = "Bellman-Ford" if "bellman" in topic.lower() else "Floyd-Warshall" if "floyd" in topic.lower() else "Dijkstra's"
    return (f"Apply {algo} algorithm to the weighted graph with edges {_edges(rng, True)} to find the shortest "
            "paths from A to every other vertex. Show each step.")


def _mst_q(rng, topic):
    algo = "Prim's" if "prim" in topic.lower() else "Kruskal's"
    return f"Find the minimum spanning tree of the graph with edges {_edges(rng)} using {algo} algorithm. Show each step and the total cost."


def _bfs_q(rng, topic):
    dfs = "depth" in topic.lower() or "dfs" in topic.lower()
    order = "depth-first" if dfs else "breadth-first"
    edges = ", ".join(e.split(" (")[0] for e in _edges(rng).split(", "))
    return (f"Perform {order} search from A on the graph with edges {edges}. Write the visiting order and show the "
            f"{'stack' if dfs else 'queue'} at each step.")


def _postfix_q(rng, topic):
    expr = rng.choice(["A + B * (C - D) / E", "(A + B) * C - D / (E + F)", "A * (B + C) - D ^ E / F", "A + (B * C - (D / E ^ F) * G) * H"])
    target = "prefix" if "prefix" in topic.lower() else "postfix"
    return f"Convert the infix expression {expr} to {target} using a stack. Show the stack and output after each symbol."


def _complexity_q(rng, topic):
    rec = rng.choice(["T(n) = 2T(n/2) + n", "T(n) = 3T(n/4) + n log n", "T(n) = T(n-1) + n", "T(n) = 4T(n/2) + n^2"])
    return f"Find the time complexity of the recurrence {rec} using the master method or the recursion tree, and express it in Big-O notation."


def _cpu_q(rng, topic):
    algo = next((a for a in ("round robin", "SJF", "priority", "FCFS", "SRTF") if a.lower() in topic.lower()), rng.choice(["SJF", "round robin (quantum 2)"]))
    rows = "; ".join(f"P{i} (arrival {i - 1}, burst {rng.randint(2, 9)})" for i in range(1, 6))
    return f"For the processes {rows}, draw the Gantt chart using {algo} scheduling and find the average waiting and turnaround times."


def _page_q(rng, topic):
    ref = " ".join(str(rng.randint(0, 7)) for _ in range(14))
    algo = next((a for a in ("LRU", "FIFO", "optimal") if a.lower() in topic.lower()), "FIFO, LRU and optimal")
    return f"For the reference string {ref} with 3 frames, count the page faults using {algo} page replacement."


def _banker_q(rng, topic):
    return ("Five processes P0-P4 share resources A, B, C (10, 5, 7 instances). Allocation: P0 (0,1,0), P1 (2,0,0), "
            "P2 (3,0,2), P3 (2,1,1), P4 (0,0,2); Max: P0 (7,5,3), P1 (3,2,2), P2 (9,0,2), P3 (2,2,2), P4 (4,3,3). Use the "
            "Banker's algorithm to check whether the system is in a safe state and give the safe sequence.")


def _kmap_q(rng, topic):
    ms = sorted(rng.sample(range(16), 7))
    return f"Simplify F(A, B, C, D) = Σm({', '.join(map(str, ms))}) using a K-map and draw the logic circuit."


def _number_q(rng, topic):
    n = rng.randint(100, 999)
    return f"Convert ({n})10 to binary, octal and hexadecimal, and find the 2's complement of the 8-bit binary form of {n % 128}."


def _sparse_q(rng, topic):
    cells = sorted(rng.sample(range(25), 6))
    rows = [[0] * 5 for _ in range(5)]
    for c in cells:
        rows[c // 5][c % 5] = rng.randint(1, 9)
    m = "; ".join(" ".join(map(str, r)) for r in rows)
    return f"Represent the 5 x 5 sparse matrix with rows [{m}] in triplet (row, column, value) form, and find its transpose in the same form."


def _matrix_q(rng, topic):
    a, b, c = rng.randint(1, 5), rng.randint(1, 4), rng.randint(1, 5)
    return f"Find the eigenvalues and eigenvectors of the matrix [[{a}, {b}], [{b}, {c}]]."


def _prob_q(rng, topic):
    p = rng.choice([0.3, 0.4, 0.45])
    return (f"A machine produces 60% of the items and has a defect rate of 2%; a second machine produces the rest with "
            f"a defect rate of {int(p * 10)}%. An item picked at random is defective. Using Bayes' theorem, find the "
            "probability that it came from the second machine.")


def _stats_q(rng, topic):
    xs = _nums(rng, 7, 10, 60)
    return f"For the data {', '.join(map(str, xs))}, find the mean, median, variance and standard deviation."


def _regression_q(rng, topic):
    pts = ", ".join(f"({x}, {2 * x + rng.randint(-2, 2)})" for x in range(1, 7))
    return f"Fit a simple linear regression line y = a + bx to the points {pts} by least squares, and predict y for x = 8."


def _metrics_q(rng, topic):
    tp, fp, fn, tn = rng.randint(40, 60), rng.randint(5, 15), rng.randint(5, 15), rng.randint(40, 60)
    return f"A classifier gives TP = {tp}, FP = {fp}, FN = {fn}, TN = {tn}. Compute accuracy, precision, recall and F1-score, and comment on the result."


def _kmeans_q(rng, topic):
    pts = ", ".join(f"({rng.randint(1, 9)}, {rng.randint(1, 9)})" for _ in range(6))
    return f"Apply k-means clustering with k = 2 to the points {pts}, taking the first two points as initial centroids. Show two iterations."


def _normal_q(rng, topic):
    return ("Relation R(A, B, C, D, E) has the functional dependencies A -> B, B -> C, CD -> E and A -> D. Find the "
            "candidate keys, state the highest normal form of R, and decompose it into 3NF.")


def _sql_q(rng, topic):
    return ("For the tables Student(roll, name, dept, cgpa) and Course(code, title, credits) with Enrolls(roll, code, "
            "grade), write SQL queries to (i) list students of CSE with CGPA above 8, (ii) count students in each "
            "course, (iii) find courses with no enrolment.")


def _subnet_q(rng, topic):
    n = rng.choice([4, 8])
    return f"Divide the network 192.168.{rng.randint(1, 254)}.0/24 into {n} equal subnets. Give the subnet mask, and the network, broadcast and host range of each subnet."


def _crc_q(rng, topic):
    data = "".join(rng.choice("01") for _ in range(10))
    return f"Find the CRC code word for the data {data} using the generator polynomial x^4 + x + 1 (10011). Show the division."


def _hamming_q(rng, topic):
    data = "".join(rng.choice("01") for _ in range(7))
    return f"Encode the data {data} using the Hamming code with even parity, and show how a single-bit error in position 5 is detected and corrected."


def _cocomo_q(rng, topic):
    kloc = rng.choice([20, 32, 45, 60])
    mode = rng.choice(["organic", "semi-detached"])
    return f"Estimate the effort, development time and average staffing for a {kloc} KLOC {mode} project using the basic COCOMO model."


def _fp_q(rng, topic):
    return ("A system has 24 external inputs, 46 external outputs, 8 inquiries, 4 internal files and 2 external "
            "interfaces, all of average complexity, and a total degree of influence of 42. Compute its function points.")


def _ohm_q(rng, topic):
    r1, r2, r3, v = rng.randint(2, 10), rng.randint(2, 10), rng.randint(2, 10), rng.choice([12, 24, 30])
    return f"In a circuit, R1 = {r1} Ω is in series with R2 = {r2} Ω and R3 = {r3} Ω in parallel, across a {v} V supply. Find the current in each resistor using Kirchhoff's laws."


NUMERICAL_FAMILIES: list[tuple[re.Pattern, object]] = [(re.compile(p, re.I), g) for p, g in [
    (r"\b(sort|sorting)\b", _sort_q),
    (r"\b(hash|hashing|collision)", _hash_q),
    (r"\b(avl|b-tree|b tree|heap|binary search trees?|bst|red.black)\b", _tree_q),
    (r"\b(binary search(?! tree)|linear search|searching)\b", _search_q),
    (r"\bsparse matri", _sparse_q),
    (r"\btravers", _traversal_q),
    (r"\b(shortest path|dijkstra|bellman|floyd)", _shortest_q),
    (r"\b(spanning tree|prim|kruskal)", _mst_q),
    (r"\b(breadth.first|depth.first|bfs|dfs)\b", _bfs_q),
    (r"\b(postfix|prefix|infix|expression conversion|expression evaluation)", _postfix_q),
    (r"\b(recurrence|time complexity|asymptotic|big.o|master method)", _complexity_q),
    (r"\b(cpu scheduling|process scheduling|fcfs|sjf|round robin|scheduling algorithm)", _cpu_q),
    (r"\b(page replacement|lru|fifo page|paging)\b", _page_q),
    (r"\b(banker|deadlock avoidance)", _banker_q),
    (r"\b(k-map|karnaugh|boolean (algebra|function)|minimi[sz]ation)", _kmap_q),
    (r"\b(number system|binary number|complement|radix conversion)", _number_q),
    (r"\b(eigen|cayley|rank of (a )?matri|matrix algebra|linear algebra)", _matrix_q),
    (r"\b(bayes|probability|random variable)", _prob_q),
    (r"\b(mean|median|variance|standard deviation|descriptive statistics)\b", _stats_q),
    (r"\b(regression|least squares)\b", _regression_q),
    (r"\b(confusion matrix|precision|recall|f1|evaluation metric|performance metric)", _metrics_q),
    (r"\b(k-means|kmeans|clustering)\b", _kmeans_q),
    (r"\b(normali[sz]ation|normal form|functional dependenc|bcnf|3nf)", _normal_q),
    (r"\b(sql|relational algebra|quer(y|ies))\b", _sql_q),
    (r"\b(subnet|ip address|cidr)", _subnet_q),
    (r"\b(crc|cyclic redundancy)", _crc_q),
    (r"\b(hamming|error correct)", _hamming_q),
    (r"\b(cocomo|cost estimation|effort estimation|size estimation)", _cocomo_q),
    (r"\b(function point)", _fp_q),
    (r"\b(ohm|kirchhoff|network theorem|thevenin|norton|series and parallel)", _ohm_q),
]]
# numerical in nature, but no generator above: the teacher adds the values
NUMERICAL_HINT = re.compile(
    r"\b(numerical|calculat\w*|comput(e|ation)\w*|estimat\w*|equation\w*|theorem\w*|transform\w*|integral\w*|integration by|"
    r"differential|derivative|laplace|fourier|z-transform|circuit\w*|stress|strain|thermodynamic\w*|"
    r"efficiency|interest|depreciation|break.even|load flow|beam\w*|truss\w*|signal\w*|filter design)\b",
    re.I,
)


def numerical_family(topic: str):
    for pat, gen in NUMERICAL_FAMILIES:
        if pat.search(topic):
            return gen
    return None


def is_numerical(topic: str) -> bool:
    return numerical_family(topic) is not None or bool(NUMERICAL_HINT.search(topic))


# --------------------------------------------------------------------------- theory questions by level

THEORY = {
    1: ["Define {t}. List its main features.", "What is {t}? State its key properties."],
    2: ["Explain {t} with a suitable example.", "Describe {t} with a neat diagram.",
        "Discuss the role of {t} in {s}."],
    3: ["Illustrate the use of {t} in solving a practical problem in {s}, with an example.",
        "Demonstrate the working of {t} on a small example of your choice.",
        "Apply {t} to a real-world scenario and explain each step."],
    4: ["Compare {t} and {t2} with suitable examples.", "Analyze the advantages and limitations of {t}.",
        "Differentiate between {t} and {t2}."],
    5: ["Evaluate the suitability of {t} for a given application in {s}, and justify your answer.",
        "Critically assess {t} and recommend when it should be preferred over {t2}."],
    6: ["Design a solution based on {t} for a real-world problem in {s}, and explain your design choices.",
        "Propose a scheme using {t} and {t2} to solve a practical problem, and justify it."],
}


def _numerical(topic: str, level: int, rng: random.Random, t2: str) -> str:
    gen = numerical_family(topic)
    if gen is not None:
        text = gen(rng, topic)
    else:
        text = f"Solve a numerical problem on {topic}. [Teacher: add the values before use.]"
    if gen is not None and level == 4:
        text += " Analyze the result and comment on the efficiency of the method."
    elif gen is not None and level >= 5:
        text += " Evaluate whether this method suits the data, and justify your answer."
    return text


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------- picking topics


def unit_topics(u: Unit) -> list[str]:
    """Clean, examinable topics of a unit (falls back to its title)."""
    out = []
    for t in merge_fragments(u.topics):
        c = _clean_topic(t)
        if c and len(c.split()) == 1 and (c.lower().endswith("ly") or len(c) < 4):
            continue  # "singly" (from "singly, doubly and circular lists"), "IO"
        if c and not _GENERIC_TOPIC.match(c) and not _JUNK.search(c) and 1 <= len(c.split()) <= 9:
            out.append(c)
    title = _clean_topic(u.title)
    if not out and title:
        out = [title]
    seen: set[str] = set()
    return [t for t in out if not (t in seen or seen.add(t))]


def co_for(unit: int, topic: str, cos: list[CourseOutcome]) -> CourseOutcome | None:
    covering = [c for c in cos if unit in c.units] or cos
    if not covering:
        return None
    words = set(tokenize(topic))
    return max(covering, key=lambda c: (len(words & set(tokenize(c.statement))), -covering.index(c)))


class _Picker:
    """Hands out topics of each unit without repeats (until a unit runs out), numericals first when asked."""

    def __init__(self, s: Syllabus, rng: random.Random):
        self.rng = rng
        self.left = {}
        for u in s.units:
            ts = unit_topics(u)
            rng.shuffle(ts)
            self.left[u.number] = ts
        self.all = {n: list(ts) for n, ts in self.left.items()}

    def take(self, unit: int, numerical: bool | None = None) -> str:
        pool = self.left.get(unit) or []
        if not pool:
            pool = self.left[unit] = list(self.all.get(unit) or ["the topics of this unit"])
            self.rng.shuffle(pool)
        if numerical is not None:
            for i, t in enumerate(pool):
                if is_numerical(t) == numerical:
                    return pool.pop(i)
        return pool.pop(0)

    def has_numerical(self, unit: int) -> bool:
        return any(is_numerical(t) for t in self.all.get(unit, []))

    def other(self, unit: int, not_this: str) -> str:
        cands = [t for t in self.all.get(unit, []) if t != not_this]
        return self.rng.choice(cands) if cands else "related techniques"


def _question(paper: str, number: str, unit: Unit, level: int, marks: int, pick: _Picker, cos, subj: str,
              want_numerical: bool | None) -> Question:
    topic = pick.take(unit.number, want_numerical)
    numerical = is_numerical(topic) and level >= 3
    t2 = pick.other(unit.number, topic)
    if numerical:
        text = _numerical(topic, level, pick.rng, t2)
    else:
        text = pick.rng.choice(THEORY[min(max(level, 1), 6)]).format(t=topic, t2=t2, s=subj)
    co = co_for(unit.number, topic, cos)
    return Question(paper, number, _cap(text), unit.number, co.id if co else "", level, marks,
                    "Numerical" if numerical else "Theory", topic)


def _subject(s: Syllabus) -> str:
    return (s.title or "this course").strip()


def _units(s: Syllabus) -> list[Unit]:
    return [u for u in s.units if unit_topics(u)] or s.units


# --------------------------------------------------------------------------- papers


def mid_term_1(s: Syllabus, cos: list[CourseOutcome], seed: int = 0, marks: int = 5,
               levels: tuple[tuple[int, ...], tuple[int, ...]] = ((2, 3, 3), (2, 3, 4))) -> Paper:
    rng = random.Random(f"mt1-{seed}")
    pick = _Picker(s, rng)
    units = _units(s)[:2] or [Unit(1, "Unit 1", [])]
    qs: list[Question] = []
    for u, lv in zip(units, levels, strict=False):
        want_num = pick.has_numerical(u.number)
        for i, level in enumerate(lv):
            # one numerical per unit when the unit has numerical topics, on an Apply-or-higher slot
            numerical = True if (want_num and level >= 3 and i == 1) else (False if want_num else None)
            qs.append(_question("Mid Term 1", f"Q{len(qs) + 1}", u, level, marks, pick, cos, _subject(s), numerical))
    attempt = max(1, len(qs) - 2)
    return Paper("mt1", "Mid Term 1", f"Attempt any {attempt} questions. Each question carries {marks} marks.", qs,
                 attempt * marks)


def mid_term_2(s: Syllabus, cos: list[CourseOutcome], seed: int = 0, marks: int = 7, n_questions: int = 8,
               attempt: int = 5) -> Paper:
    rng = random.Random(f"put-{seed}")
    pick = _Picker(s, rng)
    units = _units(s) or [Unit(1, "Unit 1", [])]
    n = len(units)
    qs: list[Question] = []
    for k in range(n_questions):
        if k < n:
            ua = ub = units[k]
        else:  # mixed questions: part a and part b from different units
            j = k - n
            ua, ub = units[(2 * j) % n], units[(2 * j + 1) % n]
        la = 2 + (k % 2)            # 2, 3, 2, 3 ...
        lb = 3 + (k % 3)            # 3, 4, 5, 3 ...
        num_b = True if pick.has_numerical(ub.number) and k % 2 == 0 else None
        qs.append(_question("Mid Term 2 / PUT", f"Q{k + 1}a", ua, la, marks, pick, cos, _subject(s), False))
        qs.append(_question("Mid Term 2 / PUT", f"Q{k + 1}b", ub, lb, marks, pick, cos, _subject(s), num_b))
    return Paper("put", "Mid Term 2 / PUT",
                 f"Attempt any {attempt} questions. Each question has parts a and b of {marks} marks each.", qs,
                 attempt * 2 * marks)


def assignments(s: Syllabus, cos: list[CourseOutcome], seed: int = 0, marks: int = 5) -> Paper:
    rng = random.Random(f"asg-{seed}")
    pick = _Picker(s, rng)
    units = _units(s)
    qs: list[Question] = []
    for idx, u in enumerate(units):
        top = 5 if idx == len(units) - 1 else 4
        for i, level in enumerate((2, 3, top), 1):
            numerical = True if (level == 3 and pick.has_numerical(u.number)) else None
            qs.append(_question(f"Assignment {u.number}", f"A{u.number}.{i}", u, level, marks, pick, cos, _subject(s),
                                numerical))
    return Paper("asg", "Assignments", f"Three questions from each unit. Each question carries {marks} marks.", qs,
                 sum(q.marks for q in qs))


def mcq_blueprint(s: Syllabus, cos: list[CourseOutcome], seed: int = 0, per_unit: int = 2) -> list[Question]:
    """What the AI model is asked to fill in: unit, topic, CO and level of each MCQ."""
    rng = random.Random(f"mcq-{seed}")
    pick = _Picker(s, rng)
    qs = []
    for u in _units(s):
        for _ in range(per_unit):
            topic = pick.take(u.number)
            co = co_for(u.number, topic, cos)
            qs.append(Question("MCQ", f"MCQ{len(qs) + 1}", "", u.number, co.id if co else "", (1, 2, 2, 3)[len(qs) % 4],
                               1, "Theory", topic))
    return qs


def all_papers(s: Syllabus, cos: list[CourseOutcome], seed: int = 0) -> list[Paper]:
    return [mid_term_1(s, cos, seed), mid_term_2(s, cos, seed), assignments(s, cos, seed)]


# --------------------------------------------------------------------------- text for copying


def as_text(p: Paper, course: str = "") -> str:
    lines = [f"{course} - {p.title}".strip(" -"), p.instructions]
    if p.max_marks:
        lines.append(f"Maximum marks: {p.max_marks}")
    lines.append("")
    for q in p.questions:
        if q.options:
            lines.append(f"{q.number}. {q.text}  {q.tag}")
            lines += [f"   ({'ABCD'[i]}) {o}" for i, o in enumerate(q.options)]
            lines.append(f"   Answer: {q.answer}")
        else:
            lines.append(f"{q.number}. {q.text}  {q.tag}{'  (Numerical)' if q.kind == 'Numerical' else ''}")
    lines += ["", "Bloom's spread: " + ", ".join(f"L{k} {LEVEL_NAMES.get(k, '')}: {v}" for k, v in p.bloom_spread().items()),
              "Marks per CO: " + ", ".join(f"{k}: {v}" for k, v in p.marks_by_co().items())]
    return "\n".join(lines)


def google_forms_text(mcqs: list[Question]) -> str:
    """One block per MCQ: paste the question into a Google Forms 'Multiple choice' item, then the options."""
    blocks = []
    for q in mcqs:
        blocks.append("\n".join([f"{q.number}. {q.text}", *q.options, f"Correct answer: {q.options['ABCD'.index(q.answer)] if q.answer in 'ABCD' and q.options else q.answer}",
                                 f"(Unit {q.unit}, {q.co}, BL{q.bloom}, 1 mark)"]))
    return "\n\n".join(blocks)


def as_rows(p: Paper) -> list[dict]:
    rows = []
    for q in p.questions:
        r = {"Q.No.": q.number, "Question": q.text, "Unit": q.unit, "CO": q.co, "Bloom level": q.bloom,
             "Marks": q.marks, "Type": q.kind}
        if q.options:
            r.update({f"Option {'ABCD'[i]}": o for i, o in enumerate(q.options)})
            r["Answer"] = q.answer
        rows.append(r)
    return rows
