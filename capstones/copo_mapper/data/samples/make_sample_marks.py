"""Generate the synthetic marks used in the examples (60 students, fixed seed).

The numbers are invented for demonstration. Replace them with your own marks files,
in the same layout, to compute real attainment.
"""

import csv
import random
from pathlib import Path

HERE = Path(__file__).parent
random.seed(2026)

# question, co, max marks, component
QUESTIONS = [
    ("CIE1_Q1", "CO1", 10, "CIE1"),
    ("CIE1_Q2", "CO2", 10, "CIE1"),
    ("CIE1_Q3", "CO2", 5, "CIE1"),
    ("CIE2_Q1", "CO3", 10, "CIE2"),
    ("CIE2_Q2", "CO4", 10, "CIE2"),
    ("CIE2_Q3", "CO5", 5, "CIE2"),
    ("ASSIGN_1", "CO5", 10, "Assignment"),
    ("ASSIGN_2", "CO6", 10, "Assignment"),
    ("SEE_TOTAL", "ALL", 100, "SEE"),
]
# how hard each CO is for this class (mean fraction of marks)
DIFFICULTY = {"CO1": 0.78, "CO2": 0.72, "CO3": 0.66, "CO4": 0.64, "CO5": 0.55, "CO6": 0.74, "ALL": 0.70}

with open(HERE / "CS301_question_map.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["question", "co", "max_marks", "component"])
    w.writerows(QUESTIONS)

with open(HERE / "CS301_marks.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["student_id"] + [q[0] for q in QUESTIONS])
    for i in range(1, 61):
        ability = random.gauss(0, 0.12)
        row = [f"22CS{i:03d}"]
        for name, co, mx, _ in QUESTIONS:
            if name.startswith("CIE2") and i in (17, 41):  # two students absent for CIE2
                row.append("AB")
                continue
            frac = min(max(random.gauss(DIFFICULTY[co] + ability, 0.13), 0), 1)
            row.append(round(frac * mx * 2) / 2)  # half marks
        w.writerow(row)

with open(HERE / "CS301_course_exit_survey.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["co", "rating"])
    w.writerows([("CO1", 4.3), ("CO2", 4.1), ("CO3", 3.9), ("CO4", 3.8), ("CO5", 3.4), ("CO6", 4.2)])

print("wrote CS301_question_map.csv, CS301_marks.csv, CS301_course_exit_survey.csv")
