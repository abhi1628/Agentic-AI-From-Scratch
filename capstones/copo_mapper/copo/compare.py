"""Compare a generated mapping with one made by faculty.

Metrics
-------
- exact agreement: share of cells with the same strength (0 counts as a strength)
- within-one agreement: share of cells that differ by at most 1
- presence agreement: both mapped or both blank, ignoring strength
- quadratic weighted kappa: agreement corrected for chance, with larger
  disagreements penalised more (1 = perfect, 0 = chance level)
- per-outcome agreement, and the list of cells that differ by 2 or more
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

from .model import CoPoMatrix


def read_matrix_csv(source: str | Path | io.StringIO) -> dict[str, dict[str, int]]:
    text = source.getvalue() if isinstance(source, io.StringIO) else Path(source).read_text(encoding="utf-8-sig")
    out: dict[str, dict[str, int]] = {}
    for row in csv.DictReader(io.StringIO(text)):
        co = (row.pop("CO", None) or row.pop("co", "")).strip().upper()
        out[co] = {}
        for k, v in row.items():
            if not k or k.strip().lower() in ("statement", "bloom"):
                continue
            v = (v or "").strip()
            out[co][k.strip().upper()] = int(float(v)) if v not in ("", "-") else 0
    return out


def weighted_kappa(a: list[int], b: list[int], k: int = 4) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b, strict=True):
        observed[x][y] += 1
    ha = [sum(observed[i]) for i in range(k)]
    hb = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * observed[i][j]
            den += w * ha[i] * hb[j] / n
    return 1.0 - num / den if den else 1.0


@dataclass
class Agreement:
    cells: int
    exact: float
    within_one: float
    presence: float
    kappa: float
    per_outcome: dict[str, float] = field(default_factory=dict)
    big_differences: list[tuple[str, str, int, int]] = field(default_factory=list)
    precision: float = 0.0  # of the cells the tool maps, the share the reference also maps
    recall: float = 0.0  # of the cells the reference maps, the share the tool also maps
    two_level: bool = False

    def summary(self) -> str:
        lines = [
            f"cells compared:        {self.cells}",
            f"exact agreement:       {self.exact:.0%}" + ("  (same H, L or blank)" if self.two_level else ""),
        ]
        if not self.two_level:
            lines.append(f"within one level:      {self.within_one:.0%}")
        lines += [
            f"mapped vs blank agree: {self.presence:.0%}",
            f"precision / recall:    {self.precision:.0%} / {self.recall:.0%}  (links the tool makes that the "
            "reference has / links in the reference the tool finds)",
            f"weighted kappa:        {self.kappa:.2f}",
        ]
        if self.big_differences:
            head = "mapped by only one side" if self.two_level else "differences of 2 or more"
            lines.append(f"{head}: " + ", ".join(f"{c}/{o} ({g} vs {f})" for c, o, g, f in self.big_differences))
        return "\n".join(lines)


def compare(m: CoPoMatrix, faculty: dict[str, dict[str, int]]) -> Agreement:
    """Agreement between the matrix and a faculty mapping. On a High/Low matrix, a faculty sheet written
    on 3/2/1 is collapsed the same way as the engine's output (2 -> Low, 1 -> not mapped)."""
    if m.scale.kind == "HL":
        faculty = {co: {o: m.scale.collapse(v) for o, v in row.items()} for co, row in faculty.items()}
    gen, fac, keys = [], [], []
    for co in m.cos:
        if co.id not in faculty:
            continue
        for o in m.outcomes:
            if o.id in faculty[co.id]:
                gen.append(m.level(co.id, o.id))
                fac.append(faculty[co.id][o.id])
                keys.append((co.id, o.id))
    n = len(gen) or 1
    per = {}
    for o in m.outcomes:
        pairs = [(g, f) for (c, oid), g, f in zip(keys, gen, fac, strict=True) if oid == o.id]
        if pairs:
            per[o.id] = sum(g == f for g, f in pairs) / len(pairs)
    if m.scale.kind == "HL":  # on two levels the meaningful disagreement is mapped vs not mapped
        big = [(c, o, g, f) for (c, o), g, f in zip(keys, gen, fac, strict=True) if (g > 0) != (f > 0)]
    else:
        big = [(c, o, g, f) for (c, o), g, f in zip(keys, gen, fac, strict=True) if abs(g - f) >= 2]
    tp = sum(g > 0 and f > 0 for g, f in zip(gen, fac, strict=True))
    n_gen, n_fac = sum(g > 0 for g in gen), sum(f > 0 for f in fac)
    return Agreement(
        len(gen),
        sum(g == f for g, f in zip(gen, fac, strict=True)) / n,
        sum(abs(g - f) <= 1 for g, f in zip(gen, fac, strict=True)) / n,
        sum((g > 0) == (f > 0) for g, f in zip(gen, fac, strict=True)) / n,
        weighted_kappa(gen, fac),
        per,
        big,
        tp / n_gen if n_gen else 0.0,
        tp / n_fac if n_fac else 0.0,
        m.scale.kind == "HL",
    )
