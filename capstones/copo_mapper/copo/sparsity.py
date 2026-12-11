"""Keep the matrix sparse and defensible.

A dense matrix (every CO mapped to most POs, or one PO mapped to every CO) is the
most common NBA observation on CO-PO files: it says nothing about which COs
actually build which outcomes. ``SparsityPolicy`` encodes three rules:

1. **Per CO**: at most ``max_pos`` POs and ``max_psos`` PSOs; keep the strongest.
2. **Per outcome**: no PO or PSO column mapped by every CO (with ``min_cos`` or more
   COs). The weakest link in a full column is removed.
3. **Coverage**: every CO keeps at least one PO, and a removal never empties a row.

"Strongest" means higher level first, then the evidence score from the rule engine
(how many independent pieces of evidence support the link).
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import CoPoMatrix


@dataclass
class SparsityPolicy:
    max_pos: int = 4
    max_psos: int = 2
    no_full_columns: bool = True
    min_cos: int = 3  # the column rule applies from this many COs upward
    exempt: tuple[str, ...] = ()  # outcome ids allowed to map every CO

    def describe(self) -> str:
        parts = [f"at most {self.max_pos} POs and {self.max_psos} PSOs per CO"]
        if self.no_full_columns:
            parts.append("no PO or PSO mapped by every CO")
        return "; ".join(parts)


def _strength(m: CoPoMatrix, co: str, oid: str) -> tuple[int, float]:
    c = m.cell(co, oid)
    return (c.level, c.score)


def _drop(m: CoPoMatrix, co: str, oid: str, reason: str) -> str:
    cell = m.cell(co, oid)
    note = f"{co}/{oid}: removed {m.scale.label(cell.level)} ({reason})"
    cell.evidence.append(f"sparsity: {reason}")
    cell.level, cell.justification = 0, ""
    return note


def enforce(m: CoPoMatrix, policy: SparsityPolicy | None = None) -> list[str]:
    """Thin the matrix in place. Returns one line per removed link."""
    p = policy or SparsityPolicy()
    changes: list[str] = []
    pos = [o.id for o in m.framework.pos]
    psos = [o.id for o in m.framework.psos]

    for co in m.cos:
        for ids, cap, kind in ((pos, p.max_pos, "POs"), (psos, p.max_psos, "PSOs")):
            mapped = sorted((o for o in ids if m.level(co.id, o)), key=lambda o: _strength(m, co.id, o), reverse=True)
            for oid in mapped[cap:]:
                changes.append(_drop(m, co.id, oid, f"{co.id} already has its {cap} strongest {kind}"))

    if p.no_full_columns and len(m.cos) >= p.min_cos:
        for oid in pos + psos:
            if oid in p.exempt:
                continue
            col = [c.id for c in m.cos if m.level(c.id, oid)]
            if len(col) < len(m.cos):
                continue
            # weakest link whose row keeps at least one PO afterwards
            for co_id in sorted(col, key=lambda c: _strength(m, c, oid)):
                others = [o for o in pos if o != oid and m.level(co_id, o)]
                if oid in psos or others:
                    changes.append(_drop(m, co_id, oid, f"{oid} was mapped by every CO; this was its weakest link"))
                    break
    if changes:
        m.notes.append(f"Sparsity policy ({p.describe()}) removed {len(changes)} link(s).")
    return changes


def density(m: CoPoMatrix) -> dict[str, float | list[str]]:
    """Simple density statistics for reports and audits."""
    n_co, n_po = len(m.cos), len(m.framework.pos)
    filled = sum(1 for c in m.cos for o in m.framework.pos if m.level(c.id, o.id))
    full_cols = [o.id for o in m.outcomes if m.cos and all(m.level(c.id, o.id) for c in m.cos)]
    return {
        "po_fill": filled / (n_co * n_po) if n_co and n_po else 0.0,
        "avg_pos_per_co": filled / n_co if n_co else 0.0,
        "full_columns": full_cols,
    }
