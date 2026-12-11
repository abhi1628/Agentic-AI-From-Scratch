"""Mapping scales.

NBA's SAR tables use 3 (High), 2 (Medium) and 1 (Low). Many departments map with
two levels only, High and Low, which forces a clear decision on every cell and
keeps the matrix sparse. Both are supported:

- ``Scale("123")``: strengths 1, 2, 3.
- ``Scale("HL")``: High and Low. The engine still reasons on 1..3 internally, then
  collapses: 3 -> High, 2 -> Low, 1 -> not mapped (a slight link is not worth a
  cell when only two levels exist). ``low_value`` is the number written for Low
  in averages and attainment (2 by default, as in most two-level course files;
  set 1 if your department writes Low as 1).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scale:
    kind: str = "HL"
    low_value: int = 2

    def __post_init__(self) -> None:
        if self.kind not in ("HL", "123"):
            raise ValueError("scale must be 'HL' or '123'")
        if self.low_value not in (1, 2):
            raise ValueError("low_value must be 1 or 2")

    @property
    def values(self) -> list[int]:
        return [self.low_value, 3] if self.kind == "HL" else [1, 2, 3]

    def collapse(self, level: int) -> int:
        """Turn an internal 0..3 strength into a value allowed on this scale."""
        if self.kind == "123":
            return max(0, min(3, int(level)))
        if level >= 3:
            return 3
        if level == 2:
            return self.low_value
        return 0

    def label(self, level: int) -> str:
        if not level:
            return "-"
        if self.kind == "123":
            return str(level)
        return "H" if level >= 3 else "L"

    def name(self, level: int) -> str:
        if not level:
            return "no mapping"
        if self.kind == "HL":
            return "High" if level >= 3 else "Low"
        return {1: "Slight (Low)", 2: "Moderate (Medium)", 3: "Substantial (High)"}[level]

    def parse(self, token: str | int | None) -> int:
        """Read a cell from a faculty sheet: 3/2/1, H/M/L, High/Medium/Low, '-' or blank."""
        t = str(token if token is not None else "").strip().upper()
        if t in ("", "-", "0", "NA", "N/A", "--"):
            return 0
        if t[:1] == "H" or t == "3":
            return 3
        if t[:1] == "M":
            return self.low_value if self.kind == "HL" else 2
        if t[:1] == "L":
            return self.low_value if self.kind == "HL" else 1
        if t == "2":
            return self.low_value if self.kind == "HL" else 2
        if t == "1":
            return self.low_value if self.kind == "HL" else 1
        try:
            return self.collapse(round(float(t)))
        except ValueError:
            return 0

    @property
    def legend(self) -> str:
        if self.kind == "HL":
            return f"H = High (3), L = Low ({self.low_value}), - = not mapped"
        return "3 = Substantial (High), 2 = Moderate (Medium), 1 = Slight (Low), - = no correlation"


THREE_LEVEL = Scale("123")
HIGH_LOW = Scale("HL", 2)
