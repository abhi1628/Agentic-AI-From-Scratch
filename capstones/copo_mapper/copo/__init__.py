"""CO-PO Mapper: an agentic assistant for NBA outcome-based education files.

Pipeline: read syllabus -> write/clean COs -> map COs to POs and PSOs ->
review the matrix -> compute attainment -> export Excel and PDF.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:  # make the repository's agentcore importable when running from this folder
    import agentcore  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

__version__ = "1.4.0"
