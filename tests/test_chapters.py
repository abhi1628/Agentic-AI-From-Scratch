"""Every chapter demo and capstone script must run offline with the mock model."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(ROOT.glob("chapters/*/demo.py")) + [
    ROOT / "chapters/01_llm_basics/bpe_tokenizer.py",
    ROOT / "chapters/01_llm_basics/sampling.py",
    ROOT / "chapters/01_llm_basics/raw_http_call.py",
    ROOT / "chapters/02_structured_output/function_calling_by_hand.py",
    ROOT / "chapters/03_agent_loop/react_in_100_lines.py",
    ROOT / "capstones/research_assistant/research_assistant.py",
    ROOT / "capstones/data_analyst/data_analyst.py",
    ROOT / "capstones/code_reviewer/code_reviewer.py",
]
EXPECT = {
    "03_agent_loop/react_in_100_lines.py": "ANSWER: 649",
    "11_safety/demo.py": "emails sent: []",
    "09_mcp/demo.py": "L3 Apply",
    "code_reviewer/code_reviewer.py": "mutable default argument",
}


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AFS_", "OPENAI_", "ANTHROPIC_"))}
    env["AFS_PROVIDER"] = "mock"
    return env


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_script_runs_offline(script):
    if script.parent.name == "data_analyst":
        pytest.importorskip("pandas")
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=_env(), cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-2000:]
    key = f"{script.parent.name}/{script.name}"
    if key in EXPECT:
        assert EXPECT[key] in proc.stdout


def test_copo_cli(tmp_path):
    app = ROOT / "capstones" / "copo_mapper"
    s = app / "data" / "samples"
    cmd = [
        sys.executable, "-m", "copo", "map", str(s / "CS301_data_structures_syllabus.txt"),
        "--psos", str(s / "psos_cse.json"), "--marks", str(s / "CS301_marks.csv"), "--qmap", str(s / "CS301_question_map.csv"),
        "--compare", str(s / "CS301_faculty_mapping.csv"), "--out-dir", str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=_env(), cwd=app)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "weighted kappa" in proc.stdout
    assert (tmp_path / "CS301_CO_PO.xlsx").exists() and (tmp_path / "CS301_CO_PO_report.pdf").exists()
