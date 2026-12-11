"""The browser (GitHub Pages) build of the CO-PO mapper."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_builder():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "web" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_site_has_every_module_the_app_imports(tmp_path):
    b = load_builder()
    out = b.build(tmp_path / "site")
    html = (out / "index.html").read_text(encoding="utf-8")
    options = json.loads(re.search(r"const options = (\{.*?\});\n", html, re.S).group(1))
    files = options["files"]
    assert options["entrypoint"] == "app.py" and "app.py" in files
    for mount, spec in files.items():
        assert (out / spec["url"].lstrip("./")).is_file(), mount
        assert not any(part.startswith(".") for part in Path(mount).parts), "Pages artifacts drop hidden files"
    # every copo and agentcore module the app can import is shipped
    for pkg, src in (("copo", ROOT / "capstones" / "copo_mapper" / "copo"), ("agentcore", ROOT / "agentcore")):
        for p in src.glob("*.py"):
            assert f"{pkg}/{p.name}" in files
    assert any(r.startswith("reportlab") and "<5" in r for r in options["requirements"])
    assert "{{" not in html


def test_windows_launcher_uses_crlf_and_the_app_requirements():
    bat = (ROOT / "run_mapper.bat").read_bytes()
    assert b"\r\n" in bat and b"\n" not in bat.replace(b"\r\n", b"")
    assert b"capstones\\copo_mapper\\requirements.txt" in bat and b"streamlit run app.py" in bat
