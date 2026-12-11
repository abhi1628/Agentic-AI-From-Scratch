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


def test_app_single_flow():
    """Example syllabus -> one CO per unit -> mapping -> 54-lecture plan, then merged units and pasted COs."""
    pytest = __import__("pytest")
    testing = pytest.importorskip("streamlit.testing.v1")
    app = Path(__file__).resolve().parents[1] / "capstones" / "copo_mapper" / "app.py"
    at = testing.AppTest.from_file(str(app), default_timeout=120).run()
    assert not at.exception
    at.button(key="example").click().run()
    assert not at.exception
    assert [c.bloom_level for c in at.session_state.cos] == [2, 3, 4, 4, 5]
    assert at.session_state.matrix is not None and len(at.session_state.lectures) == 54
    at.text_input(key="groups_text").set_value("1-2, 3, 4, 5").run()
    assert [c.units for c in at.session_state.cos] == [[1, 2], [3], [4], [5]]
    at.radio(key="co_mode").set_value("own").run()
    at.text_area(key="own_text").set_value("Explain linked lists and arrays with examples\nDesign a route planner using graphs").run()
    at.button(key="use_own").click().run()
    assert not at.exception
    assert [c.bloom_level for c in at.session_state.cos] == [2, 6]
    assert len(at.session_state.matrix.cos) == 2


def test_loading_screen_and_credit():
    html = (ROOT / "web" / "index.template.html").read_text(encoding="utf-8")
    assert "Preparing the mapper" in html and 'class="preparing"' in html and ".Toastify" in html
    from copo.credits import AUTHOR, CAUTION

    assert AUTHOR in html.replace("&copy;", "") or "Abhishek Singh" in html
    app = (ROOT / "capstones" / "copo_mapper" / "app.py").read_text(encoding="utf-8")
    assert "CAUTION" in app and "footer" in app and len(CAUTION.split()) < 60
