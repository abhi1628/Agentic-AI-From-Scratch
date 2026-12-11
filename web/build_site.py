"""Build the browser version of the CO-PO mapper into _site/ (served by GitHub Pages).

The site is the same Streamlit app, run inside the visitor's browser by stlite
(Streamlit on Pyodide, Python compiled to WebAssembly). Nothing is installed and no
server runs the app: syllabi, course files and marks are read in the browser tab and
never uploaded anywhere.

    python web/build_site.py            # writes _site/
    python -m http.server -d _site 8000 # preview at http://localhost:8000

The GitHub Actions workflow .github/workflows/pages.yml runs this on every push.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "capstones" / "copo_mapper"
STLITE_VERSION = "1.14.0"

# Packages the app needs inside Pyodide (pandas and lxml come prebuilt with Pyodide).
REQUIREMENTS = ["openpyxl", "reportlab>=4.0,<5", "pypdf", "python-docx"]  # reportlab 5 needs a newer Pillow than Pyodide has


def collect() -> dict[str, Path]:
    """Mount path inside the browser's Python -> source file in the repository."""
    files: dict[str, Path] = {"app.py": APP / "app.py"}
    for p in sorted((APP / "copo").glob("*.py")):
        files[f"copo/{p.name}"] = p
    for p in sorted((ROOT / "agentcore").glob("*.py")):
        files[f"agentcore/{p.name}"] = p
    for p in sorted((APP / "data" / "samples").iterdir()):
        if p.is_file() and p.suffix in (".txt", ".csv", ".json", ".md"):
            files[f"data/samples/{p.name}"] = p
    return files


def build(out: Path, pyodide_url: str | None = None, stlite_base: str | None = None) -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "files").mkdir(parents=True)
    files = collect()
    for mount, src in files.items():
        dest = out / "files" / mount
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    base = stlite_base or f"https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE_VERSION}/build"
    options = {
        "entrypoint": "app.py",
        "requirements": REQUIREMENTS,
        "files": {mount: {"url": f"./files/{mount}"} for mount in files},
        # the theme of .streamlit/config.toml, given here because Pages artifacts leave out hidden files
        "streamlitConfig": {
            "client.toolbarMode": "viewer",
            "browser.gatherUsageStats": False,
            "theme.primaryColor": "#1F3A5F",
            "theme.backgroundColor": "#FFFFFF",
            "theme.secondaryBackgroundColor": "#F2F5F9",
            "theme.textColor": "#1C2430",
            "theme.font": "sans serif",
        },
    }
    if pyodide_url:
        options["pyodideUrl"] = pyodide_url
    html = (Path(__file__).parent / "index.template.html").read_text(encoding="utf-8")
    html = html.replace("{{STLITE_BASE}}", base).replace("{{MOUNT_OPTIONS}}", json.dumps(options, indent=2))
    (out / "index.html").write_text(html, encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "_site"))
    p.add_argument("--pyodide-url", help="self-hosted pyodide.mjs (default: stlite's CDN)")
    p.add_argument("--stlite-base", help="self-hosted @stlite/browser build folder (default: jsDelivr)")
    a = p.parse_args()
    out = build(Path(a.out), a.pyodide_url, a.stlite_base)
    print(f"Built {out} ({len(collect())} files). Preview: python -m http.server -d {out} 8000")


if __name__ == "__main__":
    main()
