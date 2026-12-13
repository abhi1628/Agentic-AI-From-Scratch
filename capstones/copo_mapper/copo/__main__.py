"""Command line interface.

    python -m copo map data/samples/CS301_data_structures_syllabus.txt --psos data/samples/psos_cse.json
    python -m copo map syllabus.pdf --provider ollama --model qwen3:8b --marks marks.csv --qmap question_map.csv
    python -m copo bloom "Design and develop a hash table for a spell checker"
    python -m copo explain outputs/CS301_mapping.json CO6 PO3
    python -m copo frameworks

    # course files (.docx) and university syllabus books
    python -m copo audit course_files/*.docx                # NBA-style audit, also across files
    python -m copo remap course_files/DBMS.docx             # map the file's own COs, compare with its matrix
    python -m copo rgpv All_Scheme_and_Syllabus.txt --list  # courses found in a scheme-and-syllabus book
    python -m copo rgpv All_Scheme_and_Syllabus.txt --code CD304 --psos psos.json

Scale: High/Low by default (--scale 123 for NBA's 3/2/1). Sparsity is on by default:
at most 4 POs and 2 PSOs per CO, and no PO mapped by every CO (--dense turns it off).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agentcore.llm import get_llm

from .agents import classify_text, explain_cell
from .attainment import AttainmentConfig
from .bloom import check_co
from .compare import compare, read_matrix_csv
from .export_excel import write_excel
from .export_pdf import write_pdf
from .frameworks import FRAMEWORKS, load_psos
from .model import CoPoMatrix, Course
from .pipeline import map_course, run
from .scale import Scale
from .sparsity import SparsityPolicy, density


def print_matrix(m: CoPoMatrix) -> None:
    ids = [o.id for o in m.outcomes]
    print("\n" + " " * 18 + "".join(f"{i:>6}" for i in ids))
    for co in m.cos:
        print(f"{co.id:<5}{co.bloom_tag:<13}" + "".join(f"{m.label(co.id, i):>6}" for i in ids))
    avgs = m.averages()
    print(f"{'Avg':<18}" + "".join(f"{(f'{avgs[i]:.2f}' if avgs[i] is not None else '-'):>6}" for i in ids))
    d = density(m)
    full = ", ".join(d["full_columns"]) or "none"
    print(f"\n{m.scale.legend}. POs per CO: {d['avg_pos_per_co']:.1f}; PO cells filled: {d['po_fill']:.0%}; "
          f"columns mapped by every CO: {full}")


def print_units(m: CoPoMatrix) -> None:
    if not m.unit_texts:
        return
    print("\nUnits covered by each CO (edit with --units 'CO1: 1-2; CO2: 3' or --unit-map units.csv):")
    print(" " * 8 + "".join(f"{c.id:>6}" for c in m.cos))
    for n in sorted(m.unit_texts):
        title = m.unit_texts[n].split(":")[0][:30]
        print(f"Unit {n:<3}" + "".join(f"{('x' if n in c.units else '-'):>6}" for c in m.cos) + f"   {title}")


def unit_links(a: argparse.Namespace) -> dict[str, list[int]] | None:
    from .units import parse_links, read_csv

    if getattr(a, "unit_map", None):
        return read_csv(a.unit_map)
    if getattr(a, "units", None):
        return parse_links(a.units)
    return None


def scale_and_policy(a: argparse.Namespace) -> tuple[Scale, SparsityPolicy | None]:
    scale = Scale(a.scale, a.low)
    policy = None if a.dense else SparsityPolicy(max_pos=a.max_pos, max_psos=a.max_psos)
    return scale, policy


def add_mapping_options(p: argparse.ArgumentParser, framework: str = "nba2024") -> None:
    p.add_argument("--framework", default=framework, choices=sorted(FRAMEWORKS))
    p.add_argument("--scale", default="HL", choices=["HL", "123"], help="HL = High/Low (default), 123 = 3/2/1")
    p.add_argument("--low", type=int, default=2, choices=[1, 2], help="number written for Low on the HL scale")
    p.add_argument("--max-pos", type=int, default=4, help="most POs one CO may map to (default 4)")
    p.add_argument("--max-psos", type=int, default=2, help="most PSOs one CO may map to (default 2)")
    p.add_argument("--dense", action="store_true", help="turn the sparsity policy off")
    p.add_argument("--provider", default="rules", help="rules (no model), ollama, openai, anthropic")
    p.add_argument("--model", help="model name, e.g. qwen3:8b")
    p.add_argument("--units", help="Unit-to-CO links, e.g. 'CO1: 1-2; CO2: 3; CO3: 3,4' (suggested when omitted)")
    p.add_argument("--unit-map", help="Unit x CO CSV (columns Unit, Title, CO1, CO2, ... with x where linked)")
    p.add_argument("--lectures", type=int, default=54, help="lectures in the unit-wise lecture plan (0 = no plan)")
    p.add_argument("--out-dir", default="outputs")


def export_all(m: CoPoMatrix, issues, out_dir: str, stem: str, attainment=None, lectures=None, papers=None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem.replace("/", "_").replace(" ", "")
    m.save(out / f"{stem}_mapping.json")
    write_excel(m, out / f"{stem}_CO_PO.xlsx", issues, attainment, lectures=lectures, papers=papers)
    write_pdf(m, out / f"{stem}_CO_PO_report.pdf", issues, attainment, lectures=lectures, papers=papers)
    if papers:
        from .papers import as_text

        (out / f"{stem}_question_papers.txt").write_text(
            "\n\n\n".join(as_text(p, m.course.code) for p in papers), encoding="utf-8")
    if lectures:
        from .lecture_plan import to_csv

        (out / f"{stem}_lecture_plan.csv").write_text(to_csv(lectures), encoding="utf-8")
    print(f"\nWrote {out / (stem + '_CO_PO.xlsx')}, {out / (stem + '_CO_PO_report.pdf')} and {out / (stem + '_mapping.json')}")


def cmd_map(a: argparse.Namespace) -> int:
    llm = None if a.provider == "rules" else get_llm(a.provider, a.model)
    psos = load_psos(a.psos) if a.psos else None
    cfg = AttainmentConfig(threshold=a.threshold, target=a.target)
    scale, policy = scale_and_policy(a)
    result = run(
        a.syllabus,
        framework_key=a.framework,
        psos=psos,
        llm=llm,
        course_type=a.course_type,
        marks_csv=a.marks,
        question_map_csv=a.qmap,
        survey_csv=a.survey,
        attainment_config=cfg,
        scale=scale,
        sparsity=policy,
        unit_links=unit_links(a),
    )
    m = result.matrix
    print_matrix(m)
    print_units(m)
    if result.issues:
        print("\nReviewer findings:")
        for i in result.issues:
            print("  ", i)
    if a.compare:
        print("\nAgreement with faculty mapping:")
        print(compare(m, read_matrix_csv(a.compare)).summary())
    lectures = None
    if getattr(a, "lectures", 0) and result.syllabus.units:
        from .lecture_plan import make_plan, unit_summary

        lectures = make_plan(result.syllabus.units, m.cos, a.lectures)
        print(f"\nLecture plan ({len(lectures)} lectures): "
              + ", ".join(f"Unit {r['Unit']}: {r['Lectures']}" for r in unit_summary(lectures, result.syllabus.units)))
    papers = None
    if not getattr(a, "no_papers", False) and result.syllabus.units:
        from .papers import all_papers

        papers = all_papers(result.syllabus, m.cos)
    export_all(m, result.issues, a.out_dir, m.course.code or Path(a.syllabus).stem, result.attainment, lectures,
               papers)
    if result.attainment:
        print("\nCO attainment: " + ", ".join(f"{c.co}={c.final:.2f}{'' if c.attained else ' (below target)'}" for c in result.attainment.cos))
    if llm is not None:
        print(f"\nLLM calls: {llm.calls}, tokens in/out: {llm.usage.input_tokens}/{llm.usage.output_tokens}")
    return 0


def cmd_audit(a: argparse.Namespace) -> int:
    from .coursefile import audit_many, read_course_file

    files = [read_course_file(f) for f in a.files]
    findings = audit_many(files, "HL" if a.scale == "HL" else "123")
    for cf in files:
        print(f"{cf.label}: {len(cf.cos)} COs, {len(cf.po_map)} mapping rows, {len(cf.experiments)} lab experiments")
    order = {"error": 0, "warning": 1, "info": 2}
    for f in sorted(findings, key=lambda f: (order[f.severity], f.course)):
        print(" ", f)
    n = {k: sum(f.severity == k for f in findings) for k in order}
    print(f"\n{n['error']} errors, {n['warning']} warnings, {n['info']} notes")
    return 1 if n["error"] and a.strict else 0


def cmd_remap(a: argparse.Namespace) -> int:
    from .agents import COWriterAgent
    from .coursefile import audit, faculty_matrix, read_course_file

    cf = read_course_file(a.file)
    if not cf.cos:
        print("No Course Outcomes found in", a.file)
        return 1
    llm = None if a.provider == "rules" else get_llm(a.provider, a.model)
    scale, policy = scale_and_policy(a)
    psos = load_psos(a.psos) if a.psos else cf.psos or None
    course = Course(cf.code, cf.subject, a.course_type or ("theory+lab" if cf.experiments else "theory"), semester=cf.semester)
    cos = COWriterAgent(llm).from_statements(cf.cos, improve=False)
    from .units import apply_links

    links = unit_links(a) or {co: sorted(u) for co, u in cf.unit_links.items()}
    apply_links(cos, links)
    source = "as given" if unit_links(a) else "from the file's test tables" if cf.unit_links else "suggested"
    m, issues = map_course(course, cos, a.framework, psos, llm, 2, lambda *_: None, scale, policy, cf.experiments,
                           cf.unit_texts)
    print(f"{cf.label}: {len(cos)} COs, {len(cf.units)} units (Unit-to-CO links {source}), "
          f"{len(cf.experiments)} lab experiments, framework {a.framework}")
    print_matrix(m)
    print_units(m)
    for f in audit(cf, a.scale):
        print(" ", f)
    fac = faculty_matrix(cf, scale)
    if fac:
        print("\nAgreement with the mapping already in the file:")
        print(compare(m, fac).summary())
    export_all(m, issues, a.out_dir, (cf.code or Path(a.file).stem) + "_remap")
    return 0


def cmd_rgpv(a: argparse.Namespace) -> int:
    from .agents import COWriterAgent
    from .rgpv import find, load_library

    lib = load_library(a.library)
    if a.list or not a.code:
        for c in lib:
            s = c.syllabus
            extra = f", {len(s.outcomes)} COs" if s.outcomes else ""
            extra += f", {len(s.experiments)} experiments" if s.experiments else ""
            print(f"{c.code:<11} {c.title[:55]:<56} sem {c.semester or '?':<2} {c.branch[:30]} ({len(s.units)} units{extra})")
        print(f"\n{len(lib)} courses")
        return 0
    hits = find(lib, a.code, a.branch or "")
    if not hits:
        print(f"{a.code} not found; use --list to see the codes")
        return 1
    c = hits[0]
    if len(hits) > 1:
        print(f"{len(hits)} courses have code {a.code}; using {c.key} (narrow with --branch)")
    llm = None if a.provider == "rules" else get_llm(a.provider, a.model)
    scale, policy = scale_and_policy(a)
    s = c.syllabus
    writer = COWriterAgent(llm)
    cos = writer.from_statements(s.outcomes, improve=True) if s.outcomes else writer.draft(s)
    print(f"{c.key}: {'COs from the syllabus' if s.outcomes else 'COs drafted from the units'}")
    for co in cos:
        print(f"  {co.id} [{co.bloom_tag}] {co.statement}")
    course = Course(s.code, s.title, a.course_type or s.course_type, semester=c.semester)
    psos = load_psos(a.psos) if a.psos else None
    from .pipeline import unit_texts_of
    from .units import apply_links

    if links := unit_links(a):
        apply_links(cos, links)
    m, issues = map_course(course, cos, a.framework, psos, llm, 2, lambda *_: None, scale, policy, s.experiments,
                           unit_texts_of(s))
    print_matrix(m)
    print_units(m)
    export_all(m, issues, a.out_dir, s.code)
    return 0


def cmd_bloom(a: argparse.Namespace) -> int:
    print(classify_text(a.text))
    for p in check_co(a.text):
        print(" -", p)
    return 0


def cmd_explain(a: argparse.Namespace) -> int:
    print(explain_cell(CoPoMatrix.load(a.matrix), a.co.upper(), a.outcome.upper()))
    return 0


def cmd_frameworks(_: argparse.Namespace) -> int:
    for fw in FRAMEWORKS.values():
        print(f"{fw.key}: {fw.name}\n  source: {fw.source}")
        for o in fw.pos:
            print(f"  {o.id:<5} {o.title}")
    return 0


def cmd_papers(a: argparse.Namespace) -> int:
    from . import ai, papers
    from .syllabus import load_syllabus
    from .unitcos import unit_cos

    s = load_syllabus(a.syllabus)
    cos = unit_cos(s)
    ps = papers.all_papers(s, cos, a.seed)
    if a.ai:
        cfg = ai.get_config(a.key or "")
        if cfg is None:
            print("No AI key: set AI_API_KEY, pass --key, or fill MASKED_KEY in copo/ai_config.py. Offline questions only.")
        else:
            try:
                ps, n = ai.reword(cfg, s, ps)
                print(f"AI reworded {n} questions.")
                mcqs, _failed, _short = ai.make_mcqs_by_unit(cfg, s, papers.mcq_blueprint(s, cos, a.seed))
                ps.append(ai.mcq_paper(ai.shuffle_answers(mcqs, a.seed)))
            except ai.AIError as e:
                print(e)
    for p in ps:
        print(papers.as_text(p, s.code), end="\n\n\n")
    return 0


def cmd_mask_key(a: argparse.Namespace) -> int:
    import getpass

    from .keymask import mask

    key = a.key or getpass.getpass("Paste the AI key (it is not shown): ")
    print("\nMasked key (paste it between the quotes of MASKED_KEY in copo/ai_config.py):\n")
    print(mask(key))
    print("\nMasking only keeps the key out of plain sight; the app can be inspected to recover it.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m copo", description="Agentic CO-PO mapper for NBA files")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("map", help="map a syllabus end to end and export Excel and PDF")
    m.add_argument("syllabus", help="syllabus file: .pdf, .docx, .txt or .md")
    add_mapping_options(m)
    m.add_argument("--psos", help="PSO file: JSON list or one PSO per line")
    m.add_argument("--course-type", choices=["theory", "lab", "project", "theory+lab"])
    m.add_argument("--marks", help="marks CSV for attainment")
    m.add_argument("--qmap", help="question map CSV for attainment")
    m.add_argument("--survey", help="course exit survey CSV (optional)")
    m.add_argument("--threshold", type=float, default=60.0, help="%% marks to attain a CO (default 60)")
    m.add_argument("--target", type=float, default=2.0, help="target attainment level (default 2)")
    m.add_argument("--compare", help="faculty mapping CSV to measure agreement against")
    m.add_argument("--no-papers", action="store_true", help="leave out the question papers")
    m.set_defaults(func=cmd_map)

    au = sub.add_parser("audit", help="audit the CO-PO section of course files (.docx), one or many")
    au.add_argument("files", nargs="+")
    au.add_argument("--scale", default="HL", choices=["HL", "123"], help="the department's mapping scale")
    au.add_argument("--strict", action="store_true", help="exit with status 1 when there are errors")
    au.set_defaults(func=cmd_audit)

    rm = sub.add_parser("remap", help="map a course file's own COs and compare with the matrix in the file")
    rm.add_argument("file", help="course file (.docx)")
    add_mapping_options(rm, framework="nba2015")
    rm.add_argument("--psos", help="PSO file (default: the PSOs listed in the course file)")
    rm.add_argument("--course-type", choices=["theory", "lab", "project", "theory+lab"])
    rm.set_defaults(func=cmd_remap)

    rg = sub.add_parser("rgpv", help="pick a course from a university scheme-and-syllabus text and map it")
    rg.add_argument("library", help="the syllabus book as text (pdftotext output)")
    rg.add_argument("--code", help="course code, e.g. CD304 or 'CD 603 (A)'")
    rg.add_argument("--branch", help="part of the branch name when a code is shared, e.g. 'Data Science'")
    rg.add_argument("--list", action="store_true", help="list the courses found")
    add_mapping_options(rg, framework="nba2015")
    rg.add_argument("--psos", help="PSO file: JSON list or one PSO per line")
    rg.add_argument("--course-type", choices=["theory", "lab", "project", "theory+lab"])
    rg.set_defaults(func=cmd_rgpv)

    q = sub.add_parser("papers", help="Mid Term 1, Mid Term 2 / PUT and assignment questions from a syllabus")
    q.add_argument("syllabus")
    q.add_argument("--seed", type=int, default=0, help="another number gives another set of questions")
    q.add_argument("--ai", action="store_true", help="reword the questions and add 10 MCQs per unit with an AI key")
    q.add_argument("--key", help="AI key (default: AI_API_KEY or the masked key in copo/ai_config.py)")
    q.set_defaults(func=cmd_papers)

    mk = sub.add_parser("mask-key", help="mask an AI key for copo/ai_config.py")
    mk.add_argument("key", nargs="?", help="the key (asked for when left out)")
    mk.set_defaults(func=cmd_mask_key)

    b = sub.add_parser("bloom", help="classify one CO by Bloom's level and check its wording")
    b.add_argument("text")
    b.set_defaults(func=cmd_bloom)

    e = sub.add_parser("explain", help="explain why a cell has its strength")
    e.add_argument("matrix", help="the *_mapping.json written by 'map'")
    e.add_argument("co")
    e.add_argument("outcome")
    e.set_defaults(func=cmd_explain)

    f = sub.add_parser("frameworks", help="list the PO frameworks")
    f.set_defaults(func=cmd_frameworks)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
