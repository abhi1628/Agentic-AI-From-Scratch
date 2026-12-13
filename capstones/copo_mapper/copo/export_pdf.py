"""PDF report: course outcomes, the colour-coded matrix, justifications, review and attainment."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .attainment import AttainmentResult
from .credits import SHORT_CREDIT
from .lecture_plan import Lecture
from .model import CoPoMatrix
from .review import Issue

NAVY = colors.HexColor("#1F3A5F")
LEVEL_COLORS = {3: colors.HexColor("#1B7837"), 2: colors.HexColor("#7FBF7B"), 1: colors.HexColor("#D9F0D3")}
GRID = colors.HexColor("#B0B7C3")
MUTED = colors.HexColor("#555555")

_styles = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=_styles["Title"], textColor=NAVY, fontSize=18, spaceAfter=4, alignment=0)
H2 = ParagraphStyle("h2", parent=_styles["Heading2"], textColor=NAVY, spaceBefore=10, spaceAfter=6)
BODY = ParagraphStyle("body", parent=_styles["BodyText"], fontSize=9, leading=12)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10)
META = ParagraphStyle("meta", parent=BODY, textColor=MUTED)


def _p(text: str, style=BODY) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(15 * mm, 8 * mm, doc.title)
    canvas.drawCentredString(doc.pagesize[0] / 2, 8 * mm, SHORT_CREDIT)
    canvas.drawRightString(doc.pagesize[0] - 15 * mm, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _table(data, widths, header_rows: int = 1, extra=None) -> Table:
    t = Table(data, colWidths=widths, repeatRows=header_rows)
    style = [
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, header_rows - 1), colors.white),
        ("FONTNAME", (0, 0), (-1, header_rows - 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    t.setStyle(TableStyle(style + (extra or [])))
    return t


def _po_chart(result: AttainmentResult, target: float, width: float) -> Drawing:
    ids = [k for k, v in result.pos.items() if v is not None]
    vals = [result.pos[k] for k in ids]
    d = Drawing(width, 170)
    if not ids:
        return d
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 35, 25, width - 90, 125
    chart.data = [vals]
    chart.categoryAxis.categoryNames = ids
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.groupSpacing = 12
    chart.valueAxis.valueMin, chart.valueAxis.valueMax, chart.valueAxis.valueStep = 0, 3, 0.5
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = colors.HexColor("#2C7FB8")
    chart.bars[0].strokeColor = None
    d.add(chart)
    y = chart.y + chart.height * target / 3
    d.add(Line(chart.x, y, chart.x + chart.width, y, strokeColor=colors.HexColor("#D95F02"), strokeDashArray=[3, 2]))
    d.add(String(chart.x + chart.width + 4, y - 2, f"target {target:g}", fontSize=7, fontName="Helvetica",
                 fillColor=colors.HexColor("#D95F02")))
    return d


def _paper_story(p, width) -> list:
    from .bloom import LEVEL_NAMES

    out = [PageBreak(), Paragraph(escape(p.title), H2),
           _p(escape(p.instructions) + (f" Maximum marks: {p.max_marks}." if p.max_marks else ""), SMALL), Spacer(1, 4)]
    rows = [["Q.No.", "Question", "Unit", "CO", "BL", "Marks", "Type"]]
    for q in p.questions:
        text = escape(q.text)
        if q.options:
            text += "<br/>" + "<br/>".join(f"({'ABCD'[i]}) {escape(o)}" for i, o in enumerate(q.options))
            text += f"<br/><b>Answer: {q.answer}</b>"
        rows.append([q.number, _p(text, SMALL), str(q.unit), q.co, str(q.bloom), str(q.marks),
                     "MCQ" if q.options else q.kind])
    rest = width - (16 + 12 + 14 + 12 + 14 + 22) * mm
    out.append(_table(rows, [16 * mm, rest, 12 * mm, 14 * mm, 12 * mm, 14 * mm, 22 * mm],
                      extra=[("ALIGN", (2, 0), (-1, -1), "CENTER")]))
    total = len(p.questions) or 1
    spread = "; ".join(f"L{k} {LEVEL_NAMES.get(k, '')}: {v} ({round(100 * v / total)}%)" for k, v in p.bloom_spread().items())
    cos = "; ".join(f"{k}: {v}" for k, v in p.marks_by_co().items())
    out += [Spacer(1, 4), _p(f"<b>Bloom's spread:</b> {spread}", SMALL), _p(f"<b>Marks per CO:</b> {cos}", SMALL)]
    return out


def write_pdf(
    m: CoPoMatrix,
    path: str | Path,
    issues: list[Issue] | None = None,
    attainment: AttainmentResult | None = None,
    include_justifications: bool = True,
    lectures: list[Lecture] | None = None,
    papers: list | None = None,
) -> Path:
    out = Path(path)
    title = f"CO-PO Mapping Report - {m.course.code} {m.course.title}".strip()
    doc = SimpleDocTemplate(
        str(out), pagesize=landscape(A4), leftMargin=15 * mm, rightMargin=15 * mm, topMargin=13 * mm,
        bottomMargin=14 * mm, title=title, author=m.course.faculty or "CO-PO Mapper",
    )
    width = doc.width
    story = [Paragraph(escape(title), H1)]
    meta = [m.framework.name, f"Course type: {m.course.course_type}"]
    for v in (m.course.program, m.course.semester, m.course.academic_year, m.course.faculty):
        if v:
            meta.append(v)
    meta.append(f"Generated {date.today().strftime('%d %b %Y')}")
    story += [_p(" | ".join(meta), META), Spacer(1, 6)]

    # Course outcomes
    story.append(Paragraph("Course Outcomes", H2))
    rows = [["CO", "Statement", "Bloom level"]] + [[co.id, _p(co.statement), co.bloom_tag] for co in m.cos]
    story.append(_table(rows, [16 * mm, width - 50 * mm, 34 * mm]))

    # Unit-to-CO table
    if m.unit_texts and any(co.units for co in m.cos):
        story.append(Paragraph("Syllabus units covered by each CO", H2))
        head = ["Unit", "Content"] + [co.id for co in m.cos]
        rows = [head]
        extra = [("ALIGN", (2, 0), (-1, -1), "CENTER")]
        for r, n in enumerate(sorted(m.unit_texts), 1):
            rows.append([str(n), _p(m.unit_texts[n][:110], SMALL)] + ["\u2713" if n in co.units else "" for co in m.cos])
            for c, co in enumerate(m.cos, 2):
                if n in co.units:
                    extra.append(("BACKGROUND", (c, r), (c, r), LEVEL_COLORS[2]))
        cw = 13 * mm
        story.append(_table(rows, [12 * mm, width - 12 * mm - cw * len(m.cos)] + [cw] * len(m.cos), extra=extra))

    # Matrix
    outcomes = m.outcomes
    story.append(Paragraph("CO-PO / PSO Mapping Matrix", H2))
    head = ["CO"] + [o.id for o in outcomes]
    data = [head]
    extra = []
    for r, co in enumerate(m.cos, 1):
        row = [co.id]
        for c, o in enumerate(outcomes, 1):
            lvl = m.level(co.id, o.id)
            row.append(m.label(co.id, o.id))
            if lvl:
                extra.append(("BACKGROUND", (c, r), (c, r), LEVEL_COLORS[lvl]))
                if lvl == 3:
                    extra.append(("TEXTCOLOR", (c, r), (c, r), colors.white))
        data.append(row)
    avgs = m.averages()
    data.append(["Avg"] + [f"{avgs[o.id]:.2f}" if avgs[o.id] is not None else "-" for o in outcomes])
    n = len(data) - 1
    extra += [
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (0, n), (-1, n), "Helvetica-Bold"),
        ("BACKGROUND", (0, n), (-1, n), colors.HexColor("#EEF1F5")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]
    col_w = min(16 * mm, (width - 18 * mm) / max(len(outcomes), 1))
    story.append(_table(data, [18 * mm] + [col_w] * len(outcomes), extra=extra))
    story.append(Spacer(1, 4))
    story.append(_p(f"{m.scale.legend}. Average is over mapped cells only.", SMALL))
    for note in m.notes:
        story.append(_p(note, SMALL))

    # Outcome statements (compact)
    story.append(Paragraph("Programme Outcomes and PSOs", H2))
    rows = [["ID", "Title", "Statement"]] + [[o.id, _p(o.title, SMALL), _p(o.statement, SMALL)] for o in outcomes]
    story.append(_table(rows, [14 * mm, 48 * mm, width - 62 * mm]))
    story.append(_p(f"Source: {m.framework.source}.", SMALL))

    if include_justifications:
        story.append(PageBreak())
        story.append(Paragraph("Justification for each mapping", H2))
        rows = [["CO", "Outcome", "Strength", "Justification", "Source"]]
        extra = []
        for co in m.cos:
            for o in outcomes:
                cell = m.cell(co.id, o.id)
                if cell.level:
                    rows.append([co.id, o.id, m.label(co.id, o.id), _p(cell.justification, SMALL), cell.source])
                    extra.append(("BACKGROUND", (2, len(rows) - 1), (2, len(rows) - 1), LEVEL_COLORS[cell.level]))
                    if cell.level == 3:
                        extra.append(("TEXTCOLOR", (2, len(rows) - 1), (2, len(rows) - 1), colors.white))
        extra.append(("ALIGN", (0, 0), (2, -1), "CENTER"))
        story.append(_table(rows, [14 * mm, 18 * mm, 18 * mm, width - 70 * mm, 20 * mm], extra=extra))

    if issues:
        story.append(Paragraph("Reviewer findings", H2))
        rows = [["Severity", "Where", "Finding"]] + [
            [i.severity, f"{i.co}/{i.outcome}".strip("/") or "course", _p(i.message, SMALL)] for i in issues
        ]
        story.append(_table(rows, [20 * mm, 24 * mm, width - 44 * mm]))

    if attainment is not None:
        cfg = attainment.config
        story.append(PageBreak())
        story.append(Paragraph("CO Attainment", H2))
        story.append(_p(
            f"{attainment.n_students} students. A student attains a CO with at least {cfg.threshold:.0f}% of its marks. "
            f"Level 3/2/1 when at least {cfg.level_cutoffs[2]:.0f}/{cfg.level_cutoffs[1]:.0f}/{cfg.level_cutoffs[0]:.0f}% "
            f"of students attain it. Direct = {cfg.w_internal:g} x internal + {cfg.w_external:g} x external; "
            f"final = {cfg.w_direct:g} x direct + {cfg.w_indirect:g} x course exit survey. Target level {cfg.target:g}.",
            META,
        ))
        story.append(Spacer(1, 4))
        rows = [["CO", "Internal\n% students", "Internal\nlevel", "External\n% students", "External\nlevel", "Direct",
                 "Indirect\n(survey)", "Final", "Target", "Attained"]]
        extra = [("ALIGN", (0, 0), (-1, -1), "CENTER")]
        for i, c in enumerate(attainment.cos, 1):
            rows.append([
                c.co,
                f"{c.pct_attained['internal']:.1f}" if "internal" in c.pct_attained else "-",
                str(c.levels.get("internal", "-")),
                f"{c.pct_attained['external']:.1f}" if "external" in c.pct_attained else "-",
                str(c.levels.get("external", "-")),
                f"{c.direct:.2f}",
                f"{c.indirect:.2f}" if c.indirect is not None else "-",
                f"{c.final:.2f}",
                f"{c.target:g}",
                "Yes" if c.attained else "No",
            ])
            extra.append(("BACKGROUND", (9, i), (9, i), colors.HexColor("#D9F0D3" if c.attained else "#F4CCCC")))
        story.append(_table(rows, [(width / 10)] * 10, extra=extra))
        gaps = attainment.gaps()
        if gaps:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Action plan", H2))
            for g in gaps:
                story.append(_p("- " + g))

        story.append(Paragraph("PO / PSO attainment from this course", H2))
        ids = [o.id for o in outcomes]
        rows = [["Outcome"] + ids, ["Attainment"] + [f"{attainment.pos[i]:.2f}" if attainment.pos[i] is not None else "-" for i in ids]]
        story.append(KeepTogether([
            _table(rows, [24 * mm] + [min(16 * mm, (width - 24 * mm) / len(ids))] * len(ids), extra=[("ALIGN", (0, 0), (-1, -1), "CENTER")]),
            Spacer(1, 4),
            _p("PO attainment = sum(mapping strength x CO attainment) / sum(mapping strength).", SMALL),
            _po_chart(attainment, cfg.target, width * 0.7),
        ]))

    if lectures:
        story += [PageBreak(), Paragraph(f"Unit-wise Lecture Plan ({len(lectures)} lectures)", H2)]
        rows = [["Lecture", "Unit", "Topic", "CO", "Bloom level", "Planned date", "Date conducted"]]
        rows += [[str(x.number), str(x.unit), _p(x.topic, SMALL), x.co, x.bloom_tag, "", ""] for x in lectures]
        rest = width - (16 + 12 + 14 + 28 + 26 + 28) * mm
        story.append(_table(rows, [16 * mm, 12 * mm, rest, 14 * mm, 28 * mm, 26 * mm, 28 * mm],
                            extra=[("ALIGN", (0, 0), (1, -1), "CENTER"), ("ALIGN", (3, 0), (-1, -1), "CENTER")]))

    for p in papers or []:
        story += _paper_story(p, width)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out
