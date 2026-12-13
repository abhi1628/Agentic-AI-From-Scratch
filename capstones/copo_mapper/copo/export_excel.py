"""Excel workbook for the NBA file: matrix, justifications, COs, PO statements, review and attainment.

The matrix sheet keeps working after export: each cell has a drop-down (-, 1, 2, 3),
colours follow the value through conditional formatting, and the average row is
a formula, so faculty can adjust a strength in Excel and the averages update.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .attainment import AttainmentResult
from .bloom import check_co
from .lecture_plan import Lecture
from .model import CoPoMatrix
from .review import Issue

NAVY = "1F3A5F"
FILLS = {3: "1B7837", 2: "7FBF7B", 1: "D9F0D3"}
THIN = Side(style="thin", color="B0B7C3")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEAD_FONT = Font(bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor=NAVY)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _header(ws, row: int, values: list[str]) -> None:
    for col, v in enumerate(values, 1):
        c = ws.cell(row=row, column=col, value=v)
        c.font, c.fill, c.alignment, c.border = HEAD_FONT, HEAD_FILL, CENTER, BORDER


def _title(ws, m: CoPoMatrix, title: str) -> int:
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=14, color=NAVY)
    ws["A2"] = f"{m.course.code} {m.course.title}".strip()
    ws["A2"].font = Font(bold=True, size=12)
    meta = [m.framework.name]
    if m.course.program:
        meta.append(m.course.program)
    if m.course.academic_year:
        meta.append(m.course.academic_year)
    meta.append(f"generated {date.today().isoformat()}")
    ws["A3"] = " | ".join(meta)
    ws["A3"].font = Font(italic=True, color="555555")
    return 5


def _paper_sheet(wb, m: CoPoMatrix, p) -> None:
    from .bloom import LEVEL_NAMES

    ws = wb.create_sheet(p.title.replace("/", "-")[:31])
    r = _title(ws, m, p.title)
    ws.cell(r - 1, 1, f"{p.instructions}" + (f"  Maximum marks: {p.max_marks}" if p.max_marks else ""))
    mcq = any(q.options for q in p.questions)
    head = ["Q.No.", "Question", "Unit", "CO", "Bloom level", "Marks", "Type"]
    if mcq:
        head = ["Q.No.", "Question", "Option A", "Option B", "Option C", "Option D", "Answer", "Unit", "CO",
                "Bloom level", "Marks"]
    _header(ws, r, head)
    for i, q in enumerate(p.questions, r + 1):
        vals = ([q.number, q.text, *q.options, q.answer, q.unit, q.co, q.bloom, q.marks] if mcq else
                [q.number, q.text, q.unit, q.co, q.bloom, q.marks, q.kind])
        for col, v in enumerate(vals, 1):
            c = ws.cell(i, col, v)
            c.alignment, c.border = (WRAP if col == 2 or (mcq and 3 <= col <= 6) else CENTER), BORDER
    r = r + len(p.questions) + 2
    _header(ws, r, ["Bloom level", "Level name", "Questions", "% of questions"])
    total = len(p.questions) or 1
    for k, (lv, n) in enumerate(p.bloom_spread().items(), r + 1):
        for col, v in enumerate([f"L{lv}", LEVEL_NAMES.get(lv, ""), n, round(100 * n / total)], 1):
            ws.cell(k, col, v).border = BORDER
    r = r + len(p.bloom_spread()) + 2
    _header(ws, r, ["CO", "Marks (all questions)"])
    for k, (co, mk) in enumerate(p.marks_by_co().items(), r + 1):
        ws.cell(k, 1, co).border = BORDER
        ws.cell(k, 2, mk).border = BORDER
    widths = (8, 70, 22, 22, 22, 22, 8, 6, 7, 11, 7) if mcq else (8, 80, 6, 7, 11, 7, 11)
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(1, col).column_letter].width = w


def write_excel(
    m: CoPoMatrix,
    path: str | Path,
    issues: list[Issue] | None = None,
    attainment: AttainmentResult | None = None,
    lectures: list[Lecture] | None = None,
    papers: list | None = None,
) -> Path:
    wb = Workbook()
    outcomes = m.outcomes

    # ------------------------------------------------------------- matrix
    ws = wb.active
    ws.title = "CO-PO Matrix"
    r0 = _title(ws, m, "CO-PO / PSO Mapping Matrix")
    _header(ws, r0, ["CO", "Course Outcome", "Bloom level"] + [o.id for o in outcomes])
    first = r0 + 1
    for i, co in enumerate(m.cos):
        r = first + i
        ws.cell(r, 1, co.id).font = Font(bold=True)
        ws.cell(r, 2, co.statement).alignment = WRAP
        ws.cell(r, 3, co.bloom_tag).alignment = CENTER
        for j, o in enumerate(outcomes):
            lvl = m.level(co.id, o.id)
            c = ws.cell(r, 4 + j, lvl if lvl else "-")
            c.alignment = CENTER
        for col in range(1, 4 + len(outcomes)):
            ws.cell(r, col).border = BORDER
    last = first + len(m.cos) - 1
    avg_row = last + 1
    ws.cell(avg_row, 1, "Avg").font = Font(bold=True)
    ws.cell(avg_row, 2, "Course average (mapped cells only)").font = Font(italic=True)
    for j in range(len(outcomes)):
        col = get_column_letter(4 + j)
        c = ws.cell(avg_row, 4 + j, f'=IFERROR(ROUND(AVERAGE({col}{first}:{col}{last}),2),"-")')
        c.font, c.alignment, c.border = Font(bold=True), CENTER, BORDER
    for col in range(1, 4):
        ws.cell(avg_row, col).border = BORDER

    rng = f"D{first}:{get_column_letter(3 + len(outcomes))}{last}"
    allowed = ["-"] + [str(v) for v in m.scale.values]
    dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True, showDropDown=False)
    dv.error, dv.errorTitle = "Use " + ", ".join(allowed), "Invalid strength"
    ws.add_data_validation(dv)
    dv.add(rng)
    for lvl, color in FILLS.items():
        ws.conditional_formatting.add(
            rng,
            CellIsRule(
                operator="equal",
                formula=[str(lvl)],
                fill=PatternFill("solid", fgColor=color, bgColor=color),
                font=Font(bold=True, color="FFFFFF" if lvl == 3 else "000000"),
            ),
        )
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 60
    ws.column_dimensions["C"].width = 13
    for j in range(len(outcomes)):
        ws.column_dimensions[get_column_letter(4 + j)].width = 6.5
    for i in range(len(m.cos)):
        ws.row_dimensions[first + i].height = 45
    ws.freeze_panes = ws.cell(first, 4)
    legend = avg_row + 2
    ws.cell(legend, 2, "Strength: " + m.scale.legend)
    if m.notes:
        ws.cell(legend + 2, 2, " ".join(m.notes)).alignment = WRAP
    ws.cell(legend + 1, 2, "Edit any cell with the drop-down; colours and averages update automatically.")
    ws.cell(legend + 1, 2).font = Font(italic=True, color="555555")

    # ------------------------------------------------------------- justifications
    wj = wb.create_sheet("Justifications")
    _header(wj, 1, ["CO", "Outcome", "Strength", "Justification", "Source", "Rule evidence"])
    r = 2
    for co in m.cos:
        for o in outcomes:
            cell = m.cell(co.id, o.id)
            if not cell.level:
                continue
            values = [co.id, o.id, f"{m.label(co.id, o.id)} ({cell.level})" if m.scale.kind == "HL" else cell.level,
                      cell.justification, cell.source, "\n".join(cell.evidence)]
            for col, v in enumerate(values, 1):
                c = wj.cell(r, col, v)
                c.alignment, c.border = (CENTER if col in (1, 2, 3, 5) else WRAP), BORDER
            fill = FILLS[cell.level]
            wj.cell(r, 3).fill = PatternFill("solid", fgColor=fill)
            if cell.level == 3:
                wj.cell(r, 3).font = Font(bold=True, color="FFFFFF")
            r += 1
    for col, w in zip("ABCDEF", (6, 9, 9, 70, 8, 60), strict=True):
        wj.column_dimensions[col].width = w
    wj.freeze_panes = "A2"

    # ------------------------------------------------------------- course outcomes
    if m.unit_texts:
        wu = wb.create_sheet("Unit-CO map")
        _header(wu, 1, ["Unit", "Content"] + [co.id for co in m.cos])
        for i, n in enumerate(sorted(m.unit_texts), 2):
            wu.cell(i, 1, n).alignment = CENTER
            wu.cell(i, 2, m.unit_texts[n]).alignment = WRAP
            for j, co in enumerate(m.cos, 3):
                c = wu.cell(i, j, "x" if n in co.units else "")
                c.alignment = CENTER
                if n in co.units:
                    c.fill = PatternFill("solid", fgColor=FILLS[2])
            for col in range(1, 3 + len(m.cos)):
                wu.cell(i, col).border = BORDER
        last = 1 + len(m.unit_texts)
        wu.cell(last + 1, 2, "Units per CO").font = Font(italic=True)
        for j in range(3, 3 + len(m.cos)):
            col = get_column_letter(j)
            wu.cell(last + 1, j, f'=COUNTIF({col}2:{col}{last},"x")').alignment = CENTER
        wu.cell(last + 3, 2, "Mark x where a unit teaches the CO. One CO may cover several units, and one unit may "
                             "feed several COs.").font = Font(italic=True, color="555555")
        wu.column_dimensions["A"].width = 6
        wu.column_dimensions["B"].width = 70
        for j in range(3, 3 + len(m.cos)):
            wu.column_dimensions[get_column_letter(j)].width = 7

    wc = wb.create_sheet("Course Outcomes")
    _header(wc, 1, ["CO", "Statement", "Bloom level", "Action verb", "Units", "Wording notes"])
    for i, co in enumerate(m.cos, 2):
        vals = [co.id, co.statement, co.bloom_tag, co.bloom_verb, ", ".join(map(str, co.units)), "\n".join(check_co(co.statement)) or "OK"]
        for col, v in enumerate(vals, 1):
            c = wc.cell(i, col, v)
            c.alignment, c.border = WRAP, BORDER
    for col, w in zip("ABCDEF", (6, 70, 14, 12, 8, 50), strict=True):
        wc.column_dimensions[col].width = w

    # ------------------------------------------------------------- lecture plan
    if lectures:
        wl = wb.create_sheet("Lecture Plan")
        r = _title(wl, m, "Unit-wise Lecture Plan")
        _header(wl, r, ["Lecture", "Unit", "Topic", "CO", "Bloom level", "Planned date", "Date conducted", "Remarks"])
        for i, x in enumerate(lectures, r + 1):
            for col, v in enumerate([x.number, x.unit, x.topic, x.co, x.bloom_tag, "", "", ""], 1):
                c = wl.cell(i, col, v)
                c.alignment, c.border = (WRAP if col == 3 else CENTER), BORDER
        end = r + len(lectures)
        wl.cell(end + 2, 3, f"Total lectures: {len(lectures)}").font = Font(bold=True)
        units = sorted({x.unit for x in lectures})
        for k, n in enumerate(units):
            wl.cell(end + 3 + k, 3, f"Unit {n}")
            wl.cell(end + 3 + k, 4, f'=COUNTIF(B{r + 1}:B{end},{n})').alignment = CENTER
        for col, w in zip("ABCDEFGH", (9, 6, 60, 7, 15, 13, 14, 20), strict=True):
            wl.column_dimensions[col].width = w
        wl.freeze_panes = wl.cell(r + 1, 1)

    # ------------------------------------------------------------- question papers
    for p in papers or []:
        _paper_sheet(wb, m, p)

    # ------------------------------------------------------------- outcome statements
    wp = wb.create_sheet("PO & PSO Statements")
    wp["A1"] = m.framework.source
    wp["A1"].font = Font(italic=True, color="555555")
    _header(wp, 2, ["ID", "Title", "Statement", "Knowledge profile"])
    for i, o in enumerate(outcomes, 3):
        for col, v in enumerate([o.id, o.title, o.statement, o.wk], 1):
            c = wp.cell(i, col, v)
            c.alignment, c.border = WRAP, BORDER
    for col, w in zip("ABCD", (7, 30, 90, 16), strict=True):
        wp.column_dimensions[col].width = w

    # ------------------------------------------------------------- review
    if issues is not None:
        wr = wb.create_sheet("Review")
        _header(wr, 1, ["Severity", "CO", "Outcome", "Finding"])
        for i, iss in enumerate(issues, 2):
            for col, v in enumerate([iss.severity, iss.co, iss.outcome, iss.message], 1):
                c = wr.cell(i, col, v)
                c.alignment, c.border = WRAP, BORDER
        if not issues:
            wr.cell(2, 4, "No open findings.")
        for col, w in zip("ABCD", (10, 6, 9, 100), strict=True):
            wr.column_dimensions[col].width = w

    # ------------------------------------------------------------- attainment
    if attainment is not None:
        cfg = attainment.config
        wa = wb.create_sheet("CO Attainment")
        wa["A1"] = "CO attainment"
        wa["A1"].font = Font(bold=True, size=13, color=NAVY)
        wa["A2"] = (
            f"{attainment.n_students} students | threshold {cfg.threshold:.0f}% marks | levels at "
            f"{cfg.level_cutoffs[0]:.0f}/{cfg.level_cutoffs[1]:.0f}/{cfg.level_cutoffs[2]:.0f}% of students | "
            f"direct = {cfg.w_internal:g} internal + {cfg.w_external:g} external | "
            f"final = {cfg.w_direct:g} direct + {cfg.w_indirect:g} indirect | target {cfg.target:g}"
        )
        wa["A2"].font = Font(italic=True, color="555555")
        cols = ["CO", "Internal: % students", "Internal level", "External: % students", "External level",
                "Direct", "Indirect (survey)", "Final", "Target", "Attained"]
        _header(wa, 4, cols)
        for i, c in enumerate(attainment.cos, 5):
            vals = [
                c.co,
                c.pct_attained.get("internal", "-"),
                c.levels.get("internal", "-"),
                c.pct_attained.get("external", "-"),
                c.levels.get("external", "-"),
                c.direct,
                c.indirect if c.indirect is not None else "-",
                c.final,
                c.target,
                "Yes" if c.attained else "No",
            ]
            for col, v in enumerate(vals, 1):
                cell = wa.cell(i, col, v)
                cell.alignment, cell.border = CENTER, BORDER
            wa.cell(i, 10).fill = PatternFill("solid", fgColor="D9F0D3" if c.attained else "F4CCCC")
        for j in range(1, 11):
            wa.column_dimensions[get_column_letter(j)].width = 14
        gaps = attainment.gaps()
        if gaps:
            start = 6 + len(attainment.cos)
            wa.cell(start, 1, "Action plan for COs below target").font = Font(bold=True)
            for k, g in enumerate(gaps, 1):
                wa.cell(start + k, 1, g).alignment = Alignment(wrap_text=False)

        wpo = wb.create_sheet("PO Attainment")
        wpo["A1"] = "PO / PSO attainment from this course"
        wpo["A1"].font = Font(bold=True, size=13, color=NAVY)
        wpo["A2"] = "PO attainment = sum(mapping strength x CO attainment) / sum(mapping strength)"
        wpo["A2"].font = Font(italic=True, color="555555")
        _header(wpo, 4, ["Outcome", "Title", "Mapping average", "Attainment"])
        avgs = m.averages()
        for i, o in enumerate(outcomes, 5):
            val = attainment.pos.get(o.id)
            for col, v in enumerate([o.id, o.title, avgs[o.id] if avgs[o.id] is not None else "-", val if val is not None else "-"], 1):
                c = wpo.cell(i, col, v)
                c.alignment, c.border = (WRAP if col == 2 else CENTER), BORDER
        for col, w in zip("ABCD", (9, 40, 16, 13), strict=True):
            wpo.column_dimensions[col].width = w

    out = Path(path)
    wb.save(out)
    return out
