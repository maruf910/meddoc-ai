"""PDF rendering for lab reports and claim forms (ReportLab).

Three lab layouts are generated on purpose, because real labs do not agree on
format and OCR accuracy differs a lot between them:

  ``plain``       free-text lines, no rules, no columns
  ``table``       a bordered grid of rows
  ``two_column``  label on the left, value on the right, tab-like spacing

Claim forms always use a bordered table, which is what insurers actually send.

The renderers write a PDF *and* return the plain text that the document
"contains", so the truth files can record what a perfect OCR run should have
produced (used to compute CER in M2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from meddoc.datagen.schemas import ClaimForm, LabReport, LabResult

PAGE_SIZE = A4
MARGIN = 18 * mm

_HOSPITAL = "Emirates General Diagnostics Laboratory"
_CLAIMER = "Sahala Health Insurance Company"

# The lab footer. Defined once and used for BOTH the drawn PDF and the ideal
# text, so the two can never drift apart (a drifted ideal text silently
# inflates CER, because OCR output becomes "insertions").
_LAB_FOOTER = "Electronically verified. Results released by the laboratory director."
_LAB_FOOTER_NOTE = (
    "All results are reported in SI units unless otherwise stated. Reference ranges are "
    "derived from the laboratory's current analytical method and apply to adults aged "
    "18 years and over. Pediatric reference intervals differ and are not covered by this "
    "report. Please contact the laboratory on +971 4 000 0000 with any query that relates "
    "to patient identification, sample integrity or the interpretation of a result."
)
_LAB_FOOTER_AUTH = (
    "Authorised by: Dr. H. Al Mansouri, Consultant Pathologist & Laboratory Director. "
    "Reviewed by: S. Kulkarni, Senior Biomedical Scientist."
)


@dataclass
class RenderedDocument:
    """A rendered document plus the exact text a perfect OCR pass should see."""

    pdf_path: Path
    text: str


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
            spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "Section",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            alignment=TA_LEFT,
        ),
        "cell": ParagraphStyle(
            "Cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
        ),
        "cell_bold": ParagraphStyle(
            "CellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
        ),
    }


def _fmt_value(result: LabResult) -> str:
    """Format a numeric value the way a lab sheet would."""
    if result.unit == "":
        return "Negative" if result.value == 0 else str(result.value)
    if float(result.value).is_integer():
        return f"{int(result.value)}"
    return f"{result.value:g}"


def _lab_table(
    rows: list[list[object]],
    styles: dict[str, ParagraphStyle],
    col_widths: list[float] | None = None,
) -> Table:
    data: list[list[object]] = []
    for row in rows:
        data.append(
            [
                cell if isinstance(cell, Paragraph) else Paragraph(str(cell), styles["cell"])
                for cell in row
            ]
        )

    widths = col_widths or [52 * mm, 32 * mm, 24 * mm, 18 * mm, 30 * mm]
    table = Table(data, colWidths=widths)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#888888")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _lab_plain(results: list[LabResult]) -> list[str]:
    """Free-text layout: one line per test."""
    lines = []
    for result in results:
        unit = f" {result.unit}" if result.unit else ""
        lines.append(f"{result.test}: {_fmt_value(result)}{unit}   Flag: {result.flag}")
    return lines


def _lab_two_column(results: list[LabResult]) -> list[str]:
    """Label on the left, value right-aligned by padding."""
    lines = []
    for result in results:
        unit = f" {result.unit}" if result.unit else ""
        left = f"{result.test}"
        right = f"{_fmt_value(result)}{unit}  [{result.flag}]"
        padding = max(1, 44 - len(left))
        lines.append(f"{left}{' ' * padding}{right}")
    return lines


def render_lab_report(report: LabReport, out_path: Path) -> RenderedDocument:
    """Render a lab report PDF. Returns the path and its ideal plain text."""
    styles = _styles()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    story: list[object] = [
        Paragraph(_HOSPITAL, styles["title"]),
        Paragraph("Department of Pathology &amp; Clinical Chemistry", styles["subtitle"]),
        Spacer(1, 3 * mm),
    ]

    header_rows = [
        ["Patient", report.patient, "MRN", report.mrn],
        ["Report Date", report.report_date.isoformat(), "Ordering Provider", report.provider],
    ]
    header_table = Table(header_rows, colWidths=[24 * mm, 52 * mm, 28 * mm, 52 * mm])
    header_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("RESULTS", styles["section"]))

    text_lines: list[str] = []

    if report.layout == "table":
        rows: list[list[object]] = [["Test", "Result", "Unit", "Flag", "Reference Range"]]
        text_lines: list[str] = ["Test Result Unit Flag Reference Range"]
        for result in report.results:
            ref = ""
            if result.reference_low is not None and result.reference_high is not None:
                ref = f"{result.reference_low:g} - {result.reference_high:g}"
            rows.append(
                [
                    result.test,
                    _fmt_value(result),
                    result.unit or "-",
                    result.flag,
                    ref,
                ]
            )
            # The ideal text must mirror exactly what is drawn on the page,
            # including the header row and the reference-range column.
            text_lines.append(
                f"{result.test} {_fmt_value(result)} {result.unit or '-'} {result.flag} {ref}"
            )
        story.append(_lab_table(rows, styles))
    elif report.layout == "two_column":
        lines = _lab_two_column(report.results)
        for line in lines:
            story.append(Paragraph(line.replace(" ", "&nbsp;"), styles["body"]))
        text_lines = [line.strip() for line in lines]
    else:  # plain
        lines = _lab_plain(report.results)
        for line in lines:
            story.append(Paragraph(line.replace("  ", "&nbsp;&nbsp;"), styles["body"]))
        text_lines = lines

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(_LAB_FOOTER, styles["subtitle"]))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(_LAB_FOOTER_NOTE.replace("&", "&amp;"), styles["body"]))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(_LAB_FOOTER_AUTH.replace("&", "&amp;"), styles["body"]))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=PAGE_SIZE,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"Lab Report {report.doc_id}",
        author=_HOSPITAL,
    )
    doc.build(story)

    full_text = "\n".join(
        [
            _HOSPITAL,
            "Department of Pathology & Clinical Chemistry",
            f"Patient: {report.patient}",
            f"MRN: {report.mrn}",
            f"Report Date: {report.report_date.isoformat()}",
            f"Ordering Provider: {report.provider}",
            "RESULTS",
            *text_lines,
            _LAB_FOOTER,
            _LAB_FOOTER_NOTE,
            _LAB_FOOTER_AUTH,
        ]
    )
    return RenderedDocument(pdf_path=out_path, text=full_text)


def render_claim_form(claim: ClaimForm, out_path: Path) -> RenderedDocument:
    """Render a claim form PDF. Returns the path and its ideal plain text."""
    styles = _styles()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    story: list[object] = [
        Paragraph(_CLAIMER, styles["title"]),
        Paragraph("Outpatient Claim Form &nbsp;&mdash;&nbsp; Member Copy", styles["subtitle"]),
        Spacer(1, 3 * mm),
    ]

    header_rows = [
        ["Claim ID", claim.claim_id, "Claim Date", claim.claim_date.isoformat()],
        ["Member Name", claim.patient, "Member ID", claim.member_id],
        ["Provider", claim.provider, "", ""],
    ]
    header_table = Table(header_rows, colWidths=[24 * mm, 60 * mm, 22 * mm, 50 * mm])
    header_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("SPAN", (1, 2), (3, 2)),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("DIAGNOSIS", styles["section"]))
    story.append(Paragraph(claim.diagnosis_text, styles["body"]))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("BILLED ITEMS", styles["section"]))

    rows: list[list[object]] = [["Item Code", "Description", "Amount (AED)"]]
    for item in claim.billed_items:
        rows.append([item.code, item.name, f"{item.amount:.2f}"])

    billed_table = _lab_table(rows, styles, col_widths=[30 * mm, 86 * mm, 40 * mm])
    story.append(billed_table)
    story.append(Spacer(1, 4 * mm))

    total = sum(item.amount for item in claim.billed_items)
    story.append(Paragraph(f"Total Claim Amount (AED): {total:.2f}", styles["body"]))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=PAGE_SIZE,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=f"Claim {claim.claim_id}",
        author=_CLAIMER,
    )
    doc.build(story)

    text_lines = [
        f"Claim ID: {claim.claim_id}",
        f"Claim Date: {claim.claim_date.isoformat()}",
        f"Member Name: {claim.patient}",
        f"Member ID: {claim.member_id}",
        f"Provider: {claim.provider}",
        "DIAGNOSIS",
        claim.diagnosis_text,
        "BILLED ITEMS",
        "Item Code Description Amount (AED)",
        *[f"{i.code} {i.name} {i.amount:.2f}" for i in claim.billed_items],
        f"Total Claim Amount (AED): {total:.2f}",
    ]
    full_text = "\n".join([_CLAIMER, "Outpatient Claim Form - Member Copy", *text_lines])
    return RenderedDocument(pdf_path=out_path, text=full_text)
