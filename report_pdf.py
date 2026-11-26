"""Convert locally displayed ProcureGuard AI Markdown reports to downloadable PDF.

Purely presentational: no external API calls, model execution or database writes.
Uses ReportLab's bundled Bitstream Vera font for legible PDF typography.
"""
from __future__ import annotations

from io import BytesIO
from html import escape
import os
import re

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable, KeepTogether, ListFlowable, ListItem, Paragraph,
    SimpleDocTemplate, Spacer,
)

BRAND = colors.HexColor("#0E7490")
DARK = colors.HexColor("#172B3A")
MUTED = colors.HexColor("#546579")


def _register_fonts() -> None:
    """Use font files shipped with ReportLab; no project font dependency."""
    folder = os.path.join(os.path.dirname(reportlab.__file__), "fonts")
    filenames = {
        "PG-Vera": "Vera.ttf",
        "PG-Vera-Bold": "VeraBd.ttf",
        "PG-Vera-Italic": "VeraIt.ttf",
        "PG-Vera-BoldItalic": "VeraBI.ttf",
    }
    for font_name, filename in filenames.items():
        if font_name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(font_name, os.path.join(folder, filename)))
    pdfmetrics.registerFontFamily(
        "PG-Vera", normal="PG-Vera", bold="PG-Vera-Bold",
        italic="PG-Vera-Italic", boldItalic="PG-Vera-BoldItalic",
    )


def _safe_text(text: str) -> str:
    """Normalize occasional unsupported Unicode and strip unsafe control chars."""
    text = text.replace("\t", "    ").replace("\u00a0", " ")
    # Bitstream Vera doesn't cover the entire Unicode set. Retain essential text;
    # normalize decorative marks and other non-printing characters.
    changes = {"\u2192": " -> ", "\u2010": "-", "\u2011": "-",
               "\u2022": "-", "\u2713": "Yes", "\u2717": "No", "\u200b": ""}
    for old, new in changes.items():
        text = text.replace(old, new)
    return "".join(ch for ch in text if ch in "\n\r" or ord(ch) >= 32)


def _inline_html(text: str) -> str:
    """Escape arbitrary user/model text before adding a small Markdown subset."""
    text = _safe_text(text)
    tokens = re.split(r"(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\n]+\*)", text)
    converted = []
    for token in tokens:
        if token.startswith("**") and token.endswith("**"):
            converted.append("<b>" + escape(token[2:-2]) + "</b>")
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            converted.append("<i>" + escape(token[1:-1]) + "</i>")
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            converted.append('<font color="#0E7490">' + escape(token[1:-1]) + "</font>")
        else:
            converted.append(escape(token))
    return "".join(converted)


def _header_footer(canvas, doc):
    canvas.saveState()
    page_w, page_h = A4
    canvas.setStrokeColor(colors.HexColor("#D8E1E8"))
    canvas.setLineWidth(0.7)
    canvas.setFont("PG-Vera-Bold", 9)
    canvas.setFillColor(BRAND)
    canvas.drawString(19 * mm, page_h - 15 * mm, "PROCUREGUARD AI")
    canvas.line(19 * mm, page_h - 19 * mm, page_w - 19 * mm, page_h - 19 * mm)
    canvas.line(19 * mm, 18 * mm, page_w - 19 * mm, 18 * mm)
    canvas.setFont("PG-Vera", 7.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(19 * mm, 13 * mm, "AI-generated draft - verify against source documents")
    canvas.drawRightString(page_w - 19 * mm, 13 * mm, f"Page {doc.page}")
    canvas.restoreState()


def markdown_to_pdf(markdown_text: str, document_title: str) -> bytes:
    """Return a complete PDF as bytes for st.download_button.

    Input should be the cleaned report text currently displayed in Streamlit.
    No source files or database rows are changed.
    """
    if not isinstance(markdown_text, str) or not markdown_text.strip():
        raise ValueError("Cannot generate a PDF from an empty document.")
    if not isinstance(document_title, str) or not document_title.strip():
        raise ValueError("A PDF document title is required.")
    if len(markdown_text) > 1_000_000:
        raise ValueError("This document is too large to export as PDF.")

    _register_fonts()
    styles = {
        "title": ParagraphStyle("pg_title", fontName="PG-Vera-Bold", fontSize=18,
                                leading=24, textColor=DARK, spaceAfter=8),
        "note": ParagraphStyle("pg_note", fontName="PG-Vera", fontSize=8.5,
                               leading=13, textColor=MUTED, spaceAfter=18),
        "body": ParagraphStyle("pg_body", fontName="PG-Vera", fontSize=9.25,
                               leading=15.5, textColor=DARK, spaceAfter=8,
                               alignment=TA_LEFT, splitLongWords=True),
        "bullet": ParagraphStyle("pg_bullet", fontName="PG-Vera", fontSize=9.25,
                                 leading=15.5, textColor=DARK, leftIndent=13,
                                 firstLineIndent=-10, spaceAfter=5, splitLongWords=True),
        "h1": ParagraphStyle("pg_h1", fontName="PG-Vera-Bold", fontSize=13.5,
                             leading=18, textColor=BRAND, spaceBefore=15, spaceAfter=8,
                             keepWithNext=True),
        "h2": ParagraphStyle("pg_h2", fontName="PG-Vera-Bold", fontSize=11.5,
                             leading=16, textColor=DARK, spaceBefore=13, spaceAfter=7,
                             keepWithNext=True),
        "h3": ParagraphStyle("pg_h3", fontName="PG-Vera-Bold", fontSize=10,
                             leading=14.5, textColor=DARK, spaceBefore=10, spaceAfter=6,
                             keepWithNext=True),
    }

    story = [
        Paragraph(escape(_safe_text(document_title)), styles["title"]),
        Paragraph("For review only | Not a verified fraud finding", styles["note"]),
    ]
    pending = []

    def flush() -> None:
        if pending:
            joined = " ".join(line.strip() for line in pending if line.strip())
            if joined:
                story.append(Paragraph(_inline_html(joined), styles["body"]))
            pending.clear()

    for original_line in markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = original_line.strip()
        if not line:
            flush()
            continue
        if re.fullmatch(r"(?:---+|\*\*\*+|___+)", line):
            flush()
            story.append(Spacer(1, 7))
            story.append(HRFlowable(width="100%", thickness=0.45,
                                    color=colors.HexColor("#D8E1E8")))
            story.append(Spacer(1, 7))
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            flush()
            tier = "h1" if len(heading.group(1)) <= 2 else "h2" if len(heading.group(1)) == 3 else "h3"
            story.append(Paragraph(_inline_html(heading.group(2)), styles[tier]))
            continue
        bullet = re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)(.+)$", line)
        if bullet:
            flush()
            # Keep the numbering if it was supplied; plain dot for bullets.
            marker = re.match(r"^(\d+[.)])\s+", line)
            prefix = marker.group(1) if marker else "\u2022"
            story.append(Paragraph(
                escape(prefix) + "  " + _inline_html(bullet.group(1)), styles["bullet"]
            ))
            continue
        # Markdown hard line break (two spaces) or a metadata key-value line.
        if original_line.endswith("  ") or re.match(r"^\*\*[^*]+:\*\*", line):
            flush()
            story.append(Paragraph(_inline_html(line), styles["body"]))
        else:
            pending.append(line)
    flush()

    buffer = BytesIO()
    pdf = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=19 * mm, leftMargin=19 * mm,
        topMargin=26 * mm, bottomMargin=25 * mm,
        title=f"ProcureGuard AI - {document_title}",
        author="ProcureGuard AI",
    )
    pdf.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buffer.getvalue()
