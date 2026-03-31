from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


def _register_chinese_font() -> str:
    font_candidates = [
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
    ]
    for font_path in font_candidates:
        if Path(font_path).exists():
            try:
                pdfmetrics.registerFont(TTFont("ChineseFont", font_path))
                return "ChineseFont"
            except Exception:
                continue
    return "Helvetica"


def export_to_pdf(lines: Iterable[str]) -> BytesIO:
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    font_name = _register_chinese_font()
    c.setFont(font_name, 11)

    width, height = letter
    y = height - 45
    for line in lines:
        if y < 40:
            c.showPage()
            c.setFont(font_name, 11)
            y = height - 45
        c.drawString(36, y, str(line)[:110])
        y -= 16
    c.save()
    buffer.seek(0)
    return buffer


def export_to_word(lines: Iterable[str]) -> BytesIO:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(11)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    highlight_keywords = ["故障现象", "可能原因", "维修步骤", "注意事项", "检索依据", "建议置信度"]
    for line in lines:
        paragraph = doc.add_paragraph()
        run = paragraph.add_run(str(line))
        if any(keyword in str(line) for keyword in highlight_keywords):
            run.bold = True
        paragraph.paragraph_format.space_after = Pt(6)

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
