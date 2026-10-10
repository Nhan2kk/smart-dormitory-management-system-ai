from io import BytesIO

import pytest
from docx import Document as DocxDocument

from app.modules.rag.domain.exceptions import UnsupportedDocumentError
from app.modules.rag.infrastructure.parsers import ParserRegistry


def test_parse_utf8_text() -> None:
    pages = ParserRegistry().parse("Nội quy ký túc xá".encode(), "rules.txt", "text/plain")
    assert pages[0].text == "Nội quy ký túc xá"


def test_reject_unknown_extension() -> None:
    with pytest.raises(UnsupportedDocumentError):
        ParserRegistry().parse(b"content", "rules.exe", "application/octet-stream")


def _docx_bytes() -> bytes:
    document = DocxDocument()
    document.add_heading("Điều 1. Giá phòng", level=1)
    document.add_paragraph("Bảng giá phòng áp dụng từ năm học 2026.")
    table = document.add_table(rows=3, cols=2)
    for row, values in zip(
        table.rows,
        [("Loại phòng", "Giá/tháng"), ("Phòng 4 người", "500.000đ"), ("Phòng 8 người", "")],
        strict=True,
    ):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    document.add_heading("Điều 2. Giờ giấc", level=1)
    document.add_paragraph("Sinh viên về trước 23 giờ.")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_table_stays_in_its_section_with_column_names() -> None:
    pages = ParserRegistry().parse(_docx_bytes(), "noi-quy.docx", "application/octet-stream")

    assert [page.section for page in pages] == ["Điều 1. Giá phòng", "Điều 2. Giờ giấc"]
    assert "Loại phòng: Phòng 4 người; Giá/tháng: 500.000đ" in pages[0].text
    # Ô trống không sinh "Giá/tháng: " rỗng.
    assert "Loại phòng: Phòng 8 người" in pages[0].text
    assert "Giá/tháng: \n" not in pages[0].text
    assert "500.000đ" not in pages[1].text


def test_single_row_table_is_joined_with_separators() -> None:
    document = DocxDocument()
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Hotline"
    table.rows[0].cells[1].text = "0909 000 000"
    buffer = BytesIO()
    document.save(buffer)

    pages = ParserRegistry().parse(buffer.getvalue(), "lien-he.docx", "application/octet-stream")

    assert pages[0].text == "Hotline | 0909 000 000"


def test_merged_cells_are_read_once_but_equal_values_are_kept() -> None:
    document = DocxDocument()
    table = document.add_table(rows=2, cols=3)
    for cell, value in zip(table.rows[0].cells, ("Khoản", "Tháng 1", "Tháng 2"), strict=True):
        cell.text = value
    table.rows[1].cells[0].text = "Tiền phòng"
    table.rows[1].cells[1].text = "500.000đ"
    table.rows[1].cells[2].text = "500.000đ"
    merged = document.add_table(rows=2, cols=2)
    merged.rows[0].cells[0].merge(merged.rows[0].cells[1]).text = "Ghi chú chung"
    merged.rows[1].cells[0].text = "Hạn"
    merged.rows[1].cells[1].text = "24 giờ"
    buffer = BytesIO()
    document.save(buffer)

    text = (
        ParserRegistry().parse(buffer.getvalue(), "bang.docx", "application/octet-stream")[0].text
    )

    assert "Khoản: Tiền phòng; Tháng 1: 500.000đ; Tháng 2: 500.000đ" in text
    assert "Ghi chú chung" in text
    assert text.count("Ghi chú chung") == 1
