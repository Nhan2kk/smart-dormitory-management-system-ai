"""Safe parser selection based on supported document extensions."""

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document as DocxDocument
from docx.table import Table
from pypdf import PdfReader

from app.modules.rag.domain.entities.chunk import ParsedPage
from app.modules.rag.domain.exceptions import EmptyDocumentError, UnsupportedDocumentError


class ParserRegistry:
    _MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024

    def parse(self, content: bytes, filename: str, content_type: str) -> list[ParsedPage]:
        del content_type  # Extension and file signature are checked by each parser.
        suffix = Path(filename).suffix.lower()
        try:
            if suffix == ".pdf":
                pages = self._parse_pdf(content)
            elif suffix == ".docx":
                pages = self._parse_docx(content)
            elif suffix in {".txt", ".md"}:
                pages = self._parse_text(content)
            else:
                raise UnsupportedDocumentError(
                    f"Loại tài liệu không được hỗ trợ: {suffix or 'không có'}."
                )
        except (UnsupportedDocumentError, EmptyDocumentError):
            raise
        except Exception as exc:
            raise UnsupportedDocumentError("Không thể đọc nội dung tài liệu đã tải lên.") from exc

        if not pages or not any(page.text.strip() for page in pages):
            raise EmptyDocumentError("Tài liệu không chứa văn bản có thể trích xuất.")
        return pages

    @staticmethod
    def _parse_pdf(content: bytes) -> list[ParsedPage]:
        if not content.startswith(b"%PDF"):
            raise UnsupportedDocumentError("Tệp không có định dạng PDF hợp lệ.")
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise UnsupportedDocumentError("Không hỗ trợ tệp PDF được mã hóa.")
        return [
            ParsedPage(number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]

    @staticmethod
    def _parse_docx(content: bytes) -> list[ParsedPage]:
        if not content.startswith(b"PK"):
            raise UnsupportedDocumentError("Tệp không có định dạng DOCX hợp lệ.")
        try:
            with ZipFile(BytesIO(content)) as archive:
                uncompressed_size = sum(item.file_size for item in archive.infolist())
        except BadZipFile as exc:
            raise UnsupportedDocumentError("Cấu trúc tệp DOCX không hợp lệ.") from exc
        if uncompressed_size > ParserRegistry._MAX_DOCX_UNCOMPRESSED_BYTES:
            raise UnsupportedDocumentError("Tệp DOCX vượt quá giới hạn xử lý an toàn.")

        document = DocxDocument(BytesIO(content))
        pages: list[ParsedPage] = []
        blocks: list[str] = []
        current_section: str | None = None

        def flush_section() -> None:
            if blocks:
                pages.append(
                    ParsedPage(
                        number=None,
                        text="\n\n".join(blocks),
                        section=current_section,
                    )
                )
                blocks.clear()

        # Duyệt đoạn văn và bảng theo đúng thứ tự trong tài liệu: bảng phải nằm trong mục chứa nó,
        # nếu không (vd. bảng giá, bảng mức phạt) sẽ bị gắn nhầm vào mục cuối cùng.
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                blocks.extend(ParserRegistry._table_rows(block))
                continue
            value = block.text.strip()
            if not value:
                continue
            if block.style and block.style.name.lower().startswith("heading"):
                flush_section()
                current_section = value
            blocks.append(value)
        flush_section()
        return pages

    @staticmethod
    def _table_rows(table: Table) -> list[str]:
        """Mỗi dòng bảng thành một đoạn tự hiểu được, ghép tên cột từ dòng tiêu đề.

        "Loại phòng: Phòng 4 người; Giá/tháng: 500.000đ" tìm kiếm và trích dẫn tốt hơn
        "Phòng 4 người | 500.000đ" vì đoạn đứng riêng vẫn biết từng giá trị là gì.
        """
        rows: list[list[str]] = []
        for row in table.rows:
            values: list[str] = []
            seen_cells: set[int] = set()
            for cell in row.cells:
                # Ô gộp (merge) được python-docx trả lặp lại cho từng cột nó chiếm, cùng một phần
                # tử XML: chỉ lấy một lần. Hai ô khác nhau có cùng giá trị vẫn được giữ.
                if id(cell._tc) in seen_cells:
                    continue
                seen_cells.add(id(cell._tc))
                values.append(" ".join(cell.text.split()))
            if any(values):
                rows.append(values)
        if not rows:
            return []
        header, body = rows[0], rows[1:]
        if not body or len(header) < 2 or not all(header):
            return [" | ".join(value for value in row if value) for row in rows]
        lines: list[str] = []
        for row in body:
            if len(row) != len(header):
                lines.append(" | ".join(value for value in row if value))
                continue
            pairs = [f"{name}: {value}" for name, value in zip(header, row, strict=True) if value]
            if pairs:
                lines.append("; ".join(pairs))
        return lines

    @staticmethod
    def _parse_text(content: bytes) -> list[ParsedPage]:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedDocumentError("Tệp văn bản phải sử dụng mã hóa UTF-8.") from exc
        return [ParsedPage(number=None, text=text)]
