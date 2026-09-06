"""Safe parser selection based on supported document extensions."""

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document as DocxDocument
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

        for paragraph in document.paragraphs:
            value = paragraph.text.strip()
            if not value:
                continue
            if paragraph.style and paragraph.style.name.lower().startswith("heading"):
                flush_section()
                current_section = value
                blocks.append(value)
            else:
                blocks.append(value)
        for table in document.tables:
            for row in table.rows:
                values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if values:
                    blocks.append(" | ".join(values))
        flush_section()
        return pages

    @staticmethod
    def _parse_text(content: bytes) -> list[ParsedPage]:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedDocumentError("Tệp văn bản phải sử dụng mã hóa UTF-8.") from exc
        return [ParsedPage(number=None, text=text)]
