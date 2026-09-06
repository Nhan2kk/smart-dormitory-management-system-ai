import pytest

from app.modules.rag.domain.exceptions import UnsupportedDocumentError
from app.modules.rag.infrastructure.parsers import ParserRegistry


def test_parse_utf8_text() -> None:
    pages = ParserRegistry().parse("Nội quy ký túc xá".encode(), "rules.txt", "text/plain")
    assert pages[0].text == "Nội quy ký túc xá"


def test_reject_unknown_extension() -> None:
    with pytest.raises(UnsupportedDocumentError):
        ParserRegistry().parse(b"content", "rules.exe", "application/octet-stream")
