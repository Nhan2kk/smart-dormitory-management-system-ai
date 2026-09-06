"""Document parsing port."""

from typing import Protocol

from app.modules.rag.domain.entities.chunk import ParsedPage


class DocumentParser(Protocol):
    def parse(self, content: bytes, filename: str, content_type: str) -> list[ParsedPage]: ...
