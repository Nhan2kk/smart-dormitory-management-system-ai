"""Indexed text chunk entity and metadata."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class ParsedPage:
    number: int | None
    text: str
    section: str | None = None


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    id: str
    document_id: str
    document_version: int
    position: int
    content: str
    embedding: list[float]
    page_number: int | None = None
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    id: str
    document_id: str
    document_version: int
    filename: str
    content: str
    score: float
    page_number: int | None = None
    section: str | None = None
    position: int | None = None


@dataclass(frozen=True, slots=True)
class ContextSource:
    """Một nguồn đưa cho LLM: trọn Điều/mục chứa đoạn tìm được (hoặc các đoạn liền kề).

    ``excerpt`` là đoạn khớp nhất để hiển thị trích dẫn; ``content`` là toàn bộ ngữ cảnh.
    """

    document_id: str
    document_version: int
    filename: str
    content: str
    excerpt: str
    score: float
    page_number: int | None = None
    section: str | None = None
