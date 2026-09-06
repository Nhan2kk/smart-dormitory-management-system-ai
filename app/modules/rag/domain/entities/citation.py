"""Answer citation entity."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Citation:
    source_id: str
    document_id: str
    document_version: int
    filename: str
    excerpt: str
    score: float
    page_number: int | None = None
    section: str | None = None
