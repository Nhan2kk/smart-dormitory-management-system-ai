"""Document and document-version entities."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class DocumentStatus(StrEnum):
    PROCESSING = "PROCESSING"
    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    FAILED = "FAILED"
    DELETED = "DELETED"


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    version: int
    filename: str
    content_type: str
    checksum: str
    size_bytes: int
    status: DocumentStatus
    chunk_count: int
    uploaded_by: str | None
    created_at: datetime
    updated_at: datetime
