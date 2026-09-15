"""Versioned request and response schemas for RAG endpoints."""

from dataclasses import asdict
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.modules.rag.domain.entities.answer import RagAnswer
from app.modules.rag.domain.entities.document import Document, DocumentStatus


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=2000)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=100)
    user_id: str | None = Field(default=None, min_length=1, max_length=100)
    response_tone: Literal["friendly", "concise", "formal"] = "friendly"
    response_language: Literal["vi", "en"] = "vi"
    allow_out_of_scope: bool = False
    use_regulations: bool = True

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Câu hỏi không được để trống")
        return value


class CitationResponse(BaseModel):
    source_id: str
    document_id: str
    document_version: int
    filename: str
    excerpt: str
    score: float
    page_number: int | None
    section: str | None


class ChatResponse(BaseModel):
    interaction_id: str
    conversation_id: str
    answer: str
    citations: list[CitationResponse]
    grounded: bool
    out_of_scope_answer: bool = False

    @classmethod
    def from_entity(cls, entity: RagAnswer) -> "ChatResponse":
        return cls(
            interaction_id=entity.interaction_id,
            conversation_id=entity.conversation_id,
            answer=entity.answer,
            citations=[CitationResponse(**asdict(citation)) for citation in entity.citations],
            grounded=entity.grounded,
            out_of_scope_answer=entity.out_of_scope_answer,
        )


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    rating: int = Field(ge=1, le=5)
    comment: str | None = Field(default=None, max_length=1000)


class DocumentResponse(BaseModel):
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

    @classmethod
    def from_entity(cls, entity: Document) -> "DocumentResponse":
        return cls(**asdict(entity))


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class DocumentAvailabilityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str | None = None
