"""Application-level input and output data transfer objects."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IngestDocumentCommand:
    filename: str
    content_type: str
    content: bytes
    document_id: str | None = None
    uploaded_by: str | None = None


@dataclass(frozen=True, slots=True)
class AskQuestionCommand:
    question: str
    conversation_id: str | None = None
    user_id: str | None = None
    response_tone: str = "friendly"
    response_language: str = "vi"
    allow_out_of_scope: bool = False
    use_regulations: bool = True
