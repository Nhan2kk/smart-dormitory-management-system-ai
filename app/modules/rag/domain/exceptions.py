"""RAG-specific domain exceptions."""

from app.core.exceptions import ConflictError, NotFoundError, ValidationError


class UnsupportedDocumentError(ValidationError):
    code = "unsupported_document"


class EmptyDocumentError(ValidationError):
    code = "empty_document"


class DocumentNotFoundError(NotFoundError):
    code = "document_not_found"


class DuplicateDocumentError(ConflictError):
    code = "duplicate_document"
