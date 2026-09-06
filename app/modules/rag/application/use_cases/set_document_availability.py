"""Enable or disable a document in RAG retrieval without deleting its vectors."""

from app.modules.rag.domain.exceptions import DocumentNotFoundError
from app.modules.rag.domain.ports.vector_repository import VectorRepository


class SetDocumentAvailability:
    def __init__(self, repository: VectorRepository) -> None:
        self._repository = repository

    async def execute(self, document_id: str, enabled: bool) -> None:
        if not await self._repository.set_document_availability(document_id, enabled):
            raise DocumentNotFoundError(f"Không tìm thấy tài liệu có mã {document_id}.")
