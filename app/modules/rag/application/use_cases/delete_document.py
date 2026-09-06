"""Remove a document and all indexed chunks safely."""

from app.modules.rag.domain.exceptions import DocumentNotFoundError
from app.modules.rag.domain.ports.vector_repository import VectorRepository


class DeleteDocument:
    def __init__(self, repository: VectorRepository) -> None:
        self._repository = repository

    async def execute(self, document_id: str) -> None:
        if not await self._repository.soft_delete_document(document_id):
            raise DocumentNotFoundError(f"Không tìm thấy tài liệu có mã {document_id}.")
