"""List indexed document versions."""

from app.modules.rag.domain.entities.document import Document
from app.modules.rag.domain.ports.vector_repository import VectorRepository


class ListDocuments:
    def __init__(self, repository: VectorRepository) -> None:
        self._repository = repository

    async def execute(self, limit: int, offset: int) -> tuple[list[Document], int]:
        return await self._repository.list_documents(limit, offset)
