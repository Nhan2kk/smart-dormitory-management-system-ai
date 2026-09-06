import pytest

from app.modules.rag.application.dto import IngestDocumentCommand
from app.modules.rag.application.use_cases.ingest_document import IngestDocument
from app.modules.rag.domain.entities.document import DocumentStatus
from app.modules.rag.domain.services.text_chunker import TextChunker
from app.modules.rag.infrastructure.parsers import ParserRegistry
from tests.fakes import FakeEmbeddingProvider, FakeRepository


@pytest.mark.asyncio
async def test_ingest_text_document() -> None:
    repository = FakeRepository()
    use_case = IngestDocument(
        repository,
        ParserRegistry(),
        TextChunker(200, 20),
        FakeEmbeddingProvider(),
        max_upload_size=10_000,
    )

    result = await use_case.execute(
        IngestDocumentCommand(
            filename="noi-quy.txt",
            content_type="text/plain",
            content=("Nội quy ký túc xá. " * 30).encode(),
            uploaded_by="admin-1",
        )
    )

    assert result.status == DocumentStatus.ACTIVE
    assert result.chunk_count == len(repository.chunks)
    assert result.chunk_count > 1
