"""Validate, parse, chunk, embed and index a document version."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from app.core.constants import SUPPORTED_DOCUMENT_EXTENSIONS
from app.modules.rag.application.dto import IngestDocumentCommand
from app.modules.rag.domain.entities.chunk import DocumentChunk
from app.modules.rag.domain.entities.document import Document, DocumentStatus
from app.modules.rag.domain.exceptions import DuplicateDocumentError, UnsupportedDocumentError
from app.modules.rag.domain.ports.document_parser import DocumentParser
from app.modules.rag.domain.ports.embedding_provider import EmbeddingProvider
from app.modules.rag.domain.ports.vector_repository import VectorRepository
from app.modules.rag.domain.services.text_chunker import TextChunker


class IngestDocument:
    def __init__(
        self,
        repository: VectorRepository,
        parser: DocumentParser,
        chunker: TextChunker,
        embeddings: EmbeddingProvider,
        max_upload_size: int,
    ) -> None:
        self._repository = repository
        self._parser = parser
        self._chunker = chunker
        self._embeddings = embeddings
        self._max_upload_size = max_upload_size

    async def execute(self, command: IngestDocumentCommand) -> Document:
        suffix = Path(command.filename).suffix.lower()
        if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
            raise UnsupportedDocumentError(
                f"Phần mở rộng tài liệu không được hỗ trợ: {suffix or 'không có'}."
            )
        if not command.content or len(command.content) > self._max_upload_size:
            raise UnsupportedDocumentError(
                f"Kích thước tài liệu phải từ 1 đến {self._max_upload_size} byte."
            )

        checksum = hashlib.sha256(command.content).hexdigest()
        duplicate = await self._repository.find_by_checksum(checksum)
        if duplicate:
            raise DuplicateDocumentError(
                "Nội dung này đang tồn tại trong tài liệu "
                f"{duplicate.id}, phiên bản {duplicate.version}."
            )

        document_id = command.document_id or str(uuid4())
        version = await self._repository.get_next_version(document_id)
        pages = self._parser.parse(command.content, command.filename, command.content_type)
        parts = self._chunker.split(pages)
        # Embed kèm đường dẫn tiêu đề (Chương › Điều) để khoản ngắn vẫn mang ngữ cảnh điều khoản;
        # nội dung lưu và hiển thị vẫn là đoạn gốc.
        vectors = await self._embeddings.embed_documents(
            [f"{part.section}\n{part.text}" if part.section else part.text for part in parts]
        )
        if len(parts) != len(vectors):
            raise RuntimeError("Dịch vụ embedding trả về số lượng vector không đúng.")

        now = datetime.now(UTC)
        document = Document(
            id=document_id,
            version=version,
            filename=command.filename,
            content_type=command.content_type,
            checksum=checksum,
            size_bytes=len(command.content),
            status=DocumentStatus.PROCESSING,
            chunk_count=0,
            uploaded_by=command.uploaded_by,
            created_at=now,
            updated_at=now,
        )
        await self._repository.create_document(document)
        chunks = [
            DocumentChunk(
                id=str(uuid4()),
                document_id=document_id,
                document_version=version,
                position=index,
                content=part.text,
                embedding=vector,
                page_number=part.number,
                section=part.section,
            )
            for index, (part, vector) in enumerate(zip(parts, vectors, strict=True))
        ]
        try:
            await self._repository.insert_chunks(chunks, command.filename)
            await self._repository.activate_version(document_id, version, len(chunks))
        except Exception:
            await self._repository.delete_chunks(document_id, version)
            await self._repository.mark_document_status(document_id, version, DocumentStatus.FAILED)
            raise

        return Document(
            id=document.id,
            version=document.version,
            filename=document.filename,
            content_type=document.content_type,
            checksum=document.checksum,
            size_bytes=document.size_bytes,
            status=DocumentStatus.ACTIVE,
            chunk_count=len(chunks),
            uploaded_by=document.uploaded_by,
            created_at=document.created_at,
            updated_at=datetime.now(UTC),
        )
