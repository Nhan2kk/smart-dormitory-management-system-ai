"""In-memory test doubles for provider-independent unit tests."""

from collections.abc import Sequence
from typing import Any

from app.modules.rag.domain.entities.chunk import DocumentChunk, RetrievedChunk
from app.modules.rag.domain.entities.document import Document, DocumentStatus
from app.modules.rag.domain.entities.interaction import PastInteraction


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [[float(len(text)), 0.5, 1.0] for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [float(len(text)), 0.5, 1.0]


class FakeLlmProvider:
    def __init__(
        self, answer: str = "Câu trả lời có nguồn [S1].", general_question: bool = False
    ) -> None:
        self.result = answer
        self.context: str | None = None
        self.question: str | None = None
        self.general_question: str | None = None
        self.is_general = general_question
        self.rewritten: str | None = None
        self.rewrite_inputs: tuple[str, str] | None = None

    async def answer(
        self,
        question: str,
        context: str,
        response_tone: str = "friendly",
        response_language: str = "vi",
    ) -> str:
        del response_tone, response_language
        self.question = question
        self.context = context
        return self.result

    async def answer_general(
        self,
        question: str,
        response_tone: str = "friendly",
        response_language: str = "vi",
    ) -> str:
        del response_tone, response_language
        self.general_question = question
        return self.result

    async def is_general_question(self, question: str) -> bool:
        del question
        return self.is_general

    async def rewrite_question(self, history: str, question: str) -> str:
        self.rewrite_inputs = (history, question)
        return self.rewritten or question


class FakeRepository:
    def __init__(
        self,
        search_results: list[RetrievedChunk] | None = None,
        document_chunks: list[RetrievedChunk] | None = None,
    ) -> None:
        self.documents: list[Document] = []
        self.chunks: list[DocumentChunk] = []
        self.search_results = search_results or []
        # Toàn bộ đoạn của các tài liệu, dùng khi mở rộng nguồn ra trọn Điều/mục.
        self.document_chunks = document_chunks or []
        self.search_limits: list[int] = []
        self.interactions: list[dict[str, Any]] = []

    async def ping(self) -> None: ...

    async def ensure_regular_indexes(self) -> None: ...

    async def get_next_version(self, document_id: str) -> int:
        versions = [item.version for item in self.documents if item.id == document_id]
        return max(versions, default=0) + 1

    async def find_by_checksum(self, checksum: str) -> Document | None:
        return next(
            (
                item
                for item in self.documents
                if item.checksum == checksum and item.status == DocumentStatus.ACTIVE
            ),
            None,
        )

    async def create_document(self, document: Document) -> None:
        self.documents.append(document)

    async def insert_chunks(self, chunks: Sequence[DocumentChunk], filename: str) -> None:
        del filename
        self.chunks.extend(chunks)

    async def activate_version(self, document_id: str, version: int, chunk_count: int) -> None:
        del document_id, version, chunk_count

    async def mark_document_status(
        self, document_id: str, version: int, status: DocumentStatus
    ) -> None:
        del document_id, version, status

    async def delete_chunks(self, document_id: str, version: int | None = None) -> int:
        before = len(self.chunks)
        self.chunks = [
            item
            for item in self.chunks
            if not (
                item.document_id == document_id
                and (version is None or item.document_version == version)
            )
        ]
        return before - len(self.chunks)

    async def list_documents(self, limit: int, offset: int) -> tuple[list[Document], int]:
        return self.documents[offset : offset + limit], len(self.documents)

    async def soft_delete_document(self, document_id: str) -> bool:
        return any(item.id == document_id for item in self.documents)

    async def set_document_availability(self, document_id: str, enabled: bool) -> bool:
        return any(item.id == document_id for item in self.documents)

    async def search(
        self, query_vector: list[float], limit: int, num_candidates: int
    ) -> list[RetrievedChunk]:
        del query_vector, num_candidates
        self.search_limits.append(limit)
        return self.search_results[:limit]

    async def get_chunks(self, versions: Sequence[tuple[str, int]]) -> list[RetrievedChunk]:
        wanted = set(versions)
        return sorted(
            (
                chunk
                for chunk in self.document_chunks
                if (chunk.document_id, chunk.document_version) in wanted
            ),
            key=lambda chunk: chunk.position or 0,
        )

    async def save_interaction(
        self,
        conversation_id: str,
        user_id: str | None,
        question: str,
        answer: str,
        chunks: Sequence[RetrievedChunk],
        grounded: bool,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        self.interactions.append(
            {
                **(metadata or {}),
                "conversation_id": conversation_id,
                "user_id": user_id,
                "question": question,
                "answer": answer,
                "chunks": list(chunks),
                "grounded": grounded,
            }
        )
        return "interaction-1"

    async def get_recent_interactions(
        self, conversation_id: str, user_id: str | None, limit: int
    ) -> list[PastInteraction]:
        matches = [
            PastInteraction(
                question=item["question"],
                answer=item["answer"],
                intent=item.get("intent"),
                tools_used=tuple(item.get("tools_used") or ()),
                tool_authorities=item.get("tool_authorities") or {},
            )
            for item in self.interactions
            if item["conversation_id"] == conversation_id and item["user_id"] == user_id
        ]
        return matches[-limit:]

    async def add_feedback(self, interaction_id: str, rating: int, comment: str | None) -> bool:
        del interaction_id, rating, comment
        return bool(self.interactions)
