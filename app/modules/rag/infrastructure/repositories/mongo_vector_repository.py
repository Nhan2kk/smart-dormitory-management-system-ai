"""MongoDB Atlas persistence and Vector Search adapter."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient
from pymongo.errors import PyMongoError

from app.core.exceptions import ExternalServiceError
from app.modules.rag.domain.entities.chunk import DocumentChunk, RetrievedChunk
from app.modules.rag.domain.entities.document import Document, DocumentStatus
from app.modules.rag.domain.entities.interaction import PastInteraction


class MongoVectorRepository:
    def __init__(
        self, client: AsyncMongoClient[Any], database_name: str, vector_index: str
    ) -> None:
        self._client = client
        self._database = client[database_name]
        self._documents = self._database["documents"]
        self._chunks = self._database["document_chunks"]
        self._interactions = self._database["interactions"]
        self._vector_index = vector_index

    async def ping(self) -> None:
        await self._database.command("ping")

    async def ensure_regular_indexes(self) -> None:
        await self._documents.create_index(
            [("document_id", ASCENDING), ("version", DESCENDING)],
            unique=True,
            name="uq_document_version",
        )
        await self._documents.create_index(
            [("checksum", ASCENDING), ("status", ASCENDING)], name="ix_checksum_status"
        )
        await self._chunks.create_index(
            [("document_id", ASCENDING), ("document_version", ASCENDING)],
            name="ix_chunk_document_version",
        )
        await self._interactions.create_index(
            [("conversation_id", ASCENDING), ("created_at", DESCENDING)],
            name="ix_interaction_conversation",
        )
        await self._interactions.create_index(
            [("interaction_id", ASCENDING)], unique=True, name="uq_interaction_id"
        )
        # Lịch sử chat theo người dùng: server Spring đọc trực tiếp collection này (cùng database)
        # để liệt kê cuộc trò chuyện và tin nhắn cho web/mobile.
        await self._interactions.create_index(
            [("user_id", ASCENDING), ("conversation_id", ASCENDING), ("created_at", DESCENDING)],
            name="ix_interaction_user_conversation",
        )

    async def get_next_version(self, document_id: str) -> int:
        latest = await self._documents.find_one(
            {"document_id": document_id}, projection={"version": 1}, sort=[("version", DESCENDING)]
        )
        return int(latest["version"]) + 1 if latest else 1

    async def find_by_checksum(self, checksum: str) -> Document | None:
        item = await self._documents.find_one(
            {"checksum": checksum, "status": DocumentStatus.ACTIVE.value}
        )
        return self._to_document(item) if item else None

    async def create_document(self, document: Document) -> None:
        await self._documents.insert_one(self._from_document(document))

    async def insert_chunks(self, chunks: Sequence[DocumentChunk], filename: str) -> None:
        if not chunks:
            return
        now = datetime.now(UTC)
        await self._chunks.insert_many(
            [
                {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "document_version": chunk.document_version,
                    "position": chunk.position,
                    "filename": filename,
                    "content": chunk.content,
                    "gemini_embedding": chunk.embedding,
                    "page_number": chunk.page_number,
                    "section": chunk.section,
                    "metadata": chunk.metadata,
                    "status": DocumentStatus.PROCESSING.value,
                    "created_at": now,
                }
                for chunk in chunks
            ],
            ordered=True,
        )

    async def activate_version(self, document_id: str, version: int, chunk_count: int) -> None:
        now = datetime.now(UTC)
        await self._documents.update_one(
            {"document_id": document_id, "version": version},
            {
                "$set": {
                    "status": DocumentStatus.ACTIVE.value,
                    "chunk_count": chunk_count,
                    "updated_at": now,
                }
            },
        )
        await self._chunks.update_many(
            {"document_id": document_id, "document_version": version},
            {"$set": {"status": DocumentStatus.ACTIVE.value}},
        )
        await self._documents.update_many(
            {
                "document_id": document_id,
                "version": {"$ne": version},
                "status": DocumentStatus.ACTIVE.value,
            },
            {"$set": {"status": DocumentStatus.INACTIVE.value, "updated_at": now}},
        )
        await self._chunks.update_many(
            {
                "document_id": document_id,
                "document_version": {"$ne": version},
                "status": DocumentStatus.ACTIVE.value,
            },
            {"$set": {"status": DocumentStatus.INACTIVE.value}},
        )

    async def mark_document_status(
        self, document_id: str, version: int, status: DocumentStatus
    ) -> None:
        await self._documents.update_one(
            {"document_id": document_id, "version": version},
            {"$set": {"status": status.value, "updated_at": datetime.now(UTC)}},
        )

    async def delete_chunks(self, document_id: str, version: int | None = None) -> int:
        query: dict[str, Any] = {"document_id": document_id}
        if version is not None:
            query["document_version"] = version
        result = await self._chunks.delete_many(query)
        return int(result.deleted_count)

    async def list_documents(self, limit: int, offset: int) -> tuple[list[Document], int]:
        query = {"status": {"$ne": DocumentStatus.DELETED.value}}
        total = await self._documents.count_documents(query)
        cursor = (
            self._documents.find(query).sort("created_at", DESCENDING).skip(offset).limit(limit)
        )
        documents = [self._to_document(item) async for item in cursor]
        return documents, int(total)

    async def soft_delete_document(self, document_id: str) -> bool:
        now = datetime.now(UTC)
        await self._chunks.update_many(
            {"document_id": document_id},
            {"$set": {"status": DocumentStatus.DELETED.value}},
        )
        result = await self._documents.update_many(
            {"document_id": document_id, "status": {"$ne": DocumentStatus.DELETED.value}},
            {"$set": {"status": DocumentStatus.DELETED.value, "updated_at": now}},
        )
        await self._chunks.delete_many({"document_id": document_id})
        return result.modified_count > 0

    async def set_document_availability(self, document_id: str, enabled: bool) -> bool:
        latest = await self._documents.find_one(
            {"document_id": document_id, "status": {"$ne": DocumentStatus.DELETED.value}},
            projection={"version": 1},
            sort=[("version", DESCENDING)],
        )
        if not latest:
            return False

        now = datetime.now(UTC)
        await self._documents.update_many(
            {"document_id": document_id, "status": {"$ne": DocumentStatus.DELETED.value}},
            {"$set": {"status": DocumentStatus.INACTIVE.value, "updated_at": now}},
        )
        await self._chunks.update_many(
            {"document_id": document_id},
            {"$set": {"status": DocumentStatus.INACTIVE.value}},
        )
        if enabled:
            version = int(latest["version"])
            await self._documents.update_one(
                {"document_id": document_id, "version": version},
                {"$set": {"status": DocumentStatus.ACTIVE.value, "updated_at": now}},
            )
            await self._chunks.update_many(
                {"document_id": document_id, "document_version": version},
                {"$set": {"status": DocumentStatus.ACTIVE.value}},
            )
        return True

    async def search(
        self, query_vector: list[float], limit: int, num_candidates: int
    ) -> list[RetrievedChunk]:
        pipeline: list[dict[str, Any]] = [
            {
                "$vectorSearch": {
                    "index": self._vector_index,
                    "path": "gemini_embedding",
                    "queryVector": query_vector,
                    "numCandidates": max(num_candidates, limit),
                    "limit": limit,
                    "filter": {"status": DocumentStatus.ACTIVE.value},
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "chunk_id": 1,
                    "document_id": 1,
                    "document_version": 1,
                    "filename": 1,
                    "content": 1,
                    "page_number": 1,
                    "section": 1,
                    "position": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        try:
            cursor = await self._chunks.aggregate(pipeline)
            return [
                RetrievedChunk(
                    id=item["chunk_id"],
                    document_id=item["document_id"],
                    document_version=item["document_version"],
                    filename=item["filename"],
                    content=item["content"],
                    score=float(item.get("score", 0.0)),
                    page_number=item.get("page_number"),
                    section=item.get("section"),
                    position=item.get("position"),
                )
                async for item in cursor
            ]
        except PyMongoError as exc:
            raise ExternalServiceError(
                "Tìm kiếm vector thất bại; hãy kiểm tra Atlas Vector Search index."
            ) from exc

    async def get_chunks(self, versions: Sequence[tuple[str, int]]) -> list[RetrievedChunk]:
        if not versions:
            return []
        query = {
            "status": DocumentStatus.ACTIVE.value,
            "$or": [
                {"document_id": document_id, "document_version": version}
                for document_id, version in versions
            ],
        }
        projection = {
            "_id": 0,
            "chunk_id": 1,
            "document_id": 1,
            "document_version": 1,
            "filename": 1,
            "content": 1,
            "page_number": 1,
            "section": 1,
            "position": 1,
        }
        try:
            cursor = self._chunks.find(query, projection).sort("position", ASCENDING)
            return [
                RetrievedChunk(
                    id=item["chunk_id"],
                    document_id=item["document_id"],
                    document_version=item["document_version"],
                    filename=item["filename"],
                    content=item["content"],
                    score=0.0,
                    page_number=item.get("page_number"),
                    section=item.get("section"),
                    position=item.get("position"),
                )
                async for item in cursor
            ]
        except PyMongoError as exc:
            raise ExternalServiceError("Không đọc được các đoạn tài liệu liên quan.") from exc

    async def get_recent_interactions(
        self, conversation_id: str, user_id: str | None, limit: int
    ) -> list[PastInteraction]:
        query: dict[str, Any] = {"conversation_id": conversation_id, "user_id": user_id}
        cursor = (
            self._interactions.find(
                query,
                {"question": 1, "answer": 1, "intent": 1, "tools_used": 1, "tool_authorities": 1},
            )
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        interactions = [
            PastInteraction(
                question=item["question"],
                answer=item["answer"],
                intent=item.get("intent"),
                tools_used=tuple(item.get("tools_used") or ()),
                tool_authorities=item.get("tool_authorities") or {},
            )
            async for item in cursor
        ]
        return list(reversed(interactions))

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
        interaction_id = str(uuid4())
        await self._interactions.insert_one(
            {
                **(metadata or {}),
                "interaction_id": interaction_id,
                "conversation_id": conversation_id,
                "user_id": user_id,
                "question": question,
                "answer": answer,
                "grounded": grounded,
                "retrieved_context": [
                    {
                        "chunk_id": chunk.id,
                        "document_id": chunk.document_id,
                        "document_version": chunk.document_version,
                        "score": chunk.score,
                    }
                    for chunk in chunks
                ],
                "feedback": None,
                "created_at": datetime.now(UTC),
            }
        )
        return interaction_id

    async def add_feedback(self, interaction_id: str, rating: int, comment: str | None) -> bool:
        result = await self._interactions.update_one(
            {"interaction_id": interaction_id},
            {
                "$set": {
                    "feedback": {
                        "rating": rating,
                        "comment": comment,
                        "created_at": datetime.now(UTC),
                    }
                }
            },
        )
        return result.matched_count > 0

    @staticmethod
    def _from_document(document: Document) -> dict[str, Any]:
        return {
            "document_id": document.id,
            "version": document.version,
            "filename": document.filename,
            "content_type": document.content_type,
            "checksum": document.checksum,
            "size_bytes": document.size_bytes,
            "status": document.status.value,
            "chunk_count": document.chunk_count,
            "uploaded_by": document.uploaded_by,
            "created_at": document.created_at,
            "updated_at": document.updated_at,
        }

    @staticmethod
    def _to_document(item: dict[str, Any]) -> Document:
        return Document(
            id=item["document_id"],
            version=int(item["version"]),
            filename=item["filename"],
            content_type=item["content_type"],
            checksum=item["checksum"],
            size_bytes=int(item["size_bytes"]),
            status=DocumentStatus(item["status"]),
            chunk_count=int(item.get("chunk_count", 0)),
            uploaded_by=item.get("uploaded_by"),
            created_at=item["created_at"],
            updated_at=item["updated_at"],
        )
