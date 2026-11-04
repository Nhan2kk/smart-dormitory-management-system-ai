"""Retrieve grounded context and answer a dormitory question (regulations and business flows)."""

import logging
import re
from uuid import uuid4

from app.core.exceptions import ExternalServiceRateLimitError
from app.modules.rag.application.dto import AskQuestionCommand
from app.modules.rag.domain.entities.answer import RagAnswer
from app.modules.rag.domain.entities.chunk import ContextSource, RetrievedChunk
from app.modules.rag.domain.entities.citation import Citation
from app.modules.rag.domain.ports.embedding_provider import EmbeddingProvider
from app.modules.rag.domain.ports.interaction_repository import InteractionRepository
from app.modules.rag.domain.ports.llm_provider import LlmProvider
from app.modules.rag.domain.ports.vector_repository import VectorRepository
from app.modules.rag.domain.services.context_builder import build_sources
from app.modules.rag.domain.services.conversation_history import ConversationHistory
from app.modules.rag.domain.services.hybrid_ranker import hybrid_rerank

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "Chưa tìm thấy thông tin phù hợp trong tài liệu của KTX."

# Một cặp ngoặc chứa một hoặc nhiều mã nguồn: [S1], [S1, S3], [S1; S2], [S1 và S2].
_CITATION_GROUP = re.compile(r"\[\s*S\d+(?:\s*(?:,|;|và|and)\s*S\d+)*\s*\]", re.IGNORECASE)
_SOURCE_ID = re.compile(r"S\d+", re.IGNORECASE)


def cited_source_ids(answer: str) -> set[str]:
    """Các mã nguồn (S1, S2...) mà câu trả lời thực sự trích dẫn, kể cả dạng gộp [S1, S3]."""
    return {
        source.upper()
        for group in _CITATION_GROUP.findall(answer)
        for source in _SOURCE_ID.findall(group)
    }


class AskQuestion:
    def __init__(
        self,
        repository: VectorRepository,
        interactions: InteractionRepository,
        embeddings: EmbeddingProvider,
        llm: LlmProvider,
        retrieval_limit: int,
        num_candidates: int,
        min_score: float,
        candidate_limit: int | None = None,
        source_max_chars: int = 1800,
        hybrid: bool = True,
        lexical_weight: float = 1.0,
    ) -> None:
        self._repository = repository
        self._interactions = interactions
        self._embeddings = embeddings
        self._llm = llm
        # Số nguồn (Điều/mục) tối đa đưa cho LLM.
        self._retrieval_limit = retrieval_limit
        # Số đoạn ứng viên lấy từ Vector Search trước khi xếp hạng lại và gom theo Điều.
        self._candidate_limit = max(candidate_limit or retrieval_limit, retrieval_limit)
        self._num_candidates = num_candidates
        self._min_score = min_score
        self._source_max_chars = source_max_chars
        self._hybrid = hybrid
        self._lexical_weight = lexical_weight

    async def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Đoạn ứng viên đã lọc điểm, bỏ trùng và xếp hạng lại (dùng chung cho đánh giá)."""
        vector = await self._embeddings.embed_query(question)
        chunks = await self._repository.search(vector, self._candidate_limit, self._num_candidates)
        chunks = [chunk for chunk in chunks if chunk.score >= self._min_score]
        seen_contents: set[tuple[str, str]] = set()
        unique_chunks = []
        for chunk in chunks:
            content_key = (chunk.document_id, " ".join(chunk.content.casefold().split()))
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                unique_chunks.append(chunk)
        if not self._hybrid:
            return unique_chunks
        return hybrid_rerank(question, unique_chunks, self._lexical_weight)

    async def build_sources(self, chunks: list[RetrievedChunk]) -> list[ContextSource]:
        """Gom đoạn thành tối đa ``retrieval_limit`` nguồn, mỗi nguồn là trọn Điều/mục chứa nó."""
        versions = list(
            dict.fromkeys((chunk.document_id, chunk.document_version) for chunk in chunks)
        )
        documents: dict[tuple[str, int], list[RetrievedChunk]] = {}
        try:
            for chunk in await self._repository.get_chunks(versions):
                documents.setdefault((chunk.document_id, chunk.document_version), []).append(chunk)
        except Exception as exc:  # noqa: BLE001 - không mở rộng được thì vẫn trả lời bằng đoạn gốc
            logger.warning("Could not expand retrieved chunks to their sections: %s", exc)
        return build_sources(chunks, documents, self._retrieval_limit, self._source_max_chars)

    async def execute(self, command: AskQuestionCommand) -> RagAnswer:
        conversation_id = command.conversation_id or str(uuid4())
        recent = (
            await self._interactions.get_recent_interactions(conversation_id, command.user_id, 3)
            if command.conversation_id
            else []
        )
        # Luồng nội quy không dùng công cụ dữ liệu: ẩn mọi câu trả lời tra cứu dữ liệu cũ.
        history = ConversationHistory(recent).render()
        contextual_question = (
            f"Lịch sử hội thoại:\n{history}\n\nCâu hỏi hiện tại: {command.question}"
            if history
            else command.question
        )
        # Câu hỏi nối tiếp ("thế còn phòng 8 người?") được viết lại thành câu độc lập để truy xuất;
        # nhúng cả lịch sử và câu trả lời cũ làm vector bị nhiễu và hay lấy sai điều khoản.
        retrieval_question = command.question
        if history:
            try:
                retrieval_question = await self._llm.rewrite_question(history, command.question)
            except ExternalServiceRateLimitError:
                raise
            except Exception as exc:  # noqa: BLE001 - viết lại thất bại thì vẫn trả lời được
                logger.warning("Question rewrite failed, using conversation context: %s", exc)
                retrieval_question = contextual_question
        general_question = command.allow_out_of_scope and await self._llm.is_general_question(
            retrieval_question
        )
        if general_question:
            return await self._answer_out_of_scope(command, conversation_id)

        chunks = await self.retrieve(retrieval_question) if command.use_regulations else []
        if not chunks:
            if command.allow_out_of_scope:
                return await self._answer_out_of_scope(command, conversation_id)
            answer = NOT_FOUND_ANSWER
            interaction_id = await self._interactions.save_interaction(
                conversation_id, command.user_id, command.question, answer, (), False
            )
            return RagAnswer(
                interaction_id=interaction_id,
                conversation_id=conversation_id,
                answer=answer,
                citations=(),
                grounded=False,
            )

        context_parts: list[str] = []
        citations: list[Citation] = []
        for index, source in enumerate(await self.build_sources(chunks), start=1):
            source_id = f"S{index}"
            location = [f"trang {source.page_number}"] if source.page_number else []
            if source.section:
                location.append(f"mục {source.section}")
            header = "; ".join([f"Tài liệu: {source.filename}", *location])
            context_parts.append(f"[{source_id}] {header}\n{source.content}")
            citations.append(
                Citation(
                    source_id=source_id,
                    document_id=source.document_id,
                    document_version=source.document_version,
                    filename=source.filename,
                    excerpt=source.excerpt[:350],
                    score=source.score,
                    page_number=source.page_number,
                    section=source.section,
                )
            )
        answer = await self._llm.answer(
            contextual_question,
            "\n\n".join(context_parts),
            command.response_tone,
            command.response_language,
        )
        cited_ids = cited_source_ids(answer)
        # Câu trả lời không dẫn nguồn nào thì không được coi là có căn cứ từ tài liệu.
        citations = [citation for citation in citations if citation.source_id in cited_ids]
        grounded = bool(citations)
        interaction_id = await self._interactions.save_interaction(
            conversation_id, command.user_id, command.question, answer, chunks, grounded
        )
        return RagAnswer(
            interaction_id=interaction_id,
            conversation_id=conversation_id,
            answer=answer,
            citations=tuple(citations),
            grounded=grounded,
        )

    async def _answer_out_of_scope(
        self, command: AskQuestionCommand, conversation_id: str
    ) -> RagAnswer:
        answer = await self._llm.answer_general(
            command.question, command.response_tone, command.response_language
        )
        interaction_id = await self._interactions.save_interaction(
            conversation_id, command.user_id, command.question, answer, (), False
        )
        return RagAnswer(
            interaction_id=interaction_id,
            conversation_id=conversation_id,
            answer=answer,
            citations=(),
            grounded=False,
            out_of_scope_answer=True,
        )
