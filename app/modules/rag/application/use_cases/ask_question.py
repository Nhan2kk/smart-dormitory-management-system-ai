"""Retrieve grounded context and answer a dormitory question (regulations and business flows)."""

import logging
import re
from uuid import uuid4

from app.modules.rag.application.dto import AskQuestionCommand
from app.modules.rag.domain.entities.answer import RagAnswer
from app.modules.rag.domain.entities.citation import Citation
from app.modules.rag.domain.ports.embedding_provider import EmbeddingProvider
from app.modules.rag.domain.ports.interaction_repository import InteractionRepository
from app.modules.rag.domain.ports.llm_provider import LlmProvider
from app.modules.rag.domain.ports.vector_repository import VectorRepository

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
    ) -> None:
        self._repository = repository
        self._interactions = interactions
        self._embeddings = embeddings
        self._llm = llm
        self._retrieval_limit = retrieval_limit
        self._num_candidates = num_candidates
        self._min_score = min_score

    async def execute(self, command: AskQuestionCommand) -> RagAnswer:
        conversation_id = command.conversation_id or str(uuid4())
        recent_messages = (
            await self._interactions.get_recent_messages(conversation_id, command.user_id, 3)
            if command.conversation_id
            else []
        )
        history = "\n".join(
            f"Người dùng: {question}\nTrợ lý: {answer}" for question, answer in recent_messages
        )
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
            except Exception as exc:  # noqa: BLE001 - viết lại thất bại thì vẫn trả lời được
                logger.warning("Question rewrite failed, using conversation context: %s", exc)
                retrieval_question = contextual_question
        general_question = command.allow_out_of_scope and await self._llm.is_general_question(
            retrieval_question
        )
        if general_question:
            return await self._answer_out_of_scope(command, conversation_id)

        chunks = []
        if command.use_regulations:
            vector = await self._embeddings.embed_query(retrieval_question)
            chunks = await self._repository.search(
                vector, self._retrieval_limit, self._num_candidates
            )
            chunks = [chunk for chunk in chunks if chunk.score >= self._min_score]
            seen_contents: set[tuple[str, str]] = set()
            unique_chunks = []
            for chunk in chunks:
                content_key = (chunk.document_id, " ".join(chunk.content.casefold().split()))
                if content_key not in seen_contents:
                    seen_contents.add(content_key)
                    unique_chunks.append(chunk)
            chunks = unique_chunks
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
        for index, chunk in enumerate(chunks, start=1):
            source_id = f"S{index}"
            location = f"trang {chunk.page_number}" if chunk.page_number else "không rõ trang"
            if chunk.section:
                location = f"{location}, mục {chunk.section}"
            context_parts.append(
                f"[{source_id}] Tài liệu: {chunk.filename}; {location}\n{chunk.content}"
            )
            citations.append(
                Citation(
                    source_id=source_id,
                    document_id=chunk.document_id,
                    document_version=chunk.document_version,
                    filename=chunk.filename,
                    excerpt=chunk.content[:350],
                    score=chunk.score,
                    page_number=chunk.page_number,
                    section=chunk.section,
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
