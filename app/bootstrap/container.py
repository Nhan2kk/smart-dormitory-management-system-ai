"""Composition root for wiring ports to infrastructure adapters."""

import logging
from pathlib import Path
from typing import Any

from google import genai
from pymongo import AsyncMongoClient

from app.core.settings import Settings
from app.modules.chat_agent.application.chat_agent_service import ChatAgentService
from app.modules.chat_agent.application.instructions import AgentInstructionBuilder
from app.modules.chat_agent.infrastructure.gemini_agent_provider import GeminiAgentProvider
from app.modules.chat_agent.infrastructure.mongo_agent_turn_repository import (
    MongoAgentTurnRepository,
)
from app.modules.rag.application.use_cases.add_feedback import AddFeedback
from app.modules.rag.application.use_cases.ask_question import AskQuestion
from app.modules.rag.application.use_cases.delete_document import DeleteDocument
from app.modules.rag.application.use_cases.ingest_document import IngestDocument
from app.modules.rag.application.use_cases.list_documents import ListDocuments
from app.modules.rag.application.use_cases.set_document_availability import SetDocumentAvailability
from app.modules.rag.domain.services.text_chunker import TextChunker
from app.modules.rag.infrastructure.parsers import ParserRegistry
from app.modules.rag.infrastructure.providers import GeminiEmbeddingProvider, GeminiLlmProvider
from app.modules.rag.infrastructure.providers.gemini_client import create_gemini_client
from app.modules.rag.infrastructure.repositories import MongoVectorRepository

logger = logging.getLogger(__name__)


class Container:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.mongo_client: AsyncMongoClient[Any] | None = None
        self.gemini_client: genai.Client | None = None
        self.repository: MongoVectorRepository | None = None
        self.ask_question: AskQuestion | None = None
        self.add_feedback: AddFeedback | None = None
        self.ingest_document: IngestDocument | None = None
        self.delete_document: DeleteDocument | None = None
        self.list_documents: ListDocuments | None = None
        self.set_document_availability: SetDocumentAvailability | None = None
        self.chat_agent: ChatAgentService | None = None
        self.missing_configuration = settings.validate_runtime_secrets()

    @property
    def ready(self) -> bool:
        return (
            not self.missing_configuration
            and self.repository is not None
            and self.gemini_client is not None
        )

    async def startup(self) -> None:
        if self.missing_configuration:
            logger.warning(
                "Dịch vụ khởi động khi còn thiếu cấu hình bắt buộc: %s",
                ", ".join(self.missing_configuration),
            )
            return

        self.mongo_client = AsyncMongoClient(
            self.settings.mongodb_uri.get_secret_value(),
            appname=self.settings.app_name,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
        )
        self.repository = MongoVectorRepository(
            self.mongo_client,
            self.settings.mongodb_database,
            self.settings.mongodb_gemini_vector_index,
        )
        await self.repository.ping()
        await self.repository.ensure_regular_indexes()

        self.gemini_client = create_gemini_client(self.settings)
        embeddings = GeminiEmbeddingProvider(
            self.gemini_client,
            self.settings.gemini_embedding_model,
            self.settings.embedding_dimensions,
        )
        llm = GeminiLlmProvider(
            self.gemini_client,
            self.settings.gemini_llm_model,
            self.settings.llm_max_output_tokens,
            self.settings.llm_answer_temperature,
            self.settings.llm_answer_thinking_budget,
        )
        self.ask_question = AskQuestion(
            self.repository,
            self.repository,
            embeddings,
            llm,
            self.settings.retrieval_limit,
            self.settings.retrieval_num_candidates,
            self.settings.retrieval_min_score,
            candidate_limit=self.settings.retrieval_candidates,
            source_max_chars=self.settings.retrieval_source_max_chars,
            hybrid=self.settings.retrieval_hybrid,
            lexical_weight=self.settings.retrieval_lexical_weight,
        )
        self.add_feedback = AddFeedback(self.repository)
        self.ingest_document = IngestDocument(
            self.repository,
            ParserRegistry(),
            TextChunker(self.settings.chunk_size, self.settings.chunk_overlap),
            embeddings,
            self.settings.max_upload_size_bytes,
        )
        self.delete_document = DeleteDocument(self.repository)
        self.list_documents = ListDocuments(self.repository)
        self.set_document_availability = SetDocumentAvailability(self.repository)

        agent_turns = MongoAgentTurnRepository(self.mongo_client, self.settings.mongodb_database)
        await agent_turns.ensure_indexes()
        prompt_path = (
            Path(__file__).parents[1]
            / "modules"
            / "chat_agent"
            / "infrastructure"
            / "prompts"
            / "agent_system.txt"
        )
        self.chat_agent = ChatAgentService(
            GeminiAgentProvider(
                self.gemini_client,
                self.settings.gemini_llm_model,
                self.settings.llm_max_output_tokens,
                self.settings.agent_thinking_budget,
            ),
            agent_turns,
            self.repository,
            self.ask_question,
            AgentInstructionBuilder(prompt_path.read_text(encoding="utf-8").strip()),
            max_rounds=self.settings.agent_max_rounds,
            max_tool_calls=self.settings.agent_max_tool_calls,
            turn_ttl_seconds=self.settings.agent_turn_ttl_seconds,
            result_max_chars=self.settings.agent_result_max_chars,
        )

    async def shutdown(self) -> None:
        if self.gemini_client is not None:
            await self.gemini_client.aio.aclose()
        if self.mongo_client is not None:
            await self.mongo_client.close()

    async def check_database(self) -> bool:
        if self.repository is None:
            return False
        try:
            await self.repository.ping()
        except Exception:
            return False
        return True

    def check_gemini(self) -> bool:
        """Check configuration without spending tokens on a readiness probe."""
        return self.gemini_client is not None
