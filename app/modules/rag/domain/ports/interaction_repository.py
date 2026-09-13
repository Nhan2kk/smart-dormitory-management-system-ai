"""Conversation interaction persistence port."""

from collections.abc import Sequence
from typing import Protocol

from app.modules.rag.domain.entities.chunk import RetrievedChunk


class InteractionRepository(Protocol):
    async def get_recent_messages(
        self, conversation_id: str, user_id: str | None, limit: int
    ) -> list[tuple[str, str]]: ...

    async def save_interaction(
        self,
        conversation_id: str,
        user_id: str | None,
        question: str,
        answer: str,
        chunks: Sequence[RetrievedChunk],
        grounded: bool,
    ) -> str: ...

    async def add_feedback(self, interaction_id: str, rating: int, comment: str | None) -> bool: ...
