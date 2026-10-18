"""Conversation interaction persistence port."""

from collections.abc import Sequence
from typing import Any, Protocol

from app.modules.rag.domain.entities.chunk import RetrievedChunk
from app.modules.rag.domain.entities.interaction import PastInteraction


class InteractionRepository(Protocol):
    async def get_recent_interactions(
        self, conversation_id: str, user_id: str | None, limit: int
    ) -> list[PastInteraction]: ...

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
        """``metadata``: trường bổ sung (vd luồng tra cứu dữ liệu ghi ``data_answer``)."""
        ...

    async def add_feedback(self, interaction_id: str, rating: int, comment: str | None) -> bool: ...
