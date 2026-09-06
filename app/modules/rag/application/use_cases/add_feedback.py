"""Attach user feedback to a stored RAG interaction."""

from app.core.exceptions import NotFoundError
from app.modules.rag.domain.ports.interaction_repository import InteractionRepository


class AddFeedback:
    def __init__(self, interactions: InteractionRepository) -> None:
        self._interactions = interactions

    async def execute(self, interaction_id: str, rating: int, comment: str | None) -> None:
        if not await self._interactions.add_feedback(interaction_id, rating, comment):
            raise NotFoundError(f"Không tìm thấy lượt tương tác có mã {interaction_id}.")
