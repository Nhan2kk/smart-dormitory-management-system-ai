"""Grounded answer entity."""

from dataclasses import dataclass

from app.modules.rag.domain.entities.citation import Citation


@dataclass(frozen=True, slots=True)
class RagAnswer:
    interaction_id: str
    conversation_id: str
    answer: str
    citations: tuple[Citation, ...]
    grounded: bool
    out_of_scope_answer: bool = False
