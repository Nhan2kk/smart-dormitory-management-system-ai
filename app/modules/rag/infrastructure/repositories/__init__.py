"""Vector-store repository adapters."""

from app.modules.rag.infrastructure.repositories.mongo_vector_repository import (
    MongoVectorRepository,
)

__all__ = ["MongoVectorRepository"]
