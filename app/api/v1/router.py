"""API v1 router composition."""

from fastapi import APIRouter, Depends

from app.core.security import require_service_authentication
from app.modules.rag.api.router import router as rag_router

router = APIRouter(dependencies=[Depends(require_service_authentication)])
router.include_router(rag_router, tags=["RAG"])
