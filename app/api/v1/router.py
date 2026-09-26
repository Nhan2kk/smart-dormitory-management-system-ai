"""API v1 router composition."""

from fastapi import APIRouter, Depends

from app.core.security import require_service_authentication
from app.modules.rag.api.router import router as rag_router
from app.modules.anomaly.router import router as anomaly_router

router = APIRouter(dependencies=[Depends(require_service_authentication)])
router.include_router(rag_router, tags=["RAG"])
router.include_router(anomaly_router, tags=["IoT Anomaly Detection"])
