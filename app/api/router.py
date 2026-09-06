"""Root HTTP router composition."""

from fastapi import APIRouter

from app.api.v1.endpoints.health import router as health_router
from app.api.v1.router import router as v1_router
from app.core.settings import Settings


def build_api_router(settings: Settings) -> APIRouter:
    router = APIRouter()
    router.include_router(
        health_router,
        prefix=f"{settings.api_v1_prefix}/health",
        tags=["Health"],
    )
    router.include_router(v1_router, prefix=settings.api_v1_prefix)
    return router
