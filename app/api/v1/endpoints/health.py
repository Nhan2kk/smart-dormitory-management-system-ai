"""Liveness and readiness endpoints."""

from typing import Any

from fastapi import APIRouter, Request, Response, status

from app.bootstrap.container import Container

router = APIRouter()


@router.post("/live", summary="Process liveness")
async def liveness() -> dict[str, str]:
    return {"status": "alive"}


@router.post("/ready", summary="Dependency readiness")
async def readiness(request: Request, response: Response) -> dict[str, Any]:
    container: Container = request.app.state.container
    database_ready = await container.check_database()
    openai_ready = container.check_openai()
    ready = container.ready and database_ready and openai_ready
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if ready else "not_ready",
        "database": database_ready,
        "openai": openai_ready,
        "missing_configuration": container.missing_configuration,
    }
