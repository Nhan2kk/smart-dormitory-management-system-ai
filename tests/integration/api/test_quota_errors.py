import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.error_handlers import register_error_handlers
from app.core.exceptions import ExternalServiceError, ExternalServiceRateLimitError


@pytest.mark.parametrize("daily", [True, False])
async def test_quota_http_response_preserves_429_and_retry_after(daily: bool) -> None:
    app = FastAPI()
    register_error_handlers(app)

    @app.post("/chat")
    async def chat() -> None:
        raise ExternalServiceRateLimitError("Hết hạn mức", 71233, daily_quota_exhausted=daily)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/chat")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "71233"
    assert response.json()["retry_after_seconds"] == 71233
    assert response.json()["code"] == ("ai_quota_exhausted" if daily else "ai_rate_limited")


async def test_other_provider_failures_are_still_502() -> None:
    app = FastAPI()
    register_error_handlers(app)

    @app.post("/chat")
    async def chat() -> None:
        raise ExternalServiceError("Không kết nối được")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/chat")
    assert response.status_code == 502
