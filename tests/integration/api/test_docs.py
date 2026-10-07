import pytest
from httpx import ASGITransport, AsyncClient

from app.core.settings import Settings
from app.main import create_app


@pytest.mark.asyncio
async def test_swagger_uses_public_proxy_prefix() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", root_path="/ai"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        docs = await client.get("/docs")
        schema = await client.get("/openapi.json")
        health = await client.post("/api/sdms/v1/health/live")

    assert docs.status_code == 200
    assert "url: '/ai/openapi.json'" in docs.text
    assert schema.status_code == 200
    assert schema.json()["servers"][0]["url"] == "/ai"
    assert "/api/sdms/v1/health/live" in schema.json()["paths"]
    assert health.status_code == 200


@pytest.mark.asyncio
async def test_documentation_can_be_disabled() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", docs_enabled=False))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for path in ("/docs", "/redoc", "/openapi.json"):
            response = await client.get(path)
            assert response.status_code == 404


@pytest.mark.asyncio
async def test_try_it_out_can_be_hidden_for_read_only_docs() -> None:
    app = create_app(
        Settings(_env_file=None, app_env="test", root_path="/ai", docs_try_it_out=False)
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        docs = await client.get("/docs")

    assert docs.status_code == 200
    assert '"supportedSubmitMethods": []' in docs.text
