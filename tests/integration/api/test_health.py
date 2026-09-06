import pytest
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_container
from app.core.settings import Settings
from app.main import create_app


@pytest.mark.asyncio
async def test_liveness_without_external_configuration() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        mongodb_uri="",
    )
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.post("/api/sdms/v1/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}
    assert response.headers["X-Request-ID"]


def test_application_api_does_not_expose_get_methods() -> None:
    app = create_app(Settings(_env_file=None, app_env="test"))
    paths = app.openapi()["paths"]
    application_paths = {
        path: operations for path, operations in paths.items() if path.startswith("/api/sdms/v1")
    }

    assert application_paths
    assert all("get" not in operations for operations in application_paths.values())


@pytest.mark.asyncio
async def test_http_and_validation_errors_are_in_vietnamese() -> None:
    app = create_app(Settings(_env_file=None, app_env="test"))
    app.dependency_overrides[get_container] = lambda: object()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        method_response = await client.get("/api/sdms/v1/health/live")
        validation_response = await client.post("/api/sdms/v1/chat", json={"question": ""})

    assert method_response.status_code == 405
    assert method_response.json()["message"] == "Phương thức HTTP không được hỗ trợ."
    assert validation_response.status_code == 422
    assert validation_response.json()["message"] == "Dữ liệu yêu cầu không hợp lệ."
    assert validation_response.json()["details"][0]["message"] == ("Chuỗi phải có ít nhất 2 ký tự.")
