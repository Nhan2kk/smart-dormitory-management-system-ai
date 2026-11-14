"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.error_handlers import register_error_handlers
from app.api.middleware import RequestContextMiddleware
from app.api.router import build_api_router
from app.bootstrap.container import Container
from app.core.logging import configure_logging
from app.core.settings import Settings, get_settings


def _refresh_anomaly_report() -> None:
    """Model đang chạy chưa có báo cáo đầy đủ (vd model đã train lại từ bản AI cũ) thì đánh giá
    lại ở nền, để trang Model AI có biểu đồ mà không cần train lại. Lỗi không chặn khởi động."""
    from app.modules.anomaly.dependencies import model_reevaluator

    try:
        model_reevaluator.ensure_current_report()
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("Could not start anomaly model re-evaluation")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = Container(settings)
        app.state.container = container
        _refresh_anomaly_report()
        try:
            await container.startup()
            yield
        finally:
            await container.shutdown()

    app = FastAPI(
        title="Smart Dormitory AI Service",
        version=settings.app_version,
        description="Grounded regulation Q&A backed by MongoDB Atlas Vector Search.",
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        root_path=settings.root_path,
        # Danh sách rỗng ẩn nút "Try it out" (Swagger chỉ để xem).
        swagger_ui_parameters=None if settings.docs_try_it_out else {"supportedSubmitMethods": []},
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(RequestContextMiddleware)
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.allowed_origins,
            allow_credentials=False,
            allow_methods=["POST", "DELETE"],
            allow_headers=["Content-Type", "X-Service-Token", "X-Request-ID", "X-User-ID"],
        )
    register_error_handlers(app)
    app.include_router(build_api_router(settings))
    return app


app = create_app()
