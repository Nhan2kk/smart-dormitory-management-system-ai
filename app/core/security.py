"""Internal service authentication and authorization helpers."""

import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.settings import Settings


@dataclass(frozen=True, slots=True)
class RequestPrincipal:
    user_id: str
    roles: tuple[str, ...]


service_token_header = APIKeyHeader(name="X-Service-Token", auto_error=False)


async def require_service_authentication(
    request: Request,
    x_service_token: Annotated[str | None, Security(service_token_header)],
) -> None:
    settings: Settings = request.app.state.settings
    if not settings.service_auth_enabled:
        return
    expected = settings.internal_service_token.get_secret_value()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chưa cấu hình xác thực giữa các dịch vụ.",
        )
    if x_service_token is None or not secrets.compare_digest(x_service_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token xác thực dịch vụ không hợp lệ.",
        )
