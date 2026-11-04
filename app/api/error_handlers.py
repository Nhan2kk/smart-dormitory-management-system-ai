"""Chuyển đổi ngoại lệ thành phản hồi HTTP tiếng Việt nhất quán."""

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import (
    AppError,
    ConflictError,
    ExternalServiceError,
    ExternalServiceRateLimitError,
    NotFoundError,
    ValidationError,
)

logger = logging.getLogger(__name__)


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _http_error_message(status_code: int) -> str:
    messages = {
        status.HTTP_400_BAD_REQUEST: "Yêu cầu không hợp lệ.",
        status.HTTP_401_UNAUTHORIZED: "Thông tin xác thực không hợp lệ.",
        status.HTTP_403_FORBIDDEN: "Bạn không có quyền thực hiện thao tác này.",
        status.HTTP_404_NOT_FOUND: "Không tìm thấy tài nguyên được yêu cầu.",
        status.HTTP_405_METHOD_NOT_ALLOWED: "Phương thức HTTP không được hỗ trợ.",
        status.HTTP_409_CONFLICT: "Dữ liệu yêu cầu bị xung đột.",
        status.HTTP_413_CONTENT_TOO_LARGE: "Dữ liệu tải lên vượt quá giới hạn cho phép.",
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: "Định dạng dữ liệu không được hỗ trợ.",
        status.HTTP_422_UNPROCESSABLE_CONTENT: "Dữ liệu yêu cầu không hợp lệ.",
        status.HTTP_429_TOO_MANY_REQUESTS: "Có quá nhiều yêu cầu, vui lòng thử lại sau.",
        status.HTTP_500_INTERNAL_SERVER_ERROR: "Hệ thống gặp lỗi, vui lòng thử lại sau.",
        status.HTTP_502_BAD_GATEWAY: "Dịch vụ bên ngoài đang gặp lỗi.",
        status.HTTP_503_SERVICE_UNAVAILABLE: "Dịch vụ hiện chưa sẵn sàng.",
    }
    return messages.get(status_code, "Không thể xử lý yêu cầu.")


def _validation_message(error: dict[str, Any]) -> str:
    error_type = str(error.get("type", ""))
    context = error.get("ctx") or {}
    messages = {
        "missing": "Trường này là bắt buộc.",
        "string_type": "Giá trị phải là chuỗi.",
        "int_type": "Giá trị phải là số nguyên.",
        "int_parsing": "Giá trị phải là số nguyên hợp lệ.",
        "bool_type": "Giá trị phải là đúng hoặc sai.",
        "bool_parsing": "Giá trị phải là đúng hoặc sai hợp lệ.",
        "list_type": "Giá trị phải là danh sách.",
        "json_invalid": "Nội dung JSON không hợp lệ.",
        "extra_forbidden": "Trường này không được phép xuất hiện.",
    }
    if error_type == "string_too_short":
        return f"Chuỗi phải có ít nhất {context.get('min_length')} ký tự."
    if error_type == "string_too_long":
        return f"Chuỗi không được vượt quá {context.get('max_length')} ký tự."
    if error_type == "greater_than_equal":
        return f"Giá trị phải lớn hơn hoặc bằng {context.get('ge')}."
    if error_type == "less_than_equal":
        return f"Giá trị phải nhỏ hơn hoặc bằng {context.get('le')}."
    if error_type == "value_error" and context.get("error"):
        return f"{context['error']}.".replace("..", ".")
    return messages.get(error_type, "Giá trị không hợp lệ.")


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        if isinstance(exc, ValidationError):
            status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
        elif isinstance(exc, NotFoundError):
            status_code = status.HTTP_404_NOT_FOUND
        elif isinstance(exc, ConflictError):
            status_code = status.HTTP_409_CONFLICT
        elif isinstance(exc, ExternalServiceRateLimitError):
            status_code = status.HTTP_429_TOO_MANY_REQUESTS
        elif isinstance(exc, ExternalServiceError):
            status_code = status.HTTP_502_BAD_GATEWAY
        if status_code >= 500:
            logger.exception("Yêu cầu ứng dụng xử lý thất bại.", exc_info=exc)
        content: dict[str, Any] = {
            "code": exc.code,
            "message": exc.message,
            "request_id": _request_id(request),
        }
        headers = {}
        if isinstance(exc, ExternalServiceRateLimitError) and exc.retry_after_seconds is not None:
            content["retry_after_seconds"] = exc.retry_after_seconds
            headers["Retry-After"] = str(exc.retry_after_seconds)
        return JSONResponse(
            status_code=status_code,
            content=content,
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            {
                "field": ".".join(str(part) for part in error["loc"]),
                "message": _validation_message(error),
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "code": "request_validation_error",
                "message": "Dữ liệu yêu cầu không hợp lệ.",
                "details": details,
                "request_id": _request_id(request),
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = _http_error_message(exc.status_code)
        details: dict[str, Any] | None = None
        detail: Any = exc.detail
        vietnamese_details = {
            "Chưa cấu hình xác thực giữa các dịch vụ.",
            "Token xác thực dịch vụ không hợp lệ.",
        }
        if isinstance(detail, str) and detail in vietnamese_details:
            message = detail
        elif isinstance(detail, dict):
            raw_message = detail.get("message")
            if isinstance(raw_message, str) and raw_message:
                message = raw_message
            details = {key: value for key, value in detail.items() if key != "message"}
        content: dict[str, Any] = {
            "code": "http_error",
            "message": message,
            "request_id": _request_id(request),
        }
        if details:
            content["details"] = details
        return JSONResponse(status_code=exc.status_code, content=content)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Hệ thống gặp lỗi không mong muốn.", exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "code": "internal_server_error",
                "message": "Hệ thống gặp lỗi, vui lòng thử lại sau.",
                "request_id": _request_id(request),
            },
        )
