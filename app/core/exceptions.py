"""Base exceptions shared by the application."""


class AppError(Exception):
    """Base exception safe to translate at the delivery boundary."""

    code = "application_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigurationError(AppError):
    code = "configuration_error"


class NotFoundError(AppError):
    code = "not_found"


class ConflictError(AppError):
    code = "conflict"


class ValidationError(AppError):
    code = "validation_error"


class ExternalServiceError(AppError):
    code = "external_service_error"
