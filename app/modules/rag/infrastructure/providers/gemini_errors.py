"""Translate Gemini quota metadata without exposing keys, project IDs or raw payloads."""

import math
import re
from contextlib import suppress

from google.genai import errors

from app.core.exceptions import ExternalServiceError, ExternalServiceRateLimitError


def gemini_error(exc: Exception, fallback_message: str) -> ExternalServiceError:
    if not isinstance(exc, errors.APIError) or exc.code != 429:
        return ExternalServiceError(fallback_message)

    payload = exc.details if isinstance(exc.details, dict) else {}
    error = payload.get("error", payload)
    if not isinstance(error, dict):
        error = {}
    details = error.get("details", [])
    if not isinstance(details, list):
        details = []
    daily = False
    retry_after = None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        if str(detail.get("@type", "")).endswith("QuotaFailure"):
            violations = detail.get("violations", [])
            if not isinstance(violations, list):
                continue
            for violation in violations:
                if not isinstance(violation, dict):
                    continue
                quota_id = str(violation.get("quotaId", "")).lower()
                description = str(violation.get("description", "")).lower()
                daily = daily or "perday" in quota_id or "per day" in description
        if str(detail.get("@type", "")).endswith("RetryInfo"):
            duration = str(detail.get("retryDelay", ""))
            if re.fullmatch(r"\d+(?:\.\d{1,9})?s", duration):
                with suppress(ValueError, OverflowError):
                    retry_after = math.ceil(float(duration[:-1]))

    message = (
        "Chat AI đã hết hạn mức sử dụng Gemini trong ngày. "
        "Vui lòng thử lại sau khi hạn mức được đặt lại hoặc liên hệ ban quản lý."
        if daily
        else "Gemini đang giới hạn số lượt yêu cầu. Vui lòng thử lại sau."
    )
    return ExternalServiceRateLimitError(message, retry_after, daily_quota_exhausted=daily)
