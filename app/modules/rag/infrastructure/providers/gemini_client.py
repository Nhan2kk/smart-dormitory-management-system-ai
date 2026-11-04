"""Gemini client dùng chung, có tự gọi lại khi gặp lỗi tạm thời."""

from google import genai
from google.genai import types

from app.core.settings import Settings

# Quota 429 can last until the next day. Return it immediately with Retry-After;
# retrying it here hides the metadata and amplifies calls across classifier/RAG fallbacks.
RETRYABLE_STATUS_CODES = [500, 502, 503, 504]


def create_gemini_client(settings: Settings) -> genai.Client:
    """Client có backoff mũ: chờ 2s, 4s, 8s... (tối đa ``gemini_retry_max_delay``) rồi gọi lại.

    Chỉ retry lỗi máy chủ tạm thời. Lỗi hạn mức 429 được chuyển rõ ràng về client,
    không tự lặp lại nhiều lần khi quota ngày đã hết.
    """
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=settings.gemini_retry_attempts,
                initial_delay=2.0,
                max_delay=settings.gemini_retry_max_delay,
                http_status_codes=RETRYABLE_STATUS_CODES,
            )
        ),
    )
