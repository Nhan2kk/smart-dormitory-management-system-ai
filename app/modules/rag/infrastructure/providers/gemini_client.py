"""Gemini client dùng chung, có tự gọi lại khi gặp lỗi tạm thời."""

from google import genai
from google.genai import types

from app.core.settings import Settings

# 429: hết hạn mức theo phút (gói miễn phí gemini-2.5-flash chỉ 5 lượt/phút); 5xx: lỗi tạm thời.
RETRYABLE_STATUS_CODES = [429, 500, 502, 503, 504]


def create_gemini_client(settings: Settings) -> genai.Client:
    """Client có backoff mũ: chờ 2s, 4s, 8s... (tối đa ``gemini_retry_max_delay``) rồi gọi lại.

    Không có cơ chế này, một lượt vượt hạn mức làm câu hỏi của sinh viên hoặc việc nạp tài liệu
    thất bại ngay ("Không thể tạo embedding bằng Gemini").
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
