from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from google import genai
from google.genai import errors

from app.core.exceptions import ExternalServiceError, ExternalServiceRateLimitError
from app.modules.chat_agent.infrastructure.gemini_agent_provider import GeminiAgentProvider
from app.modules.rag.infrastructure.providers.gemini_errors import gemini_error
from app.modules.rag.infrastructure.providers.gemini_provider import (
    GeminiEmbeddingProvider,
    GeminiLlmProvider,
)


def quota_error(daily: bool = True, retry: str = "71233s") -> errors.ClientError:
    return errors.ClientError(
        429,
        {
            "error": {
                "status": "RESOURCE_EXHAUSTED",
                "message": "private project/key metadata must not be returned",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                                if daily
                                else "GenerateRequestsPerMinutePerProjectPerModel",
                            }
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry,
                    },
                ],
            }
        },
    )


def test_daily_quota_is_safe_and_preserves_long_retry_delay() -> None:
    translated = gemini_error(quota_error(), "fallback")
    assert isinstance(translated, ExternalServiceRateLimitError)
    assert translated.code == "ai_quota_exhausted"
    assert translated.retry_after_seconds == 71233
    assert "trong ngày" in translated.message
    assert "private" not in translated.message


def test_minute_limit_and_fractional_retry_delay() -> None:
    translated = gemini_error(quota_error(False, "2.1s"), "fallback")
    assert isinstance(translated, ExternalServiceRateLimitError)
    assert translated.code == "ai_rate_limited"
    assert translated.retry_after_seconds == 3


@pytest.mark.parametrize("details", [None, "invalid", {"error": None}, {"details": [None]}])
def test_malformed_provider_metadata_still_preserves_429(details: Any) -> None:
    translated = gemini_error(errors.ClientError(429, details), "fallback")
    assert isinstance(translated, ExternalServiceRateLimitError)
    assert translated.retry_after_seconds is None


def test_other_errors_keep_existing_gateway_behavior() -> None:
    translated = gemini_error(
        errors.ServerError(503, {"error": {"message": "private"}}), "fallback"
    )
    assert isinstance(translated, ExternalServiceError)
    assert not isinstance(translated, ExternalServiceRateLimitError)
    assert translated.message == "fallback"


@pytest.mark.parametrize("mode", ["agent", "rag", "embedding"])
async def test_every_gemini_adapter_preserves_quota_instead_of_generic_502(mode: str) -> None:
    generate = AsyncMock(side_effect=quota_error())
    models = SimpleNamespace(generate_content=generate, embed_content=generate)
    client = cast(genai.Client, SimpleNamespace(aio=SimpleNamespace(models=models)))
    with pytest.raises(ExternalServiceRateLimitError) as captured:
        if mode == "agent":
            await GeminiAgentProvider(client, "gemini-2.5-flash", 100).classify_intent("question")
        elif mode == "rag":
            await GeminiLlmProvider(client, "gemini-2.5-flash", 100).answer("question", "context")
        else:
            await GeminiEmbeddingProvider(client, "gemini-embedding-001", 3).embed_query("question")
    assert captured.value.code == "ai_quota_exhausted"
    generate.assert_awaited_once()
