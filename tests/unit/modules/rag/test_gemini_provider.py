from types import SimpleNamespace
from typing import Any, cast

import pytest
from google import genai
from pydantic import SecretStr

from app.core.settings import Settings
from app.modules.rag.infrastructure.providers import GeminiEmbeddingProvider, GeminiLlmProvider
from app.modules.rag.infrastructure.providers.gemini_client import create_gemini_client


class FakeModels:
    def __init__(self) -> None:
        self.embedding_requests: list[dict[str, Any]] = []
        self.generation_requests: list[dict[str, Any]] = []
        self.response_text = "Về trước 23 giờ [S1]."

    async def embed_content(self, **kwargs: Any) -> Any:
        self.embedding_requests.append(kwargs)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0]) for _ in kwargs["contents"]]
        )

    async def generate_content(self, **kwargs: Any) -> Any:
        self.generation_requests.append(kwargs)
        return SimpleNamespace(text=self.response_text)


class FakeGemini:
    def __init__(self) -> None:
        self.aio = SimpleNamespace(models=FakeModels())


@pytest.mark.asyncio
async def test_gemini_embedding_provider_uses_retrieval_task_types_and_dimensions() -> None:
    fake_client = FakeGemini()
    provider = GeminiEmbeddingProvider(
        cast(genai.Client, fake_client), "gemini-embedding-001", 3, 2
    )

    vectors = await provider.embed_documents(["điện nước", "nội quy", "thanh toán"])
    query = await provider.embed_query("giờ đóng cửa")

    assert len(vectors) == 3
    assert query == [1.0, 0.0, 0.0]
    requests = fake_client.aio.models.embedding_requests
    assert len(requests) == 3
    assert requests[0]["contents"] == ["điện nước", "nội quy"]
    assert requests[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert requests[0]["config"].output_dimensionality == 3
    assert requests[2]["config"].task_type == "RETRIEVAL_QUERY"


@pytest.mark.asyncio
async def test_gemini_llm_provider_uses_system_prompt_and_language() -> None:
    fake_client = FakeGemini()
    provider = GeminiLlmProvider(cast(genai.Client, fake_client), "gemini-2.5-flash", 200)

    answer = await provider.answer("When does it close?", "[S1] Before 23:00", "formal", "en")

    assert answer == "Về trước 23 giờ [S1]."
    request = fake_client.aio.models.generation_requests[0]
    assert request["model"] == "gemini-2.5-flash"
    assert "[S1] Before 23:00" in request["contents"]
    assert "tiếng Anh" in request["contents"]
    assert request["config"].system_instruction
    # Bước trả lời: nhiệt độ thấp, có suy luận; token suy luận cộng thêm vào giới hạn đầu ra.
    assert request["config"].temperature == 0.2
    assert request["config"].thinking_config.thinking_budget == 512
    assert request["config"].max_output_tokens == 200 + 512


@pytest.mark.asyncio
async def test_gemini_general_answer_does_not_use_regulations_only_prompt() -> None:
    fake_client = FakeGemini()
    provider = GeminiLlmProvider(cast(genai.Client, fake_client), "gemini-2.5-flash", 200)

    answer = await provider.answer_general("What is the capital of France?", "concise", "en")

    request = fake_client.aio.models.generation_requests[0]
    assert "What is the capital of France?" in request["contents"]
    assert "tiếng Anh" in request["contents"]
    assert "kiến thức chung" in request["config"].system_instruction
    assert "Không tạo mã trích dẫn" in request["config"].system_instruction
    assert answer.startswith("This is general information")


@pytest.mark.asyncio
async def test_gemini_classifies_general_question_with_short_response() -> None:
    fake_client = FakeGemini()
    fake_client.aio.models.response_text = "GENERAL"
    provider = GeminiLlmProvider(cast(genai.Client, fake_client), "gemini-2.5-flash", 200)

    assert await provider.is_general_question("Thủ đô của Pháp là gì?") is True
    request = fake_client.aio.models.generation_requests[0]
    assert request["config"].max_output_tokens == 8


@pytest.mark.asyncio
async def test_gemini_answer_settings_are_configurable() -> None:
    fake_client = FakeGemini()
    provider = GeminiLlmProvider(
        cast(genai.Client, fake_client),
        "gemini-2.5-flash",
        300,
        answer_temperature=0.0,
        answer_thinking_budget=0,
    )

    await provider.answer("Hỏi?", "[S1] Nguồn")

    config = fake_client.aio.models.generation_requests[0]["config"]
    assert config.temperature == 0.0
    assert config.thinking_config.thinking_budget == 0
    assert config.max_output_tokens == 300


@pytest.mark.asyncio
async def test_gemini_helper_calls_are_deterministic_without_thinking() -> None:
    fake_client = FakeGemini()
    fake_client.aio.models.response_text = "Hạn thanh toán đăng ký KTX là bao lâu?"
    provider = GeminiLlmProvider(cast(genai.Client, fake_client), "gemini-2.5-flash", 200)

    await provider.rewrite_question("Người dùng: Đăng ký KTX\nTrợ lý: ...", "Hạn bao lâu?")
    await provider.is_general_question("Thủ đô của Pháp là gì?")

    for request in fake_client.aio.models.generation_requests:
        assert request["config"].temperature == 0.0
        assert request["config"].thinking_config.thinking_budget == 0


@pytest.mark.asyncio
async def test_other_models_keep_their_default_thinking() -> None:
    fake_client = FakeGemini()
    provider = GeminiLlmProvider(cast(genai.Client, fake_client), "gemini-2.5-pro", 200)

    await provider.answer("Hỏi?", "[S1] Nguồn")

    config = fake_client.aio.models.generation_requests[0]["config"]
    assert config.thinking_config is None
    assert config.max_output_tokens == 200


def test_gemini_client_retries_server_errors_but_not_exhausted_quota() -> None:
    settings = Settings(
        gemini_api_key=SecretStr("test-key"), gemini_retry_attempts=3, gemini_retry_max_delay=20
    )

    client = create_gemini_client(settings)

    retry = client._api_client._http_options.retry_options
    assert retry is not None
    assert retry.attempts == 3
    assert retry.max_delay == 20
    assert 429 not in (retry.http_status_codes or [])
    assert 503 in (retry.http_status_codes or [])
