from types import SimpleNamespace
from typing import Any, cast

import pytest
from google import genai

from app.modules.rag.infrastructure.providers import GeminiEmbeddingProvider, GeminiLlmProvider


class FakeModels:
    def __init__(self) -> None:
        self.embedding_requests: list[dict[str, Any]] = []
        self.generation_requests: list[dict[str, Any]] = []

    async def embed_content(self, **kwargs: Any) -> Any:
        self.embedding_requests.append(kwargs)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0]) for _ in kwargs["contents"]]
        )

    async def generate_content(self, **kwargs: Any) -> Any:
        self.generation_requests.append(kwargs)
        return SimpleNamespace(text="Về trước 23 giờ [S1].")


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
    assert request["config"].max_output_tokens == 200
