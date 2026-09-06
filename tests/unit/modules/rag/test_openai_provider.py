from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI

from app.modules.rag.infrastructure.providers.openai_provider import (
    OpenAIEmbeddingProvider,
    OpenAILlmProvider,
)


class FakeEmbeddingsResource:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        inputs = kwargs["input"]
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=[1.0, 0.0, 0.0])
                for index, _ in enumerate(inputs)
            ]
        )


class FakeResponsesResource:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return SimpleNamespace(output_text="Về trước 23 giờ [S1].")


class FakeOpenAI:
    def __init__(self) -> None:
        self.embeddings = FakeEmbeddingsResource()
        self.responses = FakeResponsesResource()


@pytest.mark.asyncio
async def test_openai_embedding_provider_batches_requests() -> None:
    fake_client = FakeOpenAI()
    provider = OpenAIEmbeddingProvider(
        cast(AsyncOpenAI, fake_client), "text-embedding-3-small", 3, batch_size=2
    )

    vectors = await provider.embed_documents(["điện nước", "nội quy", "thanh toán"])
    query = await provider.embed_query("giờ đóng cửa")

    assert len(vectors) == 3
    assert query == [1.0, 0.0, 0.0]
    assert len(fake_client.embeddings.requests) == 3
    assert fake_client.embeddings.requests[0]["dimensions"] == 3
    assert fake_client.embeddings.requests[0]["input"] == ["điện nước", "nội quy"]


@pytest.mark.asyncio
async def test_openai_llm_provider_uses_responses_api_without_storage() -> None:
    fake_client = FakeOpenAI()
    provider = OpenAILlmProvider(cast(AsyncOpenAI, fake_client), "gpt-test", 200)

    answer = await provider.answer("Mấy giờ đóng cửa?", "[S1] Trước 23 giờ")

    assert answer == "Về trước 23 giờ [S1]."
    request = fake_client.responses.requests[0]
    assert request["store"] is False
    assert request["max_output_tokens"] == 200
    assert "[S1] Trước 23 giờ" in request["input"]
