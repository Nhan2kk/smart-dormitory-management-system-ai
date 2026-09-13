"""OpenAI adapters for embeddings and grounded answer generation."""

from collections.abc import Sequence
from pathlib import Path

from openai import AsyncOpenAI, OpenAIError

from app.core.exceptions import ExternalServiceError


class OpenAIEmbeddingProvider:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        dimensions: int,
        batch_size: int = 64,
    ) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text]))[0]

    async def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [text.strip() for text in texts]
        if not cleaned or any(not text for text in cleaned):
            raise ValueError("Nội dung dùng để tạo embedding không được để trống.")

        embeddings: list[list[float]] = []
        try:
            for start in range(0, len(cleaned), self._batch_size):
                batch = cleaned[start : start + self._batch_size]
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                    dimensions=self._dimensions,
                    encoding_format="float",
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                embeddings.extend(item.embedding for item in ordered)
        except (OpenAIError, AttributeError, TypeError) as exc:
            raise ExternalServiceError("Không thể tạo embedding bằng OpenAI.") from exc

        if len(embeddings) != len(cleaned) or any(
            len(vector) != self._dimensions for vector in embeddings
        ):
            raise ExternalServiceError("OpenAI trả về số lượng hoặc số chiều embedding không đúng.")
        return embeddings


class OpenAILlmProvider:
    def __init__(self, client: AsyncOpenAI, model: str, max_output_tokens: int) -> None:
        self._client = client
        self._model = model
        self._max_output_tokens = max_output_tokens
        prompt_path = Path(__file__).parents[1] / "prompts" / "system.txt"
        self._instructions = prompt_path.read_text(encoding="utf-8").strip()

    async def answer(
        self,
        question: str,
        context: str,
        response_tone: str = "friendly",
        response_language: str = "vi",
    ) -> str:
        language_instruction = (
            "Trả lời bằng tiếng Anh." if response_language == "en" else "Trả lời bằng tiếng Việt."
        )
        tone_instructions = {
            "friendly": "Giọng điệu thân thiện và chuyên nghiệp.",
            "concise": "Trả lời ngắn gọn và trực tiếp.",
            "formal": "Giọng điệu trang trọng.",
        }
        user_content = (
            "CÂU HỎI:\n"
            f"{question}\n\n"
            "NGUỒN THAM KHẢO ĐƯỢC TRUY XUẤT:\n"
            f"{context}\n\n"
            f"{language_instruction}\n"
            f"{tone_instructions.get(response_tone, tone_instructions['friendly'])}\n"
            "Trả lời bằng tiếng Việt và dẫn nguồn [S1], [S2] khi sử dụng."
        )
        try:
            response = await self._client.responses.create(
                model=self._model,
                instructions=self._instructions,
                input=user_content,
                max_output_tokens=self._max_output_tokens,
                store=False,
            )
            answer = response.output_text.strip()
        except (OpenAIError, AttributeError, TypeError) as exc:
            raise ExternalServiceError("Không thể tạo câu trả lời bằng OpenAI.") from exc

        if not answer:
            raise ExternalServiceError("OpenAI trả về câu trả lời rỗng.")
        return answer
