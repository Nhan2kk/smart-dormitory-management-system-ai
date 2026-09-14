"""Gemini adapters for document retrieval and grounded answers."""

from collections.abc import Sequence
from math import sqrt
from pathlib import Path

from google import genai
from google.genai import errors, types

from app.core.exceptions import ExternalServiceError


class GeminiEmbeddingProvider:
    def __init__(
        self, client: genai.Client, model: str, dimensions: int, batch_size: int = 32
    ) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], task_type="RETRIEVAL_QUERY"))[0]

    async def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        cleaned = [text.strip() for text in texts]
        if not cleaned or any(not text for text in cleaned):
            raise ValueError("Nội dung dùng để tạo embedding không được để trống.")

        vectors: list[list[float]] = []
        try:
            for start in range(0, len(cleaned), self._batch_size):
                response = await self._client.aio.models.embed_content(
                    model=self._model,
                    contents=cleaned[start : start + self._batch_size],
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self._dimensions,
                    ),
                )
                vectors.extend(
                    list(embedding.values or []) for embedding in response.embeddings or []
                )
        except (errors.APIError, ValueError, TypeError, AttributeError) as exc:
            raise ExternalServiceError("Không thể tạo embedding bằng Gemini.") from exc

        if len(vectors) != len(cleaned) or any(
            len(vector) != self._dimensions for vector in vectors
        ):
            raise ExternalServiceError("Gemini trả về số lượng hoặc số chiều embedding không đúng.")
        if self._model == "gemini-embedding-001" and self._dimensions < 3072:
            normalized: list[list[float]] = []
            for vector in vectors:
                magnitude = sqrt(sum(value * value for value in vector))
                if not magnitude:
                    raise ExternalServiceError("Gemini trả về embedding không hợp lệ.")
                normalized.append([value / magnitude for value in vector])
            return normalized
        return vectors


class GeminiLlmProvider:
    def __init__(self, client: genai.Client, model: str, max_output_tokens: int) -> None:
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
        prompt = (
            f"CÂU HỎI:\n{question}\n\n"
            f"NGUỒN THAM KHẢO ĐƯỢC TRUY XUẤT:\n{context}\n\n"
            f"{language_instruction}\n"
            f"{tone_instructions.get(response_tone, tone_instructions['friendly'])}\n"
            "Dẫn nguồn [S1], [S2] khi sử dụng."
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self._instructions,
                    max_output_tokens=self._max_output_tokens,
                    thinking_config=(
                        types.ThinkingConfig(thinking_budget=0)
                        if self._model == "gemini-2.5-flash"
                        else None
                    ),
                ),
            )
            answer = (response.text or "").strip()
        except (errors.APIError, ValueError, TypeError, AttributeError) as exc:
            raise ExternalServiceError("Không thể tạo câu trả lời bằng Gemini.") from exc

        if not answer:
            raise ExternalServiceError("Gemini trả về câu trả lời rỗng.")
        return answer
