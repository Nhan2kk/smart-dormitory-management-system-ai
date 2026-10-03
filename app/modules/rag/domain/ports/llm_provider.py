"""Language model provider port."""

from typing import Protocol


class LlmProvider(Protocol):
    async def answer(
        self, question: str, context: str, response_tone: str, response_language: str
    ) -> str: ...

    async def answer_general(
        self, question: str, response_tone: str, response_language: str
    ) -> str: ...

    async def is_general_question(self, question: str) -> bool: ...

    async def rewrite_question(self, history: str, question: str) -> str:
        """Viết lại câu hỏi nối tiếp thành câu hỏi độc lập để truy xuất tài liệu."""
        ...
