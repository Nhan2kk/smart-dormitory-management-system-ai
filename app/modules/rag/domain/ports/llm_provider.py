"""Language model provider port."""

from typing import Protocol


class LlmProvider(Protocol):
    async def answer(
        self, question: str, context: str, response_tone: str, response_language: str
    ) -> str: ...
