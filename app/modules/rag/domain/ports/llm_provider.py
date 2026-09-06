"""Language model provider port."""

from typing import Protocol


class LlmProvider(Protocol):
    async def answer(self, question: str, context: str) -> str: ...
