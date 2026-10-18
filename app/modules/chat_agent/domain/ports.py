"""Cổng (port) của luồng trợ lý tra cứu dữ liệu."""

from collections.abc import Sequence
from typing import Protocol

from app.modules.chat_agent.domain.entities import (
    AgentIntent,
    AgentModelReply,
    AgentToolResult,
    AgentToolSpec,
    AgentTurn,
)


class AgentLlmProvider(Protocol):
    async def classify_intent(self, prompt: str) -> AgentIntent:
        """``prompt``: câu hỏi hiện tại, kèm lịch sử hội thoại gần đây nếu có."""
        ...

    def start_contents(self, prompt: str) -> list[str]:
        """Hội thoại mới chỉ gồm lượt hỏi của người dùng."""
        ...

    def append_tool_results(
        self, contents: list[str], results: Sequence[AgentToolResult]
    ) -> list[str]: ...

    async def generate(
        self,
        contents: list[str],
        tools: Sequence[AgentToolSpec],
        instructions: str,
        allow_tools: bool,
    ) -> AgentModelReply: ...


class AgentTurnRepository(Protocol):
    async def save(self, turn: AgentTurn) -> None: ...

    async def take(self, turn_id: str, user_id: str) -> AgentTurn | None:
        """Lấy và xóa lượt đang chờ của đúng người hỏi (mỗi lượt chỉ tiếp tục được một lần)."""
        ...
