"""Lưu tạm lượt hỏi đang chờ kết quả công cụ (MongoDB, tự xóa khi hết hạn)."""

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from pymongo import ASCENDING, AsyncMongoClient
from pymongo.errors import PyMongoError

from app.core.exceptions import ExternalServiceError
from app.modules.chat_agent.domain.entities import (
    AgentToolCall,
    AgentToolResult,
    AgentToolSpec,
    AgentTurn,
)


class MongoAgentTurnRepository:
    def __init__(self, client: AsyncMongoClient[Any], database_name: str) -> None:
        self._turns = client[database_name]["chat_agent_turns"]

    async def ensure_indexes(self) -> None:
        await self._turns.create_index("turn_id", unique=True)
        await self._turns.create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)

    async def save(self, turn: AgentTurn) -> None:
        try:
            await self._turns.insert_one(asdict(turn))
        except PyMongoError as exc:
            raise ExternalServiceError("Không lưu được lượt hỏi đang xử lý.") from exc

    async def take(self, turn_id: str, user_id: str) -> AgentTurn | None:
        try:
            item = await self._turns.find_one_and_delete({"turn_id": turn_id, "user_id": user_id})
        except PyMongoError as exc:
            raise ExternalServiceError("Không đọc được lượt hỏi đang xử lý.") from exc
        if item is None:
            return None
        # TTL index của MongoDB chỉ quét định kỳ (~60 giây) nên tự kiểm tra hạn thêm ở đây.
        expires_at = item.get("expires_at")
        if expires_at is not None:
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at < datetime.now(UTC):
                return None
        return AgentTurn(
            turn_id=item["turn_id"],
            user_id=item["user_id"],
            conversation_id=item["conversation_id"],
            question=item["question"],
            actor_role=item["actor_role"],
            response_tone=item["response_tone"],
            response_language=item["response_language"],
            refusal_message=item["refusal_message"],
            tools=tuple(AgentToolSpec(**tool) for tool in item["tools"]),
            contents=list(item["contents"]),
            pending_calls=tuple(AgentToolCall(**call) for call in item["pending_calls"]),
            local_results=tuple(AgentToolResult(**result) for result in item["local_results"]),
            round=item["round"],
            tool_call_count=item["tool_call_count"],
            successful_results=item["successful_results"],
            tools_used=list(item.get("tools_used", [])),
            evidence=list(item.get("evidence", [])),
            facts=list(item.get("facts", [])),
            expires_at=expires_at,
        )
