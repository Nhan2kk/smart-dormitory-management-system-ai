"""Thực thể của luồng trợ lý tra cứu dữ liệu."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from app.modules.rag.domain.entities.citation import Citation


class AgentIntent(StrEnum):
    """Nhóm câu hỏi: dữ liệu nghiệp vụ, nội quy/thủ tục (RAG) hoặc kiến thức chung."""

    DATA = "DATA"
    REGULATION = "REGULATION"
    GENERAL = "GENERAL"


class AgentStepStatus(StrEnum):
    TOOL_CALLS = "tool_calls"
    ANSWERED = "answered"


@dataclass(frozen=True, slots=True)
class AgentToolSpec:
    """Công cụ Spring Boot cho phép người hỏi dùng trong lượt này (đã lọc theo quyền)."""

    name: str
    description: str
    parameters: dict[str, Any]
    authorities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AgentToolResult:
    id: str
    name: str
    ok: bool
    data: Any = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AgentModelReply:
    """Một lần gọi model: nội dung hội thoại đã nối thêm lượt của model, kèm lời gọi công cụ
    hoặc câu trả lời văn bản."""

    contents: list[str]
    tool_calls: tuple[AgentToolCall, ...]
    text: str


@dataclass(slots=True)
class AgentTurn:
    """Lượt hỏi đang chờ Spring Boot trả kết quả công cụ.

    ``contents`` là hội thoại ở dạng do provider tự tuần tự hóa; ``local_results`` là kết quả
    AI service tự trả cho lời gọi không hợp lệ (công cụ không được khai báo, vượt giới hạn).
    """

    turn_id: str
    user_id: str
    conversation_id: str
    question: str
    actor_role: str
    response_tone: str
    response_language: str
    refusal_message: str
    tools: tuple[AgentToolSpec, ...]
    contents: list[str]
    pending_calls: tuple[AgentToolCall, ...]
    local_results: tuple[AgentToolResult, ...]
    round: int
    tool_call_count: int
    successful_results: int
    tools_used: list[str] = field(default_factory=list)
    # Các con số có căn cứ từ kết quả công cụ hợp lệ (xem NumericEvidence).
    evidence: list[str] = field(default_factory=list)
    # Câu số liệu tài chính chuẩn do Spring Boot dựng (xem FinancialFacts).
    facts: list[dict[str, str]] = field(default_factory=list)
    expires_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class AgentStep:
    """Kết quả trả về Spring Boot sau mỗi bước."""

    status: AgentStepStatus
    conversation_id: str
    intent: AgentIntent
    turn_id: str | None = None
    tool_calls: tuple[AgentToolCall, ...] = ()
    answer: str | None = None
    interaction_id: str | None = None
    citations: tuple[Citation, ...] = ()
    grounded: bool = False
    out_of_scope_answer: bool = False
    data_answer: bool = False
