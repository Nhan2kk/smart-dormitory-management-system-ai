"""Lệnh đầu vào của luồng trợ lý tra cứu dữ liệu."""

from dataclasses import dataclass

from app.modules.chat_agent.domain.entities import AgentToolResult, AgentToolSpec


@dataclass(frozen=True, slots=True)
class StartAgentCommand:
    question: str
    user_id: str
    actor_role: str
    tools: tuple[AgentToolSpec, ...]
    refusal_message: str
    conversation_id: str | None = None
    response_tone: str = "friendly"
    response_language: str = "vi"
    allow_out_of_scope: bool = False
    use_regulations: bool = True


@dataclass(frozen=True, slots=True)
class ResumeAgentCommand:
    turn_id: str
    user_id: str
    results: tuple[AgentToolResult, ...]
