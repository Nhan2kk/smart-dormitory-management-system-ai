"""Schema request/response của trợ lý tra cứu dữ liệu."""

from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.modules.chat_agent.domain.entities import AgentStep, AgentToolResult, AgentToolSpec
from app.modules.rag.api.schemas import CitationResponse


class AgentToolSpecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    # Structured lookup advertises the caller-specific allowlisted catalog here.
    description: str = Field(min_length=1, max_length=16000)
    parameters: dict[str, Any]
    authorities: list[str] = Field(default_factory=list, max_length=100)

    def to_entity(self) -> AgentToolSpec:
        return AgentToolSpec(self.name, self.description, self.parameters, tuple(self.authorities))


class AgentStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=2000)
    user_id: str = Field(min_length=1, max_length=100)
    actor_role: Literal["STUDENT", "ADMIN", "EMPLOYEE"]
    tools: list[AgentToolSpecRequest] = Field(default_factory=list, max_length=40)
    refusal_message: str = Field(min_length=1, max_length=600)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=100)
    response_tone: Literal["friendly", "concise", "formal"] = "friendly"
    response_language: Literal["vi", "en"] = "vi"
    allow_out_of_scope: bool = False
    use_regulations: bool = True


class AgentToolResultRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=64)
    ok: bool
    data: Any = None
    error: str | None = Field(default=None, max_length=500)

    def to_entity(self) -> AgentToolResult:
        return AgentToolResult(self.id, self.name, self.ok, self.data, self.error)


class AgentContinueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(min_length=1, max_length=100)
    user_id: str = Field(min_length=1, max_length=100)
    tool_results: list[AgentToolResultRequest] = Field(default_factory=list, max_length=20)


class AgentToolCallResponse(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class AgentStepResponse(BaseModel):
    status: Literal["tool_calls", "answered"]
    conversation_id: str
    intent: Literal["DATA", "REGULATION", "GENERAL"]
    turn_id: str | None = None
    tool_calls: list[AgentToolCallResponse] = Field(default_factory=list)
    answer: str | None = None
    interaction_id: str | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    grounded: bool = False
    out_of_scope_answer: bool = False
    data_answer: bool = False

    @classmethod
    def from_entity(cls, step: AgentStep) -> "AgentStepResponse":
        return cls(
            status=step.status.value,
            conversation_id=step.conversation_id,
            intent=step.intent.value,
            turn_id=step.turn_id,
            tool_calls=[
                AgentToolCallResponse(id=call.id, name=call.name, arguments=call.arguments)
                for call in step.tool_calls
            ],
            answer=step.answer,
            interaction_id=step.interaction_id,
            citations=[CitationResponse(**asdict(citation)) for citation in step.citations],
            grounded=step.grounded,
            out_of_scope_answer=step.out_of_scope_answer,
            data_answer=step.data_answer,
        )
