"""Route của trợ lý tra cứu dữ liệu (chỉ Spring Boot gọi, qua X-Service-Token)."""

from fastapi import APIRouter

from app.api.dependencies import ContainerDependency
from app.modules.chat_agent.api.schemas import (
    AgentContinueRequest,
    AgentStartRequest,
    AgentStepResponse,
)
from app.modules.chat_agent.application.dto import ResumeAgentCommand, StartAgentCommand

router = APIRouter()


@router.post(
    "/chat/agent",
    response_model=AgentStepResponse,
    summary="Ask a question that may need role-scoped system data",
)
async def start_agent(
    payload: AgentStartRequest, container: ContainerDependency
) -> AgentStepResponse:
    assert container.chat_agent is not None
    step = await container.chat_agent.start(
        StartAgentCommand(
            question=payload.question,
            user_id=payload.user_id,
            actor_role=payload.actor_role,
            tools=tuple(tool.to_entity() for tool in payload.tools),
            refusal_message=payload.refusal_message,
            conversation_id=payload.conversation_id,
            response_tone=payload.response_tone,
            response_language=payload.response_language,
            allow_out_of_scope=payload.allow_out_of_scope,
            use_regulations=payload.use_regulations,
        )
    )
    return AgentStepResponse.from_entity(step)


@router.post(
    "/chat/agent/continue",
    response_model=AgentStepResponse,
    summary="Send tool results executed by the backend and continue the answer",
)
async def continue_agent(
    payload: AgentContinueRequest, container: ContainerDependency
) -> AgentStepResponse:
    assert container.chat_agent is not None
    step = await container.chat_agent.resume(
        ResumeAgentCommand(
            turn_id=payload.turn_id,
            user_id=payload.user_id,
            results=tuple(result.to_entity() for result in payload.tool_results),
        )
    )
    return AgentStepResponse.from_entity(step)
