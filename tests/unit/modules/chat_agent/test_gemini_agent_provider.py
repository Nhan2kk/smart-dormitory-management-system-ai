from types import SimpleNamespace
from typing import Any, cast

from google import genai
from google.genai import types

from app.modules.chat_agent.domain.entities import AgentIntent, AgentToolResult, AgentToolSpec
from app.modules.chat_agent.infrastructure.gemini_agent_provider import GeminiAgentProvider

TOOL = AgentToolSpec(
    "xem_hoa_don",
    "Hóa đơn của sinh viên đang hỏi",
    {"type": "object", "properties": {"trang_thai": {"type": "string"}}},
)


class FakeModels:
    def __init__(self, response: types.GenerateContentResponse) -> None:
        self.response = response
        self.requests: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> types.GenerateContentResponse:
        self.requests.append(kwargs)
        return self.response


def provider_with(parts: list[types.Part]) -> tuple[GeminiAgentProvider, FakeModels]:
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )
    models = FakeModels(response)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GeminiAgentProvider(cast(genai.Client, client), "gemini-2.5-flash", 500, 0), models


async def test_function_call_is_parsed_and_signature_survives_serialization() -> None:
    call_part = types.Part(
        function_call=types.FunctionCall(name="xem_hoa_don", args={"trang_thai": "UNPAID"}),
        thought_signature=b"\x00\xffsig",
    )
    provider, models = provider_with([call_part])

    reply = await provider.generate(provider.start_contents("Hóa đơn?"), [TOOL], "rules", True)

    assert [call.name for call in reply.tool_calls] == ["xem_hoa_don"]
    assert reply.tool_calls[0].arguments == {"trang_thai": "UNPAID"}
    restored = types.Content.model_validate_json(reply.contents[-1])
    assert restored.parts[0].thought_signature == b"\x00\xffsig"
    config = models.requests[0]["config"]
    assert config.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.AUTO
    assert config.automatic_function_calling.disable is True


async def test_tools_stay_declared_but_disabled_when_not_allowed() -> None:
    provider, models = provider_with([types.Part.from_text(text="Bạn còn 2 hóa đơn.")])

    reply = await provider.generate(provider.start_contents("Hóa đơn?"), [TOOL], "rules", False)

    assert reply.text == "Bạn còn 2 hóa đơn."
    config = models.requests[0]["config"]
    assert config.tools[0].function_declarations[0].name == "xem_hoa_don"
    assert config.tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.NONE


def test_tool_results_are_wrapped_as_data() -> None:
    provider, _ = provider_with([])
    contents = provider.append_tool_results(
        provider.start_contents("q"),
        [
            AgentToolResult("c1", "xem_hoa_don", True, [{"so_tien": 100}]),
            AgentToolResult("local-1-0", "khac", False, error="Không khả dụng"),
        ],
    )

    parts = types.Content.model_validate_json(contents[-1]).parts
    assert parts[0].function_response.response == {
        "kind": "system_data",
        "data": [{"so_tien": 100}],
    }
    assert parts[1].function_response.id is None
    assert parts[1].function_response.response["kind"] == "system_error"


async def test_classifier_maps_label_and_defaults_to_regulation() -> None:
    provider, models = provider_with([types.Part.from_text(text="DATA")])
    assert await provider.classify_intent("CÂU HỎI: Tôi nợ bao nhiêu?") == AgentIntent.DATA

    models.response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[types.Part.from_text(text="???")])
            )
        ]
    )
    assert await provider.classify_intent("CÂU HỎI: abc") == AgentIntent.REGULATION
