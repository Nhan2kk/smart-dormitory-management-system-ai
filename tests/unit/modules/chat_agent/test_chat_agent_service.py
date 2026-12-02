from collections.abc import Sequence
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import ExternalServiceRateLimitError, NotFoundError
from app.modules.chat_agent.application.chat_agent_service import ChatAgentService
from app.modules.chat_agent.application.dto import ResumeAgentCommand, StartAgentCommand
from app.modules.chat_agent.application.instructions import AgentInstructionBuilder
from app.modules.chat_agent.domain.entities import (
    AgentIntent,
    AgentModelReply,
    AgentStepStatus,
    AgentToolCall,
    AgentToolResult,
    AgentToolSpec,
    AgentTurn,
)
from app.modules.rag.application.use_cases.ask_question import AskQuestion
from app.modules.rag.domain.entities.chunk import RetrievedChunk
from app.modules.rag.domain.services.conversation_history import ConversationHistory
from tests.fakes import FakeEmbeddingProvider, FakeLlmProvider, FakeRepository

REFUSAL = "Mình chỉ tra cứu được dữ liệu của chính bạn."
DEBT_TOOL = AgentToolSpec("xem_cong_no", "Công nợ của sinh viên đang hỏi", {"type": "object"})


class ScriptedAgentLlm:
    """Model giả: trả lần lượt các phản hồi đã định sẵn và ghi lại mọi lần gọi."""

    def __init__(self, intent: AgentIntent, replies: list[tuple[list[AgentToolCall], str]]):
        self.intent = intent
        self.replies = list(replies)
        self.allow_tools_history: list[bool] = []
        self.appended: list[list[AgentToolResult]] = []

    async def classify_intent(self, prompt: str) -> AgentIntent:
        self.classified_prompt = prompt
        return self.intent

    def start_contents(self, prompt: str) -> list[str]:
        return [f"user:{prompt}"]

    def append_tool_results(
        self, contents: list[str], results: Sequence[AgentToolResult]
    ) -> list[str]:
        self.appended.append(list(results))
        return [*contents, "tool-results"]

    async def generate(
        self,
        contents: list[str],
        tools: Sequence[AgentToolSpec],
        instructions: str,
        allow_tools: bool,
    ) -> AgentModelReply:
        del tools, instructions
        self.allow_tools_history.append(allow_tools)
        calls, text = self.replies.pop(0)
        return AgentModelReply([*contents, "model"], tuple(calls), text)


class InMemoryTurnRepository:
    def __init__(self) -> None:
        self.turns: dict[str, AgentTurn] = {}

    async def save(self, turn: AgentTurn) -> None:
        self.turns[turn.turn_id] = replace(turn, tools_used=list(turn.tools_used))

    async def take(self, turn_id: str, user_id: str) -> AgentTurn | None:
        turn = self.turns.get(turn_id)
        if turn is None or turn.user_id != user_id:
            return None
        return self.turns.pop(turn_id)


def build_service(
    llm: ScriptedAgentLlm,
    repository: FakeRepository | None = None,
    rag_llm: FakeLlmProvider | None = None,
    max_rounds: int = 3,
    max_tool_calls: int = 6,
    result_max_chars: int = 200,
) -> tuple[ChatAgentService, InMemoryTurnRepository, FakeRepository]:
    repository = repository or FakeRepository()
    turns = InMemoryTurnRepository()
    ask_question = AskQuestion(
        repository, repository, FakeEmbeddingProvider(), rag_llm or FakeLlmProvider(), 5, 100, 0.5
    )
    service = ChatAgentService(
        llm,
        turns,
        repository,
        ask_question,
        AgentInstructionBuilder(
            "{actor_description} {today} {language_instruction} {tone_instruction}"
        ),
        max_rounds=max_rounds,
        max_tool_calls=max_tool_calls,
        turn_ttl_seconds=600,
        result_max_chars=result_max_chars,
    )
    return service, turns, repository


def start_command(tools: tuple[AgentToolSpec, ...] = (DEBT_TOOL,)) -> StartAgentCommand:
    return StartAgentCommand(
        question="Tôi còn nợ bao nhiêu?",
        user_id="student-1",
        actor_role="STUDENT",
        tools=tools,
        refusal_message=REFUSAL,
    )


async def test_quota_during_classification_stops_without_rag_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [])
    classify = AsyncMock(side_effect=ExternalServiceRateLimitError("Quota", 71233))
    monkeypatch.setattr(llm, "classify_intent", classify)
    service, turns, repository = build_service(llm)
    rag = AsyncMock()
    monkeypatch.setattr(service._ask_question, "execute", rag)

    with pytest.raises(ExternalServiceRateLimitError):
        await service.start(start_command())

    classify.assert_awaited_once()
    rag.assert_not_awaited()
    assert not llm.allow_tools_history
    assert not turns.turns


async def test_data_question_requests_tool_then_answers_from_backend_result() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], "Bạn còn nợ 1.200.000 đ.")],
    )
    service, turns, repository = build_service(llm)

    step = await service.start(start_command())

    assert step.status == AgentStepStatus.TOOL_CALLS
    assert [call.name for call in step.tool_calls] == ["xem_cong_no"]
    assert step.turn_id in turns.turns

    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id,
            "student-1",
            (AgentToolResult("c1", "xem_cong_no", True, {"tong_no": 1200000}),),
        )
    )

    assert answer.status == AgentStepStatus.ANSWERED
    assert answer.answer == "Bạn còn nợ 1.200.000 đ."
    assert answer.data_answer is True
    assert not turns.turns
    assert repository.interactions[-1]["data_answer"] is True
    assert repository.interactions[-1]["tools_used"] == ["xem_cong_no"]


async def test_backend_utc_timestamps_reach_model_in_vietnam_time() -> None:
    campaign_tool = AgentToolSpec("dot_dang_ky", "Đợt đăng ký", {"type": "object"})
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [
            ([AgentToolCall("c1", "dot_dang_ky", {})], ""),
            ([], "Đợt mở từ 23:00 04/11/2026 đến 00:00 04/12/2026."),
        ],
    )
    service, _turns, _repository = build_service(llm, result_max_chars=2000)
    step = await service.start(start_command(tools=(campaign_tool,)))

    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id,
            "student-1",
            (
                AgentToolResult(
                    "c1",
                    "dot_dang_ky",
                    True,
                    {
                        "registrationStart": "2026-11-04T16:00Z",
                        "registrationEnd": "2026-12-03T17:00Z",
                    },
                ),
            ),
        )
    )

    assert llm.appended[0][0].data == {
        "registrationStart": "23:00 04/11/2026",
        "registrationEnd": "00:00 04/12/2026",
    }
    assert answer.answer == "Đợt mở từ 23:00 04/11/2026 đến 00:00 04/12/2026."


async def test_undeclared_tool_is_never_forwarded_to_backend() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "doanh_thu_toan_ktx", {})], ""), ([], "Doanh thu là 5 tỷ.")],
    )
    service, turns, repository = build_service(llm)

    step = await service.start(start_command())

    # Không có gì gửi cho Spring Boot; model nhận lỗi và không có dữ liệu thật nào được dùng,
    # nên câu trả lời (có thể bịa số) bị thay bằng câu từ chối chuẩn.
    assert step.status == AgentStepStatus.ANSWERED
    assert step.answer == REFUSAL
    assert step.data_answer is False
    assert llm.appended[0][0].ok is False
    assert not turns.turns
    assert repository.interactions[-1]["answer"] == REFUSAL


async def test_answer_without_successful_tool_result_is_replaced_by_refusal() -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [([], "Doanh thu tháng này khoảng 300 triệu.")])
    service, _, _ = build_service(llm)

    step = await service.start(start_command())

    assert step.answer == REFUSAL
    assert step.data_answer is False


async def test_failed_tool_result_does_not_count_as_data() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], "Bạn không nợ gì.")],
    )
    service, _, _ = build_service(llm)
    step = await service.start(start_command())

    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id,
            "student-1",
            (AgentToolResult("c1", "xem_cong_no", False, error="Không có quyền"),),
        )
    )

    assert answer.answer == REFUSAL


async def test_resume_by_another_user_is_rejected() -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [([AgentToolCall("c1", "xem_cong_no", {})], "")])
    service, turns, _ = build_service(llm)
    step = await service.start(start_command())

    with pytest.raises(NotFoundError):
        await service.resume(ResumeAgentCommand(step.turn_id, "student-2", ()))
    assert step.turn_id in turns.turns


async def test_missing_or_renamed_result_becomes_error_for_model() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], "Chưa tra cứu được.")],
    )
    service, _, _ = build_service(llm)
    step = await service.start(start_command())

    await service.resume(
        ResumeAgentCommand(
            step.turn_id, "student-1", (AgentToolResult("c1", "tool_khac", True, {"x": 1}),)
        )
    )

    sent = llm.appended[0][0]
    assert sent.ok is False
    assert sent.name == "xem_cong_no"


async def test_oversized_result_is_not_sent_to_model() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], "...")],
    )
    service, _, _ = build_service(llm)
    step = await service.start(start_command())

    await service.resume(
        ResumeAgentCommand(
            step.turn_id, "student-1", (AgentToolResult("c1", "xem_cong_no", True, "x" * 500),)
        )
    )

    assert llm.appended[0][0].ok is False


async def test_tools_are_disabled_after_max_rounds() -> None:
    call = AgentToolCall("c1", "xem_cong_no", {})
    llm = ScriptedAgentLlm(AgentIntent.DATA, [([call], ""), ([call], "Đã có kết quả tra cứu.")])
    service, _, _ = build_service(llm, max_rounds=1)
    step = await service.start(start_command())

    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id, "student-1", (AgentToolResult("c1", "xem_cong_no", True, {"no": 0}),)
        )
    )

    assert llm.allow_tools_history == [True, False]
    assert answer.status == AgentStepStatus.ANSWERED
    assert answer.answer == "Đã có kết quả tra cứu."


async def test_tool_calls_beyond_limit_are_answered_locally() -> None:
    calls = [AgentToolCall(f"c{index}", "xem_cong_no", {}) for index in range(3)]
    llm = ScriptedAgentLlm(AgentIntent.DATA, [(calls, "")])
    service, turns, _ = build_service(llm, max_tool_calls=2)

    step = await service.start(start_command())

    assert [call.id for call in step.tool_calls] == ["c0", "c1"]
    assert [result.id for result in turns.turns[step.turn_id].local_results] == ["c2"]


async def test_regulation_question_uses_existing_rag_flow() -> None:
    chunk = RetrievedChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.pdf",
        content="Sinh viên phải về trước 23 giờ.",
        score=0.91,
    )
    llm = ScriptedAgentLlm(AgentIntent.REGULATION, [])
    service, _, _ = build_service(
        llm, FakeRepository([chunk]), FakeLlmProvider("Về trước 23 giờ [S1].")
    )

    step = await service.start(start_command())

    assert step.intent == AgentIntent.REGULATION
    assert step.grounded is True
    assert step.citations[0].filename == "noi-quy.pdf"
    assert llm.allow_tools_history == []


async def test_data_question_without_any_tool_is_refused() -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [([], "Doanh thu là 1 tỷ.")])
    service, _, _ = build_service(llm)

    step = await service.start(start_command(tools=()))

    assert llm.allow_tools_history == [False]
    assert step.answer == REFUSAL


def past_debt_answer(repository: FakeRepository, tools_used: list[str]) -> None:
    repository.interactions.append(
        {
            "conversation_id": "conv-1",
            "user_id": "student-1",
            "question": "Tôi nợ bao nhiêu?",
            "answer": "Bạn nợ 7.700.000 đ.",
            "intent": "DATA",
            "tools_used": tools_used,
        }
    )


async def test_old_data_answer_is_hidden_when_its_tool_is_no_longer_allowed() -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [([], "Không có dữ liệu.")])
    service, _, repository = build_service(llm)
    past_debt_answer(repository, ["xem_cong_no"])
    other_tool = AgentToolSpec("xem_ho_so_ca_nhan", "Hồ sơ", {"type": "object"})

    await service.start(replace(start_command(tools=(other_tool,)), conversation_id="conv-1"))

    assert "7.700.000" not in llm.classified_prompt
    assert ConversationHistory.HIDDEN_ANSWER in llm.classified_prompt


async def test_old_data_answer_stays_when_tool_is_still_allowed() -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [([], "...")])
    service, _, repository = build_service(llm)
    past_debt_answer(repository, ["xem_cong_no"])

    await service.start(replace(start_command(), conversation_id="conv-1"))

    assert "7.700.000" in llm.classified_prompt


async def test_regulation_flow_never_sees_old_data_answers() -> None:
    rag_llm = FakeLlmProvider("Không rõ.")
    llm = ScriptedAgentLlm(AgentIntent.REGULATION, [])
    service, _, repository = build_service(llm, rag_llm=rag_llm)
    past_debt_answer(repository, ["xem_cong_no"])

    await service.start(replace(start_command(), conversation_id="conv-1"))

    assert rag_llm.rewrite_inputs is not None
    assert "7.700.000" not in rag_llm.rewrite_inputs[0]


async def test_answer_with_figure_missing_from_tool_data_is_replaced() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [
            ([AgentToolCall("c1", "xem_cong_no", {})], ""),
            ([], "Bạn còn nợ 1.200.000 đ, trước đó bạn từng nợ 7.700.000 đ."),
        ],
    )
    service, _, repository = build_service(llm)
    step = await service.start(start_command())

    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id,
            "student-1",
            (AgentToolResult("c1", "xem_cong_no", True, {"tong_no": 1200000}),),
        )
    )

    assert answer.answer == ChatAgentService.UNVERIFIED_ANSWER["vi"]
    assert answer.data_answer is True
    assert repository.interactions[-1]["figures_verified"] is False


async def test_user_supplied_amount_is_not_trusted_as_evidence() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], "Bạn nợ 9.000.000 đ.")],
    )
    service, _, repository = build_service(llm)
    step = await service.start(
        replace(start_command(), question="Tôi nợ 9.000.000 đồng đúng không?")
    )
    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id,
            "student-1",
            (AgentToolResult("c1", "xem_cong_no", True, {"debt": 1200000}),),
        )
    )
    assert answer.answer == ChatAgentService.UNVERIFIED_ANSWER["vi"]
    assert repository.interactions[-1]["figures_verified"] is False


async def test_grouped_tool_authorities_are_saved_with_answer() -> None:
    tool = AgentToolSpec("yeu_cau_dang_cho", "Requests", {"type": "object"}, ("tra_phong.xem",))
    llm = ScriptedAgentLlm(
        AgentIntent.DATA, [([AgentToolCall("c1", tool.name, {})], ""), ([], "Có 2 yêu cầu.")]
    )
    service, _, repository = build_service(llm)
    step = await service.start(start_command((tool,)))
    await service.resume(
        ResumeAgentCommand(
            step.turn_id, "student-1", (AgentToolResult("c1", tool.name, True, {"count": 2}),)
        )
    )
    assert repository.interactions[-1]["tool_authorities"] == {tool.name: ["tra_phong.xem"]}


DEBT_FACTS = {
    "outstandingAmount": 1200000,
    "dueSoonAmount": 0,
    "facts": [
        {
            "kind": "outstanding",
            "amount": 1200000,
            "text": "Tổng số tiền bạn còn phải trả: 1.200.000 đ.",
        },
        {"kind": "money", "amount": 0, "text": "Sắp đến hạn: 0 đ."},
    ],
}


async def answer_after_debt_tool(model_answer: str, data: dict[str, object]) -> str | None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], model_answer)],
    )
    service, _, _ = build_service(llm, result_max_chars=5000)
    step = await service.start(start_command())
    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id, "student-1", (AgentToolResult("c1", "xem_cong_no", True, data),)
        )
    )
    return answer.answer


async def test_false_no_debt_claims_are_replaced_by_system_facts() -> None:
    for wrong in (
        "Bạn không còn nợ, 0 đồng.",
        "Bạn chỉ nợ 900 đồng.",
        "Bạn đã thanh toán hết rồi nhé.",
        "You owe nothing.",
        "Tổng công nợ của bạn là 0 VND.",
        "Số tiền cần thanh toán là 0 đ.",
        "Bạn chỉ phải trả 0 đồng.",
        "Your outstanding balance is 0 VND.",
    ):
        answer = await answer_after_debt_tool(wrong, DEBT_FACTS)
        assert answer == "Tổng số tiền bạn còn phải trả: 1.200.000 đ.\nSắp đến hạn: 0 đ."


async def test_debt_answer_always_uses_field_bound_system_statements() -> None:
    correct = "Bạn còn nợ 1.200.000 đ, khoản sắp đến hạn là 0 đ."
    assert await answer_after_debt_tool(correct, DEBT_FACTS) == (
        "Tổng số tiền bạn còn phải trả: 1.200.000 đ.\nSắp đến hạn: 0 đ."
    )


async def test_zero_outstanding_uses_system_statement() -> None:
    data = {
        "outstandingAmount": 0,
        "facts": [{"kind": "outstanding", "amount": 0, "text": "Tổng số tiền còn phải trả: 0 đ."}],
    }
    assert await answer_after_debt_tool("Bạn không còn nợ, 0 đồng.", data) == (
        "Tổng số tiền còn phải trả: 0 đ."
    )


async def test_debt_system_answer_is_saved_in_history() -> None:
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [([AgentToolCall("c1", "xem_cong_no", {})], ""), ([], "Total debt is 0 VND.")],
    )
    service, _, repository = build_service(llm, result_max_chars=5000)
    step = await service.start(replace(start_command(), response_language="en"))
    data = {
        "outstandingAmount": 1200000,
        "overdueAmount": 0,
        "facts": [
            {
                "kind": "outstanding",
                "amount": 1200000,
                "text": "Total amount you still owe: 1,200,000 VND.",
            },
            {"kind": "money", "amount": 0, "text": "Of which overdue: 0 VND."},
        ],
    }
    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id, "student-1", (AgentToolResult("c1", "xem_cong_no", True, data),)
        )
    )
    expected = "Total amount you still owe: 1,200,000 VND.\nOf which overdue: 0 VND."
    assert answer.answer == expected
    assert repository.interactions[-1]["answer"] == expected
    assert repository.interactions[-1]["answer_source"] == "system_facts"


async def test_no_debt_claim_without_structured_basis_uses_standalone_fallback() -> None:
    answer = await answer_after_debt_tool("Bạn không còn nợ.", {"items": []})
    assert answer == ChatAgentService.UNVERIFIED_ANSWER["vi"]
    assert "bên dưới" not in answer


async def test_multi_tool_answer_keeps_room_and_takes_money_from_system() -> None:
    profile = AgentToolSpec("xem_ho_so_ca_nhan", "Hồ sơ", {"type": "object"})
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [
            (
                [
                    AgentToolCall("c1", "xem_ho_so_ca_nhan", {}),
                    AgentToolCall("c2", "xem_cong_no", {}),
                ],
                "",
            ),
            ([], "Bạn ở phòng 101 tòa A1, tổng công nợ của bạn là 0 VND."),
        ],
    )
    service, _, repository = build_service(llm, result_max_chars=5000)
    step = await service.start(start_command(tools=(profile, DEBT_TOOL)))

    answer = await service.resume(
        ResumeAgentCommand(
            step.turn_id,
            "student-1",
            (
                AgentToolResult("c1", "xem_ho_so_ca_nhan", True, {"roomNumber": "101"}),
                AgentToolResult("c2", "xem_cong_no", True, DEBT_FACTS),
            ),
        )
    )

    assert answer.answer is not None
    assert answer.answer.startswith("Bạn ở phòng 101 tòa A1.\n")
    assert "Tổng số tiền bạn còn phải trả: 1.200.000 đ." in answer.answer
    assert "0 VND" not in answer.answer
    assert repository.interactions[-1]["answer"] == answer.answer
