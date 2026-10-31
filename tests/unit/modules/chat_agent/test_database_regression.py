"""Offline regression fixtures, not a live Gemini tool-selection accuracy evaluation."""

import json
from pathlib import Path

import pytest

from app.modules.chat_agent.application.dto import ResumeAgentCommand, StartAgentCommand
from app.modules.chat_agent.domain.entities import (
    AgentIntent,
    AgentStepStatus,
    AgentToolCall,
    AgentToolResult,
    AgentToolSpec,
)
from app.modules.chat_agent.domain.numeric_evidence import NumericEvidence
from tests.unit.modules.chat_agent.test_chat_agent_service import ScriptedAgentLlm, build_service

DATASET = Path(__file__).parents[3] / "evaluation/datasets/chat_database_regression_vi.jsonl"
CASES = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
async def test_database_evidence_and_refusal_round_trip(case: dict) -> None:
    name = case["expected_tool"]
    llm = ScriptedAgentLlm(
        AgentIntent.DATA,
        [
            ([AgentToolCall("call-1", name, {})], ""),
            ([], case["expected_answer"]),
        ],
    )
    service, _, _ = build_service(llm, result_max_chars=12000)
    tools = (
        (AgentToolSpec(name, "Công cụ được backend cấp quyền", {"type": "object"}),)
        if case["declared"]
        else ()
    )
    # Keep one unrelated declared tool in denied cases so unknown-tool rejection is exercised.
    if not tools:
        tools = (AgentToolSpec("cong_cu_khac", "Chỉ xem dữ liệu của mình", {"type": "object"}),)
    command = StartAgentCommand(
        case["question"], "user-1", case["actor_role"], tools, "Không có quyền tra cứu dữ liệu này."
    )
    step = await service.start(command)
    if case["declared"]:
        assert step.status == AgentStepStatus.TOOL_CALLS
        step = await service.resume(
            ResumeAgentCommand(
                step.turn_id, "user-1", (AgentToolResult("call-1", name, True, case["evidence"]),)
            )
        )
    assert step.status == AgentStepStatus.ANSWERED
    assert step.answer == case["expected_answer"]
    assert step.data_answer is case["declared"]


def test_large_display_lists_are_trimmed_without_changing_totals_or_financial_facts() -> None:
    llm = ScriptedAgentLlm(AgentIntent.DATA, [])
    service, _, _ = build_service(llm, result_max_chars=600)
    original = {
        "total": 1000,
        "value": 1250000,
        "rowsListed": 50,
        "items": [{"name": "Tài sản " + "x" * 80} for _ in range(50)],
        "facts": [{"kind": "outstanding", "amount": "1250000", "text": "Còn nợ 1.250.000 đ."}],
    }
    result = service._limit_size(AgentToolResult("call", "tra_cuu_du_lieu", True, original))
    assert result.ok
    assert result.data["total"] == 1000
    assert result.data["value"] == 1250000
    assert result.data["facts"] == original["facts"]
    assert result.data["truncated"]
    assert len(result.data["items"]) < 50
    assert len(original["items"]) == 50


def test_small_business_counts_and_nested_group_values_are_checked() -> None:
    evidence = NumericEvidence()
    evidence.add(
        {"total": 14, "groups": [{"group": "A1", "value": 9}, {"group": "A2", "value": 5}]}
    )
    assert evidence.unsupported_counts("Có 14 tài sản, 9 tài sản ở tòa A1.") == []
    assert evidence.unsupported_counts("Có 17 tài sản và 3 nhân viên.") == ["17", "3"]
