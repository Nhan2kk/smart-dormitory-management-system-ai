from app.modules.chat_agent.domain.financial_answer import FinancialAnswerComposer
from app.modules.chat_agent.domain.financial_facts import FinancialFacts
from app.modules.chat_agent.domain.numeric_evidence import NumericEvidence

DEBT_RESULT = {
    "outstandingAmount": 1200000,
    "overdueAmount": 0,
    "facts": [
        {
            "kind": "outstanding",
            "amount": 1200000,
            "text": "Tổng số tiền bạn còn phải trả: 1.200.000 đ.",
        },
        {"kind": "money", "amount": 0, "text": "Trong đó đã quá hạn: 0 đ."},
    ],
}
PROFILE_RESULT = {"studentCode": "21000001", "building": "A1", "roomNumber": "101"}
OVERVIEW_RESULT = {
    "revenue": 452000000,
    "snapshot": {"overdueAmount": 0, "vacantBeds": 130},
    "occupancyRatePercent": 84.6,
    "facts": [
        {"kind": "money", "amount": 452000000, "text": "Doanh thu: 452.000.000 đ."},
        {
            "kind": "outstanding",
            "amount": 40000000,
            "text": "Công nợ chưa thu của các khoản phát sinh từ 2026-09-01 đến 2026-09-30: "
            "40.000.000 đ.",
        },
        {"kind": "money", "amount": 0, "text": "Công nợ quá hạn hiện tại trên toàn hệ thống: 0 đ."},
    ],
}


def compose(answer: str, *results: dict[str, object]) -> str:
    evidence = NumericEvidence()
    facts = FinancialFacts()
    for result in results:
        evidence.add(result)
        facts.add(result)
    return FinancialAnswerComposer(evidence, facts).compose(answer)


def system_text(result: dict[str, object]) -> str:
    facts = FinancialFacts()
    facts.add(result)
    return "\n".join(facts.texts())


def test_non_money_part_of_a_multi_question_answer_is_kept() -> None:
    answer = compose("Bạn ở phòng 101 tòa A1, còn nợ 1.200.000 đ.", PROFILE_RESULT, DEBT_RESULT)

    assert answer == "Bạn ở phòng 101 tòa A1.\n" + system_text(DEBT_RESULT)


def test_wrong_zero_total_is_never_kept_in_any_wording() -> None:
    for wrong in (
        "Tổng công nợ của bạn là 0 VND.",
        "Số dư cần thanh toán: 0 đ.",
        "You have 0 VND outstanding.",
        "Bạn ở phòng 101 và tổng tiền là 0 đồng.",
    ):
        answer = compose(wrong, PROFILE_RESULT, DEBT_RESULT)
        assert "0 VND" not in answer
        assert "0 đồng" not in answer
        assert answer.endswith(system_text(DEBT_RESULT))


def test_management_wrong_zero_total_is_replaced_by_overview_outstanding() -> None:
    answer = compose("Tỉ lệ lấp đầy là 84,6%, tổng công nợ toàn KTX là 0 đ.", OVERVIEW_RESULT)

    assert answer == "Tỉ lệ lấp đầy là 84,6%.\n" + system_text(OVERVIEW_RESULT)


def test_kept_clause_with_unsupported_number_is_dropped() -> None:
    answer = compose("Bạn ở phòng 9999, còn nợ 1.200.000 đ.", PROFILE_RESULT, DEBT_RESULT)

    assert answer == system_text(DEBT_RESULT)


def test_english_answer_keeps_room_and_replaces_money() -> None:
    answer = compose(
        "You are in room 101 in building A1 and you owe 1,200,000 VND.",
        PROFILE_RESULT,
        DEBT_RESULT,
    )

    assert answer.startswith("You are in room 101 in building A1.\n")
    assert "owe" not in answer
