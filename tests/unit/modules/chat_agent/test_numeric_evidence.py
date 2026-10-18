from app.modules.chat_agent.domain.numeric_evidence import NumericEvidence


def evidence_with(*data: object) -> NumericEvidence:
    evidence = NumericEvidence()
    for item in data:
        evidence.add(item)
    return evidence


def test_amount_in_vietnamese_or_english_format_is_supported() -> None:
    evidence = evidence_with({"outstandingAmount": 1200000, "overdueAmount": 500000})

    assert evidence.unsupported("Bạn còn nợ 1.200.000 đ, quá hạn 500.000 đ.") == []
    assert evidence.unsupported("You owe 1,200,000 VND.") == []


def test_invented_amount_is_reported() -> None:
    evidence = evidence_with({"outstandingAmount": 1200000})

    assert evidence.unsupported("Bạn còn nợ 3.400.000 đ.") == ["3.400.000"]


def test_difference_and_sum_of_two_figures_are_allowed() -> None:
    evidence = evidence_with({"revenue": 452000000, "previousRevenue": 398000000})

    assert evidence.unsupported("Tăng 54.000.000 đ, tổng hai tháng 850.000.000 đ.") == []


def test_small_numbers_dates_and_codes_from_data_are_not_flagged() -> None:
    evidence = evidence_with({"studentCode": "21000001", "dueDate": "2026-09-30T00:00:00Z"})

    answer = "SV 21000001 có 2 hóa đơn, hạn 30/09/2026 lúc 23:59, phòng 101, lấp đầy 84,6%."
    assert evidence.unsupported(answer) == []


def test_figures_survive_persistence_round_trip() -> None:
    restored = NumericEvidence(evidence_with({"revenue": 452000000.5}).values())

    assert restored.unsupported("Doanh thu 452.000.000,5 đ") == []


def test_scaled_money_is_checked_in_vietnamese_and_english() -> None:
    evidence = evidence_with({"outstandingAmount": 1200000})
    assert evidence.unsupported("Nợ 1,2 triệu đồng") == []
    assert evidence.unsupported("Nợ 3,4 triệu đồng") == ["3,4 triệu"]
    assert evidence.unsupported("Revenue 3.4 million VND") == ["3.4 million"]
    assert evidence.unsupported("Nợ 9 tỷ đồng") == ["9 tỷ"]
    assert evidence.unsupported("Nợ 900 nghìn đồng") == ["900 nghìn"]


def test_grouped_money_cannot_match_a_small_decimal() -> None:
    evidence = evidence_with({"quantity": 1.2})
    assert evidence.unsupported("Nợ 1.200 đồng") == ["1.200"]
