"""Phát biểu tài chính chuẩn do Spring Boot dựng từ dữ liệu có cấu trúc (trường ``facts``)."""

import re
from decimal import Decimal, InvalidOperation
from typing import Any

OUTSTANDING_KIND = "outstanding"


class FinancialFacts:
    """Các câu số liệu chuẩn của một lượt hỏi, gom từ kết quả công cụ hợp lệ.

    Dùng cho hai việc:
    - Chặn khẳng định "không còn nợ / hết nợ / nợ 0 đồng" khi dữ liệu có khoản còn phải trả
      lớn hơn 0, hoặc khi không có dữ liệu tổng nợ nào để làm căn cứ.
    - Làm câu trả lời thay thế khi câu của model không xác minh được: các câu này do hệ thống dựng
      nên đúng với dữ liệu và đọc độc lập được (kể cả khi mở lại lịch sử, không cần bảng số liệu).
    """

    _NO_DEBT_CLAIM = re.compile(
        r"không\s+còn\s+(?:nợ|khoản\s+nợ|phải\s+trả)"
        r"|hết\s+nợ|không\s+(?:có\s+)?(?:khoản\s+)?nợ|đã\s+(?:thanh\s+toán|trả|đóng)\s+(?:hết|đủ|xong)"
        r"|nợ\s+0(?:[.,]0+)?\s*(?:đồng|vnđ|vnd|đ|₫)?(?!\d)"
        r"|no\s+(?:outstanding|debt|amount\s+due)|owe\s+nothing|fully\s+paid|paid\s+(?:in\s+full|off)"
        r"|(?:nothing|0(?:\.0+)?\s*(?:vnd|đ)?)\s+(?:left\s+)?(?:to\s+pay|owed|outstanding)",
        re.IGNORECASE,
    )

    def __init__(self, facts: list[dict[str, str]] | None = None) -> None:
        self._facts: list[dict[str, str]] = list(facts or [])

    def add(self, data: Any) -> None:
        """Lấy các câu chuẩn trong ``data["facts"]`` của một kết quả công cụ."""
        if not isinstance(data, dict) or not isinstance(data.get("facts"), list):
            return
        for fact in data["facts"]:
            if not isinstance(fact, dict) or not isinstance(fact.get("text"), str):
                continue
            amount = self._amount(fact.get("amount"))
            self._facts.append(
                {
                    "kind": str(fact.get("kind") or ""),
                    "amount": "" if amount is None else str(amount),
                    "text": fact["text"].strip(),
                }
            )

    def to_list(self) -> list[dict[str, str]]:
        """Dạng lưu được vào MongoDB để dùng lại ở vòng sau."""
        return list(self._facts)

    def texts(self) -> list[str]:
        return list(dict.fromkeys(fact["text"] for fact in self._facts if fact["text"]))

    def has_outstanding(self) -> bool:
        """Có tổng công nợ có cấu trúc để trả lời trực tiếp, không diễn giải lại bằng model."""
        return any(
            fact.get("kind") == OUTSTANDING_KIND
            and self._amount(fact.get("amount")) is not None
            and bool(fact.get("text"))
            for fact in self._facts
        )

    def contradicts(self, answer: str) -> bool:
        """Câu trả lời khẳng định hết nợ nhưng dữ liệu không cho phép khẳng định đó."""
        if not self._NO_DEBT_CLAIM.search(answer):
            return False
        outstanding = [
            Decimal(fact["amount"])
            for fact in self._facts
            if fact["kind"] == OUTSTANDING_KIND and fact["amount"]
        ]
        return not outstanding or any(amount > 0 for amount in outstanding)

    @staticmethod
    def _amount(value: Any) -> Decimal | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None
