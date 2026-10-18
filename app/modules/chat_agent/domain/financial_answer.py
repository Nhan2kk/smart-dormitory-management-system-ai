"""Ghép câu trả lời khi có tổng công nợ chuẩn: tiền lấy từ hệ thống, phần còn lại giữ của model."""

import re

from app.modules.chat_agent.domain.financial_facts import FinancialFacts
from app.modules.chat_agent.domain.numeric_evidence import NumericEvidence


class FinancialAnswerComposer:
    """Mọi phát biểu về tiền được thay bằng câu chuẩn Spring Boot dựng từ đúng trường dữ liệu.

    Câu của model được tách thành từng ý (câu, rồi vế ngăn bởi dấu phẩy, chấm phẩy, "và", "nhưng").
    Ý nào nhắc tới tiền (có số tiền, hoặc từ như nợ, thanh toán, phải trả, doanh thu) bị bỏ; các ý
    còn lại (phòng đang ở, số hóa đơn, trạng thái yêu cầu...) được giữ nếu mọi con số trong đó có
    căn cứ. Kết quả: phần không phải tiền của model, rồi tới các câu số liệu chuẩn của hệ thống.
    """

    _SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
    _CLAUSE = re.compile(r"[,;]\s+|\s+(?:và|nhưng|and|but)\s+", re.IGNORECASE)
    _MONEY_WORDS = re.compile(
        r"nợ|thanh\s+toán|phải\s+trả|phải\s+thu|đã\s+trả|đã\s+đóng|đóng\s+tiền|số\s+tiền|doanh\s+thu"
        r"|chưa\s+thu|đã\s+thu|\bdebt|\bowe|\bowing|\bpaid\b|\bpay|payment|revenue|receivable"
        r"|outstanding|amount",
        re.IGNORECASE,
    )

    def __init__(self, evidence: NumericEvidence, facts: FinancialFacts) -> None:
        self._evidence = evidence
        self._facts = facts

    def compose(self, model_answer: str) -> str:
        kept = [
            clause
            for clause in self._clauses(model_answer)
            if not self._is_financial(clause) and not self._evidence.unsupported(clause)
        ]
        system = "\n".join(self._facts.texts())
        if not kept:
            return system
        return f"{self._sentence(kept)}\n{system}"

    def _is_financial(self, clause: str) -> bool:
        return bool(self._MONEY_WORDS.search(clause)) or self._evidence.has_money(clause)

    @classmethod
    def _clauses(cls, text: str) -> list[str]:
        clauses: list[str] = []
        for sentence in cls._SENTENCE.split(text.strip()):
            for clause in cls._CLAUSE.split(sentence):
                cleaned = clause.strip().strip(".!?").strip()
                if cleaned:
                    clauses.append(cleaned)
        return clauses

    @staticmethod
    def _sentence(clauses: list[str]) -> str:
        text = ", ".join(clauses)
        return text[0].upper() + text[1:] + "."
