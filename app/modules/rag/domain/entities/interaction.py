"""Một lượt hỏi đáp đã lưu, dùng làm lịch sử cho câu hỏi nối tiếp."""

from dataclasses import dataclass, field

DATA_INTENT = "DATA"


@dataclass(frozen=True, slots=True)
class PastInteraction:
    question: str
    answer: str
    intent: str | None = None
    tools_used: tuple[str, ...] = ()
    tool_authorities: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_data_answer(self) -> bool:
        """Câu trả lời của luồng tra cứu dữ liệu (có thể chứa số liệu nghiệp vụ)."""
        return self.intent == DATA_INTENT
