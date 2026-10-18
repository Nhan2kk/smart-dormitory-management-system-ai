"""Lịch sử hội thoại đưa cho model, đã ẩn số liệu người hỏi không còn quyền xem."""

from collections.abc import Collection, Mapping, Sequence

from app.modules.rag.domain.entities.interaction import PastInteraction


class ConversationHistory:
    """Câu trả lời dữ liệu cũ chỉ được đưa lại cho model khi mọi công cụ đã tạo ra nó vẫn nằm trong
    danh sách công cụ Spring Boot cho phép ở lượt hiện tại (theo quyền và nguồn dữ liệu đang bật).

    Nhờ vậy, khi một tài khoản bị gỡ quyền, số liệu đã xem trước đó không quay lại câu trả lời mới
    qua lịch sử. Luồng nội quy không có công cụ nào nên mọi câu trả lời dữ liệu đều bị ẩn.
    """

    HIDDEN_ANSWER = "[Câu trả lời tra cứu dữ liệu trước đó đã được ẩn]"

    def __init__(
        self,
        interactions: Sequence[PastInteraction],
        allowed_tools: Collection[str] = (),
        tool_authorities: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        self._interactions = interactions
        self._allowed_tools = frozenset(allowed_tools)
        self._tool_authorities = tool_authorities or {}

    def render(self) -> str:
        return "\n".join(
            f"Người dùng: {item.question}\nTrợ lý: {self._visible_answer(item)}"
            for item in self._interactions
        )

    def _visible_answer(self, item: PastInteraction) -> str:
        if item.is_data_answer and not self._allowed_tools.issuperset(item.tools_used):
            return self.HIDDEN_ANSWER
        if item.is_data_answer:
            for tool in item.tools_used:
                required = item.tool_authorities.get(tool)
                # Old grouped-tool answers do not record which permissions exposed the data.
                if not required and tool in {"yeu_cau_dang_cho", "xem_yeu_cau_cua_toi"}:
                    return self.HIDDEN_ANSWER
                if required and not set(required).issubset(self._tool_authorities.get(tool, ())):
                    return self.HIDDEN_ANSWER
        return item.answer
