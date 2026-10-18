from app.modules.rag.domain.entities.interaction import PastInteraction
from app.modules.rag.domain.services.conversation_history import ConversationHistory


def test_grouped_tool_history_hidden_after_partial_revocation() -> None:
    tool = "yeu_cau_dang_cho"
    item = PastInteraction(
        "Requests?",
        "Private checkout data",
        "DATA",
        (tool,),
        {tool: ["tra_phong.xem", "bao_tri.xem"]},
    )
    rendered = ConversationHistory([item], {tool}, {tool: ["bao_tri.xem"]}).render()
    assert item.answer not in rendered
    assert ConversationHistory.HIDDEN_ANSWER in rendered


def test_grouped_tool_history_visible_with_original_permissions() -> None:
    tool = "yeu_cau_dang_cho"
    item = PastInteraction(
        "Requests?", "Private checkout data", "DATA", (tool,), {tool: ["tra_phong.xem"]}
    )
    assert item.answer in ConversationHistory([item], {tool}, {tool: ["tra_phong.xem"]}).render()


def test_legacy_grouped_tool_history_is_hidden_without_permission_metadata() -> None:
    for tool in ("yeu_cau_dang_cho", "xem_yeu_cau_cua_toi"):
        item = PastInteraction("Requests?", "Private checkout data", "DATA", (tool,))
        assert item.answer not in ConversationHistory([item], {tool}).render()
        empty_metadata = PastInteraction(item.question, item.answer, "DATA", (tool,), {tool: []})
        assert item.answer not in ConversationHistory([empty_metadata], {tool}).render()
