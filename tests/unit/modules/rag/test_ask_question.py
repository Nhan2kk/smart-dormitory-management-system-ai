from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import ExternalServiceRateLimitError
from app.modules.rag.application.dto import AskQuestionCommand
from app.modules.rag.application.use_cases.ask_question import (
    NOT_FOUND_ANSWER,
    AskQuestion,
    cited_source_ids,
)
from app.modules.rag.domain.entities.chunk import RetrievedChunk
from tests.fakes import FakeEmbeddingProvider, FakeLlmProvider, FakeRepository


async def test_quota_during_rewrite_stops_before_embedding_or_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = FakeRepository()
    await repository.save_interaction(
        "conversation", "student", "Previous question", "Previous answer", (), False
    )
    llm = FakeLlmProvider()
    monkeypatch.setattr(
        llm,
        "rewrite_question",
        AsyncMock(side_effect=ExternalServiceRateLimitError("Quota", 71233)),
    )
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)
    retrieve = AsyncMock()
    monkeypatch.setattr(use_case, "retrieve", retrieve)

    with pytest.raises(ExternalServiceRateLimitError):
        await use_case.execute(
            AskQuestionCommand(
                question="Question", conversation_id="conversation", user_id="student"
            )
        )
    retrieve.assert_not_awaited()
    assert llm.context is None


@pytest.mark.asyncio
async def test_answer_only_returns_cited_sources_and_skips_duplicate_text() -> None:
    chunks = [
        RetrievedChunk(
            id=f"chunk-{index}",
            document_id="doc-1",
            document_version=1,
            filename="noi-quy.docx",
            content=content,
            score=0.9,
        )
        for index, content in enumerate(
            ["Quy định nhận phòng.", "Quy định nhận phòng. ", "Quy định trả phòng."],
            start=1,
        )
    ]
    repository = FakeRepository(chunks)
    llm = FakeLlmProvider("Nhận phòng theo quy định [S1].")
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Nhận phòng thế nào?"))

    assert [citation.source_id for citation in result.citations] == ["S1"]
    assert llm.context is not None
    assert llm.context.count("Quy định nhận phòng.") == 1
    assert "[S2]" in llm.context
    assert "[S3]" not in llm.context


@pytest.mark.asyncio
async def test_answer_contains_retrieved_citation() -> None:
    chunk = RetrievedChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.pdf",
        content="Sinh viên phải về trước 23 giờ.",
        score=0.91,
        page_number=3,
    )
    repository = FakeRepository([chunk])
    llm = FakeLlmProvider()
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Mấy giờ đóng cửa?"))

    assert result.grounded is True
    assert result.citations[0].source_id == "S1"
    assert result.interaction_id == "interaction-1"
    assert llm.context and "23 giờ" in llm.context


@pytest.mark.asyncio
async def test_no_context_does_not_call_llm() -> None:
    repository = FakeRepository()
    llm = FakeLlmProvider()
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Không có trong tài liệu?"))

    assert result.grounded is False
    assert result.citations == ()
    assert llm.context is None


@pytest.mark.asyncio
async def test_out_of_scope_question_uses_general_answer_without_citation() -> None:
    repository = FakeRepository()
    llm = FakeLlmProvider(
        "Đây là kiến thức chung, chưa xác minh từ nội quy KTX.", general_question=True
    )
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(
        AskQuestionCommand(question="Thủ đô của Pháp là gì?", allow_out_of_scope=True)
    )

    assert result.answer == llm.result
    assert result.grounded is False
    assert result.out_of_scope_answer is True
    assert result.citations == ()
    assert llm.general_question == "Thủ đô của Pháp là gì?"
    assert repository.interactions[-1]["grounded"] is False


@pytest.mark.asyncio
async def test_general_answer_can_run_without_regulations_source() -> None:
    repository = FakeRepository()
    llm = FakeLlmProvider("Đây là kiến thức chung.", general_question=True)
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(
        AskQuestionCommand(
            question="Thủ đô của Pháp là gì?",
            allow_out_of_scope=True,
            use_regulations=False,
        )
    )

    assert result.answer == llm.result
    assert result.out_of_scope_answer is True
    assert llm.general_question is not None


@pytest.mark.asyncio
async def test_general_question_ignores_incidental_document_match() -> None:
    chunk = RetrievedChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.pdf",
        content="Nội quy KTX",
        score=0.95,
    )
    repository = FakeRepository([chunk])
    llm = FakeLlmProvider("Paris là thủ đô của Pháp (kiến thức chung).", general_question=True)
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(
        AskQuestionCommand(question="Thủ đô của Pháp là gì?", allow_out_of_scope=True)
    )

    assert result.answer == llm.result
    assert result.grounded is False
    assert result.out_of_scope_answer is True
    assert result.citations == ()
    assert llm.general_question == "Thủ đô của Pháp là gì?"


@pytest.mark.asyncio
async def test_dormitory_question_uses_out_of_scope_answer_when_no_document_matches() -> None:
    repository = FakeRepository()
    llm = FakeLlmProvider(general_question=False)
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(
        AskQuestionCommand(question="KTX đóng cửa lúc mấy giờ?", allow_out_of_scope=True)
    )

    assert result.grounded is False
    assert result.out_of_scope_answer is True
    assert result.citations == ()
    assert llm.general_question == "KTX đóng cửa lúc mấy giờ?"
    assert repository.interactions[-1]["grounded"] is False


@pytest.mark.asyncio
async def test_dormitory_question_without_out_of_scope_still_uses_fallback() -> None:
    repository = FakeRepository()
    llm = FakeLlmProvider(general_question=False)
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="KTX đóng cửa lúc mấy giờ?"))

    assert result.grounded is False
    assert result.out_of_scope_answer is False
    assert llm.general_question is None


@pytest.mark.asyncio
async def test_follow_up_question_includes_same_user_conversation_history() -> None:
    chunk = RetrievedChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.pdf",
        content="Sinh viên phải về trước 23 giờ.",
        score=0.91,
        page_number=3,
    )
    repository = FakeRepository([chunk])
    await repository.save_interaction(
        "conversation-1",
        "user-1",
        "Mấy giờ đóng cửa?",
        "Ký túc xá đóng cửa lúc 23 giờ.",
        [chunk],
        True,
    )
    llm = FakeLlmProvider()
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    await use_case.execute(
        AskQuestionCommand(
            question="Nếu về muộn thì sao?",
            conversation_id="conversation-1",
            user_id="user-1",
        )
    )

    assert llm.question and "Mấy giờ đóng cửa?" in llm.question
    assert "Nếu về muộn thì sao?" in llm.question


@pytest.mark.asyncio
async def test_follow_up_question_is_rewritten_before_retrieval() -> None:
    chunk = RetrievedChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.pdf",
        content="Về sau 23 giờ phải báo bảo vệ.",
        score=0.91,
    )
    repository = FakeRepository([chunk])
    await repository.save_interaction(
        "conversation-1", "user-1", "Mấy giờ đóng cửa?", "Đóng cửa lúc 23 giờ.", [chunk], True
    )
    embeddings = FakeEmbeddingProvider()
    llm = FakeLlmProvider()
    llm.rewritten = "Sinh viên về KTX sau giờ đóng cửa thì phải làm gì?"
    use_case = AskQuestion(repository, repository, embeddings, llm, 5, 100, 0.5)

    await use_case.execute(
        AskQuestionCommand(
            question="Nếu về muộn thì sao?", conversation_id="conversation-1", user_id="user-1"
        )
    )

    assert llm.rewrite_inputs is not None and "Mấy giờ đóng cửa?" in llm.rewrite_inputs[0]
    assert embeddings.queries == [llm.rewritten]


@pytest.mark.asyncio
async def test_answer_without_citation_is_not_marked_grounded() -> None:
    chunk = RetrievedChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.pdf",
        content="Sinh viên phải về trước 23 giờ.",
        score=0.91,
    )
    repository = FakeRepository([chunk])
    llm = FakeLlmProvider("Chưa tìm thấy thông tin trong tài liệu KTX.")
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Có được nuôi mèo không?"))

    assert result.grounded is False
    assert result.citations == ()
    assert repository.interactions[-1]["grounded"] is False


def _chunks(*contents: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=f"chunk-{index}",
            document_id="doc-1",
            document_version=1,
            filename="huong-dan.md",
            content=content,
            score=0.9,
        )
        for index, content in enumerate(contents, start=1)
    ]


@pytest.mark.asyncio
async def test_grouped_citations_keep_answer_grounded() -> None:
    # Gemini hay viết [S1, S3]; trước đây dạng này bị bỏ qua nên câu trả lời đúng bị coi là
    # không có căn cứ và backend thay bằng câu "chưa có thông tin".
    repository = FakeRepository(_chunks("Giữ chỗ 24 giờ.", "Không liên quan.", "Quá hạn thì hủy."))
    llm = FakeLlmProvider("Phải thanh toán trong 24 giờ, quá hạn sẽ bị hủy [S1, S3].")
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Hạn thanh toán?"))

    assert result.grounded is True
    assert [citation.source_id for citation in result.citations] == ["S1", "S3"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Ý một [S1]. Ý hai [S2][S3].", {"S1", "S2", "S3"}),
        ("Theo [S1, S3] và [s2]", {"S1", "S2", "S3"}),
        ("Xem [S1; S4] hoặc [S2 và S5]", {"S1", "S2", "S4", "S5"}),
        ("Không có nguồn, chỉ nhắc S1 và [ghi chú].", set()),
    ],
)
def test_cited_source_ids_supports_grouped_forms(answer: str, expected: set[str]) -> None:
    assert cited_source_ids(answer) == expected


@pytest.mark.asyncio
async def test_citation_to_unknown_source_is_ignored() -> None:
    repository = FakeRepository(_chunks("Giữ chỗ 24 giờ."))
    llm = FakeLlmProvider("Giữ chỗ 24 giờ [S1][S9].")
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Giữ chỗ bao lâu?"))

    assert [citation.source_id for citation in result.citations] == ["S1"]


@pytest.mark.asyncio
async def test_no_context_answer_is_not_limited_to_regulations() -> None:
    repository = FakeRepository()
    use_case = AskQuestion(
        repository, repository, FakeEmbeddingProvider(), FakeLlmProvider(), 5, 100, 0.5
    )

    result = await use_case.execute(AskQuestionCommand(question="Căng tin mở cửa mấy giờ?"))

    assert result.answer == NOT_FOUND_ANSWER
    assert "nội quy" not in result.answer


def _article(section: str, *contents: str, start: int = 0) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=f"{section}-{index}",
            document_id="doc-1",
            document_version=1,
            filename="03-dang-ky-ktx.md",
            content=content,
            score=0.9,
            section=section,
            position=start + index,
        )
        for index, content in enumerate(contents)
    ]


@pytest.mark.asyncio
async def test_context_contains_whole_article_of_heading_hit() -> None:
    article = _article(
        "Chương II › Điều 11. Các trạng thái",
        "Điều 11. Các trạng thái của đăng ký KTX",
        "- Chờ thanh toán (PENDING_PAYMENT): đã giữ giường.",
        "- Hết hạn (EXPIRED): quá 24 giờ chưa thanh toán.",
    )
    repository = FakeRepository([article[0]], document_chunks=article)
    llm = FakeLlmProvider("Có trạng thái Chờ thanh toán [S1].")
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.5)

    result = await use_case.execute(AskQuestionCommand(question="Có những trạng thái nào?"))

    assert llm.context is not None
    assert "PENDING_PAYMENT" in llm.context and "EXPIRED" in llm.context
    assert llm.context.count("[S") == 1
    assert "mục Chương II › Điều 11. Các trạng thái" in llm.context
    assert "không rõ trang" not in llm.context
    assert result.citations[0].section == "Chương II › Điều 11. Các trạng thái"
    assert "PENDING_PAYMENT" in result.citations[0].excerpt


@pytest.mark.asyncio
async def test_candidates_are_searched_wider_than_sources_kept() -> None:
    articles = [
        chunk
        for number in range(4)
        for chunk in _article(f"Điều {number}", f"Nội dung điều {number}.", start=number * 10)
    ]
    repository = FakeRepository(articles, document_chunks=articles)
    llm = FakeLlmProvider()
    use_case = AskQuestion(
        repository, repository, FakeEmbeddingProvider(), llm, 2, 100, 0.5, candidate_limit=20
    )

    await use_case.execute(AskQuestionCommand(question="Hỏi?"))

    assert repository.search_limits == [20]
    assert llm.context is not None
    assert "[S2]" in llm.context and "[S3]" not in llm.context


@pytest.mark.asyncio
async def test_low_score_candidates_are_dropped() -> None:
    weak = RetrievedChunk(
        id="weak",
        document_id="doc-1",
        document_version=1,
        filename="noi-quy.md",
        content="Đoạn không liên quan.",
        score=0.7,
    )
    repository = FakeRepository([weak])
    llm = FakeLlmProvider()
    use_case = AskQuestion(repository, repository, FakeEmbeddingProvider(), llm, 5, 100, 0.78)

    result = await use_case.execute(AskQuestionCommand(question="Căng tin mở mấy giờ?"))

    assert result.answer == NOT_FOUND_ANSWER
    assert llm.context is None
