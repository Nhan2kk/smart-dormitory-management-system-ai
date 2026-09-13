import pytest

from app.modules.rag.application.dto import AskQuestionCommand
from app.modules.rag.application.use_cases.ask_question import AskQuestion
from app.modules.rag.domain.entities.chunk import RetrievedChunk
from tests.fakes import FakeEmbeddingProvider, FakeLlmProvider, FakeRepository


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
