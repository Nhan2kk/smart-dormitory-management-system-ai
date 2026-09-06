from app.modules.rag.domain.entities.chunk import ParsedPage
from app.modules.rag.domain.services.text_chunker import TextChunker


def test_chunker_respects_size_and_overlap() -> None:
    chunker = TextChunker(chunk_size=30, overlap=5)
    chunks = chunker.split([ParsedPage(number=2, text="Một câu ngắn. " * 10)])

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 30 for chunk in chunks)
    assert all(chunk.number == 2 for chunk in chunks)


def test_chunker_rejects_invalid_overlap() -> None:
    try:
        TextChunker(chunk_size=100, overlap=100)
    except ValueError as exc:
        assert "không hợp lệ" in str(exc)
    else:
        raise AssertionError("Phải phát sinh ValueError")
