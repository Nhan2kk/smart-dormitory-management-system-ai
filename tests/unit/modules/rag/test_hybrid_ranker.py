from app.modules.rag.domain.entities.chunk import RetrievedChunk
from app.modules.rag.domain.services.hybrid_ranker import hybrid_rerank, tokenize


def _chunks(*contents: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            id=f"chunk-{index}",
            document_id="doc-1",
            document_version=1,
            filename="huong-dan.md",
            content=content,
            score=0.9 - index * 0.01,
        )
        for index, content in enumerate(contents)
    ]


def test_exact_number_moves_matching_chunk_up() -> None:
    # Vector xếp đoạn chứa "2.200W" cuối cùng; khớp số chính xác kéo nó lên đầu.
    candidates = _chunks(
        "Sinh viên xem hóa đơn trong mục thanh toán.",
        "Sinh viên nên tắt bớt bếp điện khi ra ngoài.",
        "Công suất đỉnh từ 2.200W trở lên: mức Nguy hiểm, nguy cơ chập cháy.",
    )

    ranked = hybrid_rerank("Công suất 2200W có bị cảnh báo nguy hiểm không?", candidates)

    assert ranked[0].id == "chunk-2"


def test_question_without_diacritics_matches_vietnamese_text() -> None:
    candidates = _chunks(
        "Sinh viên xem điện nước ở tab Điện nước.",
        "Sinh viên phải thanh toán trong vòng 24 giờ kể từ lúc đăng ký KTX.",
    )

    ranked = hybrid_rerank("han thanh toan dang ky ktx", candidates)

    assert ranked[0].id == "chunk-1"


def test_zero_lexical_weight_keeps_vector_order() -> None:
    candidates = _chunks("Không liên quan.", "Thanh toán trong 24 giờ.")

    ranked = hybrid_rerank("thanh toán 24 giờ", candidates, lexical_weight=0.0)

    assert [chunk.id for chunk in ranked] == ["chunk-0", "chunk-1"]


def test_stopword_only_question_keeps_vector_order() -> None:
    candidates = _chunks("Một.", "Hai.")

    assert hybrid_rerank("thì là có không?", candidates) == candidates


def test_tokenize_adds_bigrams_and_normalises_thousand_separators() -> None:
    terms = tokenize("Trả phòng 2.200W")

    assert "trả phòng" in terms
    assert "2200w" in terms
    assert "trả" in terms and "phòng" in terms
