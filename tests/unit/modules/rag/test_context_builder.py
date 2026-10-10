from app.modules.rag.domain.entities.chunk import RetrievedChunk
from app.modules.rag.domain.services.context_builder import build_sources

ARTICLE_1 = "Chương I. Đăng ký › Điều 1. Hạn thanh toán"
ARTICLE_2 = "Chương I. Đăng ký › Điều 2. Các trạng thái"


def _chunk(position: int, content: str, section: str | None, doc: str = "doc-1") -> RetrievedChunk:
    return RetrievedChunk(
        id=f"{doc}-{position}",
        document_id=doc,
        document_version=1,
        filename=f"{doc}.md",
        content=content,
        score=0.9,
        section=section,
        position=position,
    )


DOCUMENT = [
    _chunk(0, "HƯỚNG DẪN ĐĂNG KÝ", None),
    _chunk(1, "Chương I. Đăng ký", "Chương I. Đăng ký"),
    _chunk(2, "Điều 1. Hạn thanh toán", ARTICLE_1),
    _chunk(3, "Sinh viên phải thanh toán trong vòng 24 giờ kể từ lúc đăng ký.", ARTICLE_1),
    _chunk(4, "Quá 24 giờ thì đăng ký hết hạn và giường được trả lại.", ARTICLE_1),
    _chunk(5, "Điều 2. Các trạng thái", ARTICLE_2),
    _chunk(6, "- Chờ thanh toán (PENDING_PAYMENT): đã giữ giường.", ARTICLE_2),
    _chunk(7, "- Đã duyệt (APPROVED): đăng ký hoàn tất.", ARTICLE_2),
]
DOCUMENTS = {("doc-1", 1): DOCUMENT}


def test_heading_hit_expands_to_whole_article() -> None:
    # Dòng tiêu đề đứng riêng hay được tìm thấy đầu tiên nhưng không có nội dung trả lời.
    sources = build_sources([DOCUMENT[5]], DOCUMENTS, limit=5, max_chars=2000)

    assert len(sources) == 1
    assert "PENDING_PAYMENT" in sources[0].content
    assert "APPROVED" in sources[0].content
    assert "24 giờ" not in sources[0].content
    assert sources[0].section == ARTICLE_2
    # Đoạn trúng chỉ là tiêu đề: trích dẫn hiển thị phần đầu của cả mục.
    assert "PENDING_PAYMENT" in sources[0].excerpt


def test_chapter_hit_includes_its_articles() -> None:
    sources = build_sources([DOCUMENT[1]], DOCUMENTS, limit=5, max_chars=2000)

    assert "24 giờ" in sources[0].content
    assert "PENDING_PAYMENT" in sources[0].content


def test_hits_in_same_article_share_one_source() -> None:
    sources = build_sources(
        [DOCUMENT[3], DOCUMENT[4], DOCUMENT[6]], DOCUMENTS, limit=5, max_chars=2000
    )

    assert [source.section for source in sources] == [ARTICLE_1, ARTICLE_2]
    assert sources[0].excerpt == DOCUMENT[3].content


def test_source_limit_counts_articles_not_chunks() -> None:
    sources = build_sources([DOCUMENT[3], DOCUMENT[4], DOCUMENT[6]], DOCUMENTS, 1, 2000)

    assert len(sources) == 1
    assert sources[0].section == ARTICLE_1


def test_long_article_keeps_window_around_the_hit() -> None:
    sections = "Điều 9. Dài"
    long_document = [
        _chunk(index, f"Đoạn số {index:02d} " + "x" * 80, sections) for index in range(20)
    ]

    sources = build_sources(
        [long_document[10]], {("doc-1", 1): long_document}, limit=5, max_chars=400
    )

    content = sources[0].content
    assert "Đoạn số 10" in content
    assert "Đoạn số 09" in content and "Đoạn số 11" in content
    assert "Đoạn số 00" not in content and "Đoạn số 19" not in content
    assert len(content) <= 400


def test_document_without_headings_uses_neighbouring_chunks() -> None:
    plain = [_chunk(index, f"Câu {index}.", None) for index in range(8)]

    sources = build_sources([plain[4]], {("doc-1", 1): plain}, limit=5, max_chars=2000)

    assert sources[0].content == "Câu 2.\nCâu 3.\nCâu 4.\nCâu 5.\nCâu 6."


def test_later_source_does_not_repeat_text_already_used() -> None:
    # Điều 1 được dùng trước; nguồn Chương I sau đó chỉ còn phần chưa xuất hiện.
    sources = build_sources([DOCUMENT[3], DOCUMENT[1]], DOCUMENTS, limit=5, max_chars=2000)

    assert sources[1].content.count("24 giờ") == 0
    assert "PENDING_PAYMENT" in sources[1].content


def test_hit_without_loaded_document_is_used_as_is() -> None:
    lone = _chunk(3, "Nội dung lẻ.", ARTICLE_1, doc="doc-2")

    sources = build_sources([lone], DOCUMENTS, limit=5, max_chars=2000)

    assert sources[0].content == "Nội dung lẻ."
