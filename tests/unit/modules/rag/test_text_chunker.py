from app.modules.rag.domain.entities.chunk import ParsedPage
from app.modules.rag.domain.services.text_chunker import TextChunker


def test_separate_docx_paragraphs_without_repeating_neighbouring_rules() -> None:
    page = ParsedPage(
        number=None,
        section="Nhận phòng",
        text="a) Xuất trình giấy tờ.\n\nb) Kiểm tra tài sản.\n\nc) Ký biên bản.",
    )

    chunks = TextChunker(chunk_size=600, overlap=100).split([page])

    assert [chunk.text for chunk in chunks] == [
        "a) Xuất trình giấy tờ.",
        "b) Kiểm tra tài sản.",
        "c) Ký biên bản.",
    ]
    assert all(chunk.section == "Nhận phòng" for chunk in chunks)


def test_long_paragraph_splits_on_word_boundaries() -> None:
    paragraph = "Sinh viên kiểm tra tài sản trước khi ký biên bản. " * 20
    chunks = TextChunker(chunk_size=100, overlap=0).split(
        [ParsedPage(number=4, text=paragraph)]
    )

    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == paragraph.strip()
    assert all(chunk.number == 4 for chunk in chunks)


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


def test_list_items_keep_their_chapter_and_article_context() -> None:
    page = ParsedPage(
        number=1,
        section="Nội quy",
        text=(
            "Chương II. Giờ giấc sinh hoạt\n"
            "Điều 5. Giờ đóng cửa\n"
            "a) Cổng đóng lúc 23 giờ.\n"
            "b) Về muộn phải báo bảo vệ.\n"
            "Điều 6. Khách thăm\n"
            "a) Khách ra về trước 21 giờ."
        ),
    )

    chunks = TextChunker(chunk_size=600, overlap=0).split([page])
    by_text = {chunk.text: chunk.section for chunk in chunks}

    assert by_text["a) Cổng đóng lúc 23 giờ."] == (
        "Nội quy › Chương II. Giờ giấc sinh hoạt › Điều 5. Giờ đóng cửa"
    )
    assert by_text["b) Về muộn phải báo bảo vệ."].endswith("Điều 5. Giờ đóng cửa")
    assert by_text["a) Khách ra về trước 21 giờ."].endswith("Điều 6. Khách thăm")
