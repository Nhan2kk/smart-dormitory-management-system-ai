"""Xếp hạng lại các đoạn ứng viên bằng cách kết hợp thứ hạng vector với khớp từ khóa (BM25).

Không gọi API nào: chạy trên vài chục ứng viên mà Vector Search đã trả về. Khớp từ khóa giúp các
câu hỏi chứa con số, mã, thuật ngữ chính xác ("24 giờ", "2.200W", "PENDING_PAYMENT") hoặc gõ
không dấu, vốn là điểm yếu của tìm kiếm chỉ dựa trên vector.
"""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from app.modules.rag.domain.entities.chunk import RetrievedChunk

# Từ rất phổ biến trong câu hỏi, gần như không giúp phân biệt đoạn nào liên quan.
_STOPWORD_TEXT = """
    tôi tui mình bạn em anh chị thì là có không được của và với các những cái gì nào sao
    bao nhiêu lâu khi nếu để cho phải làm như thế này đó kia một hay hoặc thôi nhé ạ à ơi
    vậy rồi đã đang sẽ cần muốn được bị ở trong ra vào lên xuống theo về từ đến tới mà nên
    ai đâu chưa mấy hỏi hãy xin vui lòng
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())
_TOKEN = re.compile(r"\w+", re.UNICODE)
_VIETNAMESE_MARKS = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]"
)


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def tokenize(text: str, fold_marks: bool = False) -> list[str]:
    """Từ đơn (bỏ từ phổ biến) và cặp từ liền nhau ("trả phòng" khác "chuyển phòng")."""
    lowered = text.casefold()
    if fold_marks:
        lowered = _strip_marks(lowered)
    # "2.200W" và "2200W": bỏ dấu phân cách nghìn để số khớp nhau.
    lowered = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", lowered)
    words = _TOKEN.findall(lowered)
    stopwords = {_strip_marks(word) for word in _STOPWORDS} if fold_marks else _STOPWORDS
    terms = [word for word in words if word not in stopwords]
    bigrams = [
        f"{first} {second}"
        for first, second in zip(words, words[1:], strict=False)
        if not (first in stopwords and second in stopwords)
    ]
    return terms + bigrams


def _bm25_scores(
    query_terms: list[str], documents: list[list[str]], k1: float = 1.2, b: float = 0.75
) -> list[float]:
    if not documents:
        return []
    count = len(documents)
    average_length = sum(len(terms) for terms in documents) / count or 1.0
    document_frequency = Counter(term for terms in documents for term in set(terms))
    scores = []
    for terms in documents:
        frequencies = Counter(terms)
        score = 0.0
        for term in set(query_terms):
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
            norm = frequency + k1 * (1 - b + b * len(terms) / average_length)
            score += idf * frequency * (k1 + 1) / norm
        scores.append(score)
    return scores


def hybrid_rerank(
    question: str,
    candidates: Sequence[RetrievedChunk],
    lexical_weight: float = 1.0,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Trộn thứ hạng vector (thứ tự đầu vào) với thứ hạng BM25 bằng Reciprocal Rank Fusion.

    ``lexical_weight`` < 1 để khớp từ khóa chỉ "đẩy nhẹ": đoạn đúng nghĩa nhưng dùng từ khác câu
    hỏi (hỏi "báo hỏng điện", tài liệu viết "báo sự cố sửa chữa") không bị đẩy khỏi ngữ cảnh.
    """
    if len(candidates) < 2:
        return list(candidates)
    # Câu hỏi gõ không dấu thì so khớp trên bản bỏ dấu của cả hai phía.
    fold = not _VIETNAMESE_MARKS.search(question.casefold())
    query_terms = tokenize(question, fold)
    if not query_terms:
        return list(candidates)
    documents = [tokenize(f"{chunk.section or ''}\n{chunk.content}", fold) for chunk in candidates]
    lexical = _bm25_scores(query_terms, documents)
    lexical_order = sorted(range(len(candidates)), key=lambda index: -lexical[index])
    lexical_rank = {index: rank for rank, index in enumerate(lexical_order, start=1)}
    # Đầu vào đã theo thứ tự vector: vị trí index tương ứng thứ hạng vector index + 1.
    fused = [
        (
            1 / (rrf_k + index + 1)
            + (lexical_weight / (rrf_k + lexical_rank[index]) if lexical[index] > 0 else 0.0),
            index,
        )
        for index in range(len(candidates))
    ]
    fused.sort(key=lambda item: (-item[0], item[1]))
    return [candidates[index] for _, index in fused]
