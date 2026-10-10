"""Gom các đoạn tìm được thành nguồn đưa cho LLM, mở rộng ra trọn Điều/mục chứa chúng.

Mỗi đoạn được cắt nhỏ (~350 ký tự) để tìm kiếm chính xác, nhưng LLM cần đọc trọn điều khoản: một
quy trình nhiều bước, hay dòng tiêu đề "Điều 11. Các trạng thái..." đứng riêng, chỉ trả lời được
khi có cả các đoạn cùng mục. Nhiều đoạn của cùng một Điều cũng chỉ chiếm một nguồn, chừa chỗ cho
các Điều khác.
"""

from collections.abc import Sequence

from app.modules.rag.domain.entities.chunk import ContextSource, RetrievedChunk

_SECTION_SEPARATOR = " › "
# Tài liệu không có tiêu đề Chương/Điều (vd. PDF thường): lấy thêm vài đoạn liền kề.
_NEIGHBOUR_SPAN = 2
# Đoạn quá ngắn (vd. dòng tên tài liệu) không đủ làm trích dẫn.
_SHORT_HIT = 40
_EXCERPT = 350


def _belongs(chunk: RetrievedChunk, section: str) -> bool:
    """Đoạn thuộc mục ``section`` hoặc một mục con của nó (Chương chứa các Điều)."""
    return chunk.section == section or bool(
        chunk.section and chunk.section.startswith(section + _SECTION_SEPARATOR)
    )


def _is_heading(chunk: RetrievedChunk) -> bool:
    """Đoạn chỉ là dòng tiêu đề của chính mục nó ("Điều 11. Các trạng thái...")."""
    text = " ".join(chunk.content.split())
    if len(text) < _SHORT_HIT:
        return True
    return bool(chunk.section) and text == (chunk.section or "").split(_SECTION_SEPARATOR)[-1]


def _members(hit: RetrievedChunk, document: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    if hit.position is None or not document:
        return [hit]
    if hit.section:
        members = [chunk for chunk in document if _belongs(chunk, hit.section)]
    else:
        members = [
            chunk
            for chunk in document
            if chunk.position is not None
            and abs(chunk.position - hit.position) <= _NEIGHBOUR_SPAN
            and not chunk.section
        ]
    if not any(chunk.id == hit.id for chunk in members):
        members.append(hit)
    return sorted(members, key=lambda chunk: chunk.position or 0)


def _window(members: list[RetrievedChunk], hit_id: str, max_chars: int) -> list[RetrievedChunk]:
    """Giữ đoạn khớp nhất và mở rộng dần sang hai bên cho tới khi chạm giới hạn ký tự."""
    anchor = next(index for index, chunk in enumerate(members) if chunk.id == hit_id)
    start = end = anchor
    used = len(members[anchor].content)
    while True:
        grew = False
        for candidate in (end + 1, start - 1):
            if 0 <= candidate < len(members) and not start <= candidate <= end:
                size = len(members[candidate].content) + 1
                if used + size <= max_chars:
                    used += size
                    start, end = min(start, candidate), max(end, candidate)
                    grew = True
        if not grew:
            return members[start : end + 1]


def build_sources(
    ranked: Sequence[RetrievedChunk],
    documents: dict[tuple[str, int], list[RetrievedChunk]],
    limit: int,
    max_chars: int,
) -> list[ContextSource]:
    """Biến danh sách đoạn đã xếp hạng thành tối đa ``limit`` nguồn, không lặp nội dung."""
    sources: list[ContextSource] = []
    used_ids: set[str] = set()
    for hit in ranked:
        if len(sources) >= limit:
            break
        if hit.id in used_ids:
            continue
        document = documents.get((hit.document_id, hit.document_version), [])
        members = [
            chunk
            for chunk in _members(hit, document)
            if chunk.id == hit.id or chunk.id not in used_ids
        ]
        members = _window(members, hit.id, max_chars)
        used_ids.update(chunk.id for chunk in members)
        content = "\n".join(chunk.content for chunk in members)
        sources.append(
            ContextSource(
                document_id=hit.document_id,
                document_version=hit.document_version,
                filename=hit.filename,
                content=content,
                # Đoạn trúng chỉ là dòng tiêu đề thì trích phần đầu của cả mục cho có nội dung.
                excerpt=content[:_EXCERPT] if _is_heading(hit) else hit.content,
                score=hit.score,
                page_number=hit.page_number,
                section=hit.section,
            )
        )
    return sources
