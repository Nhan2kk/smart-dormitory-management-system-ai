"""Split documents at paragraph and sentence boundaries without mixing rules."""

import re

from app.modules.rag.domain.entities.chunk import ParsedPage

_CHAPTER = re.compile(r"^(Chương\s+[IVXLC\d]+)\b[.:]?\s*(.*)$", re.IGNORECASE)
_ARTICLE = re.compile(r"^(Điều\s+\d+[a-z]?)\b[.:]?\s*(.*)$", re.IGNORECASE)
_HEADING_TITLE_LENGTH = 80


def _heading(match: re.Match[str]) -> str:
    title = match.group(2).strip()
    if len(title) > _HEADING_TITLE_LENGTH:
        title = title[:_HEADING_TITLE_LENGTH].rsplit(" ", 1)[0] + "…"
    return f"{match.group(1)}. {title}" if title else match.group(1)


class TextChunker:
    def __init__(self, chunk_size: int, overlap: int) -> None:
        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("Kích thước đoạn hoặc độ chồng lấn không hợp lệ.")
        self._chunk_size = chunk_size
        self._overlap = overlap

    def split(self, pages: list[ParsedPage]) -> list[ParsedPage]:
        chunks: list[ParsedPage] = []
        for page in pages:
            text = self._normalize(page.text)
            if not text:
                continue
            # A paragraph is usually one rule or list item. Keep its meaning
            # independent from the rules next to it in the source document.
            chapter: str | None = None
            article: str | None = None
            for paragraph in re.split(
                r"\n\s*\n|\n(?=\s*(?:[-•]\s|\d+[.)]\s|[a-zA-Z][.)]\s|Điều\s+\d+|Chương\s+))",
                text,
            ):
                # PDF extraction often inserts line breaks at visual line wraps.
                paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
                if not paragraph:
                    continue
                if chapter_match := _CHAPTER.match(paragraph):
                    chapter, article = _heading(chapter_match), None
                elif article_match := _ARTICLE.match(paragraph):
                    article = _heading(article_match)
                # Khoản "a) ..." đứng riêng mất nghĩa; ghi kèm Chương/Điều đang chứa nó vào section
                # để lúc embed và trích dẫn biết khoản đó thuộc điều nào.
                section = (
                    " › ".join(part for part in (page.section, chapter, article) if part) or None
                )
                chunks.extend(
                    ParsedPage(number=page.number, text=part, section=section)
                    for part in self._split_long_paragraph(paragraph)
                )
        return chunks

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _split_long_paragraph(self, text: str) -> list[str]:
        if len(text) <= self._chunk_size:
            return [text]
        parts: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self._chunk_size, len(text))
            if end < len(text):
                minimum = start + self._chunk_size // 2
                sentence_end = max(
                    text.rfind(". ", minimum, end),
                    text.rfind("; ", minimum, end),
                    text.rfind("? ", minimum, end),
                )
                if sentence_end >= minimum:
                    end = sentence_end + 1
                else:
                    word_end = text.rfind(" ", minimum, end)
                    if word_end >= minimum:
                        end = word_end
            part = text[start:end].strip()
            if part:
                parts.append(part)
            if end == len(text):
                break
            # Only long paragraphs overlap; neighbouring rules never do.
            next_start = max(0, end - self._overlap)
            if next_start > 0 and not text[next_start - 1].isspace():
                boundary = text.find(" ", next_start, end)
                next_start = boundary + 1 if boundary >= 0 else end
            start = max(next_start, start + 1)
            while start < len(text) and text[start].isspace():
                start += 1
        return parts
