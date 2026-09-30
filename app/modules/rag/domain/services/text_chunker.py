"""Split documents at paragraph and sentence boundaries without mixing rules."""

import re

from app.modules.rag.domain.entities.chunk import ParsedPage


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
            for paragraph in re.split(
                r"\n\s*\n|\n(?=\s*(?:[-•]\s|\d+[.)]\s|[a-zA-Z][.)]\s|Điều\s+\d+))",
                text,
            ):
                # PDF extraction often inserts line breaks at visual line wraps.
                paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
                if paragraph:
                    chunks.extend(
                        ParsedPage(number=page.number, text=part, section=page.section)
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
