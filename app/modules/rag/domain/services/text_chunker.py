"""Deterministic text chunking that preserves source-page metadata."""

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
            start = 0
            while start < len(text):
                tentative_end = min(start + self._chunk_size, len(text))
                end = self._find_boundary(text, start, tentative_end)
                chunk = text[start:end].strip()
                if chunk:
                    chunks.append(ParsedPage(number=page.number, text=chunk, section=page.section))
                if end >= len(text):
                    break
                start = max(end - self._overlap, start + 1)
        return chunks

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _find_boundary(self, text: str, start: int, end: int) -> int:
        if end >= len(text):
            return len(text)
        minimum = start + self._chunk_size // 2
        candidates = [
            text.rfind("\n\n", minimum, end),
            text.rfind(". ", minimum, end),
            text.rfind("; ", minimum, end),
            text.rfind(" ", minimum, end),
        ]
        boundary = max(candidates)
        return boundary + 1 if boundary >= minimum else end
