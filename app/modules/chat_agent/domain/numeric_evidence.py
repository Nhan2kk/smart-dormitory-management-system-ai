"""Đối chiếu các con số trong câu trả lời với dữ liệu công cụ đã trả về."""

import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from typing import Any


class NumericEvidence:
    """Tập con số có căn cứ của một lượt hỏi, chỉ lấy từ kết quả công cụ.

    Một con số "đáng kể" (giá trị từ 1.000 trở lên: tiền, mã số, số đo lớn) trong câu trả lời chỉ
    được chấp nhận khi trùng một con số có căn cứ, hoặc là tổng/hiệu của hai con số có căn cứ
    (model được phép so sánh, ví dụ doanh thu tăng bao nhiêu so với kỳ trước). Số nhỏ (đếm số
    khoản, số phòng, phần trăm) và ngày giờ không được kiểm tra.

    Đây là kiểm tra chặn bịa số, không chứng minh mọi phát biểu của model là đúng.
    """

    MIN_CHECKED_VALUE = Decimal(1000)
    _DATE_OR_TIME = re.compile(
        r"\d{4}-\d{2}-\d{2}(?:T[\d:.]+(?:Z|[+-]\d{2}:\d{2})?)?"
        r"|\d{1,2}/\d{1,2}/\d{4}|\d{1,2}/\d{4}|\d{1,2}:\d{2}(?::\d{2})?"
    )
    _AMOUNT = re.compile(
        r"(\d+(?:[.,]\d+)*)(?:\s*(nghìn|ngàn|triệu|tỷ|tỉ|thousand|million|billion|bn|k|m)\b)?"
        r"(?:\s*(đồng|vnđ|vnd|đ|₫)(?!\w))?",
        re.IGNORECASE,
    )
    _SCALES = {
        "nghìn": 1000,
        "ngàn": 1000,
        "thousand": 1000,
        "k": 1000,
        "triệu": 1000000,
        "million": 1000000,
        "m": 1000000,
        "tỷ": 1000000000,
        "tỉ": 1000000000,
        "billion": 1000000000,
        "bn": 1000000000,
    }

    def __init__(self, values: Iterable[str] = ()) -> None:
        self._values: set[Decimal] = {Decimal(value) for value in values}

    def add(self, data: Any) -> None:
        """Thêm mọi con số trong dữ liệu JSON (số và chữ số nằm trong chuỗi như mã phòng, MSSV)."""
        if isinstance(data, bool) or data is None:
            return
        if isinstance(data, int | float):
            self._values.add(Decimal(str(data)))
        elif isinstance(data, str):
            for _, candidates, _ in self._tokens(data):
                self._values.update(candidates)
        elif isinstance(data, dict):
            for value in data.values():
                self.add(value)
        elif isinstance(data, list | tuple):
            for value in data:
                self.add(value)

    def values(self) -> list[str]:
        """Dạng lưu được vào MongoDB để dùng lại ở vòng sau."""
        return sorted(str(value) for value in self._values)

    def unsupported_counts(self, answer: str) -> list[str]:
        """Check explicit business counts, including figures below the money threshold."""
        pattern = re.compile(
            r"(?<![\w.,])(\d+)\s+(?:nhân viên|tài sản|phòng|giường|tòa|hóa đơn|yêu cầu|lượt"
            r"|employees?|assets?|rooms?|beds?|buildings?|bills?|requests?)\b",
            re.IGNORECASE,
        )
        return [
            match.group(1)
            for match in pattern.finditer(answer)
            if Decimal(match.group(1)) not in self._values
        ]

    @classmethod
    def has_money(cls, text: str) -> bool:
        """Văn bản có số tiền (kèm đ/đồng/VND hoặc nghìn/triệu/tỷ)."""
        return any(is_money for _, _, is_money in cls._tokens(text))

    def unsupported(self, answer: str) -> list[str]:
        """Các con số đáng kể trong câu trả lời không tìm thấy căn cứ.

        Số tiền (có đơn vị đ/đồng/VND hoặc nghìn/triệu/tỷ) luôn được kiểm tra, kể cả 0 và số nhỏ.
        """
        large = sorted(value for value in self._values if value >= self.MIN_CHECKED_VALUE)
        derived = {left + right for left in large for right in large}
        derived |= {abs(left - right) for left in large for right in large}
        missing: list[str] = []
        for token, candidates, is_money in self._tokens(answer):
            if not is_money and all(value < self.MIN_CHECKED_VALUE for value in candidates):
                continue
            if not any(value in self._values or value in derived for value in candidates):
                missing.append(token)
        return missing

    @classmethod
    def _tokens(cls, text: str) -> list[tuple[str, set[Decimal], bool]]:
        """(chuỗi gốc, các cách đọc giá trị, có phải số tiền hay không)."""
        tokens = []
        for match in cls._AMOUNT.finditer(cls._DATE_OR_TIME.sub(" ", text)):
            scale = cls._SCALES.get((match.group(2) or "").lower(), 1)
            is_money = bool(match.group(2) or match.group(3))
            values = {value * scale for value in cls._candidates(match.group(1))}
            # Báo lỗi bằng con số kèm đơn vị nghìn/triệu/tỷ, không kèm chữ "đồng".
            end = match.end(2) if match.group(2) else match.end(1)
            tokens.append((match.string[match.start(1) : end], values, is_money))
        return tokens

    @staticmethod
    def _candidates(token: str) -> set[Decimal]:
        """Cách đọc có thể của một số viết kiểu Việt/Anh: 1.200.000, 1,200,000, 84,6, 84.6."""
        parts = re.split(r"[.,]", token)
        candidates: set[Decimal] = set()
        try:
            if len(parts) == 1:
                return {Decimal(token)}
            if all(len(part) == 3 for part in parts[1:]):
                return {Decimal("".join(parts))}
            candidates.add(Decimal(f"{''.join(parts[:-1])}.{parts[-1]}"))
        except InvalidOperation:
            return set()
        return candidates
