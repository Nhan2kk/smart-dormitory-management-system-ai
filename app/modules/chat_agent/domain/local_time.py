"""Đổi mốc thời gian trong kết quả công cụ sang giờ Việt Nam trước khi model đọc."""

import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo


class VietnamTimeLocalizer:
    """Đổi mọi chuỗi ngày giờ ISO có múi giờ (``...Z`` hoặc ``...+00:00``) sang giờ Việt Nam.

    Spring Boot trả mốc thời gian theo UTC (ví dụ ``2026-11-04T16:00Z``). Nếu đưa nguyên cho
    model, nó đọc thẳng 16:00 thay vì 23:00 giờ Việt Nam. Lớp này đổi các chuỗi đó thành
    ``"23:00 04/11/2026"``, đúng cách hệ thống hiển thị. Chuỗi chỉ có ngày (``2026-11-04``) hoặc
    giờ không kèm múi giờ được giữ nguyên vì không biết chúng thuộc múi giờ nào.
    """

    ZONE = ZoneInfo("Asia/Ho_Chi_Minh")
    FORMAT = "%H:%M %d/%m/%Y"
    _ISO_WITH_ZONE = re.compile(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})$"
    )

    def localize(self, value: Any) -> Any:
        """Bản sao của ``value`` với mọi mốc thời gian có múi giờ đã đổi sang giờ Việt Nam."""
        if isinstance(value, dict):
            return {key: self.localize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.localize(item) for item in value]
        if isinstance(value, str):
            return self._localize_text(value)
        return value

    def _localize_text(self, text: str) -> str:
        if not self._ISO_WITH_ZONE.match(text):
            return text
        try:
            moment = datetime.fromisoformat(self._trim_fraction(text))
        except ValueError:
            return text
        return moment.astimezone(self.ZONE).strftime(self.FORMAT)

    @staticmethod
    def _trim_fraction(text: str) -> str:
        """``fromisoformat`` chỉ nhận tối đa 6 chữ số phần giây lẻ; Java có thể gửi tới 9."""
        return re.sub(r"(\.\d{6})\d+", r"\1", text)
