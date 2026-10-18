"""Dựng system instruction cho trợ lý tra cứu dữ liệu."""

from collections.abc import Callable
from datetime import datetime, timedelta, timezone

VIETNAM_TIMEZONE = timezone(timedelta(hours=7))


class AgentInstructionBuilder:
    _ACTORS = {
        "STUDENT": "sinh viên của KTX. Chỉ được xem dữ liệu của chính mình.",
        "ADMIN": "quản trị viên KTX.",
        "EMPLOYEE": "nhân viên quản lý KTX, chỉ được xem dữ liệu theo quyền được cấp.",
    }
    _TONES = {
        "friendly": "Giọng điệu thân thiện và chuyên nghiệp.",
        "concise": "Trả lời ngắn gọn và trực tiếp.",
        "formal": "Giọng điệu trang trọng.",
    }

    def __init__(
        self,
        template: str,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._template = template
        self._clock = clock or (lambda: datetime.now(VIETNAM_TIMEZONE))

    def build(self, actor_role: str, response_tone: str, response_language: str) -> str:
        return self._template.format(
            actor_description=self._ACTORS.get(actor_role, self._ACTORS["STUDENT"]),
            today=self._clock().strftime("%d/%m/%Y"),
            language_instruction=(
                "Trả lời bằng tiếng Anh."
                if response_language == "en"
                else "Trả lời bằng tiếng Việt."
            ),
            tone_instruction=self._TONES.get(response_tone, self._TONES["friendly"]),
        )
