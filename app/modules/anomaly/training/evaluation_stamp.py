"""Gắn và kiểm "dấu vân tay" model trong ``evaluation.json``.

Báo cáo đánh giá (chỉ số + dữ liệu biểu đồ) được lưu thành file riêng cạnh model. Nếu file model bị
thay mà báo cáo không được tính lại, trang Model AI sẽ hiện số liệu của model cũ. Vì vậy mỗi báo cáo
ghi lại phiên bản và sha256 của các file model mà nó được tính trên đó; khi đọc, so với
``model_manifest.json`` của model đang chạy (sha256 trong manifest đã được kiểm với file ``.joblib``
lúc nạp model).
"""

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from app.modules.anomaly.training.trainer import MANIFEST_FILE

STAMP_KEY = "evaluatedModel"
EVALUATED_AT_KEY = "evaluatedAt"


class EvaluationModelCheck(StrEnum):
    MATCH = "MATCH"  # báo cáo tính trên đúng các file model đang chạy
    MISMATCH = "MISMATCH"  # báo cáo của model khác: không được hiển thị
    UNSTAMPED = "UNSTAMPED"  # báo cáo cũ chưa có dấu vân tay, không kiểm được


class EvaluationStamp:
    """Dấu vân tay = phiên bản model + sha256 từng file model, đọc từ manifest của thư mục model."""

    @staticmethod
    def fingerprint(models_dir: Path) -> dict[str, Any]:
        manifest = json.loads((models_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        return {
            "modelVersion": manifest["model_version"],
            "artifacts": {
                name: meta["sha256"] for name, meta in sorted(manifest["artifacts"].items())
            },
        }

    @classmethod
    def stamp(cls, evaluation: dict[str, Any], models_dir: Path) -> dict[str, Any]:
        """Bản sao của ``evaluation`` kèm dấu vân tay model và thời điểm đánh giá."""
        return {
            **evaluation,
            STAMP_KEY: cls.fingerprint(models_dir),
            EVALUATED_AT_KEY: datetime.now(UTC).isoformat(),
        }

    @classmethod
    def check(cls, evaluation: dict[str, Any], models_dir: Path) -> EvaluationModelCheck:
        stamped = evaluation.get(STAMP_KEY)
        if not isinstance(stamped, dict):
            return EvaluationModelCheck.UNSTAMPED
        try:
            current = cls.fingerprint(models_dir)
        except (OSError, ValueError, KeyError):
            return EvaluationModelCheck.MISMATCH
        if stamped == current:
            return EvaluationModelCheck.MATCH
        return EvaluationModelCheck.MISMATCH
