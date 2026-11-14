"""Đánh giá lại model đang chạy (không train): tính lại báo cáo + biểu đồ cho trang Model AI.

Dùng khi model đang chạy có báo cáo cũ (thiếu biểu đồ, chưa có dấu vân tay) hoặc báo cáo không
khớp file model. Chấm model trên bộ đánh giá độc lập giống ``scripts/iot/plot_evaluation.py``
(18 phòng mới chưa từng thấy + kịch bản sự cố seed B), tính khoảng tin cậy bằng bootstrap theo
phòng rồi ghi ``evaluation.json`` kèm dấu vân tay vào đúng thư mục của model được chấm.

Chạy trong luồng nền, mỗi thời điểm một lượt; trạng thái chỉ giữ trong bộ nhớ. Lúc service khởi
động, ``ensure_current_report`` tự chạy một lượt nếu báo cáo của model đang chạy chưa đủ, nên sau
deploy model hiện tại (kể cả model đã train lại nằm trong kho) cũng có biểu đồ mà không cần train.
"""

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.exceptions import ConflictError
from app.modules.anomaly.training.evaluation_sets import INDEPENDENT_SEED, EvaluationSetBuilder
from app.modules.anomaly.training.evaluation_stamp import EvaluationModelCheck
from app.modules.anomaly.training.metrics import evaluate_detailed
from app.modules.anomaly.training.registry import ModelRegistry
from app.modules.anomaly.training.synthetic import generate_evaluation_anomalies

logger = logging.getLogger(__name__)

RUNNING = "RUNNING"
SUCCEEDED = "SUCCEEDED"
FAILED = "FAILED"
# ``requestedBy`` của lượt tự chạy khi service khởi động.
AUTO_REQUESTER = "SYSTEM_STARTUP"


class ReevaluationAlreadyRunningError(ConflictError):
    """Đang có một lượt đánh giá lại chưa xong."""


class ModelReevaluator:
    """Chạy lượt đánh giá lại model đang chạy ở nền và giữ trạng thái lượt gần nhất."""

    def __init__(self, registry: ModelRegistry, service: Any, bootstrap_iterations: int) -> None:
        self._registry = registry
        self._service = service
        self._bootstrap_iterations = bootstrap_iterations
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None

    def current_job(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._job) if self._job else None

    def needs_refresh(self) -> bool:
        """Model đang chạy chưa có báo cáo đầy đủ: thiếu file, chưa có dấu vân tay, lệch model
        hoặc thiếu dữ liệu biểu đồ (báo cáo do bản AI cũ tạo)."""
        if not self._service.models_verified:
            return False
        evaluation, check = self._registry.checked_evaluation(self._service.models_dir)
        if evaluation is None or check != EvaluationModelCheck.MATCH:
            return True
        report = evaluation.get("report")
        return not isinstance(report, dict) or not report.get("charts")

    def ensure_current_report(self) -> bool:
        """Gọi lúc service khởi động: tự đánh giá lại khi báo cáo của model đang chạy chưa đủ."""
        if not self.needs_refresh():
            return False
        logger.info("Active anomaly model has no up-to-date report; re-evaluating in background")
        self.start(AUTO_REQUESTER)
        return True

    def start(self, requested_by: str | None) -> dict[str, Any]:
        if not self._service.models_verified:
            raise ConflictError("Model đang chạy không hợp lệ nên không đánh giá được")
        models_dir: Path = self._service.models_dir
        with self._lock:
            if self._job and self._job["status"] == RUNNING:
                raise ReevaluationAlreadyRunningError("Đang có một lượt đánh giá lại chưa xong")
            self._job = {
                "status": RUNNING,
                "modelVersion": self._service.model_version,
                "requestedBy": requested_by,
                "startedAt": _now(),
                "finishedAt": None,
                "message": None,
            }
            job = dict(self._job)
        threading.Thread(
            target=self._run, args=(models_dir,), name="anomaly-reevaluate", daemon=True
        ).start()
        return job

    def _run(self, models_dir: Path) -> None:
        # Nạp riêng model của thư mục này: nếu giữa chừng có model mới được áp dụng, báo cáo vẫn
        # được tính và ghi cho đúng model đã chọn lúc bắt đầu.
        from app.modules.anomaly.service import AnomalyDetectionService
        from app.modules.anomaly.training.jobs import summarize_report

        try:
            service = AnomalyDetectionService(models_dir=models_dir)
            if not service.models_verified:
                raise RuntimeError("Không nạp được model để đánh giá")
            normal, evaluate_from = EvaluationSetBuilder().independent_normal()
            report = evaluate_detailed(
                service,
                normal,
                generate_evaluation_anomalies(seed=INDEPENDENT_SEED),
                lambda sample: bool(sample["timestamp"] >= evaluate_from),
                self._bootstrap_iterations,
            )
            self._registry.write_evaluation(
                models_dir, {"summary": summarize_report(report), "report": report}
            )
            self._finish(SUCCEEDED, None)
        except Exception as exc:  # noqa: BLE001 - lỗi nào cũng phải báo về giao diện
            logger.exception("Re-evaluating anomaly model in %s failed", models_dir)
            self._finish(FAILED, str(exc))

    def _finish(self, status: str, message: str | None) -> None:
        with self._lock:
            assert self._job is not None
            self._job.update(status=status, finishedAt=_now(), message=message)


def _now() -> str:
    return datetime.now(UTC).isoformat()
