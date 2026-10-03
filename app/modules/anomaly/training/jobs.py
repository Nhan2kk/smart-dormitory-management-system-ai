"""Train lại model bất thường khi BQL bấm nút trên giao diện, rồi tự áp dụng nếu đạt chất lượng.

Một lần train lại chạy trong luồng nền (mỗi thời điểm chỉ một job):

1. Sinh dữ liệu mô phỏng (cùng profile với simulator IoT) và lấy telemetry REAL nếu có cấu hình.
2. Train model ứng viên vào thư mục tạm của kho model.
3. Đánh giá ứng viên và model đang chạy trên cùng một bộ dữ liệu.
4. Cổng chất lượng: cảnh báo giả không vượt ngưỡng và không bắt sự cố kém hơn model đang chạy.
   Đạt thì lưu phiên bản, đánh dấu áp dụng và nạp ngay vào service; không đạt thì giữ model cũ.
"""

import logging
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from app.core.exceptions import ConfigurationError, ConflictError
from app.modules.anomaly.training.evaluation import evaluate_models, summarize
from app.modules.anomaly.training.registry import ModelRegistry
from app.modules.anomaly.training.synthetic import generate_anomalies, generate_normal
from app.modules.anomaly.training.trainer import MANIFEST_FILE, train_models

logger = logging.getLogger(__name__)

# Cổng chất lượng (đơn vị: số cảnh báo giả mỗi phòng mỗi ngày, trên dữ liệu bình thường).
MAX_FALSE_ALERTS_PER_ROOM_DAY = 0.10
RECALL_TOLERANCE = 1e-9

RUNNING = "RUNNING"
ACTIVATED = "ACTIVATED"
REJECTED = "REJECTED"
FAILED = "FAILED"


class RetrainUnavailableError(ConfigurationError):
    """Chức năng train lại chưa được cấu hình (thiếu thư mục lưu model)."""


class RetrainAlreadyRunningError(ConflictError):
    """Đang có một lần train lại chưa xong."""


RealDataLoader = Callable[[], list[dict[str, Any]]]
SampleGenerator = Callable[[], list[dict[str, Any]]]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def quality_gate(candidate: dict[str, Any], current: dict[str, Any] | None) -> list[str]:
    """Danh sách lý do không đạt; rỗng nghĩa là đạt."""
    reasons = []
    if candidate["maxFalseAlertsPerRoomDay"] > MAX_FALSE_ALERTS_PER_ROOM_DAY:
        reasons.append(
            f"Cảnh báo giả {candidate['maxFalseAlertsPerRoomDay']:.3f}/phòng/ngày vượt ngưỡng "
            f"{MAX_FALSE_ALERTS_PER_ROOM_DAY}"
        )
    if candidate["falseAlertsBeforeEventPerRoomDay"] > MAX_FALSE_ALERTS_PER_ROOM_DAY:
        reasons.append(
            "Cảnh báo giả trên phòng kịch bản trước sự cố "
            f"{candidate['falseAlertsBeforeEventPerRoomDay']:.3f}/phòng/ngày vượt ngưỡng"
        )
    if current:
        for kind, recall in current["eventRecall"].items():
            new_recall = candidate["eventRecall"].get(kind, 0.0)
            if new_recall + RECALL_TOLERANCE < recall:
                reasons.append(
                    f"Bắt sự cố {kind} kém hơn model đang chạy ({new_recall:.0%} < {recall:.0%})"
                )
    return reasons


class RetrainJobManager:
    def __init__(
        self,
        registry: ModelRegistry,
        service: Any,
        real_data_loader: RealDataLoader | None = None,
        normal_generator: SampleGenerator = generate_normal,
        anomaly_generator: SampleGenerator = generate_anomalies,
    ) -> None:
        self._registry = registry
        self._service = service
        self._real_data_loader = real_data_loader
        self._normal_generator = normal_generator
        self._anomaly_generator = anomaly_generator
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = self._recover_job()

    def _recover_job(self) -> dict[str, Any] | None:
        job = self._registry.load_job()
        if job and job.get("status") == RUNNING:
            # Service khởi động lại giữa chừng: job cũ không còn chạy.
            job.update(
                status=FAILED, finishedAt=_now(), message="Bị gián đoạn do service khởi động lại"
            )
            self._registry.save_job(job)
        return job

    @property
    def enabled(self) -> bool:
        return self._registry.enabled

    @property
    def real_data_configured(self) -> bool:
        return self._real_data_loader is not None

    def current_job(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._job) if self._job else None

    def start(self, requested_by: str | None) -> dict[str, Any]:
        if not self._registry.enabled:
            raise RetrainUnavailableError("Chưa cấu hình ANOMALY_MODEL_STORE_DIR cho AI service")
        with self._lock:
            if self._job and self._job["status"] == RUNNING:
                raise RetrainAlreadyRunningError("Đang có một lần train lại chưa hoàn tất")
            self._job = {
                "id": uuid.uuid4().hex,
                "status": RUNNING,
                "stage": "PREPARING_DATA",
                "requestedBy": requested_by,
                "startedAt": _now(),
                "finishedAt": None,
                "previousVersion": self._service.model_version,
                "candidateVersion": None,
                "activeVersion": self._service.model_version,
                "message": None,
                "gateReasons": [],
                "data": None,
                "metrics": None,
            }
            job = dict(self._job)
        self._registry.save_job(job)
        threading.Thread(target=self._run, name=f"anomaly-retrain-{job['id']}", daemon=True).start()
        return job

    def _update(self, **changes: Any) -> None:
        with self._lock:
            assert self._job is not None
            self._job.update(changes)
            job = dict(self._job)
        self._registry.save_job(job)

    def _run(self) -> None:
        staging = None
        try:
            simulated = self._normal_generator()
            real: list[dict[str, Any]] = []
            real_error = None
            if self._real_data_loader is not None:
                self._update(stage="LOADING_REAL_DATA")
                try:
                    real = self._real_data_loader()
                except Exception as exc:  # noqa: BLE001 - thiếu dữ liệu thật vẫn train được
                    real_error = str(exc)
                    logger.warning("Could not load REAL telemetry for retraining: %s", exc)
            normal = simulated + real
            self._update(
                stage="TRAINING",
                data={
                    "simulatedSamples": len(simulated),
                    "realSamples": len(real),
                    "realRooms": sorted({sample["room_code"] for sample in real}),
                    "realDataError": real_error,
                },
            )

            version = f"v2-iforest-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
            staging = self._registry.staging_dir(version)
            manifest = train_models(normal, staging, version)
            self._update(stage="EVALUATING", candidateVersion=version)

            from app.modules.anomaly.service import AnomalyDetectionService

            anomalies = self._anomaly_generator()
            candidate_service = AnomalyDetectionService(models_dir=staging)
            if not candidate_service.models_verified:
                raise RuntimeError("Model vừa train không nạp được")
            candidate_report = evaluate_models(
                candidate_service, normal, anomalies, manifest["dataset"]["splits"]
            )
            candidate_summary = summarize(candidate_report)
            current_summary = None
            if self._service.models_verified:
                # Đánh giá model đang chạy trên cùng dữ liệu và cùng mốc chia để so sánh công bằng.
                current_report = evaluate_models(
                    self._service, normal, anomalies, manifest["dataset"]["splits"]
                )
                current_summary = summarize(current_report)
            gate = quality_gate(candidate_summary, current_summary)
            metrics = {"candidate": candidate_summary, "current": current_summary}

            if gate:
                self._registry.discard(staging)
                self._update(
                    status=REJECTED,
                    stage="DONE",
                    finishedAt=_now(),
                    metrics=metrics,
                    gateReasons=gate,
                    message="Model mới không đạt yêu cầu, giữ nguyên model đang chạy",
                )
                return

            self._update(stage="ACTIVATING", metrics=metrics)
            target = self._registry.commit_version(
                staging, version, {"summary": candidate_summary, "report": candidate_report}
            )
            staging = None
            if not self._service.reload(target):
                raise RuntimeError(f"Không nạp được {target / MANIFEST_FILE}")
            with self._lock:
                requested_by = self._job["requestedBy"] if self._job else None
            self._registry.activate(version, requested_by)
            self._update(
                status=ACTIVATED,
                stage="DONE",
                finishedAt=_now(),
                activeVersion=version,
                message="Đã train lại và áp dụng model mới",
            )
        except Exception as exc:  # noqa: BLE001 - mọi lỗi đều phải ghi vào trạng thái job
            logger.exception("Anomaly model retraining failed")
            if staging is not None:
                self._registry.discard(staging)
            self._update(status=FAILED, stage="DONE", finishedAt=_now(), message=str(exc))
