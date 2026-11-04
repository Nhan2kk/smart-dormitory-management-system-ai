"""Train lại model bất thường khi BQL bấm nút trên giao diện, rồi tự áp dụng nếu đạt chất lượng.

Một lần train lại chạy trong luồng nền (mỗi thời điểm chỉ một job):

1. Gộp toàn bộ dữ liệu bình thường: telemetry sinh theo profile dùng chung với IoT + telemetry
   trong MongoDB (thiết bị thật và simulator của IoT). Đọc MongoDB lỗi thì job dừng (FAILED).
2. Train **ứng viên đo lường** (chế độ ``split``) bằng cấu hình đã chốt của model đang chạy, đánh
   giá ứng viên và model đang chạy trên cùng bộ kịch bản (``metrics.evaluate_detailed``).
3. Cổng chất lượng (``quality_gate``). Không đạt thì giữ model cũ.
4. Đạt thì train **model dùng thật** trên 100% dữ liệu (chế độ ``full``, cùng cấu hình), lưu phiên
   bản, đánh dấu áp dụng và nạp ngay vào service.

Mỗi lượt (kể cả bị từ chối/lỗi) được lưu hồ sơ đầy đủ vào lịch sử: dữ liệu, cấu hình, chỉ số của
ứng viên và model đang chạy, kết quả từng tiêu chí, thời gian, người chạy.
"""

import json
import logging
import tempfile
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
import sklearn  # type: ignore[import-untyped]

from app.core.exceptions import ConfigurationError, ConflictError
from app.modules.anomaly.training.dataset import series_key
from app.modules.anomaly.training.metrics import evaluate_detailed
from app.modules.anomaly.training.registry import ModelRegistry
from app.modules.anomaly.training.synthetic import (
    MILD_KINDS,
    generate_evaluation_anomalies,
    generate_normal,
)
from app.modules.anomaly.training.telemetry_data import TelemetryLoadResult
from app.modules.anomaly.training.trainer import (
    MANIFEST_FILE,
    TrainConfig,
    partition,
    train_models,
)

logger = logging.getLogger(__name__)

# Cổng chất lượng (đã chốt trong KE_HOACH_TRAIN_MODEL_TOAN_BO_DU_LIEU.md mục 2).
# Số lần bootstrap theo phòng cho khoảng tin cậy 95% trong báo cáo của model ứng viên.
REPORT_BOOTSTRAP_ITERATIONS = 100
MAX_FALSE_ALERTS_PER_ROOM_DAY = 0.05
MIN_PRECISION = 0.90
MIN_KIND_RECALL = 0.95
MAX_MEDIAN_DELAY_HOURS = 2.0
MAX_REAL_FALSE_ALERTS_PER_DAY = 0.10
# Chỉ xét báo nhầm trên dữ liệu thật khi đã chấm đủ 7 ngày giờ thật: với vài giờ, 1 lần báo nhầm
# đã thành ~2 lần/ngày và chặn mọi lần train lại, còn 0 lần thì không chứng minh được gì.
MIN_REAL_EVALUATED_HOURS = 7 * 24
MAX_NEW_ROOM_FALSE_ALERTS_PER_ROOM_DAY = 0.08
# Dung sai khi so với model đang chạy (tránh từ chối vì dao động nhỏ do ngẫu nhiên).
COMPARE_TOLERANCE = 0.01
EVALUATION_SEED = 7

RUNNING = "RUNNING"
ACTIVATED = "ACTIVATED"
REJECTED = "REJECTED"
FAILED = "FAILED"


class RetrainUnavailableError(ConfigurationError):
    """Chức năng train lại chưa được cấu hình (thiếu thư mục lưu model)."""


class RetrainAlreadyRunningError(ConflictError):
    """Đang có một lần train lại chưa xong."""


class TelemetryUnavailableError(RuntimeError):
    """Đã cấu hình MongoDB nhưng không đọc được telemetry: không train để tránh mất dữ liệu thật."""


TelemetryLoader = Callable[..., "list[dict[str, Any]] | TelemetryLoadResult"]
SampleGenerator = Callable[[], list[dict[str, Any]]]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    """Các chỉ số chính (phương pháp kết hợp ML + luật, như hệ thống chạy thật)."""
    overall = report["overall"]["combined"]
    kinds = report["byKind"]["combined"]
    by_source = report["falseAlertsBySource"]["combined"]
    return {
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
        "prAuc": overall["prAuc"],
        "falseAlertsPerRoomDay": overall["falseAlertsPerRoomDay"],
        "medianDelayHours": overall["medianDelayHours"],
        "kindRecall": {
            kind: values["recall"] for kind, values in kinds.items() if kind not in MILD_KINDS
        },
        "mildRecall": report["mildSensitivity"]["combined"]["recall"],
        "realFalseAlertsPerDay": by_source.get("REAL"),
        "realEvaluatedHours": report.get("normalHoursBySource", {}).get("REAL", 0),
        "holdoutFalseAlertsPerRoomDay": report.get("falseAlertsBySplit", {})
        .get("combined", {})
        .get("holdout"),
        "confusion": overall["confusion"],
    }


def gate_checks(candidate: dict[str, Any], current: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Từng tiêu chí của cổng chất lượng; ``code`` để giao diện dịch, ``passed`` là kết quả."""
    checks = [
        {
            "code": "FALSE_ALERTS",
            "value": candidate["falseAlertsPerRoomDay"],
            "limit": MAX_FALSE_ALERTS_PER_ROOM_DAY,
            "passed": candidate["falseAlertsPerRoomDay"] <= MAX_FALSE_ALERTS_PER_ROOM_DAY,
        },
        {
            "code": "PRECISION",
            "value": candidate["precision"],
            "limit": MIN_PRECISION,
            "passed": candidate["precision"] >= MIN_PRECISION,
        },
    ]
    for kind, recall in sorted(candidate["kindRecall"].items()):
        checks.append(
            {
                "code": "KIND_RECALL",
                "kind": kind,
                "value": recall,
                "limit": MIN_KIND_RECALL,
                "passed": recall >= MIN_KIND_RECALL,
            }
        )
    delay = candidate.get("medianDelayHours")
    checks.append(
        {
            "code": "DETECTION_DELAY",
            "value": delay,
            "limit": MAX_MEDIAN_DELAY_HOURS,
            "passed": delay is not None and delay <= MAX_MEDIAN_DELAY_HOURS,
        }
    )
    real = candidate.get("realFalseAlertsPerDay")
    real_hours = candidate.get("realEvaluatedHours") or 0
    if real is not None and real_hours >= MIN_REAL_EVALUATED_HOURS:
        checks.append(
            {
                "code": "REAL_FALSE_ALERTS",
                "value": real,
                "limit": MAX_REAL_FALSE_ALERTS_PER_DAY,
                "hours": real_hours,
                "passed": real <= MAX_REAL_FALSE_ALERTS_PER_DAY,
            }
        )
    holdout = candidate.get("holdoutFalseAlertsPerRoomDay")
    if holdout is not None:
        checks.append(
            {
                "code": "NEW_ROOM_FALSE_ALERTS",
                "value": holdout,
                "limit": MAX_NEW_ROOM_FALSE_ALERTS_PER_ROOM_DAY,
                "passed": holdout <= MAX_NEW_ROOM_FALSE_ALERTS_PER_ROOM_DAY,
            }
        )
    if current:
        checks.append(
            {
                "code": "F1_NOT_WORSE",
                "value": candidate["f1"],
                "limit": round(current["f1"] - COMPARE_TOLERANCE, 4),
                "passed": candidate["f1"] + COMPARE_TOLERANCE >= current["f1"],
            }
        )
        for kind, recall in sorted(current.get("kindRecall", {}).items()):
            new_recall = candidate["kindRecall"].get(kind, 0.0)
            checks.append(
                {
                    "code": "KIND_RECALL_NOT_WORSE",
                    "kind": kind,
                    "value": new_recall,
                    "limit": round(recall - COMPARE_TOLERANCE, 4),
                    "passed": new_recall + COMPARE_TOLERANCE >= recall,
                }
            )
    return checks


GATE_MESSAGES = {
    "FALSE_ALERTS": "Báo nhầm {value} lần/phòng/ngày, vượt ngưỡng {limit}",
    "PRECISION": "Precision {value} thấp hơn ngưỡng {limit}",
    "KIND_RECALL": "Bắt sự cố {kind} {value} thấp hơn ngưỡng {limit}",
    "DETECTION_DELAY": "Độ trễ phát hiện {value} giờ vượt ngưỡng {limit} giờ",
    "REAL_FALSE_ALERTS": "Báo nhầm trên dữ liệu thật {value} lần/ngày, vượt ngưỡng {limit}",
    "NEW_ROOM_FALSE_ALERTS": "Báo nhầm ở phòng mới {value} lần/phòng/ngày, vượt ngưỡng {limit}",
    "F1_NOT_WORSE": "F1 {value} kém hơn model đang chạy (tối thiểu {limit})",
    "KIND_RECALL_NOT_WORSE": "Bắt sự cố {kind} {value} kém hơn model đang chạy (tối thiểu {limit})",
}


def quality_gate(candidate: dict[str, Any], current: dict[str, Any] | None) -> list[str]:
    """Danh sách lý do không đạt (tiếng Việt, để ghi log/hiển thị); rỗng nghĩa là đạt."""
    return [
        GATE_MESSAGES[check["code"]].format(**check)
        for check in gate_checks(candidate, current)
        if not check["passed"]
    ]


def default_anomaly_generator() -> list[dict[str, Any]]:
    return generate_evaluation_anomalies(seed=EVALUATION_SEED)


def environment_info() -> dict[str, Any]:
    from app.modules.anomaly.training.profile import PROFILE_VERSION

    return {
        "profileVersion": PROFILE_VERSION,
        "libraries": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }


def active_train_config(models_dir: Path) -> TrainConfig:
    """Cấu hình đã chốt của model đang chạy (mặc định nếu model cũ chưa ghi cấu hình)."""
    try:
        manifest = json.loads((models_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return TrainConfig()
    return TrainConfig.from_dict(manifest.get("train_config"))


def held_out_filter(manifest: dict[str, Any]) -> Callable[[dict[str, Any]], bool]:
    splits = manifest["dataset"]["splits"]

    def keep(sample: dict[str, Any]) -> bool:
        split = splits.get(series_key(sample))
        return split is not None and partition(sample["timestamp"], split) == "test"

    return keep


def data_info(
    normal: list[dict[str, Any]], manifest: dict[str, Any], telemetry: dict[str, Any] | None
) -> dict[str, Any]:
    dataset = manifest["dataset"]
    return {
        "samples": len(normal),
        "rooms": len({sample["room_code"] for sample in normal}),
        "bySource": dataset.get("samples_by_source"),
        "trainHoursBySource": dataset.get("train_hours_by_source"),
        "byOccupancy": dataset.get("train_samples_by_occupancy"),
        "timeRange": dataset.get("time_range"),
        "telemetry": telemetry,
        "warning": (telemetry or {}).get("warning"),
    }


class RetrainJobManager:
    def __init__(
        self,
        registry: ModelRegistry,
        service: Any,
        telemetry_loader: TelemetryLoader | None = None,
        normal_generator: SampleGenerator = generate_normal,
        anomaly_generator: SampleGenerator = default_anomaly_generator,
    ) -> None:
        self._registry = registry
        self._service = service
        self._telemetry_loader = telemetry_loader
        self._normal_generator = normal_generator
        self._anomaly_generator = anomaly_generator
        self._lock = threading.Lock()
        self._feedback: list[dict[str, Any]] = []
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

    def current_job(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._job) if self._job else None

    def start(
        self, requested_by: str | None, feedback: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        if not self._registry.enabled:
            raise RetrainUnavailableError("Chưa cấu hình ANOMALY_MODEL_STORE_DIR cho AI service")
        with self._lock:
            if self._job and self._job["status"] == RUNNING:
                raise RetrainAlreadyRunningError("Đang có một lần train lại chưa hoàn tất")
            self._job = {
                "id": uuid.uuid4().hex,
                "trigger": "UI_RETRAIN",
                "status": RUNNING,
                "stage": "PREPARING_DATA",
                "requestedBy": requested_by,
                "startedAt": _now(),
                "finishedAt": None,
                "durationSeconds": None,
                "previousVersion": self._service.model_version,
                "candidateVersion": None,
                "activeVersion": self._service.model_version,
                "message": None,
                "gateReasons": [],
                "gateChecks": [],
                "data": None,
                "config": None,
                "metrics": None,
                "evaluation": None,
                "environment": environment_info(),
                "artifacts": None,
                "feedback": {
                    "falseAlarms": sum(
                        1 for f in feedback or [] if f.get("verdict") == "FALSE_ALARM"
                    ),
                    "trueIncidents": sum(
                        1 for f in feedback or [] if f.get("verdict") == "TRUE_INCIDENT"
                    ),
                },
            }
            self._feedback = list(feedback or [])
            job = dict(self._job)
        self._registry.save_job(job)
        threading.Thread(target=self._run, name=f"anomaly-retrain-{job['id']}", daemon=True).start()
        return job

    def _update(self, **changes: Any) -> None:
        with self._lock:
            assert self._job is not None
            self._job.update(changes)
            if changes.get("finishedAt"):
                started = datetime.fromisoformat(self._job["startedAt"])
                finished = datetime.fromisoformat(changes["finishedAt"])
                self._job["durationSeconds"] = round((finished - started).total_seconds(), 1)
            job = dict(self._job)
        self._registry.save_job(job)

    def _load_normal(self) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        normal = self._normal_generator()
        if self._telemetry_loader is None:
            return normal, None
        try:
            loaded = (
                self._telemetry_loader(feedback=self._feedback)
                if self._feedback
                else self._telemetry_loader()
            )
        except Exception as exc:  # noqa: BLE001 - mọi lỗi đọc đều dừng job
            # Train tiếp chỉ với dữ liệu sinh sẽ cho ra model mất dữ liệu thật và phản hồi của
            # nhân viên, mà vẫn dễ qua cổng chất lượng và được áp dụng âm thầm.
            raise TelemetryUnavailableError(
                "Không đọc được telemetry từ MongoDB nên không train lại, "
                f"giữ model đang chạy: {exc}"
            ) from exc
        if isinstance(loaded, TelemetryLoadResult):
            return normal + loaded.samples, loaded.stats()
        return normal + loaded, {"kept": len(loaded)}

    def _run(self) -> None:
        from app.modules.anomaly.service import AnomalyDetectionService

        staging = None
        try:
            self._update(stage="LOADING_DATA")
            normal, telemetry = self._load_normal()
            config = active_train_config(self._service.models_dir)
            self._update(stage="TRAINING", config=config.to_dict())

            version = f"v3-iforest-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
            with tempfile.TemporaryDirectory() as measure_dir:
                measured = train_models(normal, Path(measure_dir), version, config, "split")
                self._update(stage="EVALUATING", data=data_info(normal, measured, telemetry))
                anomalies = self._anomaly_generator()
                keep = held_out_filter(measured)
                candidate_service = AnomalyDetectionService(models_dir=Path(measure_dir))
                if not candidate_service.models_verified:
                    raise RuntimeError("Model vừa train không nạp được")
                candidate_report = evaluate_detailed(
                    candidate_service, normal, anomalies, keep, REPORT_BOOTSTRAP_ITERATIONS
                )
            candidate = summarize_report(candidate_report)
            current = None
            current_report = None
            if self._service.models_verified:
                # Đánh giá model đang chạy trên cùng dữ liệu và cùng mốc chia để so sánh công bằng.
                current_report = evaluate_detailed(self._service, normal, anomalies, keep)
                current = summarize_report(current_report)
            checks = gate_checks(candidate, current)
            reasons = quality_gate(candidate, current)
            metrics = {"candidate": candidate, "current": current}
            evaluation = {"candidate": candidate_report, "current": current_report}

            if reasons:
                self._update(
                    status=REJECTED,
                    stage="DONE",
                    finishedAt=_now(),
                    candidateVersion=version,
                    metrics=metrics,
                    evaluation=evaluation,
                    gateChecks=checks,
                    gateReasons=reasons,
                    message="Model mới không đạt yêu cầu, giữ nguyên model đang chạy",
                )
                return

            # Đạt: train model dùng thật trên 100% dữ liệu với cùng cấu hình.
            self._update(
                stage="TRAINING_FULL",
                candidateVersion=version,
                metrics=metrics,
                evaluation=evaluation,
                gateChecks=checks,
            )
            staging = self._registry.staging_dir(version)
            manifest = train_models(normal, staging, version, config, "full")
            self._update(stage="ACTIVATING", artifacts=manifest["artifacts"])
            target = self._registry.commit_version(
                staging, version, {"summary": candidate, "report": candidate_report}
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


__all__ = [
    "ACTIVATED",
    "FAILED",
    "REJECTED",
    "RUNNING",
    "RetrainAlreadyRunningError",
    "RetrainJobManager",
    "RetrainUnavailableError",
    "TelemetryUnavailableError",
    "default_anomaly_generator",
    "gate_checks",
    "quality_gate",
    "summarize_report",
]
